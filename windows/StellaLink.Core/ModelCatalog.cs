using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace StellaLink.Core;

public enum ModelSource { ModelScope, HuggingFace }

public sealed record Repository(ModelSource Source, string Id, long Downloads = 0, long Likes = 0,
    string License = "", string Revision = "")
{
    internal static bool ValidId(string id) => id.Length is > 2 and <= 300 &&
        id.Split('/') is [var owner, var name] && ValidPart(owner) && ValidPart(name) &&
        !id.Any(char.IsWhiteSpace);

    internal static bool ValidPart(string part) => part.Length is > 0 and <= 512 && part is not "." and not ".." &&
        !part.Any(c => char.IsControl(c) || c is '\\' or '/' or '\u202A' or '\u202B' or '\u202C' or '\u202D' or '\u202E');

    internal static string Escape(string path)
    {
        var parts = path.Split('/');
        if (!parts.All(ValidPart)) throw new InvalidDataException("仓库路径无效。");
        return string.Join('/', parts.Select(Uri.EscapeDataString));
    }

    public static Repository? Direct(string input, ModelSource source)
    {
        string raw = input.Trim();
        if (raw.Contains("://", StringComparison.Ordinal))
        {
            if (!Uri.TryCreate(raw, UriKind.Absolute, out var link) || link.Scheme != Uri.UriSchemeHttps ||
                !link.IsDefaultPort || link.UserInfo.Length != 0)
                throw new ArgumentException("请使用公开仓库的 HTTPS 链接。");
            source = link.IdnHost switch {
                "modelscope.cn" or "www.modelscope.cn" => ModelSource.ModelScope,
                "huggingface.co" or "www.huggingface.co" => ModelSource.HuggingFace,
                _ => throw new ArgumentException("仅支持魔搭或 Hugging Face 公开仓库链接。")
            };
            var parts = link.AbsolutePath.Trim('/').Split('/');
            int start = source == ModelSource.ModelScope && parts[0] == "models" ? 1 : 0;
            if (parts.Length < start + 2) throw new ArgumentException("仓库链接不完整。");
            raw = Uri.UnescapeDataString(parts[start]) + "/" + Uri.UnescapeDataString(parts[start + 1]);
        }
        else if (!raw.Contains('/')) return null;
        if (!ValidId(raw)) throw new ArgumentException("请输入作者名/仓库名，或粘贴公开仓库链接。");
        return new(source, raw);
    }

    internal void Check()
    {
        if (!Enum.IsDefined(Source) || !ValidId(Id) || (Revision.Length != 0 &&
            (Revision.Length != 40 || !Revision.All(Uri.IsHexDigit))))
            throw new InvalidDataException("仓库名称或版本无效。");
    }

    internal string Host => Source == ModelSource.ModelScope ? "https://www.modelscope.cn" : "https://huggingface.co";
    internal string Branch => Revision.Length != 0 ? Revision : Source == ModelSource.ModelScope ? "master" : "main";
    internal string DownloadUrl(ModelPart part)
    {
        Check();
        part.Check();
        var prefix = Source == ModelSource.ModelScope ? "/models/" : "/";
        return $"{Host}{prefix}{Escape(Id)}/resolve/{Branch}/{Escape(part.Path)}";
    }
}

public sealed record ModelPage(IReadOnlyList<Repository> Repositories, string? Next, long? Total = null);

public sealed record ModelPart(string Path, long Size, string Sha256)
{
    internal void Check()
    {
        if (Path.Length > 1024 || !ImageWeights.Supported(Path) ||
            !Path.Split('/').All(Repository.ValidPart) || Size is < 24 or > (1L << 40) ||
            Sha256.Length != 0 && (Sha256.Length != 64 || !Sha256.All(Uri.IsHexDigit)))
            throw new InvalidDataException("权重文件的路径、大小或 SHA-256 无效。");
    }
}

public sealed record ModelVariant(Repository Repo, string Path, ModelPart[] Parts, int Expected)
{
    private static readonly Regex Split = new(@"^(.+)-([0-9]{5})-of-([0-9]{5})\.gguf$",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
    private static readonly Regex Format = new(@"(?:^|[-_. ])([IT]?Q[0-9][A-Z0-9_]*|BF16|F16|F32|F8_E4M3|MXFP4|NVFP4|PTQ1_0)(?=[.\- ]|$)",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    [JsonIgnore] public string Name => System.IO.Path.GetFileName(Path);
    [JsonIgnore] public bool SafeTensors => ImageWeights.IsSafeTensors(Path);
    [JsonIgnore] public string Quant => Format.Matches(Name).LastOrDefault()?.Groups[1].Value.ToUpperInvariant() ??
        (SafeTensors ? Name.Contains(".fp16.",StringComparison.OrdinalIgnoreCase) ? "FP16" : "SafeTensors" : "GGUF");
    [JsonIgnore] public string LocalName => SafeTensors && Path.Contains('/') ?
        Path.Split('/')[^2] + "-" + Name : Name;
    [JsonIgnore] public long Size => Parts.Sum(p => p.Size);
    [JsonIgnore] public bool VerifiedSource => Parts.All(p => p.Sha256.Length == 64);
    [JsonIgnore] public bool Complete => Expected is >= 1 and <= 512 && Parts.Length == Expected && Size <= 1L << 40;
    [JsonIgnore] public bool Projector => Name.Contains("mmproj", StringComparison.OrdinalIgnoreCase);

    internal void Check()
    {
        if (!Complete || SafeTensors && Expected != 1) throw new InvalidDataException("分片不完整或文件过大。");
        var group = Group(Repo, Parts);
        if (group.Count != 1 || group[0].Path != Path || !group[0].Complete || !Parts.SequenceEqual(group[0].Parts))
            throw new InvalidDataException("文件清单不一致，请重新选择。");
    }

    public static IReadOnlyList<ModelVariant> Group(Repository repo, IEnumerable<ModelPart> files)
    {
        repo.Check();
        var unique = new Dictionary<string,ModelPart>(StringComparer.Ordinal);
        var result = new List<ModelVariant>();
        var groups = new Dictionary<(string Path, int Count), SortedDictionary<int, ModelPart>>();
        foreach (var f in files)
        {
            f.Check();
            if (!unique.TryAdd(f.Path,f))
            {
                if (unique[f.Path] != f) throw new InvalidDataException("目录中同名文件大小或摘要不一致。");
                continue;
            }
            var match = Split.Match(f.Path);
            if (!match.Success) { result.Add(new(repo, f.Path, [f], 1)); continue; }
            int index = int.Parse(match.Groups[2].Value), count = int.Parse(match.Groups[3].Value);
            if (index < 1 || index > count) continue;
            var key = (match.Groups[1].Value + ".gguf", count);
            if (!groups.TryGetValue(key, out var parts)) groups.Add(key, parts = []);
            parts.Add(index,f);
        }
        foreach (var (key, parts) in groups)
            result.Add(new(repo,key.Path,parts.Values.ToArray(),key.Count));
        return result.OrderByDescending(f => f.Complete).ThenBy(f => f.Projector)
            .ThenBy(f => f.Size).ThenBy(f => f.Path, StringComparer.OrdinalIgnoreCase).ToArray();
    }
}
