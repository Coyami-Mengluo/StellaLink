using System.Buffers.Binary;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace StellaLink.Core;

/// <summary>Only data files. A renamed executable, a Git LFS pointer, or an HTML error must not reach the image engine.</summary>
public static class ImageWeights
{
    public static bool IsSafeTensors(string name) => name.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase);
    public static bool IsShard(string name) => IsSafeTensors(name) &&
        Regex.IsMatch(name, @"-[0-9]+-of-[0-9]+\.safetensors$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
    public static bool Supported(string name) => name.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ||
        IsSafeTensors(name) && !IsShard(name);

    // Returns true for raw Diffusers U-Nets that need their text encoder for model detection.
    internal static async Task<bool> CheckAsync(Stream file, string name, CancellationToken token)
    {
        if (!Supported(name)) throw new InvalidDataException("请选择完整的 GGUF 或 SafeTensors 文件，暂不支持 SafeTensors 分片。");
        if (file.Length < 24) throw new InvalidDataException("权重文件太短，请检查下载是否完整。");
        if (!IsSafeTensors(name))
        {
            await GgufLayout.CheckLocalAsync(file, token).ConfigureAwait(false);
            return false;
        }
        file.Position = 0;
        byte[] prefix = new byte[8];
        await file.ReadExactlyAsync(prefix, token).ConfigureAwait(false);
        long length = BinaryPrimitives.ReadInt64LittleEndian(prefix);
        long payload = file.Length - length - 8;
        if (length is < 2 or > 100_000_000 || payload <= 0) throw Invalid();
        byte[] bytes = new byte[(int)length];
        await file.ReadExactlyAsync(bytes, token).ConfigureAwait(false);
        try
        {
            if (bytes[0] != (byte)'{') throw Invalid();
            using var doc = JsonDocument.Parse(bytes, new JsonDocumentOptions { MaxDepth = 12 });
            if (doc.RootElement.ValueKind != JsonValueKind.Object) throw Invalid();
            HashSet<string> names = new(StringComparer.Ordinal);
            List<(long Start, long End)> ranges = [];
            foreach (var entry in doc.RootElement.EnumerateObject())
            {
                token.ThrowIfCancellationRequested();
                if (!names.Add(entry.Name) || names.Count > 250_000 || entry.Value.ValueKind != JsonValueKind.Object)
                    throw Invalid();
                if (entry.NameEquals("__metadata__")) continue;
                if (!entry.Value.TryGetProperty("dtype", out var type) || type.ValueKind != JsonValueKind.String ||
                    !entry.Value.TryGetProperty("shape", out var shape) || shape.ValueKind != JsonValueKind.Array ||
                    !entry.Value.TryGetProperty("data_offsets", out var offsets) || offsets.ValueKind != JsonValueKind.Array ||
                    offsets.GetArrayLength() != 2 || !offsets[0].TryGetInt64(out var start) ||
                    !offsets[1].TryGetInt64(out var end) || start < 0 || end < start || end > payload)
                    throw Invalid();
                foreach (var dimension in shape.EnumerateArray())
                    if (!dimension.TryGetInt64(out var count) || count < 0) throw Invalid();
                ranges.Add((start, end));
            }
            ranges.Sort();
            long next = 0;
            foreach (var range in ranges)
            {
                if (range.Start != next) throw Invalid();
                next = range.End;
            }
            if (next != payload) throw Invalid();
            return names.Contains("conv_in.weight") && names.Any(n => n.StartsWith("down_blocks.", StringComparison.Ordinal));
        }
        catch (Exception e) when (e is JsonException or InvalidOperationException) { throw Invalid(); }

        static InvalidDataException Invalid() => new("SafeTensors 索引或数据区无效。请检查模型类型和文件完整性。");
    }
}
