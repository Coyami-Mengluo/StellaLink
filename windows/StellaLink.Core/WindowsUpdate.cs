using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace StellaLink.Core;

public sealed class WindowsRelease
{
    public string Version { get; }
    public string Edition { get; }
    public string Installer { get; }
    public long Bytes { get; }
    public string Sha256 { get; }
    internal WindowsRelease(string version,string edition,string installer,long bytes,string sha256)
    {
        Version = version;
        Edition = edition;
        Installer = installer;
        Bytes = bytes;
        Sha256 = sha256;
    }
}

/// <summary>Only an authenticated manifest can name the exact installer for this edition.
/// The update channel is separate from the Android release tag.</summary>
public sealed class WindowsUpdate : IDisposable
{
    private const int Limit = 32768;
    private const string Channel = "https://github.com/Coyami-Mengluo/StellaLink/releases/download/windows-latest/";
    private readonly HttpClient client;
    private readonly byte[] key;
    private readonly string installed;
    private WindowsRelease? selected;
    public static string Current => typeof(WindowsUpdate).Assembly
        .GetCustomAttribute<AssemblyInformationalVersionAttribute>()!.InformationalVersion.Split('+')[0];
    public const string Edition = "standard";
    internal static byte[] PinnedKey()
    {
        using var stream = typeof(WindowsUpdate).Assembly.GetManifestResourceStream("StellaLink.UpdatePublicKey")!;
        using var reader = new StreamReader(stream);
        return Convert.FromBase64String(reader.ReadToEnd().Trim());
    }
    public WindowsUpdate(HttpMessageHandler? handler = null) : this(handler,PinnedKey(),Current) { }
    internal WindowsUpdate(HttpMessageHandler? handler,byte[] publicKey,string version)
    {
        key = publicKey;
        installed = version;
        client = new HttpClient(handler ?? new SocketsHttpHandler {
            AllowAutoRedirect=false, UseCookies=false, UseProxy=true, ConnectTimeout=TimeSpan.FromSeconds(14)
        }) { Timeout = Timeout.InfiniteTimeSpan };
        client.DefaultRequestHeaders.UserAgent.ParseAdd("StellaLink-Windows/" + Current);
        client.DefaultRequestHeaders.AcceptEncoding.ParseAdd("identity");
    }
    public void Dispose() => client.Dispose();
    internal static (int,int,int,int) VersionKey(string version)
    {
        var m = Regex.Match(version,@"\A(0|[1-9][0-9]{0,4})\.(0|[1-9][0-9]{0,4})\.(0|[1-9][0-9]{0,4})(?:-preview\.([1-9][0-9]{0,4}))?\z",
            RegexOptions.CultureInvariant);
        if (!m.Success) throw new InvalidDataException("无法识别 Windows 版本号。");
        return (int.Parse(m.Groups[1].Value),int.Parse(m.Groups[2].Value),int.Parse(m.Groups[3].Value),
            m.Groups[4].Success ? int.Parse(m.Groups[4].Value) : int.MaxValue);
    }
    internal const string InstallerName = "StellaLink-Windows-x64-Setup.exe";

    internal static WindowsRelease VerifyManifest(byte[] envelope,byte[] publicKey,string edition)
    {
        if (envelope.Length is < 1 or > Limit) throw new InvalidDataException("更新清单长度异常。");
        try
        {
            using var wrapper = JsonDocument.Parse(envelope);
            byte[] payload = wrapper.RootElement.GetProperty("payload").GetBytesFromBase64();
            byte[] signature = wrapper.RootElement.GetProperty("signature").GetBytesFromBase64();
            using var signing = ECDsa.Create();
            signing.ImportSubjectPublicKeyInfo(publicKey,out int used);
            if (used != publicKey.Length || !signing.VerifyData(payload,signature,HashAlgorithmName.SHA256,
                DSASignatureFormat.IeeeP1363FixedFieldConcatenation))
                throw new InvalidDataException("Windows 更新签名验证失败。");
            using var data = JsonDocument.Parse(payload);
            var json = data.RootElement;
            if (json.GetProperty("format").GetInt32() != 1 || json.GetProperty("product").GetString() != "StellaLink-Windows-x64")
                throw new InvalidDataException("更新清单与 Windows 版不匹配。");
            string version = json.GetProperty("version").GetString() ?? "";
            VersionKey(version);
            var row = json.GetProperty("assets").EnumerateArray().Single(e => e.GetProperty("edition").GetString() == edition);
            string installer = InstallerName;
            string digest = row.GetProperty("sha256").GetString() ?? "";
            long bytes = row.GetProperty("bytes").GetInt64();
            if (row.GetProperty("name").GetString() != installer || bytes is <= 0 or > 2147483648L ||
                digest.Length != 64 || !digest.All(Uri.IsHexDigit))
                throw new InvalidDataException("安装包清单无效。");
            return new(version,edition,installer,bytes,digest);
        }
        catch (Exception e) when (e is CryptographicException or JsonException or KeyNotFoundException or
            InvalidOperationException or FormatException or OverflowException)
        {
            throw new InvalidDataException("无法验证 Windows 更新清单。",e);
        }
    }

    private async Task<HttpResponseMessage> RequestAsync(string name,CancellationToken token)
    {
        var url = new Uri(Channel + name);
        for (int step = 0; step < 6; step++)
        {
            if (url.Scheme != Uri.UriSchemeHttps || !url.IsDefaultPort || url.UserInfo.Length != 0 ||
                url.IdnHost is not ("github.com" or "release-assets.githubusercontent.com" or
                    "objects.githubusercontent.com" or "github-releases.githubusercontent.com"))
                throw new InvalidDataException("更新服务器重定向异常，已停止。");
            using var request = new HttpRequestMessage(HttpMethod.Get,url);
            request.Headers.CacheControl = new() { NoCache=true };
            var response = await client.SendAsync(request,HttpCompletionOption.ResponseHeadersRead,token).ConfigureAwait(false);
            if (response.StatusCode == HttpStatusCode.OK) return response;
            using (response)
            {
                int code = (int)response.StatusCode;
                if (code is 301 or 302 or 303 or 307 or 308 && response.Headers.Location is Uri target)
                {
                    url = new Uri(url,target);
                    continue;
                }
                if (code == 404 && name == "windows-x64.json") throw new IOException("发布页暂未提供 Windows 更新清单。");
                throw new IOException($"更新服务返回 HTTP {code}，请稍后重试。");
            }
        }
        throw new InvalidDataException("更新重定向次数过多。");
    }

    public async Task<WindowsRelease?> CheckAsync(CancellationToken token)
    {
        selected = null;
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(token);
        timeout.CancelAfter(TimeSpan.FromSeconds(30));
        using var response = await RequestAsync("windows-x64.json",timeout.Token).ConfigureAwait(false);
        if (response.Content.Headers.ContentLength > Limit) throw new InvalidDataException("更新清单过大。");
        await using var stream = await response.Content.ReadAsStreamAsync(timeout.Token).ConfigureAwait(false);
        byte[] data = new byte[Limit+1];
        int n = 0;
        while (n < data.Length)
        {
            int read = await stream.ReadAsync(data.AsMemory(n),timeout.Token).ConfigureAwait(false);
            if (read == 0) break;
            n += read;
        }
        var release = VerifyManifest(data[..n],key,Edition);
        if (VersionKey(release.Version).CompareTo(VersionKey(installed)) > 0) selected = release;
        return selected;
    }

    private void EnsureSelected(WindowsRelease item)
    {
        if (!ReferenceEquals(selected,item) || item.Edition != Edition ||
            VersionKey(item.Version).CompareTo(VersionKey(installed)) <= 0)
            throw new InvalidOperationException("请重新检查更新。");
    }

    private static string CacheName(WindowsRelease item,string folder) =>
        Path.Combine(folder,$"StellaLink-{item.Version}-{item.Edition}-{item.Sha256[..12]}.exe");

    public async Task DownloadAsync(WindowsRelease item,string folder,IProgress<long>? progress,CancellationToken token)
    {
        EnsureSelected(item);
        Directory.CreateDirectory(folder);
        var path = CacheName(item,folder);
        if (File.Exists(path))
        {
            try
            {
                using var existing = await LockVerifiedAsync(item,folder,token).ConfigureAwait(false);
                progress?.Report(item.Bytes);
                return;
            }
            catch (InvalidDataException) { File.Delete(path); }
        }
        var tmp = Path.Combine(folder,Guid.NewGuid().ToString("N")+".tmp");
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(token);
        timeout.CancelAfter(TimeSpan.FromSeconds(45));
        using var response = await RequestAsync(item.Installer,timeout.Token).ConfigureAwait(false);
        if (response.Content.Headers.ContentLength is long length && length != item.Bytes)
            throw new InvalidDataException("更新包大小与签名清单不符。");
        try
        {
            using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            await using var source = await response.Content.ReadAsStreamAsync(timeout.Token).ConfigureAwait(false);
            await using (var output = new FileStream(tmp,FileMode.CreateNew,FileAccess.Write,FileShare.None,65536,true))
            {
                byte[] buf = new byte[256*1024];
                long total = 0, notified = 0;
                while (true)
                {
                    timeout.CancelAfter(TimeSpan.FromSeconds(45));
                    int n = await source.ReadAsync(buf,timeout.Token).ConfigureAwait(false);
                    if (n == 0) break;
                    total += n;
                    if (total > item.Bytes) throw new InvalidDataException("安装包长度超出签名清单。");
                    hash.AppendData(buf,0,n);
                    await output.WriteAsync(buf.AsMemory(0,n),timeout.Token).ConfigureAwait(false);
                    if (total - notified > 512*1024 || total == item.Bytes)
                    {
                        progress?.Report(total);
                        notified = total;
                    }
                }
                if (total != item.Bytes || !Matches(item,hash.GetHashAndReset()))
                    throw new InvalidDataException("更新文件校验失败，请重新下载。");
            }
            token.ThrowIfCancellationRequested();
            EnsureSelected(item);
            File.Move(tmp,path,overwrite:false);
        }
        finally { if (File.Exists(tmp)) File.Delete(tmp); }
    }

    private static bool Matches(WindowsRelease item,byte[] hash) =>
        Convert.ToHexString(hash).Equals(item.Sha256,StringComparison.OrdinalIgnoreCase);

    // Keep the handle open without write/delete sharing until the installer process is created.
    public async Task<FileStream> LockVerifiedAsync(WindowsRelease item,string folder,CancellationToken token)
    {
        EnsureSelected(item);
        var file = new FileStream(CacheName(item,folder),FileMode.Open,FileAccess.Read,FileShare.Read,1<<20,
            FileOptions.Asynchronous | FileOptions.SequentialScan);
        try
        {
            if (file.Length != item.Bytes || !Matches(item,await SHA256.HashDataAsync(file,token).ConfigureAwait(false)))
                throw new InvalidDataException("更新包已变化，请重新下载。");
            EnsureSelected(item);
            return file;
        }
        catch { file.Dispose(); throw; }
    }
}
