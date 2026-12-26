using System.Buffers.Binary;
using System.Globalization;
using System.Net;
using System.Net.Security;
using System.Net.Sockets;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Authentication;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text;

[assembly: InternalsVisibleTo("Checks")]

namespace StellaLink.Core;

/// <summary>Ephemeral credentials for the phone's dedicated TLS listener. Never serialize this object.</summary>
public sealed class PhoneEndpoint
{
    internal IPAddress Address { get; }
    internal int Port { get; }
    internal byte[] Pin { get; }
    internal string Key { get; }

    public PhoneEndpoint(string url, string fingerprint, string key) : this(url, fingerprint, key, false) { }
    internal PhoneEndpoint(string url, string fingerprint, string key, bool allowLoopback)
    {
        if (!Uri.TryCreate(url.Trim(), UriKind.Absolute, out var uri) || uri.Scheme != "https" ||
            uri.UserInfo.Length != 0 || uri.Query.Length != 0 || uri.Fragment.Length != 0 ||
            uri.AbsolutePath.TrimEnd('/') is not ("" or "/v1") || uri.Port < 1024 ||
            !IPAddress.TryParse(uri.Host, out var ip) || ip.AddressFamily != AddressFamily.InterNetwork)
            throw new ArgumentException("请填写手机显示的 HTTPS 内网地址，含端口和 /v1");
        var octets = ip.GetAddressBytes();
        if (!(octets[0] == 10 || octets[0] == 172 && octets[1] is >= 16 and <= 31 ||
              octets[0] == 192 && octets[1] == 168 || allowLoopback && IPAddress.IsLoopback(ip)))
            throw new ArgumentException("分层协同仅支持内网 IPv4 地址");
        var pin = string.Concat(fingerprint.Where(c => c != ':' && !char.IsWhiteSpace(c)));
        if (pin.Length != 64 || !pin.All(Uri.IsHexDigit))
            throw new ArgumentException("请输入手机显示的 64 位 SHA-256 证书指纹");
        key = key.Trim();
        if (!key.StartsWith("sk-sl-", StringComparison.Ordinal) || key.Length != 49 ||
            key.Any(c => !char.IsAsciiLetterOrDigit(c) && c != '-' && c != '_'))
            throw new ArgumentException("请复制手机显示的完整访问密钥");
        Address = ip;
        Port = uri.Port;
        Pin = Convert.FromHexString(pin);
        Key = key;
    }

    public static string FingerprintFromPem(string pem)
    {
        using var certificate = X509Certificate2.CreateFromPem(pem);
        return certificate.GetCertHashString(HashAlgorithmName.SHA256);
    }

    internal bool Matches(X509Certificate? certificate, SslPolicyErrors errors)
    {
        if (certificate == null || (errors & SslPolicyErrors.RemoteCertificateNotAvailable) != 0)
            return false;
        using var leaf = new X509Certificate2(certificate);
        var now = DateTime.UtcNow;
        // The Android listener rotates a self-signed certificate at each start.
        // Only this exact leaf, within validity, for this IP SAN is accepted.
        return CryptographicOperations.FixedTimeEquals(Pin, leaf.GetCertHash(HashAlgorithmName.SHA256))
            && now >= leaf.NotBefore.ToUniversalTime() && now <= leaf.NotAfter.ToUniversalTime()
            && leaf.MatchesHostname(Address.ToString(), allowWildcards: false, allowCommonName: false);
    }
}

internal static class Wire
{
    internal const string Upgrade = "stellalink-layers/1";
    internal const string Route = "/v1/stella/layers";
    internal const int MaxBatch = 16;
    internal const int HeaderBytes = 16;

    internal static void Frame(Span<byte> dst, int operation, int pos, int count)
    {
        "SL01"u8.CopyTo(dst);
        BinaryPrimitives.WriteInt32LittleEndian(dst[4..], operation);
        BinaryPrimitives.WriteInt32LittleEndian(dst[8..], pos);
        BinaryPrimitives.WriteInt32LittleEndian(dst[12..], count);
    }

    // Do not buffer past the upgrade, or the first binary bytes may be lost.
    internal static (string, Dictionary<string, string>) Headers(Stream socket)
    {
        int left = 16384;
        string Line()
        {
            StringBuilder value = new();
            while (left-- > 0)
            {
                int c = socket.ReadByte();
                if (c == -1) throw new EndOfStreamException("协同连接已关闭");
                if (c == '\r' && socket.ReadByte() == '\n') { left--; return value.ToString(); }
                if (c < 32 || c > 126) throw new InvalidDataException("协同响应头格式不正确");
                value.Append((char)c);
            }
            throw new InvalidDataException("协同响应头过长");
        }
        string first = Line();
        var headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        while (true)
        {
            string line = Line();
            if (line.Length == 0) return (first, headers);
            int split = line.IndexOf(':');
            if (split <= 0 || !headers.TryAdd(line[..split], line[(split + 1)..].Trim()) || headers.Count > 64)
                throw new InvalidDataException("协同响应头无效");
        }
    }

    internal static long Number(Dictionary<string, string> headers, string key)
    {
        if (!long.TryParse(headers.GetValueOrDefault(key), NumberStyles.None, CultureInfo.InvariantCulture, out var n))
            throw new InvalidDataException("协同响应缺少必要参数");
        return n;
    }
}

/// <summary>Each connection starts with empty KV and is good for exactly one generation.</summary>
public sealed class LayerLink : ILayerExchange, IDisposable
{
    private TcpClient client = new(AddressFamily.InterNetwork) { NoDelay = true };
    private readonly SslStream tls;
    private readonly CancellationTokenRegistration abort;
    private readonly int width, context;
    private readonly CancellationToken token;
    private bool decoding, finished;
    public int Processed { get; private set; }
    public long WorkerWeights { get; }
    public long WorkerKv { get; }
    public bool WorkerGpu { get; }
    public long Transferred { get; private set; }
    public int Batches { get; private set; }

    public LayerLink(PhoneEndpoint endpoint, ModelSession session, CancellationToken token)
    {
        this.token = token;
        var model = session.Info;
        int cut = session.Options.Cut;
        width = model.Width;
        context = session.Options.Context;
        abort = token.Register(() => client.Dispose());
        try
        {
            if (!BitConverter.IsLittleEndian || session.Options.Suffix || cut < 1 || cut >= model.Layers)
                throw new InvalidOperationException("协同模式需要已加载的前段模型");
            var digest = session.Fingerprint(token);
            // A phone waking its LAN stack can drop the first TLS hello.
            // Retry once only before seeing a certificate or sending any
            // credentials. Never replay an authenticated layer request.
            for (int attempt = 0; ; attempt++)
            {
                token.ThrowIfCancellationRequested();
                using var handshake = CancellationTokenSource.CreateLinkedTokenSource(token);
                handshake.CancelAfter(TimeSpan.FromSeconds(attempt==0 ? 7 : 9));
                client.ConnectAsync(endpoint.Address, endpoint.Port, handshake.Token).AsTask().GetAwaiter().GetResult();
                bool sawCertificate = false;
                tls = new SslStream(client.GetStream(), false, (_, cert, _, errors) =>
                {
                    sawCertificate = true;
                    return endpoint.Matches(cert, errors);
                });
                try
                {
                    tls.AuthenticateAsClientAsync(new SslClientAuthenticationOptions
                    {
                        TargetHost = endpoint.Address.ToString(),
                        EnabledSslProtocols = SslProtocols.Tls12 | SslProtocols.Tls13,
                        AllowRenegotiation = false
                    }, handshake.Token).GetAwaiter().GetResult();
                    break;
                }
                catch(Exception e) when (attempt==0 && !sawCertificate && !token.IsCancellationRequested &&
                    e is IOException or OperationCanceledException or SocketException)
                {
                    tls.Dispose();
                    client.Dispose();
                    client = new TcpClient(AddressFamily.InterNetwork) { NoDelay = true };
                }
            }
            tls.WriteTimeout = 15000;
            tls.ReadTimeout = 300000;
            var request = $"GET {Wire.Route} HTTP/1.1\r\nHost: {endpoint.Address}:{endpoint.Port}\r\n" +
                $"Connection: Upgrade\r\nUpgrade: {Wire.Upgrade}\r\nAuthorization: Bearer {endpoint.Key}\r\n" +
                $"X-Stella-File: {digest}\r\nX-Stella-Layers: {model.Layers}\r\nX-Stella-Cut: {cut}\r\n" +
                $"X-Stella-Width: {width}\r\nX-Stella-Context: {context}\r\n\r\n";
            var bytes = Encoding.ASCII.GetBytes(request);
            try { tls.Write(bytes); }
            finally { CryptographicOperations.ZeroMemory(bytes); }

            var (status, headers) = Wire.Headers(tls);
            var parts = status.Split(' ');
            if (parts.Length < 2 || parts[0] != "HTTP/1.1") throw new InvalidDataException("手机响应格式不匹配");
            if (parts[1] != "101")
                throw new InvalidOperationException(parts[1] switch
                {
                    "401" => "手机访问密钥无效，请重新复制",
                    "403" => "请使用手机显示的内网地址直接连接",
                    "404" => "请在手机端开启 Windows 分层协同，并确认两端版本匹配",
                    "409" => "两端 GGUF 不一致，请核对文件、量化版本和层数",
                    "422" => "上下文超过手机的设置上限，请降低上下文或调整手机模型配置",
                    "429" => "手机正在处理另一项任务，请稍后重试",
                    "503" => "手机未能准备后段模型，请查看手机上的提示",
                    _ => "手机拒绝了分层请求，请检查连接设置"
                });
            var kv = checked(model.KvPerToken * context / model.Layers * (model.Layers - cut));
            WorkerWeights = Wire.Number(headers, "X-Stella-Weights");
            WorkerKv = Wire.Number(headers, "X-Stella-Kv");
            var backend = headers.GetValueOrDefault("X-Stella-Backend");
            if (headers.GetValueOrDefault("Upgrade") != Wire.Upgrade ||
                !string.Equals(headers.GetValueOrDefault("Connection"), "Upgrade", StringComparison.OrdinalIgnoreCase) ||
                Wire.Number(headers, "X-Stella-Cut") != cut || WorkerWeights <= 0 || WorkerWeights > model.FileSize ||
                WorkerKv != kv || backend is not ("vulkan" or "cpu"))
                throw new InvalidDataException("后段层分配或缓存核对失败");
            WorkerGpu = backend == "vulkan";
            tls.ReadTimeout = 120000;
        }
        catch (Exception e)
        {
            Dispose();
            token.ThrowIfCancellationRequested();
            if (e is AuthenticationException)
                throw new InvalidOperationException("手机证书验证失败，请核对本次服务的指纹、地址和设备时间", e);
            if (e is OperationCanceledException or SocketException)
                throw new InvalidOperationException("无法连接到手机，请检查局域网、地址与端口", e);
            throw;
        }
    }

    private void Exchange(int op, int pos, int count, ReadOnlySpan<byte> send, Span<byte> receive)
    {
        token.ThrowIfCancellationRequested();
        Span<byte> frame = stackalloc byte[Wire.HeaderBytes];
        Span<byte> response = stackalloc byte[Wire.HeaderBytes];
        Wire.Frame(frame, op, pos, count);
        try
        {
            tls.Write(frame);
            if (!send.IsEmpty) tls.Write(send);
            tls.ReadExactly(response);
            if (!response.SequenceEqual(frame)) throw new InvalidDataException("后段批次与请求不符");
            if (!receive.IsEmpty) tls.ReadExactly(receive);
            Transferred += send.Length + receive.Length + 2 * Wire.HeaderBytes;
        }
        catch (Exception e) when (e is IOException or ObjectDisposedException or SocketException)
        {
            token.ThrowIfCancellationRequested();
            throw new IOException("分层连接中断，本轮已停止。请检查手机状态后重试。", e);
        }
    }

    public void Step(int position, int count, ReadOnlySpan<float> input, Span<float> lastRow)
    {
        if (finished || Processed != position || count is < 1 or > Wire.MaxBatch || position > context - count ||
            input.Length != checked(count * width) || !(lastRow.IsEmpty || lastRow.Length == width) ||
            decoding && (count != 1 || lastRow.IsEmpty))
            throw new InvalidDataException("前段批次或位置不连续");
        Exchange(lastRow.IsEmpty ? 0 : 1, position, count, MemoryMarshal.AsBytes(input), MemoryMarshal.AsBytes(lastRow));
        decoding |= !lastRow.IsEmpty;
        Processed += count;
        Batches++;
    }

    public void Complete()
    {
        if (finished || !decoding) throw new InvalidOperationException("本轮协同尚未生成");
        Exchange(2, Processed, 0, default, default);
        finished = true;
    }

    public void Dispose()
    {
        abort.Dispose();
        client.Dispose();
        tls?.Dispose();
    }
}
