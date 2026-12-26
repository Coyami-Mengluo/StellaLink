using System.Buffers.Binary;
using System.Diagnostics;
using System.Net;
using System.Net.Security;
using System.Net.Sockets;
using System.Security.Authentication;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text;
using StellaLink.Core;

// Test peer only. Lives in a separate process with a separate GGUF mapping, KV
// and GPU context. Bind to loopback; pass credentials via private pipes only.
internal sealed class Loopback : IDisposable
{
    private readonly Process process;
    private readonly string url, pin, key;
    public int Pid => process.Id;
    public PhoneEndpoint Endpoint(bool badPin = false, bool badKey = false) => new(url,
        badPin ? new string('0', 64) : pin, badKey ? "sk-sl-" + new string('a', 43) : key, true);

    public Loopback(ModelInfo model, string mode)
    {
        var start = new ProcessStartInfo(Environment.ProcessPath!)
        {
            UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true
        };
        if (Path.GetFileNameWithoutExtension(Environment.ProcessPath!).Equals("dotnet", StringComparison.OrdinalIgnoreCase))
            start.ArgumentList.Add(typeof(Loopback).Assembly.Location);
        start.ArgumentList.Add(model.Path);
        start.ArgumentList.Add("--worker");
        start.ArgumentList.Add(mode);
        process = Process.Start(start)!;
        try
        {
            var boot = process.StandardOutput.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds(30)).GetAwaiter().GetResult();
            if (boot == null) throw new IOException("Worker did not start: " + process.StandardError.ReadToEnd());
            var parts = boot.Split(' ');
            url = "https://127.0.0.1:" + parts[0] + "/v1";
            pin = parts[1]; key = parts[2];
        }
        catch { Dispose(); throw; }
    }

    public void Dispose()
    {
        using (process)
        {
            if (!process.HasExited) process.StandardInput.Close();
            if (!process.WaitForExit(10000)) { process.Kill(); throw new TimeoutException("Worker shutdown timeout"); }
            var error = process.StandardError.ReadToEnd();
            if (process.ExitCode != 0) throw new IOException("Worker failed: " + error);
            var report = process.StandardOutput.ReadToEnd().Trim();
            if (report.Length != 0) Console.WriteLine(report);
        }
    }

    public static async Task Serve(ModelInfo model, string mode)
    {
        using var rsa = RSA.Create(2048);
        var request = new CertificateRequest("CN=Test worker", rsa, HashAlgorithmName.SHA256, RSASignaturePadding.Pkcs1);
        var names = new SubjectAlternativeNameBuilder();
        names.AddIpAddress(IPAddress.Loopback);
        request.CertificateExtensions.Add(names.Build());
        using var ephemeral = request.CreateSelfSigned(DateTimeOffset.UtcNow.AddMinutes(-5), DateTimeOffset.UtcNow.AddHours(1));
        // Windows Schannel needs a key container for its server credential.
        // The temporary import is released on dispose; never install a CA.
        var pkcs = ephemeral.Export(X509ContentType.Pkcs12);
        using var cert = new X509Certificate2(pkcs);
        CryptographicOperations.ZeroMemory(pkcs);
        string key = "sk-sl-" + Convert.ToBase64String(RandomNumberGenerator.GetBytes(32)).TrimEnd('=')
            .Replace('+', '-').Replace('/', '_');
        using var source = File.OpenRead(model.Path);
        var hash = Convert.ToHexString(SHA256.HashData(source)).ToLowerInvariant();
        if (mode == "mismatch") hash = new string('0', 64);
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start(1);
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        Console.WriteLine($"{port} {cert.GetCertHashString(HashAlgorithmName.SHA256)} {key}");
        using var stop = new CancellationTokenSource();
        _ = Task.Run(() => { Console.ReadLine(); stop.Cancel(); });
        int completed = 0, requests = 0, frames = 0, attempts = 0;
        while (!stop.IsCancellationRequested)
        {
            try
            {
                using var socket = await listener.AcceptTcpClientAsync(stop.Token);
                attempts++;
                if(mode=="lost-hello" && attempts==1) continue;
                socket.NoDelay = true;
                using var secure = new SslStream(socket.GetStream()) { ReadTimeout = 30000, WriteTimeout = 15000 };
                secure.AuthenticateAsServer(cert, false, SslProtocols.Tls12 | SslProtocols.Tls13, false);
                var (line, h) = Wire.Headers(secure);
                requests++;
                void Send(string value) => secure.Write(Encoding.ASCII.GetBytes(value));
                if (line != "GET /v1/stella/layers HTTP/1.1" || h["Host"] != $"127.0.0.1:{port}" ||
                    h["Connection"] != "Upgrade" || h["Upgrade"] != "stellalink-layers/1")
                    throw new InvalidDataException("Bad client headers");
                if (h["Authorization"] != "Bearer " + key)
                {
                    Send("HTTP/1.1 401 Unauthorized\r\n\r\n");
                    continue;
                }
                if (h["X-Stella-File"] != hash || int.Parse(h["X-Stella-Layers"]) != model.Layers ||
                    int.Parse(h["X-Stella-Width"]) != model.Width)
                {
                    Send("HTTP/1.1 409 Conflict\r\n\r\n");
                    continue;
                }
                int cut = int.Parse(h["X-Stella-Cut"]), context = int.Parse(h["X-Stella-Context"]);
                using var session = new ModelSession(model, new(context, 6, Kv: mode == "disk" ? KvPolicy.Storage : KvPolicy.Auto,
                    Cut: cut, Suffix: true, PreferGpu: mode == "gpu", Backend: GpuBackend.Vulkan));
                string backend = session.Backend.StartsWith("Vulkan", StringComparison.Ordinal) ? "vulkan" : "cpu";
                Console.WriteLine($"  suffix cut={cut} {session.Backend}");
                Send("HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: stellalink-layers/1\r\n" +
                    $"X-Stella-Cut: {cut}\r\nX-Stella-Weights: {session.Weights}\r\nX-Stella-Kv: {session.KvBytes}\r\n" +
                    $"X-Stella-Backend: {backend}\r\n\r\n");
                var header = new byte[16];
                int position = 0;
                bool decoding = false;
                while (true)
                {
                    secure.ReadExactly(header);
                    int op = BinaryPrimitives.ReadInt32LittleEndian(header.AsSpan(4));
                    int pos = BinaryPrimitives.ReadInt32LittleEndian(header.AsSpan(8));
                    int n = BinaryPrimitives.ReadInt32LittleEndian(header.AsSpan(12));
                    if (BitConverter.ToInt32(header) != 0x31304c53 || op is < 0 or > 2 || pos != position)
                        throw new InvalidDataException("Frame sequence mismatch");
                    if (op == 2)
                    {
                        if (n != 0 || !decoding) throw new InvalidDataException("Invalid end frame");
                        session.Dispose();
                        secure.Write(header);
                        completed++;
                        break;
                    }
                    if (n is < 1 or > 16 || n + pos > context || decoding && (op != 1 || n != 1))
                        throw new InvalidDataException("Malformed batch");
                    var input = new float[n * model.Width];
                    ReadFloats(secure, input);
                    if (mode == "drop") break;
                    var output = new float[op == 1 ? model.Width : 0];
                    session.Suffix(pos, n, input, output);
                    frames++;
                    position += n;
                    decoding = op == 1;
                    if (mode == "bad-frame") header[8] ^= 1;
                    secure.Write(header);
                    WriteFloats(secure, output);
                }
            }
            catch (OperationCanceledException) when (stop.IsCancellationRequested) { break; }
            catch (AuthenticationException) when (mode == "pin") { /* expected pin failure */ }
            catch (IOException) { /* coordinator cancelled or rejected the session */ }
        }
        if (mode == "pin" && requests != 0) throw new Exception("Credentials sent before authenticating peer");
        if (mode == "lost-hello" && (attempts!=2 || requests!=1 || completed!=1))
            throw new Exception("TLS retry must not duplicate authenticated requests");
        Console.WriteLine($"worker={Environment.ProcessId} mode={mode} requests={requests} completed={completed} batches={frames}");
    }

    private static void ReadFloats(Stream stream, float[] data) =>
        stream.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()));
    private static void WriteFloats(Stream stream, float[] data)
    {
        if (data.Length > 0) stream.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()));
    }
}
