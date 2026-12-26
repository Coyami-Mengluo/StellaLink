using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Security.Authentication;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text;
using System.Threading.RateLimiting;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Server.Kestrel.Core;
using Microsoft.Extensions.Logging;
using static StellaLink.Core.ApiJson;

namespace StellaLink.Core;

public sealed class ApiAddress
{
    public IPAddress Address { get; }
    public string Label { get; }
    private readonly IPAddress mask;
    private readonly string network;
    public bool Local => Address.Equals(IPAddress.Loopback);
    private ApiAddress(IPAddress address,IPAddress mask,string network,string label)
    {
        Address=address; this.mask=mask; this.network=network; Label=label;
    }
    public static readonly ApiAddress Loopback=new(IPAddress.Loopback,IPAddress.Broadcast,"","仅本机");
    public override string ToString() => Label;
    internal static bool Private(IPAddress value)
    {
        var b=value.GetAddressBytes();
        return b.Length==4 && (b[0]==10 || b[0]==172 && b[1] is >=16 and <=31 || b[0]==192 && b[1]==168);
    }
    public static IReadOnlyList<ApiAddress> Lan()
    {
        List<ApiAddress> result=[];
        foreach (var card in NetworkInterface.GetAllNetworkInterfaces().Where(i=>i.OperationalStatus==OperationalStatus.Up &&
            i.NetworkInterfaceType is NetworkInterfaceType.Wireless80211 or NetworkInterfaceType.Ethernet or NetworkInterfaceType.GigabitEthernet))
        {
            foreach (var a in card.GetIPProperties().UnicastAddresses)
                if (a.Address.AddressFamily==AddressFamily.InterNetwork && Private(a.Address) && a.PrefixLength>0 &&
                    result.All(v=>!v.Address.Equals(a.Address)))
                    result.Add(new(a.Address,a.IPv4Mask,card.Id,$"{card.Name}    ·    {a.Address}"));
        }
        return result;
    }
    public bool Available => Local || Lan().Any(a=>a.network==network && Address.Equals(a.Address) && mask.Equals(a.mask));
    internal bool Allows(IPAddress? peer)
    {
        if (peer==null) return false;
        if (Local) return IPAddress.IsLoopback(peer);
        if (!Private(peer)) return false;
        var a=Address.GetAddressBytes(); var b=peer.GetAddressBytes(); var m=mask.GetAddressBytes();
        return Enumerable.Range(0,4).All(i=>(a[i]&m[i])==(b[i]&m[i]));
    }
}

public sealed record ApiTarget(ModelInfo Model,InferenceOptions Options,Sampling Sampling,PhoneEndpoint? Phone)
{
    public string ModelId => Path.GetFileNameWithoutExtension(Model.Path) is {Length:>0} id ? id : "stellalink";
}

public sealed record ApiActivity(bool Generating,int Queued,int Completed,string Detail,Route? Route=null,
    Usage? Result=null,int Calls=0,int Results=0);

/// <summary>One model session, no global listener and no remote management endpoints.</summary>
public sealed partial class ApiServer : IAsyncDisposable
{
    private readonly Runner runner;
    private readonly ApiTarget target;
    private readonly ApiAddress address;
    private readonly byte[] authorization;
    private readonly X509Certificate2? certificate;
    private readonly ConcurrencyLimiter engine=new(new ConcurrencyLimiterOptions {
        PermitLimit=1, QueueLimit=4, QueueProcessingOrder=QueueProcessingOrder.OldestFirst });
    private readonly CancellationTokenSource stop=new();
    private readonly IWebHost host;
    private readonly long created=DateTimeOffset.UtcNow.ToUnixTimeSeconds();
    private readonly object control = new();
    private CancellationTokenSource? current;
    private IPAddress? reusable;
    private int completed,requestedCalls,receivedResults;
    private int disposed;
    private bool started;
    public string Url { get; private set; }="";
    public string? PublicCertificate => certificate?.ExportCertificatePem();
    public string? Fingerprint => certificate?.GetCertHashString(HashAlgorithmName.SHA256);
    public string ModelId => target.ModelId;
    public bool NetworkAvailable => address.Available;
    public event Action<ApiActivity>? Activity;
    public static string NewKey() => "sk-sl-"+Convert.ToBase64String(RandomNumberGenerator.GetBytes(32))
        .TrimEnd('=').Replace('+','-').Replace('/','_');

    private static X509Certificate2 NewCertificate(IPAddress ip)
    {
        using var rsa=RSA.Create(2048);
        var req=new CertificateRequest("CN=StellaLink Windows",rsa,HashAlgorithmName.SHA256,RSASignaturePadding.Pkcs1);
        var names=new SubjectAlternativeNameBuilder();
        names.AddIpAddress(ip);
        req.CertificateExtensions.Add(names.Build());
        req.CertificateExtensions.Add(new X509BasicConstraintsExtension(false,false,0,true));
        req.CertificateExtensions.Add(new X509EnhancedKeyUsageExtension(new OidCollection { new("1.3.6.1.5.5.7.3.1") },false));
        using var ephemeral=req.CreateSelfSigned(DateTimeOffset.UtcNow.AddMinutes(-5),DateTimeOffset.UtcNow.AddDays(7));
        // Schannel needs a temporary key container. No trust store is modified.
        var bytes=ephemeral.Export(X509ContentType.Pkcs12);
        try { return new X509Certificate2(bytes); }
        finally { CryptographicOperations.ZeroMemory(bytes); }
    }

    public ApiServer(Runner runner,ApiTarget target,ApiAddress address,int port,bool https,string key)
    {
        if (port is <1024 or >65535 && !(port==0 && address.Local))
            throw new ArgumentException("API 端口请填写 1024 至 65535。");
        if (key.Length!=49 || !key.StartsWith("sk-sl-",StringComparison.Ordinal) ||
            key.Any(c=>!char.IsAsciiLetterOrDigit(c) && c is not ('-' or '_')))
            throw new ArgumentException("访问密钥无效，请重置。");
        if (!address.Available) throw new InvalidOperationException("网络地址已失效。");
        this.runner=runner;
        this.target=target;
        this.address=address;
        authorization=Encoding.ASCII.GetBytes("Bearer "+key);
        certificate=https?NewCertificate(address.Address):null;
        host=new WebHostBuilder()
            .UseSetting(WebHostDefaults.PreventHostingStartupKey,"true")
            .UseContentRoot(AppContext.BaseDirectory)
            .ConfigureLogging(logging=>logging.ClearProviders())
            .UseKestrel(options=>
            {
                options.AddServerHeader=false;
                options.Limits.MaxConcurrentConnections=24;
                options.Limits.MaxRequestBodySize=BodyLimit;
                options.Limits.MaxRequestHeadersTotalSize=16384;
                options.Limits.MaxRequestLineSize=2048;
                options.Limits.RequestHeadersTimeout=TimeSpan.FromSeconds(12);
                options.Limits.KeepAliveTimeout=TimeSpan.FromMinutes(1);
                options.Listen(address.Address,port,endpoint=>
                {
                    endpoint.Protocols=HttpProtocols.Http1;
                    if (certificate!=null) endpoint.UseHttps(tls=>
                    {
                        tls.ServerCertificate=certificate;
                        tls.SslProtocols=SslProtocols.Tls12|SslProtocols.Tls13;
                    });
                });
            }).Configure(app=>app.Run(HandleAsync)).Build();
    }

    public async Task StartAsync(CancellationToken token=default)
    {
        await host.StartAsync(token).ConfigureAwait(false);
        started=true;
        var endpoint=host.ServerFeatures.Get<IServerAddressesFeature>()!.Addresses.Single();
        Url=endpoint.TrimEnd('/')+"/v1";
    }
    public void CancelCurrent()
    {
        lock(control) current?.Cancel();
    }
    public int Waiting => (int)(engine.GetStatistics()?.CurrentQueuedCount??0);
    private void Report(string detail,Route? route=null,Usage? result=null)
    {
        bool active;
        lock (control) active=current!=null;
        Activity?.Invoke(new(active,Waiting,Volatile.Read(ref completed),detail,route,result,
            Volatile.Read(ref requestedCalls),Volatile.Read(ref receivedResults)));
    }

    // Local calls are never queued. Change owner only while holding the same permit as HTTP.
    public IDisposable? TryLocal()
    {
        var lease=engine.AttemptAcquire();
        if (!lease.IsAcquired || stop.IsCancellationRequested) { lease.Dispose(); return null; }
        if (reusable!=null)
        {
            SafeReset();
            reusable=null;
        }
        return lease;
    }
    private void SafeReset()
    {
        try { runner.Reset(); }
        catch { runner.Unload(); }
    }

    private async Task HandleAsync(HttpContext http)
    {
        try
        {
            var peer=http.Connection.RemoteIpAddress;
            if (!address.Allows(peer)) throw new ApiFault(403,"forbidden","此来源不在允许的网络内。");
            var headers=http.Request.Headers;
            if (headers.Authorization.Count!=1 || headers.Authorization[0] is not string sent ||
                sent.Length!=authorization.Length || !CryptographicOperations.FixedTimeEquals(Encoding.ASCII.GetBytes(sent),authorization))
            {
                http.Response.Headers.WWWAuthenticate="Bearer";
                throw new ApiFault(401,"invalid_api_key","需要有效的 Bearer 密钥。");
            }
            if (headers.ContainsKey("Origin") || headers.ContainsKey("Access-Control-Request-Method"))
                throw new ApiFault(403,"unsupported_origin","请使用受信任的 API 客户端。");
            http.Response.Headers.CacheControl="no-store";
            if (stop.IsCancellationRequested) throw ApiFault.Unavailable();
            string path=http.Request.Path.Value?.TrimEnd('/')??"";
            if (path=="/v1/models" && HttpMethods.IsGet(http.Request.Method))
            {
                var row=new {id=ModelId,@object="model",created,owned_by="stellalink"};
                await JsonResponse(http,new {@object="list",data=new[]{row}},http.RequestAborted).ConfigureAwait(false);
                return;
            }
            if (path is not ("/v1/models" or "/v1/chat/completions"))
                throw new ApiFault(404,"not_found","未提供此接口。");
            if (path!="/v1/chat/completions" || !HttpMethods.IsPost(http.Request.Method))
                throw new ApiFault(405,"method_not_allowed","请求方法不正确。");
            if (!http.Request.HasJsonContentType() || headers.ContentEncoding.Count>0)
                throw new ApiFault(415,"unsupported_media_type","需要未压缩的 application/json。");
            if (http.Request.ContentLength>BodyLimit)
                throw new ApiFault(413,"request_too_large","请求体超过 8 MiB。");
            var input=await ReadChatAsync(http).ConfigureAwait(false);
            await ServeAsync(http,peer!,input).ConfigureAwait(false);
        }
        catch (Exception error)
        {
            if (http.RequestAborted.IsCancellationRequested) return;
            var fault=error switch {
                ApiFault f=>f,
                Microsoft.AspNetCore.Http.BadHttpRequestException bad=>new ApiFault(bad.StatusCode,"bad_request","请求格式或长度无效。"),
                OperationCanceledException when stop.IsCancellationRequested=>ApiFault.Unavailable(),
                OperationCanceledException=>new ApiFault(503,"cancelled","请求已取消或超时。"),
                InvalidOperationException e when e.Message.Contains("上下文")=>new ApiFault(400,"context_length_exceeded","输入超过当前上下文。"),
                ArgumentException=>Invalid("请检查输入文本或参数。"),
                _=>new ApiFault(500,"inference_error","推理失败，请在 Windows 端检查模型和设置。")
            };
            try
            {
                if (!http.Response.HasStarted)
                {
                    http.Response.StatusCode=fault.Status;
                    if (fault.Status==429) http.Response.Headers.RetryAfter="2";
                    await JsonResponse(http,fault.Body,http.RequestAborted).ConfigureAwait(false);
                }
                else if (http.Response.ContentType=="text/event-stream")
                {
                    await Event(http,fault.Body,http.RequestAborted).ConfigureAwait(false);
                    await Send(http,"data: [DONE]\n\n",http.RequestAborted).ConfigureAwait(false);
                }
                else http.Abort();
            }
            catch { http.Abort(); }
        }
    }

    private async Task<ApiChat> ReadChatAsync(HttpContext http)
    {
        using var timeout=CancellationTokenSource.CreateLinkedTokenSource(http.RequestAborted,stop.Token);
        timeout.CancelAfter(TimeSpan.FromSeconds(45));
        using var data=new MemoryStream();
        await http.Request.Body.CopyToAsync(data,timeout.Token).ConfigureAwait(false);
        var span=data.GetBuffer().AsMemory(0,checked((int)data.Length));
        if (span.Span.StartsWith(Encoding.UTF8.Preamble)) span=span[Encoding.UTF8.Preamble.Length..];
        return ApiChat.Parse(span,ModelId,target.Sampling,target.Options.Context);
    }

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref disposed,1)!=0) return;
        stop.Cancel();
        try
        {
            if (started) await host.StopAsync(CancellationToken.None).ConfigureAwait(false);
        }
        finally
        {
            using (var last=await engine.AcquireAsync().ConfigureAwait(false))
                if (last.IsAcquired && started) SafeReset();
            host.Dispose();
            engine.Dispose();
            certificate?.Dispose();
            CryptographicOperations.ZeroMemory(authorization);
            stop.Dispose();
        }
    }
}
