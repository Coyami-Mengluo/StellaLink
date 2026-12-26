using System.Text.Json;
using StellaLink.Core;

internal static class ApiProbe
{
    internal static async Task Serve(ModelInfo info,bool llama,System.Net.IPAddress? phone=null)
    {
        if (!Console.IsInputRedirected || !Console.IsOutputRedirected)
            throw new InvalidOperationException("Run tools/windows_agent_probe.py with private IPC pipes.");
        using var runner=new Runner();
        string key=ApiServer.NewKey();
        var options=new InferenceOptions(Math.Min(info.MaxContext,8192),Math.Min(Environment.ProcessorCount,6),
            Engine:llama?InferenceEngine.LlamaCpp:InferenceEngine.StellaLink);
        var address=phone==null ? ApiAddress.Loopback :
            ApiAddress.Lan().Single(a=>a.Allows(phone) && !a.Address.Equals(phone));
        int port=0;
        if (!address.Local)
        {
            using var socket=new System.Net.Sockets.TcpListener(address.Address,0);
            socket.Start();
            port=((System.Net.IPEndPoint)socket.LocalEndpoint).Port;
        }
        await using var server=new ApiServer(runner,new(info,options,new Sampling(0,0),null),
            address,port,true,key);
        await server.StartAsync();
        Console.WriteLine(JsonSerializer.Serialize(new {url=server.Url,key,certificate=server.PublicCertificate,
            sha256=server.Fingerprint,model=server.ModelId}));
        await Console.In.ReadLineAsync().WaitAsync(TimeSpan.FromMinutes(address.Local?10:3));
    }
}
