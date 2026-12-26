using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Net.Sockets;
using System.Text.Json;
using System.Windows;
using StellaLink;
using StellaLink.Core;

internal static partial class Program
{
    private static async Task ApiWindowTest(MainWindow win,string profile,string folder)
    {
        string previousLimit=win.Limit.Text;
        win.Limit.Text="256";
        Click(win.ApiLaunch);
        var panel=win.Api;
        Check(panel.Visibility==Visibility.Visible && !panel.Locked && panel.Local.IsChecked==true,"API off by default, loopback selected");
        using var reserve=new TcpListener(IPAddress.Loopback,0);
        reserve.Start();
        int port=((IPEndPoint)reserve.LocalEndpoint).Port;
        reserve.Stop();
        panel.Port.Text=port.ToString();
        await Capture(win,Path.Combine(folder,"api.png"));
        Click(panel.Toggle);
        await panel.Pending;
        Check(panel.Server!=null && !win.Settings.IsEnabled && !win.OpenModel.IsEnabled && panel.CopyUrl.IsEnabled,
            "start from WPF and lock inference configuration " + panel.Notice.Text);
        var server=panel.Server!;
        var address=new Uri(server.Url);
        Check(address.Port==port && address.Host=="127.0.0.1" && address.AbsolutePath=="/v1","actual address and port");
        using var http=new HttpClient(new SocketsHttpHandler { UseProxy=false }) {Timeout=TimeSpan.FromSeconds(90)};
        using var reject=await http.GetAsync(server.Url+"/models");
        Check(reject.StatusCode==HttpStatusCode.Unauthorized,"API requires a key");
        var prefs=new ProfileFile<ApiPreferences>(profile,"api-v1.dat").Read();
        Check(!panel.Masked.Text.Contains(prefs.Key) && prefs.Port==port && prefs.Key.Length==49,"protected key, masked in UI");
        http.DefaultRequestHeaders.Authorization=new AuthenticationHeaderValue("Bearer",prefs.Key);
        string query=server.Url+"/chat/completions";
        using var response=await http.PostAsJsonAsync(query,new { model=server.ModelId,
            messages=new[]{new {role="user",content="中国的首都是哪里？只回答城市名。"}},temperature=0,max_tokens=20 });
        string text=await response.Content.ReadAsStringAsync();
        Check(response.IsSuccessStatusCode && text.Contains("北京") && text.Contains("completion_tokens"),"real API response from the WPF session");
        var tools=new[]{new {type="function",function=new {name="lookup_weather",
            description="Read current weather and observation code for a city",
            parameters=new {type="object",properties=new{city=new {type="string"}},required=new[]{"city"}}}}};
        var prompt=new {role="user",content="Call lookup_weather for Paris with only the city argument. Then report its temperature and observation code. Do not guess."};
        using var agent=await http.PostAsJsonAsync(query,new {model=server.ModelId,messages=new[]{prompt},
            tools,tool_choice="required",temperature=0,max_tokens=256});
        using var data=JsonDocument.Parse(await agent.Content.ReadAsStringAsync());
        var assistant=data.RootElement.GetProperty("choices")[0].GetProperty("message");
        var call=assistant.GetProperty("tool_calls")[0];
        var function=call.GetProperty("function");
        using var arguments=JsonDocument.Parse(function.GetProperty("arguments").GetString()!);
        Check(agent.IsSuccessStatusCode && function.GetProperty("name").GetString()=="lookup_weather" &&
            arguments.RootElement.GetProperty("city").GetString()=="Paris","API panel requests a real Agent tool");
        var feedback=new {role="tool",tool_call_id=call.GetProperty("id").GetString(),
            content="{\"city\": \"Paris\", \"temperature_c\": 29, \"observation_code\": \"ZX-731\"}"};
        using var follow=await http.PostAsJsonAsync(query,new {model=server.ModelId,
            messages=new object[]{prompt,assistant,feedback},tools,tool_choice="none",temperature=0,max_tokens=256});
        string reply=await follow.Content.ReadAsStringAsync();
        Check(follow.IsSuccessStatusCode && reply.Contains("29") && reply.Contains("731"),"WPF Agent follows up using the tool result");
        await System.Windows.Threading.Dispatcher.Yield(System.Windows.Threading.DispatcherPriority.ApplicationIdle);
        Check(panel.AgentStats.Text.Contains("已请求 1") && panel.AgentStats.Text.Contains("已收到 1") && panel.Stats.Text.Contains("已完成 3"),
            "Agent counts do not include history replays");
        Check(new HistoryStore(profile).Read().Chats.Single().Turns.Count==2 && win.Messages.Children.Count==2,
            "API messages isolated from UI history");
        await Capture(win,Path.Combine(folder,"api-live.png"));
        await Capture(win,Path.Combine(folder,"api-min.png"),900,570);
        Click(panel.BackButton);
        Check(win.ApiChip.Text=="运行中" && win.Settings.IsEnabled==false,"status remains visible outside API page");
        Click(win.ApiLaunch);
        Click(panel.Toggle);
        await panel.Pending;
        Check(!panel.Locked && win.Settings.IsEnabled==false,"overlay blocks underlying controls");
        Click(panel.BackButton);
        Check(win.Settings.IsEnabled && win.OpenModel.IsEnabled,"stopping API unlocks local model");
        win.Limit.Text=previousLimit;
        using var reclaimed=new TcpListener(IPAddress.Loopback,port);
        reclaimed.Start();
        Check(reclaimed.Server.IsBound,"API port released");
    }
}
