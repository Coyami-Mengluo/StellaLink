using System.Net;
using System.Net.Http.Headers;
using System.Net.Security;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using StellaLink.Core;
using static StellaLink.Core.ApiJson;

internal static class ApiChecks
{
    private static void Check(bool ok,string description)
    {
        if (!ok) throw new Exception("FAILED "+description);
        Console.WriteLine("PASS "+description);
    }

    private static void Policy(ModelInfo info)
    {
        const string id="sample", function="mcp.weather/lookup:current.v1";
        var fixture=Path.Combine("app","src","androidTest","assets","agent-complex-request.json");
        using var data=JsonDocument.Parse(File.ReadAllBytes(fixture));
        var tools=data.RootElement.GetProperty("tools").Clone();
        var messages=new[]{new {role="user",content="what is the weather?"}};
        ApiChat Read(object request) => ApiChat.Parse(Encoding.UTF8.GetBytes(Json(request)),id,new Sampling(100,0),1024);
        void Fault(string code,Action action)
        {
            try {action();}
            catch (ApiFault e) {Check(e.Code==code,code+" "+e.Message);return;}
            throw new Exception("expected "+code);
        }
        var selected=new {type="function",function=new {name=function}};
        var api=Read(new {model=id, messages, tools, tool_choice=selected, parallel_tool_calls=false,
            max_completion_tokens=1000,temperature=.1,stream=true,stream_options=new {include_usage=true}});
        Check(api.Tools.Required && !api.Tools.Parallel && api.Tools.Accepts(function) && api.Sample.Limit==100 &&
            api.IncludeUsage,"forced tool selection and configured generation limit");
        var prompt=Encoding.UTF8.GetString(api.Tools.Encode(api,info).Bytes);
        Check(prompt.Contains(function) && !prompt.Contains("NEVER_IN_PROMPT") && !prompt.Contains("cache_control"),
            "strip nested agent transport extensions");
        const string value="test </tool_call> \\ \" { [ x";
        string call=Json(new { name=function,arguments=new { city=value } });
        var parsed=new ApiOutput(api,ToolFormat.Qwen,_=>{});
        string example="  <think>hidden</think>hello<tool_call>\n"+call+"\n</tool_call>";
        foreach (var c in example) parsed.Push(c.ToString());
        parsed.Complete();
        Check(parsed.Content=="hello" && parsed.Calls.Single().Name==function &&
            JsonDocument.Parse(parsed.Calls[0].Arguments).RootElement.Str("city")==value,"SSE fragments, hidden reasoning and closing markers in JSON strings");
        foreach (var f in new[]{ToolFormat.Qwen,ToolFormat.Xml,ToolFormat.Qwen4,ToolFormat.Llama,ToolFormat.Deep,ToolFormat.Generic})
        {
            string raw=ToolPolicy.Render(new("id",function,"{\"city\":\"Paris\"}"),f);
            if (f==ToolFormat.Deep) raw="<｜DSML｜ calls>\n"+raw+"\n</｜DSML｜ calls>";
            var result=new ApiOutput(api,f,_=>{});
            for(int i=0;i<raw.Length;i+=3) result.Push(raw.Substring(i,Math.Min(3,raw.Length-i)));
            result.Complete();
            Check(result.Calls.Single().Arguments=="{\"city\":\"Paris\"}" && result.Content=="","render and parse "+f);
        }
        var ordered=Read(new {model=id,messages=new object[]{
            new { role="developer", content="be brief" },new {role="user",content=new[]{new {type="text",text="hi"}}},
            new {role="assistant",tool_calls=new[]{new ToolCall("a",function,"{}").Wire,new ToolCall("b",function,"{}").Wire}},
            new {role="tool",tool_call_id="b",content="second"},new {role="tool",tool_call_id="a",content="first"}
        }});
        Check(ordered.Messages[^2].Text=="first" && ordered.Messages[^1].Text=="second","parallel replies ordered by tool_call_id");
        Fault("invalid_request",()=>Read(new {model=id,messages=new[]{new {role="tool",tool_call_id="orphan",content="ignored"}}}));
        Fault("invalid_request",()=>Read(new {model=id,messages,tool_choice="required"}));
        Fault("invalid_request",()=>Read(new {model=id,messages,tools,tool_choice=new {type="function",function=new {name="unknown"}}}));
        Fault("invalid_request",()=>Read(new {model=id,messages,tools=new[]{new {type="mcp"}}}));
        Fault("invalid_request",()=>Read(new {model=id,messages,tools=new[]{new {type="function",function=new {name="foo",parameters=new {properties=new {x=1}}}}}}));
        Fault("invalid_request",()=>Read(new {model=id,messages,max_tokens=1,max_completion_tokens=1}));
        Fault("invalid_request",()=>ApiJson.Parse("{\"a\":1,\"a\":2}"u8.ToArray()));
        Fault("invalid_request",()=>ApiJson.Parse(Encoding.UTF8.GetBytes("{\"x\":"+new string('[',68)+"1"+new string(']',68)+"}")));
        Fault("request_too_large",()=>ApiJson.Parse(new byte[BodyLimit+1]));
        Fault("tool_choice_not_satisfied",()=>new ApiOutput(api,ToolFormat.Qwen,_=>{}).Complete());
        Fault("parallel_tool_calls_not_satisfied",()=>api.Tools.Verify(2));
        var no=Read(new {model=id,messages,tools,tool_choice="none",stop=new[]{"END","EXT"}});
        var filtered=new ApiOutput(no,ToolFormat.Qwen,_=>{});
        filtered.Push("<tool_call>no</tool_call>E");filtered.Push("N");filtered.Push("D more");
        filtered.Complete();
        Check(filtered.Stopped && filtered.Content=="<tool_call>no</tool_call>" && filtered.Calls.Count==0,
            "none blocks tool execution, stop text across chunks omitted");
    }

    public static async Task Run(ModelInfo info,bool lan)
    {
        Policy(info);
        using var run=new Runner();
        var options=new InferenceOptions(2048,Math.Min(6,Environment.ProcessorCount));
        string key=ApiServer.NewKey();
        var address=lan ? ApiAddress.Lan().First() : ApiAddress.Loopback;
        int port=0;
        if (lan)
        {
            using var temp=new TcpListener(address.Address,0);
            temp.Start();
            port=((IPEndPoint)temp.LocalEndpoint).Port;
        }
        var target=new ApiTarget(info,options,new Sampling(512,0),null);
        await using var api=new ApiServer(run,target,address,port,true,key);
        await api.StartAsync();
        Check(api.Url.StartsWith("https://"+address.Address+":") && api.NetworkAvailable && api.ModelId==Path.GetFileNameWithoutExtension(info.Path),
            lan ? "bound chosen private IPv4 interface, TLS" : "TLS loopback server");
        using var handler=new SocketsHttpHandler {UseProxy=false,MaxConnectionsPerServer=15};
        handler.SslOptions.RemoteCertificateValidationCallback=(_,cert,_,errors)=>
            cert?.GetCertHashString(HashAlgorithmName.SHA256)==api.Fingerprint &&
            (errors&~SslPolicyErrors.RemoteCertificateChainErrors)==0;
        using var client=new HttpClient(handler) {Timeout=TimeSpan.FromSeconds(90)};
        client.DefaultRequestHeaders.Authorization=new AuthenticationHeaderValue("Bearer",key);
        using var list=await client.GetAsync(api.Url+"/models");
        Check(list.IsSuccessStatusCode && (await list.Content.ReadAsStringAsync()).Contains(api.ModelId),"authenticated model discovery");
        async Task<HttpResponseMessage> Post(string str,CancellationToken token=default)
        {
            using var body=new StringContent(str,Encoding.UTF8,"application/json");
            return await client.PostAsync(api.Url+"/chat/completions",body,token);
        }
        string Query(string prompt,int limit=12) => Json(new {model=api.ModelId,temperature=0,max_tokens=limit,
            messages=new[]{new {role="user",content=prompt}}});
        string request=Query("中国的首都是哪里？只回答城市名。");
        using var bad=await Post(request.Replace(api.ModelId,"wrong"));
        Check(bad.StatusCode==HttpStatusCode.NotFound,"unknown model");
        using var first=await Post(request);
        var text=await first.Content.ReadAsStringAsync();
        Check(first.IsSuccessStatusCode && text.Contains("北京"),"real Qwen response on bound TLS address");
        using var again=await Post(request);
        using var againBody=JsonDocument.Parse(await again.Content.ReadAsStringAsync());
        Check(againBody.RootElement.Field("usage").Field("prompt_tokens_details").Field("cached_tokens").GetInt32()>0,
            "same peer KV reused");
        using var huge=await Post(Query(new string('中',9000)));
        Check(huge.StatusCode==HttpStatusCode.BadRequest && (await huge.Content.ReadAsStringAsync()).Contains("context_length_exceeded"),
            "context overflow returns a public 400 error");
        using var streamFailure=await Post(Json(new {model=api.ModelId,stream=true,temperature=0,max_tokens=1,
            tools=new[]{new {type="function",function=new {name="get_weather"}}},tool_choice="required",
            messages=new[]{new {role="user",content="Use get_weather."}}}));
        string errorEvents=await streamFailure.Content.ReadAsStringAsync();
        Check(streamFailure.IsSuccessStatusCode && errorEvents.Contains("tool_choice_not_satisfied") &&
            !errorEvents.Contains("\"tool_calls\":") && errorEvents.EndsWith("data: [DONE]\n\n",StringComparison.Ordinal),
            "failed required tool in SSE terminates with error and DONE, no call");
        using var local=api.TryLocal() ?? throw new Exception("could not reserve model");
        using var stop=new CancellationTokenSource();
        var queue=Enumerable.Range(0,4).Select(i=>Post(request,stop.Token)).ToArray();
        using var timeout=new CancellationTokenSource(TimeSpan.FromSeconds(12));
        while(api.Waiting!=4) await Task.Delay(20,timeout.Token);
        using var extra=await Post(request);
        Check(extra.StatusCode==HttpStatusCode.TooManyRequests && extra.Headers.RetryAfter!=null,"bounded FIFO and retry-after");
        stop.Cancel();
        try { await Task.WhenAll(queue); } catch (OperationCanceledException) { }
        while(api.Waiting!=0) await Task.Delay(20,timeout.Token);
        Check(api.Waiting==0,"disconnect releases queue permits");
        local.Dispose();
        var entered=new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        api.Activity+=a=>{ if (a.Generating && a.Route!=null) entered.TrySetResult(); };
        var pending=Post(Query("从1开始逐个列出一千个正整数，每行一个。",512));
        await entered.Task.WaitAsync(TimeSpan.FromSeconds(15));
        api.CancelCurrent();
        using var cancelled=await pending;
        Check(cancelled.StatusCode==HttpStatusCode.ServiceUnavailable,"cancel current generation");
        using var final=await Post(request);
        Check(final.IsSuccessStatusCode && (await final.Content.ReadAsStringAsync()).Contains("北京"),"continue after cancellation");
    }
}
