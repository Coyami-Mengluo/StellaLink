using System.Net;
using System.Threading.Channels;
using System.Threading.RateLimiting;
using Microsoft.AspNetCore.Http;
using static StellaLink.Core.ApiJson;

namespace StellaLink.Core;

public sealed partial class ApiServer
{
    private static async Task Send(HttpContext http,string text,CancellationToken token)
    {
        using var timeout=CancellationTokenSource.CreateLinkedTokenSource(token);
        timeout.CancelAfter(TimeSpan.FromSeconds(35));
        await http.Response.WriteAsync(text,timeout.Token).ConfigureAwait(false);
        await http.Response.Body.FlushAsync(timeout.Token).ConfigureAwait(false);
    }

    private static Task JsonResponse(HttpContext http,object data,CancellationToken token)
    {
        http.Response.ContentType="application/json; charset=utf-8";
        return Send(http,Json(data),token);
    }
    private static Task Event(HttpContext http,object data,CancellationToken token) =>
        Send(http,"data: "+Json(data)+"\n\n",token);

    private async Task<RateLimitLease> ReserveAsync(CancellationToken aborted)
    {
        using var timeout=CancellationTokenSource.CreateLinkedTokenSource(aborted,stop.Token);
        timeout.CancelAfter(TimeSpan.FromSeconds(60));
        try
        {
            var permit=engine.AcquireAsync(1,timeout.Token);
            if (!permit.IsCompleted) Report("有请求正在排队");
            var lease=await permit.ConfigureAwait(false);
            if (lease.IsAcquired) return lease;
            lease.Dispose();
            throw ApiFault.Busy();
        }
        catch (OperationCanceledException) when (!stop.IsCancellationRequested && !aborted.IsCancellationRequested)
        {
            throw ApiFault.Busy();
        }
    }

    private async Task ServeAsync(HttpContext http,IPAddress peer,ApiChat input)
    {
        using var lease=await ReserveAsync(http.RequestAborted).ConfigureAwait(false);
        using var cancel=CancellationTokenSource.CreateLinkedTokenSource(http.RequestAborted,stop.Token);
        var token=cancel.Token;
        token.ThrowIfCancellationRequested();
        lock (control) current=cancel;
        string id="chatcmpl-"+Guid.NewGuid().ToString("N");
        long time=DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        object ChunkData(object delta,string? finish=null) => new {
            id,@object="chat.completion.chunk",created=time,model=ModelId,choices=new[]{new {index=0,delta,finish_reason=finish}} };
        bool delivered=false;
        try
        {
            if (!peer.Equals(reusable)) SafeReset();
            reusable=null;
            int results=0;
            for (int i=input.Messages.Count-1; i>=0 && input.Messages[i].Role=="tool"; --i) results++;
            Report(results>0 ? "正在处理工具结果" : input.Tools.Enabled ? "正在处理 Agent 请求" : "准备推理");
            var prompt=input.Tools.Encode(input,target.Model);
            Channel<string>? output=null;
            if (input.Streaming)
            {
                http.Response.ContentType="text/event-stream";
                http.Response.Headers.CacheControl="no-cache, no-store";
                await Event(http,ChunkData(new {role="assistant"}),token).ConfigureAwait(false);
                output=Channel.CreateBounded<string>(new BoundedChannelOptions(64) { SingleReader=true,SingleWriter=true });
            }
            var parsed=new ApiOutput(input,ToolPolicy.ForModel(target.Model),s=>
            {
                if (output!=null && !output.Writer.TryWrite(s))
                    output.Writer.WriteAsync(s,token).AsTask().GetAwaiter().GetResult();
            });
            using var compute=CancellationTokenSource.CreateLinkedTokenSource(token);
            var generation=Task.Run(()=>
            {
                try
                {
                    var result=runner.Execute(target.Model,target.Options,target.Phone,prompt,input.Sample,
                        stage=>Report(stage),route=>Report("正在推理",route),chunk=>
                        {
                            if (chunk.Text.Length==0) return;
                            parsed.Push(chunk.Text);
                            if (parsed.Stopped) compute.Cancel();
                        },compute.Token);
                    token.ThrowIfCancellationRequested();
                    parsed.Complete();
                    return result;
                }
                finally { output?.Writer.TryComplete(); }
            },CancellationToken.None);
            if (output!=null)
            {
                try
                {
                    using var timer=CancellationTokenSource.CreateLinkedTokenSource(token);
                    try
                    {
                        Task heartbeat=Task.Delay(TimeSpan.FromSeconds(8),timer.Token);
                        Task<bool> wait=output.Reader.WaitToReadAsync(token).AsTask();
                        while (true)
                        {
                            if (await Task.WhenAny(wait,heartbeat).ConfigureAwait(false)==heartbeat)
                            {
                                await Send(http,": keep-alive\n\n",token).ConfigureAwait(false);
                                heartbeat=Task.Delay(TimeSpan.FromSeconds(8),timer.Token);
                                continue;
                            }
                            if (!await wait.ConfigureAwait(false)) break;
                            while (output.Reader.TryRead(out var s))
                                await Event(http,ChunkData(new {content=s}),token).ConfigureAwait(false);
                            wait=output.Reader.WaitToReadAsync(token).AsTask();
                        }
                    }
                    finally { timer.Cancel(); }
                }
                catch
                {
                    cancel.Cancel();
                    try { await generation.ConfigureAwait(false); } catch { }
                    throw;
                }
            }
            var final=await generation.ConfigureAwait(false);
            var stats=final.Usage!;
            token.ThrowIfCancellationRequested();
            var usage=new {prompt_tokens=stats.Prompt,completion_tokens=stats.Generated,total_tokens=stats.Prompt+stats.Generated,
                prompt_tokens_details=new {cached_tokens=stats.Reused}};
            string reason=parsed.Calls.Count!=0?"tool_calls":parsed.Stopped||stats.Ended?"stop":"length";
            if (input.Streaming)
            {
                if (parsed.Calls.Count>0)
                    await Event(http,ChunkData(new {tool_calls=parsed.Calls.Select((c,i)=>c.Delta(i))}),token).ConfigureAwait(false);
                await Event(http,ChunkData(new {},reason),token).ConfigureAwait(false);
                if (input.IncludeUsage)
                    await Event(http,new {id,@object="chat.completion.chunk",created=time,model=ModelId,choices=Array.Empty<object>(),usage},token)
                        .ConfigureAwait(false);
                await Send(http,"data: [DONE]\n\n",token).ConfigureAwait(false);
            }
            else
            {
                object message=parsed.Calls.Count==0 ? new {role="assistant",content=parsed.Content} :
                    new {role="assistant",content=parsed.Content.Length==0?null:parsed.Content,tool_calls=parsed.Calls.Select(c=>c.Wire)};
                await JsonResponse(http,new {id,@object="chat.completion",created=time,model=ModelId,
                    choices=new[]{new {index=0,message,finish_reason=reason}},usage},token).ConfigureAwait(false);
            }
            delivered=true;
            if (!stats.Cancelled && !parsed.Stopped && !token.IsCancellationRequested) reusable=peer;
            // Count only this turn. The history may repeat previous calls and results.
            Interlocked.Add(ref requestedCalls,parsed.Calls.Count);
            Interlocked.Add(ref receivedResults,results);
            Interlocked.Increment(ref completed);
            string timing = stats.Generated > 1 ? $"  ·  {stats.TokensPerSecond:F1} token/s" :
                stats.Generated == 1 ? $"  ·  首字 {stats.FirstMs:N0} ms" : "";
            Report($"{stats.Prompt:N0} 输入  ·  {stats.Generated:N0} 输出{timing}",final.Route,stats);
        }
        finally
        {
            if (reusable==null) SafeReset();
            lock (control) current=null;
            Report(delivered?"等待请求":token.IsCancellationRequested?"已取消":"请求未完成");
        }
    }
}
