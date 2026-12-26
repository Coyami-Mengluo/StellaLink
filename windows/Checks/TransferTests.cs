using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using StellaLink.Core;

internal static partial class DownloadChecks
{
    private sealed class Stub(Func<HttpRequestMessage,CancellationToken,Task<HttpResponseMessage>> serve) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request,CancellationToken token) => serve(request,token);
    }
    private static async Task Reject<T>(Func<Task> action,string text) where T:Exception
    {
        try {await action();}
        catch (T) {Check(true,text);return;}
        throw new Exception("Expected rejection: "+text);
    }

    private static byte[] Gguf(string name,int part=0,int count=1,int bytes=2048)
    {
        using var data=new MemoryStream();
        using var writer=new BinaryWriter(data);
        void Text(string s) { var utf=Encoding.UTF8.GetBytes(s);writer.Write((long)utf.Length);writer.Write(utf); }
        void Value(string n,int v) { Text(n);writer.Write(4);writer.Write(v); }
        writer.Write("GGUF"u8);
        writer.Write(3);
        writer.Write(1L);
        writer.Write(count>1?5L:2L);
        Text("general.architecture"); writer.Write(8); Text("llama");
        Value("general.alignment",32);
        if (count>1) {Value("split.no",part);Value("split.count",count);Value("split.tensors.count",count);}
        Text(name); writer.Write(1);writer.Write((long)bytes/4);writer.Write(0);writer.Write(0L);
        while(data.Position%32!=0) writer.Write((byte)0);
        byte[] file=new byte[data.Length+bytes];
        data.GetBuffer().AsSpan(0,(int)data.Length).CopyTo(file);
        file.AsSpan((int)data.Length).Fill((byte)(part+7));
        return file;
    }
    private static ModelPart Part(string path,byte[] data) => new(path,data.Length,Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant());
    private static HttpResponseMessage Data(byte[] bytes,RangeHeaderValue? ranges,bool corrupt=false)
    {
        var range=ranges?.Ranges.Single();
        int start=(int)(range?.From??0),end=(int)(range?.To??bytes.Length-1);
        var result=new HttpResponseMessage(range==null?HttpStatusCode.OK:HttpStatusCode.PartialContent)
            {Content=new ByteArrayContent(bytes,start,end-start+1)};
        if (range!=null) result.Content.Headers.ContentRange=new ContentRangeHeaderValue(start,end,bytes.Length+(corrupt?1:0));
        return result;
    }
    private static async Task Offline()
    {
        var folder=Path.Combine(Path.GetTempPath(),"StellaLink-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            var repo=Repository.Direct("https://huggingface.co/org/repo/tree/main/quant",ModelSource.ModelScope)!;
            await ImageFiles(repo,folder);
            Check(repo.Source==ModelSource.HuggingFace && repo.Id=="org/repo","detect pasted Hugging Face URL");
            Check(Repository.Direct("https://modelscope.cn/models/a/b/files",ModelSource.HuggingFace)?.Id=="a/b","detect ModelScope URL");
            await Reject<ArgumentException>(()=>Task.FromResult(Repository.Direct("https://unsafe.invalid/a/b",ModelSource.ModelScope)),"reject arbitrary URLs");
            await Reject<InvalidDataException>(()=>Task.FromResult(ModelVariant.Group(repo,[new("../bad.gguf",72,"")])),"reject unsafe paths");
            var a=Gguf("tensor.0",0,2,2052);
            var b=Gguf("tensor.1",1,2,800);
            var first=Part("F16/alpha-F16-IQ3_S-00001-of-00002.gguf",a);
            var second=Part("F16/alpha-F16-IQ3_S-00002-of-00002.gguf",b);
            var group=ModelVariant.Group(repo,[second,first,second]).Single();
            Check(group.Complete && group.Quant=="IQ3_S" && group.Name=="alpha-F16-IQ3_S.gguf" && group.Parts[0]==first,
                "deduplicate and sort shards, preserve final quant");
            Check(!ModelVariant.Group(repo,[second]).Single().Complete,"block incomplete GGUF variants");
            using var hub=new ModelHub(new Stub((r,_)=>Task.FromResult(Data(r.RequestUri!.AbsolutePath.Contains("-00001-")?a:b,r.Headers.Range))));
            var transfer=new ModelDownload(hub);
            var split=DownloadJob.Create(group,folder);
            await transfer.RunAsync(split,4,null,default);
            var merged=File.ReadAllBytes(split.Output);
            Check(merged.AsSpan(0,4).SequenceEqual("GGUF"u8) && BitConverter.ToInt64(merged,8)==2 && BitConverter.ToInt64(merged,16)==2 &&
                !Encoding.UTF8.GetString(merged).Contains("split.") && merged.AsSpan(merged.Length-800).IndexOfAnyExcept((byte)8)<0 &&
                merged.AsSpan(merged.Length-800-2080,2052).IndexOfAnyExcept((byte)7)<0 &&
                merged.AsSpan(merged.Length-800-28,28).IndexOfAnyExcept((byte)0)<0,"rebase aligned tensors into one GGUF");
            var duplicate=DownloadJob.Create(group,folder);
            Check(split.Output!=duplicate.Output && !File.Exists(duplicate.Output),"preserve existing models");
            var before=SHA256.HashData(merged);
            await Reject<IOException>(()=>transfer.RunAsync(split,1,null,default),"existing output never overwritten");
            Check(SHA256.HashData(File.ReadAllBytes(split.Output)).SequenceEqual(before),"original remains intact");
            b=Gguf("tensor.0",1,2,800);
            await Reject<InvalidDataException>(()=>transfer.RunAsync(duplicate,1,null,default),"duplicate shard tensors blocked");
            var single=Gguf("matrix",bytes:(34<<20));
            var large=ModelVariant.Group(repo,[Part("folder/CON.gguf",single)]).Single();
            var task=DownloadJob.Create(large,folder);
            Check(task.FileName=="_CON.gguf","Windows reserved name handled");
            using var cancel=new CancellationTokenSource();
            using var stall=new ModelHub(new Stub(async (r,t)=>
            {
                if (r.Headers.Range!.Ranges.Single().From>0)
                {
                    cancel.Cancel();
                    await Task.Delay(10000,t);
                }
                return Data(single,r.Headers.Range);
            }));
            var interrupted=new ModelDownload(stall);
            await Reject<OperationCanceledException>(()=>interrupted.RunAsync(task,1,null,cancel.Token),"cancel running transfer");
            Check(interrupted.Checkpoint?.Bytes==16<<20,"pause only reports fully persisted chunks");
            Check(File.Exists(task.Partial) && File.Exists(task.Map) && !File.Exists(task.Output),"partial is not exposed as a model");
            int active=0,calls=0,peak=0;
            using var resume=new ModelHub(new Stub(async (r,t)=>
            {
                if (r.Headers.Range!.Ranges.Single().From==0) throw new Exception("Completed range requested again.");
                Interlocked.Increment(ref calls);
                int now=Interlocked.Increment(ref active);
                lock (single) peak=Math.Max(now,peak);
                await Task.Delay(50,t);
                Interlocked.Decrement(ref active);
                return Data(single,r.Headers.Range);
            }));
            var restored=JsonSerializer.Deserialize<DownloadJob>(JsonSerializer.Serialize(task))!;
            await new ModelDownload(resume).RunAsync(restored,4,null,default);
            Check(calls==2 && peak==2 && !File.Exists(restored.Map) && !File.Exists(restored.Partial) && File.Exists(restored.Output),
                "persistent chunk resume skips completed data and uses parallel ranges");
            var next=DownloadJob.Create(large,folder);
            using var whole=new ModelHub(new Stub((_,_)=>Task.FromResult(Data(single,null))));
            bool sequential=false;
            await new ModelDownload(whole).RunAsync(next,4,new ProgressSink(p=>sequential|=p.Stage==TransferStage.Sequential),default);
            Check(sequential && File.Exists(next.Output),"HTTP 200 fallback stream, no overwrite at incorrect offsets");
            using var wrong=new ModelHub(new Stub((r,_)=>Task.FromResult(Data(single,r.Headers.Range,true))));
            next=DownloadJob.Create(large,folder);
            await Reject<InvalidDataException>(()=>new ModelDownload(wrong).RunAsync(next,1,null,default),"reject incorrect Content-Range");
            next.DiscardPartial();
            var good=Gguf("ok");
            var chosen=DownloadJob.Create(ModelVariant.Group(repo,[Part("foo.gguf",good)]).Single(),folder);
            using var test=new ModelHub(new Stub((r,_)=>Task.FromResult(Data(good,r.Headers.Range))));
            good[^1]++;
            var damaged=new ModelDownload(test);
            await Reject<InvalidDataException>(()=>damaged.RunAsync(chosen,1,null,default),"reject bad publisher digest");
            Check(damaged.Checkpoint?.Bytes==0,"bad digest invalidates saved progress");
            Check(!File.Exists(chosen.Output),"checksum failure never publishes output");
            good[^1]--;
            await new ModelDownload(test).RunAsync(chosen,1,null,default);
            Check(File.Exists(chosen.Output),"redownload damaged section");
            var redirect=new HttpResponseMessage(HttpStatusCode.Redirect);
            redirect.Headers.Location=new Uri("http://example.org/file");
            using var insecure=new ModelHub(new Stub((_,_)=>Task.FromResult(redirect)));
            await Reject<InvalidDataException>(()=>insecure.SearchAsync(ModelSource.HuggingFace,"test"),"reject HTTP downgrade");
            using var search=new ModelHub(new Stub((r,_)=>
            {
                Check(r.RequestUri!.Query.Contains("filter=gguf") && r.RequestUri.Query.Contains("sort=lastModified") &&
                    r.RequestUri.Query.Contains("Qwen%203"),"encode dynamic search, sort and GGUF filter");
                var reply=new HttpResponseMessage(HttpStatusCode.OK){Content=new StringContent(
                    "[{\"id\":\"a/b\",\"gated\":false,\"tags\":[\"license:mit\"]},{\"id\":\"z/y\",\"private\":true},{\"id\":\"s/t\",\"gated\":\"auto\"}]")};
                reply.Headers.TryAddWithoutValidation("Link","<https://example.invalid/s?cursor=cc%2Bd>; rel=\"next\"");
                return Task.FromResult(reply);
            }));
            var page=await search.SearchAsync(ModelSource.HuggingFace,"Qwen 3",true,true);
            Check(page.Repositories.Single().License=="mit" && page.Next=="cc+d","no private/gated results, only cursor retained");
            Check(Directory.GetFiles(folder).Length==4,"no stray partial files");
        }
        finally
        {
            foreach (var f in Directory.EnumerateFiles(folder))
                if (Path.GetExtension(f) is ".part" or ".map" or ".gguf") File.Delete(f);
            Directory.Delete(folder);
        }
    }

    private static async Task ImageFiles(Repository repo,string folder)
    {
        static byte[] Weights(string offsets)
        {
            byte[] json=Encoding.UTF8.GetBytes("{\"x\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":"+offsets+"}}");
            return [..BitConverter.GetBytes((long)json.Length),..json,..new byte[8]];
        }
        var safe=Weights("[0,8]");
        var file=Part("vae/model.fp16.safetensors",safe);
        var asset=ModelVariant.Group(repo,[file]).Single();
        var job=DownloadJob.Create(asset,folder);
        Check(asset.SafeTensors && job.FileName=="vae-model.fp16.safetensors", "Diffusers component names preserve directory and extension");
        using var hub=new ModelHub(new Stub((r,_)=>Task.FromResult(Data(safe,r.Headers.Range))));
        await new ModelDownload(hub).RunAsync(job,4,null,default);
        Check(File.ReadAllBytes(job.Output).SequenceEqual(safe), "SafeTensors download verified before publication");
        Check(DownloadJob.Create(asset,folder).FileName.EndsWith("(2).safetensors"), "SafeTensors duplicate handling");
        File.Delete(job.Output);
        await Reject<InvalidDataException>(()=>ImageWeights.CheckAsync(new MemoryStream(Weights("[0,9]")),file.Path,default),
            "out of bounds tensor rejected");
        await Reject<InvalidDataException>(()=>ImageWeights.CheckAsync(new MemoryStream(Weights("[1,8]")),file.Path,default),
            "unindexed bytes rejected");
        await Reject<InvalidDataException>(()=>Task.FromResult(ModelVariant.Group(repo,
            [Part("diffusion_pytorch_model-00001-of-00002.safetensors",safe)])), "SafeTensors shards must not be concatenated");
        await Reject<InvalidDataException>(()=>Task.FromResult(ModelVariant.Group(repo,[Part("model.ckpt",safe)])),
            "pickle checkpoints are not offered");
        await Reject<InvalidDataException>(()=>Task.Run(()=>(job with {FileName="fake.gguf"}).Check()),"extension substitution rejected");
        await Reject<InvalidDataException>(()=>ImageWeights.CheckAsync(new MemoryStream(Gguf("a")),file.Path,default),
            "incorrect weight file magic rejected");
    }
}
