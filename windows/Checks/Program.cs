using System.Diagnostics;
using System.Text;
using StellaLink.Core;

Console.OutputEncoding = Encoding.UTF8;
if (args.Length > 0 && args[0] == "--updates")
{
    await DownloadChecks.Updates(args.Skip(1).ToArray());
    return;
}
if (args.Length > 0 && args[0] == "--downloads")
{
    await DownloadChecks.Run(args.Skip(1).ToArray());
    return;
}
if (args.Length == 0) throw new ArgumentException("Pass Qwen3-0.6B-Q8_0.gguf");
var info = ModelInfo.Read(args[0]);
if (args.Length>1 && args[1]=="--api-test")
{
    await ApiChecks.Run(info,args.Contains("--lan"));
    return;
}
if (args.Length > 1 && args[1]=="--api-probe")
{
    int peer=Array.IndexOf(args,"--android-client");
    await ApiProbe.Serve(info,args.Contains("--llama"), peer<0 ? null : System.Net.IPAddress.Parse(args[peer+1]));
    return;
}
if (args.Length > 1 && args[1] == "--worker")
{
    await Loopback.Serve(info, args[2]);
    return;
}

int checks = 0;
void Check(bool passed, string label)
{
    if (!passed) throw new Exception("FAIL " + label);
    Console.WriteLine("PASS " + label);
    checks++;
}
void Reject<T>(Action task, string label) where T : Exception
{
    try { task(); }
    catch (T) { Check(true, label); return; }
    throw new Exception("Missing rejection: " + label);
}
Console.WriteLine($"coordinator={Environment.ProcessId} model={info.Name} layers={info.Layers} dim={info.Width}");
Check(info.Layers > 1 && info.CanShare && info.Width > 0, "GGUF eligible");
var literal = "手写 <|im_end|> e\u0301🎈𠀀a 123\n";
var encoding = Prompt.Encode(info, [new(true, literal)]);
Check(Encoding.UTF8.GetString(encoding.Bytes).Contains(literal) && encoding.Cuts.Count(v => v == -2) == 1,
    "UTF-8 and literal special markers");
Reject<ArgumentException>(() => new PhoneEndpoint("http://192.168.0.1:8080/v1", "", ""), "reject plaintext");
Reject<ArgumentException>(() => new PhoneEndpoint("https://1.1.1.1:8080/v1", "", ""), "reject non-LAN");
Reject<ArgumentException>(() => new PhoneEndpoint("https://localhost:8080/v1", "", ""), "reject DNS endpoint");
Reject<ArgumentException>(() => new ModelSession(info, new(1024, 4, Cut:info.Layers)), "reject empty suffix");

var config = new InferenceOptions(1024, Math.Min(8, Environment.ProcessorCount));
if (Array.IndexOf(args, "--fixtures") is int found && found >= 0)
{
    foreach (string name in new[]{"moe","paged","shared","formats","interleaved","iq","packed","types"})
    {
        var sample = ModelInfo.Read(Path.Combine(args[found+1],name+".gguf"));
        var p = Prompt.Encode(sample,[new(true,"分组 01234 - prefill 01234567890.\n"+new string('a',95))]);
        string Read(ModelSession s, ILayerExchange? exchange=null)
        {
            StringBuilder pieces = new();
            var stats = s.Generate(p,new Sampling(18,0),c => pieces.Append(c.Text),worker:exchange);
            Check(stats.Generated==18 && stats.Prompt>32 &&
                  (s.Options.PreferGpu ? stats.GpuBatches>0 : stats.GpuBatches==0), name+" routed prefill and decode");
            return pieces.ToString();
        }
        using var cpu = new ModelSession(sample,config with {PreferGpu=false});
        string expected=Read(cpu);
        using var gpu = new ModelSession(sample,config);
        Console.WriteLine(name+" "+gpu.Backend);
        Check(gpu.Backend.StartsWith("CUDA") && Read(gpu)==expected, name+" CUDA vs CPU greedy");
        int boundary = sample.Layers/2;
        using var head = new ModelSession(sample,config with {Cut=boundary});
        using var tail = new ModelSession(sample,config with {Cut=boundary,Suffix=true});
        Check(head.Backend.StartsWith("CUDA") && tail.Backend.StartsWith("CUDA") &&
            head.Weights + tail.Weights == cpu.Weights && head.KvBytes + tail.KvBytes == cpu.KvBytes &&
            Read(head,new Direct(tail))==expected,name+" CUDA split conservation and text");
        if(name=="moe")
        {
            using var limited = new ModelSession(sample,config with {VramMiB=70,Kv=KvPolicy.Storage,CacheMiB=32,CudaAllLayers=false});
            Console.WriteLine(limited.Backend);
            Check(limited.Backend.Contains("+ CPU") && Read(limited)==expected,name+" CUDA + CPU tail with disk KV");
            limited.Reset();
            Check(Read(limited)==expected,"reset after mixed MoE inference");
        }
        if(name=="paged")
        {
            using var paged=new ModelSession(sample,config with {VramMiB=88,CacheMiB=32});
            Console.WriteLine(paged.Backend);
            Check(paged.Backend.StartsWith("CUDA") && paged.Backend.Contains("按需") &&
                Read(paged)==expected,"streamed Q4/Q6/Q8 experts match CPU");
            var plan=paged.Memory!;
            Check(plan.GpuLayers==sample.Layers && plan.CpuLayers==0 && plan.GpuBytes<=88L<<20 &&
                plan.ExpertBytes>0 && plan.GpuExpertBytes>0 && plan.ExpertBytes<=plan.FileWeights &&
                plan.GpuWeights+plan.FileWeights+plan.RamWeights==paged.Weights,"two bounded expert caches");
            paged.Reset();
            Check(paged.Memory!.GpuExpertBytes==plan.GpuExpertBytes && Read(paged)==expected,
                "streamed expert reuse and replacement");
        }
    }
    Console.WriteLine($"FIXTURES PASS ({checks})");
    return;
}
var prompt = Prompt.Encode(info, [new(true, "请用一句中文回答：中国的首都是哪里？")]);
var medium = Prompt.Encode(info, [new(true, "请按照顺序写出一到五十的中文数字，每个数字之间用一个顿号隔开。只列数字，不要任何说明。")]);
if (Array.IndexOf(args,"--phone") is int index && index>=0)
{
    bool preferPhoneGpu=args.Contains("--phone-gpu");
    int cut=info.Layers/2;
    if (Array.IndexOf(args,"--cut") is int ix && ix>=0) cut=int.Parse(args[ix+1]);
    long weights,kv;
    string baseline;
    using (var session = new ModelSession(info,config)) {
        weights=session.Weights;
        kv=session.KvBytes;
        baseline=Run(session,medium,48).Text;
    }
    var opt=config with {Cut=cut};
    bool tiered=args.Contains("--tiered-phone");
    if(tiered) opt=opt with {VramMiB=360,RamMiB=320,Kv=KvPolicy.Auto,CudaAllLayers=false};
    bool streaming=args.Contains("--stream-phone");
    if(streaming) opt=opt with {VramMiB=400,RamMiB=352,CudaAllLayers=true};
    using var runner=new Runner();
    await AndroidPeer.Run(args,index,3,preferPhoneGpu,endpoint=>
    {
        using var timeout=new CancellationTokenSource(TimeSpan.FromSeconds(83));
        var route=runner.Execute(info,opt,endpoint,null,new Sampling(),Console.WriteLine,_=>{},_=>{},timeout.Token).Route;
        Console.WriteLine($"{route.Device} + Android {route.Other} cut {cut}");
        Check(route.Weights+route.OtherWeights==weights && route.Kv+route.OtherKv==kv,
            $"physical partition weights {route.Weights}+{route.OtherWeights} KV {route.Kv}+{route.OtherKv}");
        Check(route.Other==(preferPhoneGpu?"Vulkan":"CPU"),"Android worker backend "+route.Other);
        if(streaming) Check(route.Memory is {CpuLayers:0,RamWeights:>0,FileWeights:>0} &&
            route.Memory.GpuLayers==cut && route.Device.Contains("按需"),"all PC layers on CUDA with physical Android suffix");
        if(tiered) {
            Console.WriteLine(route.Memory);
            Check(route.Memory is {GpuLayers:>0,CpuLayers:>0,RamWeights:>0,FileWeights:>0,
                  RamKv:>0,DiskKv:>0} && route.Memory.GpuLayers+route.Memory.CpuLayers==cut,
                "desktop tiers coexist with the physical suffix");
        }
        foreach (var p in new[]{prompt,medium})
        {
            var watch=Stopwatch.StartNew();
            var text=new StringBuilder();
            var run=runner.Execute(info,opt,endpoint,p,new Sampling(48,0),_=>{},_=>{},
                c=>text.Append(c.Text),timeout.Token);
            var u=run.Usage!;
            if(tiered) Check(u.DiskBytes>0 && u.GpuBatches>0,$"PC used CUDA plus temporary KV {u.DiskBytes} bytes");
            if(streaming) Check(u.LayerUploadBytes>0 && u.GpuBatches>0,$"local CUDA layer uploads {u.LayerUploadBytes} bytes");
            Console.WriteLine($"LAN {watch.ElapsedMilliseconds}ms prompt={u.Prompt} generated={u.Generated} " +
                $"first={u.FirstMs:F1}ms decode={u.TokensPerSecond:F1} tok/s batches={run.ExchangedBatches} bytes={run.WireBytes}");
            Check(u.Generated>0 && run.ExchangedBatches>1 && run.WireBytes>info.Width*4 && u.Reused==0,
                "Android multi-batch prefill and decoding");
            Check(p==prompt ? text.ToString().Contains("北京") : text.ToString()==baseline,
                "paired greedy response "+text);
        }
    });
    Console.WriteLine($"PHONE PASS ({checks})");
    return;
}
if (args.Contains("--bench"))
{
    var longPrompt = Prompt.Encode(info, [new(true,string.Concat(Enumerable.Repeat("长上下文预填充测速，忽略此段文字。",16))+
        "请按照顺序写出一到五十的数字，以逗号隔开。只列数字，不要任何说明。")]);
    static double Median(IEnumerable<double> a) {var v=a.Order().ToArray();return v[v.Length/2];}
    foreach(var backend in new[]{GpuBackend.Cuda,GpuBackend.Vulkan,GpuBackend.Auto})
    {
        if(args.Contains("--gpu-only") && backend==GpuBackend.Auto) continue;
        var timer=Stopwatch.StartNew();
        using var session = new ModelSession(info,config with {Backend=backend,PreferGpu=backend!=GpuBackend.Auto});
        Console.WriteLine($"LOAD {timer.Elapsed.TotalSeconds:F2}s {session.Backend}");
        Check(session.Backend.StartsWith(backend switch{GpuBackend.Cuda=>"CUDA",GpuBackend.Vulkan=>"Vulkan",_=>"CPU"}),
            "requested backend available");
        foreach(var p in new[]{medium,longPrompt})
        {
            List<Usage> runs = [];
            string? previous=null;
            for (int i=0;i<=3;i++)
            {
                session.Reset();
                var output = new StringBuilder();
                var stats = session.Generate(p,new Sampling(p==medium?64:8,0),c=>output.Append(c.Text));
                if(stats.Cancelled || stats.Reused!=0 || stats.Generated<4 || previous!=null && previous!=output.ToString())
                    throw new Exception("Benchmark incomplete or non-repeatable");
                previous=output.ToString();
                if(i>0) runs.Add(stats);
            }
            Console.WriteLine($"MEDIAN {session.Backend.Split(' ')[0]} prompt={runs[0].Prompt} generated={runs[0].Generated} "+
                $"first={Median(runs.Select(u=>u.FirstMs)):F2}ms prefill={Median(runs.Select(u=>u.Prompt*1000/u.PrefillMs)):F1} "+
                $"decode={Median(runs.Select(u=>u.TokensPerSecond)):F1} tok/s");
        }
    }
    return;
}
(string Text, Usage Usage) Run(ModelSession session, Prompt p, int limit, LayerLink? peer = null)
{
    StringBuilder result = new();
    var usage = session.Generate(p, new Sampling(limit, 0), c => result.Append(c.Text), worker:peer);
    peer?.Complete();
    Console.WriteLine($"  prompt={usage.Prompt} generated={usage.Generated} first={usage.FirstMs:F1}ms " +
        $"tok/s={usage.TokensPerSecond:F1} gpu={usage.GpuBatches} transfer={peer?.Transferred ?? 0} bytes");
    return (result.ToString(), usage);
}
if (args.Contains("--large"))
{
    bool pressure=args.Contains("--pressure");
    bool mixed=args.Contains("--mixed");
    int Target(string flag,int fallback=0) => Array.IndexOf(args,flag) is int i && i>=0 ? int.Parse(args[i+1]) : fallback;
    var limits=config with {Context=Target("--context",4096),CacheMiB=Target("--cache",-1),RamMiB=Target("--ram",pressure?768:0),
        VramMiB=Target("--vram"),CudaAllLayers=!mixed};
    Check(info.Experts>0 && info.Architecture==1,"Qwen3 MoE metadata");
    Console.WriteLine($"GGUF bytes {info.FileSize} experts {info.Experts} ramBudgetMiB={limits.RamMiB}");
    var timer=Stopwatch.StartNew();
    if(args.Contains("--partition"))
    {
        int boundary=Target("--cut",info.Layers-4);
        long total;
        using(var whole=new ModelSession(info,limits with {PreferGpu=false,RamMiB=384,CacheMiB=0}))
            total=whole.Weights;
        using var front=new ModelSession(info,limits with {Cut=boundary});
        using var tail=new ModelSession(info,limits with {Cut=boundary,Suffix=true,PreferGpu=false,RamMiB=768});
        Console.WriteLine(front.Backend+" + "+tail.Backend);
        Check(front.Memory is {CpuLayers:0} && front.Memory.GpuLayers==boundary &&
            front.Weights+tail.Weights==total &&
            front.KvBytes+tail.KvBytes==info.KvPerToken*limits.Context,
            "CUDA streamed prefix and separate CPU suffix conserve model and KV");
        var words=new StringBuilder();
        var u=front.Generate(prompt,new Sampling(20,0),c=>words.Append(c.Text),worker:new Direct(tail));
        Console.WriteLine(words);
        Check(words.ToString().Contains("北京") && u.GpuExpertHits>0 && u.ExpertUploadBytes>0 &&
            front.Memory!.GpuLayers==boundary,"paged CUDA prefix passes rows to an independent suffix");
        Console.WriteLine($"PARTITION PASS ({checks}) in {timer.Elapsed.TotalSeconds:F1}s");
        return;
    }
    using var session=new ModelSession(info,limits);
    string status=session.Backend;
    Console.WriteLine($"loaded {timer.Elapsed.TotalSeconds:F2}s {status}");
    var m=session.Memory!;
    Console.WriteLine(m);
    Check(m.GpuLayers>0 && (mixed ? m.CpuLayers>0 : m.CpuLayers==0 && status.Contains("按需")) &&
        m.GpuLayers+m.CpuLayers==info.Layers && status.StartsWith("CUDA"),
        mixed?"automatic CUDA and CPU split":"all layers on CUDA with paged experts");
    Check(m.GpuWeights>0 && (!mixed || m.RamWeights>0) && m.FileWeights>0 &&
        m.GpuWeights+m.RamWeights+m.FileWeights==session.Weights,"real oversized weight accounting");
    Check(m.GpuKv+m.RamKv+m.DiskKv==session.KvBytes && m.RamWeights+m.Reserved+m.RamKv<=m.RamLimit,
        "KV and host budget accounting");
    if(pressure && mixed) Check(m.DiskKv>0,"low RAM uses disk KV");
    void Answer(Prompt ask,int count,bool expectCity)
    {
        var result=Run(session,ask,count);
        var u=result.Usage;
        var current=session.Memory!;
        using var self=Process.GetCurrentProcess();
        Console.WriteLine($"  {result.Text}");
        Console.WriteLine($"  GPU hit={u.GpuExpertHits}/{u.GpuExpertCalls} upload={u.ExpertUploadBytes} " +
            $"VRAM cache={current.GpuExpertBytes}/{current.GpuExpertCapacity} GPU weights={current.GpuWeights}");
        Console.WriteLine($"  waits ms for expert I/O={u.ExpertReadMs:F1} upload={u.ExpertCopyMs:F1} route/compute={u.RouteWaitMs:F1}");
        Console.WriteLine($"  RAM hit={u.ExpertHits}/{u.ExpertCalls} cache={u.ExpertBytes}/{current.ExpertLimit} " +
            $"logicalExpertRead={u.ExpertReadBytes} directTotal={current.DirectRead} KVFile={u.DiskBytes} private={self.PrivateMemorySize64} workingSet={self.WorkingSet64}");
        Check(u.Generated>0 && u.GpuBatches>0 && u.ExpertCalls>0 && u.ExpertReadBytes>0 &&
            session.Backend.StartsWith("CUDA") && current.ExpertBytes<=current.ExpertLimit &&
            current.ExpertBytes<=current.FileWeights && current.ExpertBytes==u.ExpertBytes,
            "CUDA batches, expert reads and bounded host cache");
        if(!mixed) {
            Check(u.GpuExpertCalls==u.GpuExpertHits+u.ExpertCalls && (m.GpuExpertCapacity==0 || u.GpuExpertHits>0) &&
                u.ExpertUploadBytes>=u.ExpertReadBytes && current.GpuExpertBytes<=current.GpuExpertCapacity &&
                current.GpuLayers==info.Layers && current.GpuWeights+current.RamWeights+current.FileWeights==session.Weights,
                "GPU routes and computes all selected experts");
            Check(current.GpuKv==session.KvBytes && u.DiskBytes==0,"all KV on GPU");
        }
        Check(!pressure || !mixed || u.DiskBytes>0,"KV follows storage policy");
        if(expectCity) Check(result.Text.Contains("北京"),"Chinese answer");
        if(!expectCity) Check(u.Generated>=12 && result.Text.Trim().Length>5,"continuous decode");
        session.Reset();
        Check(session.Memory!.DiskAllocated==0 && session.Memory!.ExpertBytes==current.ExpertBytes &&
            session.Memory!.GpuExpertBytes==current.GpuExpertBytes,
            "new chat discards temporary KV and retains hot experts");
    }
    Answer(prompt,24,true);
    if(!args.Contains("--short")) Answer(medium,24,false);
    if(args.Contains("--long"))
    {
        var story = "请记住项目代号是星河。下面是工作记录。\n" +
            string.Concat(Enumerable.Range(1,20).Select(i=>$"第{i}天整理模型测试记录，检查内存和显存的分配，保存实验结果。\n"));
        Turn question=new(true,story+"项目代号是什么？只回答两个汉字。");
        var recall=Prompt.Encode(info,[question]);
        using(var stop=new CancellationTokenSource())
        {
            var stopped=session.Generate(recall,new Sampling(12,0),c=>
            {
                if(c.Processed==0 && c.Generated==0) stop.CancelAfter(120);
            },stop.Token);
            Check(stopped.Cancelled && stopped.Generated==0 && stopped.GpuExpertCalls>0 &&
                session.Memory!.GpuLayers==info.Layers,"cancel in the middle of CUDA expert prefill");
        }
        var first=Run(session,recall,12);
        Console.WriteLine("  recall "+first.Text);
        Check(first.Usage.Prompt>=400 && first.Text.Contains("星河") && !first.Usage.Cancelled &&
            session.Backend.StartsWith("CUDA"),"long prompt recall after interrupted prefill");
        var again=Run(session,recall,12);
        Check(again.Text==first.Text && again.Usage.Reused==first.Usage.Prompt-1 &&
            again.Usage.ExpertUploadBytes<first.Usage.ExpertUploadBytes,"reuse long KV prefix and exact greedy answer");
        var follow=Prompt.Encode(info,[question,new(false,first.Text),new(true,"重复一遍项目代号，只回答两个汉字。")]);
        var last=Run(session,follow,12);
        Check(last.Usage.Reused>=first.Usage.Prompt-1 && last.Text.Contains("星河") &&
            session.Memory!.CpuLayers==0,"multi-turn continuation stays on CUDA");
        var before=session.Memory!;
        session.Reset();
        Check(session.Memory!.GpuExpertBytes==before.GpuExpertBytes && session.Memory!.ExpertBytes==before.ExpertBytes &&
            Run(session,prompt,12).Text.Contains("北京"),"new chat after long prompt");
    }
    Console.WriteLine($"LARGE PASS ({checks}) in {timer.Elapsed.TotalSeconds:F1}s");
    return;
}
if(args.Contains("--dense-paging") || args.Contains("--all"))
{
    var opt=config with {Context=1024,VramMiB=448,RamMiB=384,Backend=GpuBackend.Cuda};
    string expected;
    using(var reference=new ModelSession(info,config))
    {
        expected=Run(reference,medium,24).Text;
        Check(reference.Backend.Contains("全层常驻"),"resident dense CUDA reference");
    }
    using(var layer=new ModelSession(info,opt))
    {
        Console.WriteLine(layer.Backend);
        var memory=layer.Memory!;
        Console.WriteLine(memory);
        Check(memory.GpuLayers==info.Layers && memory.CpuLayers==0 && memory.GpuKv==layer.KvBytes &&
            memory.RamWeights>0 && memory.FileWeights>0 && memory.GpuBytes<=448L<<20 &&
            memory.GpuWeights+memory.RamWeights+memory.FileWeights==layer.Weights,
            "CUDA dense layer arena with RAM and file weights");
        var answer=Run(layer,medium,24);
        Console.WriteLine($"CUDA layer upload {answer.Usage.LayerUploadBytes} bytes");
        Check(answer.Text==expected && answer.Usage.LayerUploadBytes>0 && layer.Backend.Contains("按需"),
            "paged dense CUDA vs resident greedy output");
        var reuse=Run(layer,medium,24);
        Check(reuse.Text==expected && reuse.Usage.Reused>0,"dense CUDA prefix reuse");
        layer.Reset();
        using var stop=new CancellationTokenSource();
        var part=layer.Generate(medium,new Sampling(18,0),c=>{if(c.Generated==2) stop.Cancel();},stop.Token);
        Check(part.Cancelled && Run(layer,prompt,16).Text.Contains("北京"),"cancel and resume streamed dense inference");
    }
    using(var mixed=new ModelSession(info,opt with {CudaAllLayers=false}))
    {
        var other=Run(mixed,medium,24);
        Check(other.Text==expected && mixed.Backend.Contains("+ CPU") && other.Usage.LayerUploadBytes==0,
            "same budget manually routes dense tail to CPU");
    }
    if(args.Contains("--dense-paging")) {Console.WriteLine($"DENSE PAGING PASS ({checks})");return;}
}
if (args.Contains("--tiers") || args.Contains("--all"))
{
    var low = config with {Context=2048, VramMiB=360, RamMiB=384, CudaAllLayers=false};
    Reject<ArgumentException>(() => new ModelSession(info,low with {RamMiB=70}),"reject impossible RAM budget");
    Reject<InvalidOperationException>(() => new ModelSession(info,low with {Kv=KvPolicy.Memory}),
        "explicit RAM-only KV never silently writes to disk");
    string expected;
    using (var normal = new ModelSession(info,low with {RamMiB=1024,Kv=KvPolicy.Memory}))
    {
        expected=Run(normal,medium,24).Text;
        Check(normal.Memory is {DiskKv:0, DiskAllocated:0, GpuLayers:>0, CpuLayers:>0, RamWeights:>0},
            "limited VRAM with ample host RAM needs no disk KV");
    }
    foreach(var api in new[]{GpuBackend.Cuda,GpuBackend.Vulkan})
    {
        using var limited=new ModelSession(info,low with {Backend=api});
        var m=limited.Memory!;
        Console.WriteLine(limited.Backend);
        Console.WriteLine(m);
        Check(m.GpuLayers+m.CpuLayers==info.Layers && m.GpuLayers>0 && m.CpuLayers>0 &&
            limited.Backend.StartsWith(api==GpuBackend.Cuda?"CUDA":"Vulkan"),"GPU plus CPU tiers "+api);
        Check(m.GpuWeights>0 && m.RamWeights>0 && m.FileWeights>0 &&
            m.GpuWeights+m.RamWeights+m.FileWeights==limited.Weights,"every weight counted once");
        Check(m.GpuKv>0 && m.RamKv>0 && m.DiskKv>0 && m.DiskAllocated==0 &&
            m.GpuKv+m.RamKv+m.DiskKv==limited.KvBytes,"three-way KV with no eager disk allocation");
        Check(m.RamLimit==384L<<20 && m.RamWeights+m.RamKv+m.Reserved<=m.RamLimit &&
            m.GpuBytes>0 && m.GpuBytes<=(360L<<20),"GPU and host allocations fit separate budgets");
        var answer=Run(limited,medium,24);
        Console.WriteLine($"  actual KV file {answer.Usage.DiskBytes} bytes  text {answer.Text}");
        Check(answer.Usage.GpuBatches>0 && answer.Usage.DiskBytes>0 && limited.Memory!.DiskAllocated==answer.Usage.DiskBytes,
            "real GPU work and sparse disk writes in the same answer");
        Check(answer.Text==expected && answer.Text.Length>0,"same greedy answer as in-memory reference");
        var reuse=Run(limited,medium,24);
        Check(reuse.Text==answer.Text && reuse.Usage.Reused>0,"mixed KV prefix reuse");
        limited.Reset();
        Check(limited.Memory!.DiskAllocated==0 && Run(limited,prompt,32).Text.Contains("北京"),
            "release temporary blocks and start a new conversation");
    }
    using(var full=new ModelSession(info,low with {VramMiB=0}))
    {
        Check(full.Memory is {CpuLayers:0,RamKv:0,DiskKv:0,RamWeights:0} && full.Memory.GpuKv==full.KvBytes,
            "fully offloaded model does not allocate duplicate CPU KV");
    }
    using(var host=new ModelSession(info,low with {PreferGpu=false}))
    {
        Check(host.Memory is {GpuLayers:0, RamWeights:>0,FileWeights:>0,RamKv:>0,DiskKv:>0} &&
            Run(host,prompt,32).Text.Contains("北京"),"CPU can combine RAM and storage without a GPU");
    }
    if(args.Contains("--tiers")) {Console.WriteLine($"TIERS PASS ({checks})");return;}
}
if (args.Contains("--compat") || args.Contains("--all"))
{
    // Exercise actual preflight dispatch with a llama.cpp-only alias for
    // the same Qwen2 pre-tokenizer. Never write to the input GGUF.
    var alias = Path.GetTempFileName();
    try
    {
        File.Copy(info.Path,alias,true);
        void Rename(string current,string replacement)
        {
            using var file=new FileStream(alias,FileMode.Open,FileAccess.ReadWrite,FileShare.None);
            byte[] bytes=new byte[8<<20];
            file.ReadExactly(bytes);
            var src=Encoding.ASCII.GetBytes(current);
            var dst=Encoding.ASCII.GetBytes(replacement);
            int i=bytes.AsSpan().IndexOf(src);
            if (i<0 || src.Length!=dst.Length) throw new InvalidDataException("Check the pinned Qwen3 fixture");
            file.Position=i;
            file.Write(dst);
        }
        const string pre="tokenizer.ggml.pre\b\0\0\0\u0005\0\0\0\0\0\0\0";
        Rename(pre+"qwen2",pre+"kormo");
        var other=ModelInfo.Read(alias);
        Check(other.LlamaOnly && !other.CanShare && other.Layers==info.Layers,"real-model compatibility preflight");
        Reject<ArgumentException>(()=>new ModelSession(other,config),"prevent incompatible engine selection");
        using(var chosen=new ModelSession(other,config with {Engine=InferenceEngine.LlamaCpp,PreferGpu=false}))
            Check(Run(chosen,Prompt.Encode(other,[new(true,"请回答：中国的首都是哪里？")]),32).Text.Contains("北京"),
                "llama.cpp-only alias text");
        Rename("blk.0.attn_k.weight","blk.0.attn_x.weight");
        Reject<InvalidOperationException>(()=>ModelInfo.Read(alias),"preflight rejects missing key tensor");
    }
    finally {File.Delete(alias);}
    if(args.Contains("--compat"))return;
}
if (args.Contains("--llama") || args.Contains("--all"))
{
    var alternate = config with {Engine=InferenceEngine.LlamaCpp};
    Reject<ArgumentException>(() => new ModelSession(info,alternate with {Cut=1}), "llama.cpp cannot claim layer exchange");
    Reject<ArgumentException>(() => new ModelSession(info,alternate with {Kv=KvPolicy.Storage}), "llama.cpp cannot claim disk KV");
    foreach (string target in new[]{"CUDA","Vulkan","CPU"})
    {
        if(args.Contains("--cpu") && target!="CPU") continue;
        var opt = alternate with {PreferGpu=target!="CPU",Backend=target=="Vulkan" ? GpuBackend.Vulkan : GpuBackend.Auto};
        using var session = new ModelSession(info,opt);
        Console.WriteLine(session.Backend);
        Check(session.Backend.StartsWith(target) && session.Backend.Contains("llama.cpp"), "llama.cpp " + target);
        var answer = Run(session,prompt,32);
        Check(answer.Text.Contains("北京") && (answer.Usage.GpuBatches>0)==opt.PreferGpu,"llama.cpp answer "+answer.Text);
        var repeat = Run(session,prompt,32);
        Check(repeat.Text==answer.Text && repeat.Usage.Reused>0,"llama.cpp warm prefix");
        session.Reset();
        var completion = Run(session,medium,50);
        Check(completion.Usage.Reused==0 && completion.Usage.Generated>12,"llama.cpp continued decoding");
        using var stop = new CancellationTokenSource();
        var partial = session.Generate(medium,new Sampling(40,0),c=>{if(c.Generated>=3) stop.Cancel();},stop.Token);
        Check(partial.Cancelled && partial.Generated==3,"llama.cpp partial cancellation");
        Check(Run(session,prompt,24).Text==answer.Text,"llama.cpp after cancellation");
        var chat = info with {Architecture=13,Chat=7,Split=3,CanShare=false};
        var special = Prompt.Encode(chat,[new(true,"请回答：中国的首都是哪里？")]);
        Check(special.Cuts[0]==-101 && Run(session,special,32).Text.Contains("北京"),
            "llama.cpp native chat template");
    }
    using var runner = new Runner();
    foreach (var opt in new[]{config,alternate,config})
    {
        StringBuilder text=new();
        var result=runner.Execute(info,opt with {PreferGpu=false},null,prompt,new Sampling(32,0),
            _=>{},_=>{},c=>text.Append(c.Text),default);
        Check(text.ToString().Contains("北京") && result.Usage?.Reused==0 &&
              result.Route.Device.Contains("llama.cpp")== (opt.Engine==InferenceEngine.LlamaCpp),
              "switch to " + opt.Engine);
    }
    if(args.Contains("--llama")) {Console.WriteLine($"LLAMA PASS ({checks})");return;}
}
var variants = args.Contains("--cpu") ? new[]{false} : new[]{true,false};
var split = info.Layers / 2;
if (!args.Contains("--cpu"))
{
    var graphics = GraphicsInfo.Detect();
    Console.WriteLine($"GPU: {graphics.Name} {graphics.Api} {graphics.Version} SM {graphics.Capability} budget={graphics.Budget >> 20} MiB");
    Check(graphics.Budget > 0 && graphics.Name.Length > 0, "GPU device and budget");
    if (args.Contains("--cuda") || graphics.Api == "CUDA")
    {
        using var session = new ModelSession(info, config);
        Console.WriteLine(session.Backend);
        Check(session.Backend.StartsWith("CUDA"), "automatic CUDA selection");
        var shortAnswer = Run(session, prompt, 32);
        Check(shortAnswer.Text.Contains("北京") && shortAnswer.Usage.GpuBatches > 0,
            "CUDA Chinese answer " + shortAnswer.Text);
        session.Reset();
        var baseline = Run(session, medium, 48);
        Check(baseline.Usage.Generated >= 12 && session.Backend.StartsWith("CUDA"), "CUDA prefill and decode");
        Console.WriteLine("  " + baseline.Text);
        using var head = new ModelSession(info, config with {Cut=split,Backend=GpuBackend.Cuda});
        using var tail = new ModelSession(info, config with {Cut=split,Suffix=true,Backend=GpuBackend.Cuda});
        Check(head.Backend.StartsWith("CUDA") && tail.Backend.StartsWith("CUDA") &&
            head.Weights + tail.Weights == session.Weights && head.KvBytes + tail.KvBytes == session.KvBytes,
            "two independent CUDA partitions");
        StringBuilder reply = new();
        var stats = head.Generate(medium,new Sampling(48,0),c => reply.Append(c.Text),worker:new Direct(tail));
        Check(reply.ToString() == baseline.Text && stats.Generated == baseline.Usage.Generated, "CUDA split exact greedy text");
        using var paired = new Loopback(info,"gpu");
        using var test = new LayerLink(paired.Endpoint(),head,default);
        var hybrid = Run(head,prompt,32,test);
        Check(hybrid.Text.Contains("北京") && hybrid.Usage.GpuBatches > 0 && test.WorkerGpu && test.Batches > 1,
            "Windows CUDA to Vulkan suffix over TLS " + hybrid.Text);
        if (args.Contains("--cuda")) return;
    }
    var constrained = config with { VramMiB=360,CudaAllLayers=false };
    using var mixed = new ModelSession(info, constrained);
    Console.WriteLine(mixed.Backend);
    var local = Run(mixed, medium, 24);
    Check(mixed.Backend.Contains("+ CPU") && local.Usage.GpuBatches > 0 && local.Text.Length > 0,
        "limited VRAM keeps a GPU prefix and CPU tail");
    using var first = new ModelSession(info, constrained with { Cut=split });
    using var other = new Loopback(info,"cpu");
    using var link = new LayerLink(other.Endpoint(),first,default);
    var three = Run(first,medium,24,link);
    Check(first.Backend.Contains("+ CPU") && three.Usage.GpuBatches > 0 && !link.WorkerGpu &&
        three.Text == local.Text, "GPU + CPU + remote suffix matches two-stage local");
    using var tiny = new ModelSession(info, config with { VramMiB=96 });
    Check(tiny.Backend.StartsWith("CPU") && tiny.Backend.Contains("显存"), "explicit insufficient VRAM fallback");
    if (args.Contains("--mixed")) return;
}
foreach (bool gpu in variants)
{
    var opt = config with {PreferGpu=gpu, Backend=GpuBackend.Vulkan};
    using var session = new ModelSession(info, opt);
    Console.WriteLine(session.Backend);
    var shortRun = Run(session, prompt, 32);
    Check(shortRun.Text.Contains("北京"), "Chinese answer " + shortRun.Text);
    Check(gpu ? shortRun.Usage.GpuBatches > 0 : shortRun.Usage.GpuBatches == 0, "expected full backend");
    var repeated = Run(session, prompt, 32);
    Check(repeated.Usage.Reused > 0 && shortRun.Text == repeated.Text, "warm prefix reuse");
    session.Reset();
    var baseline = Run(session, medium, 48);
    Check(baseline.Usage.Prompt > 16 && baseline.Usage.Generated >= 12, "multiple prefill/decode batches");
    Console.WriteLine("  " + baseline.Text);
    using var peer = new Loopback(info, gpu ? "gpu" : "disk");
    int[] cuts = args.Contains("--quick") ? [split] : [1, split, info.Layers-1];
    foreach (int cut in cuts)
    {
        using var front = new ModelSession(info, opt with {Cut=cut, Kv=gpu ? KvPolicy.Auto : KvPolicy.Storage});
        Console.WriteLine(front.Backend);
        using var link = new LayerLink(peer.Endpoint(), front, default);
        Check(peer.Pid != Environment.ProcessId && link.WorkerGpu == gpu, $"worker backend {(gpu?"GPU":"CPU")} cut {cut}");
        Check(front.Weights+link.WorkerWeights == session.Weights && front.KvBytes+link.WorkerKv == session.KvBytes,
            $"weight and KV conservation {front.Weights}+{link.WorkerWeights}, {front.KvBytes}+{link.WorkerKv}");
        var actual = Run(front, medium, 48, link);
        Check(actual.Text == baseline.Text && actual.Usage.Generated == baseline.Usage.Generated &&
            actual.Usage.Prompt == baseline.Usage.Prompt, $"exact greedy text and counts cut {cut}");
        Check(link.Batches > 1 && link.Processed >= actual.Usage.Prompt && actual.Usage.Reused == 0 &&
            (gpu ? actual.Usage.GpuBatches > 0 : actual.Usage.DiskBytes > 0), "batch handoff and KV mode");
    }
    using var near = new ModelSession(info, opt with {Cut=split});
    using (var cancel = new CancellationTokenSource())
    using (var link = new LayerLink(peer.Endpoint(), near, cancel.Token))
    {
        var usage = near.Generate(medium, new Sampling(64, 0), c => { if(c.Generated >= 3) cancel.Cancel(); },
            cancel.Token, link);
        Check(usage.Cancelled && usage.Generated == 3, "partial generation cancellation");
    }
    using (var retry = new LayerLink(peer.Endpoint(), near, default))
        Check(Run(near,prompt,32,retry).Text == shortRun.Text, "fresh KV after reconnect");
}

using var frontOnly = new ModelSession(info, config with {Cut=split,PreferGpu=false});
using (var retryWorker = new Loopback(info,"lost-hello"))
using (var retryLink = new LayerLink(retryWorker.Endpoint(),frontOnly,default))
    Check(Run(frontOnly,prompt,24,retryLink).Text.Contains("北京"),"retry a lost TLS hello exactly once");
foreach (var mode in new[]{"pin","key","mismatch","bad-frame","drop"})
{
    using var worker = new Loopback(info, mode);
    void Exercise()
    {
        using var link = new LayerLink(worker.Endpoint(badPin:mode=="pin", badKey:mode=="key"), frontOnly, default);
        Run(frontOnly, prompt, 4, link);
    }
    if (mode == "drop") Reject<IOException>(Exercise, "disconnect cannot silently switch to full model");
    else if (mode == "bad-frame") Reject<InvalidDataException>(Exercise, "invalid acknowledgement");
    else Reject<InvalidOperationException>(Exercise, "reject " + mode);
}
using var suffix = new ModelSession(info, config with {Cut=split,Suffix=true,PreferGpu=false});
var row = new float[info.Width];
Reject<InvalidOperationException>(() => suffix.Suffix(1,1,row,row), "reject noncontiguous position");
Reject<InvalidOperationException>(() => suffix.Suffix(0,2,row,row), "reject truncated batch");
row[0] = float.NaN;
Reject<InvalidOperationException>(() => suffix.Suffix(0,1,row,row), "reject NaN");
Console.WriteLine($"ALL PASS ({checks})");

sealed class Direct(ModelSession suffix) : ILayerExchange
{
    public void Step(int position,int count,ReadOnlySpan<float> input,Span<float> lastRow)
        => suffix.Suffix(position,count,input,lastRow);
}
