using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using StellaLink.Core;

internal static partial class DownloadChecks
{
    private static void Check(bool ok,string text)
    {
        if (!ok) throw new Exception("FAIL " + text);
        Console.WriteLine("PASS " + text);
    }

    private sealed class ProgressSink(Action<TransferProgress> callback) : IProgress<TransferProgress>
    {
        public void Report(TransferProgress value) => callback(value);
    }

    public static async Task Run(string[] args)
    {
        if (args.Length > 0 && args[0] is "--live" or "--live-ms")
        {
            string destination = Path.GetFullPath(args[1]);
            Directory.CreateDirectory(destination);
            await Live(destination,args[0] == "--live-ms");
            return;
        }
        await Offline();
    }

    private static async Task Live(string destination,bool full)
    {
        using var hub = new ModelHub();
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(15));
        var ct = timeout.Token;
        var transfer = new ModelDownload(hub);
        async Task Download(ModelVariant selected)
        {
            var job = DownloadJob.Create(selected,destination);
            Console.WriteLine($"Downloading {selected.Path} ({selected.Parts.Length} parts, {selected.Size:N0} bytes)");
            var clock = Stopwatch.StartNew();
            TransferStage? stage = null;
            var meter = new ProgressSink(p =>
            {
                if (stage == p.Stage && clock.Elapsed.TotalSeconds < 5) return;
                Console.WriteLine($"{p.Stage} {p.Bytes}/{p.Total} {p.BytesPerSecond/1048576:F1} MiB/s");
                clock.Restart();
                stage = p.Stage;
            });
            await transfer.RunAsync(job,4,meter,ct);
            Check(File.Exists(job.Output) && !File.Exists(job.Partial) && !File.Exists(job.Map) &&
                selected.VerifiedSource,"verified SHA-256 of all source files, only one GGUF remains");
            var info = ModelInfo.Read(job.Output);
            Console.WriteLine($"{info.Name}, {info.Family}, {info.Layers} layers, context {info.MaxContext}");
            Check(info.MaxContext >= 64 && info.Layers > 0,"desktop inference engine opens " + selected.Name);
        }
        var search = await hub.SearchAsync(ModelSource.ModelScope,"Qwen3-0.6B",token:ct);
        var repo = search.Repositories.Single(r => r.Id == "Qwen/Qwen3-0.6B-GGUF");
        Check(repo.Downloads > 0 && search.Next != null,"ModelScope live search and pagination");
        var files = await hub.FilesAsync(repo, ct);
        var qwen = files.Single(f=>f.Name == "Qwen3-0.6B-Q8_0.gguf");
        Check(qwen.Size == 639446688 && qwen.VerifiedSource && qwen.Quant == "Q8_0", "ModelScope real file metadata");
        if (full)
        {
            await Download(qwen);
            return;
        }
        byte[] buffer = new byte[65536];
        await hub.ReadRangeAsync(repo,qwen.Parts[0],0,buffer.Length,(p,b,_) =>
        { b.CopyTo(buffer.AsMemory((int)p)); return ValueTask.CompletedTask; },ct);
        Check(buffer.AsSpan(0,4).SequenceEqual("GGUF"u8),"ModelScope range through actual redirect");
        var hf = await hub.SearchAsync(ModelSource.HuggingFace,"SmolLM2",token:ct);
        Check(hf.Repositories.Count > 0 && hf.Next != null, "Hugging Face live search and next cursor");
        var page = await hub.SearchAsync(ModelSource.HuggingFace,"SmolLM2",cursor:hf.Next,token:ct);
        Check(page.Repositories.Count > 0 && page.Repositories[0].Id != hf.Repositories[0].Id, "real cursor navigation");
        var tiny = await hub.FilesAsync(Repository.Direct("https://huggingface.co/ggml-org/models",ModelSource.ModelScope)!,ct);
        var single = tiny.Single(f => f.Path == "tinyllamas/stories260K.gguf");
        var split = tiny.Single(f => f.Path == "tinyllamas/split/stories15M-q8_0.gguf");
        Check(single.VerifiedSource && split.Expected == 3 && split.Complete, "real HF shard directory");
        await Download(split);
        await Download(single);
    }

}
