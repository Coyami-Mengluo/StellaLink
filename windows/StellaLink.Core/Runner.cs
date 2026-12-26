namespace StellaLink.Core;

public sealed record Route(string Device, long Weights, long Kv, string Other, long OtherWeights, long OtherKv,
    MemoryPlan? Memory = null);
public sealed record GenerationResult(Route Route, Usage? Usage, long WireBytes, int ExchangedBatches);

/// <summary>Serialized by the window. A changed file or partition invalidates the previous native session.</summary>
public sealed class Runner : IDisposable
{
    private ModelSession? current;
    public bool Loaded => current != null;

    public GenerationResult Execute(ModelInfo info, InferenceOptions options, PhoneEndpoint? phone,
        Prompt? prompt, Sampling sampling, Action<string> stage, Action<Route> ready,
        Action<Chunk> emit, CancellationToken token)
    {
        if ((options.Cut > 0) != (phone != null) || options.Suffix)
            throw new InvalidOperationException("请选择有效的分层位置与手机连接");
        token.ThrowIfCancellationRequested();
        if (current?.Info != info || current.Options != options)
        {
            Unload();
            stage(options.PreferGpu ? "准备模型并校验显卡…" : "正在加载模型…");
            current = new ModelSession(info, options);
        }
        token.ThrowIfCancellationRequested();
        var session = current;
        if (phone != null)
        {
            stage("正在核对电脑上的 GGUF…");
            session.Fingerprint(token);
            stage("正在连接并核对手机模型…");
        }
        using var link = phone != null ? new LayerLink(phone, session, token) : null;
        Route Describe()
        {
            string other = link == null ? "" : link.WorkerGpu ? "Vulkan" : "CPU";
            return new Route(session.Backend, session.Weights, session.KvBytes, other,
                link?.WorkerWeights ?? 0, link?.WorkerKv ?? 0, session.Memory);
        }
        ready(Describe());
        if (prompt == null)
        {
            if (link == null) throw new ArgumentException("连接校验需要后段节点");
            stage("验证后段计算…");
            var input = new float[info.Width];
            for (int i = 0; i < input.Length; i++) input[i] = ((i * 17) % 131 - 65) / 64f;
            var row = new float[info.Width];
            link.Step(0, 1, input, row);
            if (row.Any(x => !float.IsFinite(x)) || row.All(x => x == 0))
                throw new InvalidDataException("手机后段未返回有效向量");
            link.Complete();
            return new(Describe(), null, link.Transferred, link.Batches);
        }
        stage("处理输入…");
        var usage = session.Generate(prompt, sampling, emit, token, link);
        if (!usage.Cancelled) link?.Complete();
        return new(Describe(), usage, link?.Transferred ?? 0, link?.Batches ?? 0);
    }

    public void Reset() => current?.Reset();
    public void Unload()
    {
        current?.Dispose();
        current = null;
    }
    public void Dispose() => Unload();
}
