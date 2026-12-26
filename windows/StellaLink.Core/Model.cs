using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text;
using Microsoft.Win32.SafeHandles;

namespace StellaLink.Core;

public sealed record ModelInfo(string Path, string Name, int Layers, int Width, int MaxContext,
    int Architecture, int Chat, int Split, bool AddBos, int Experts, int Quant, long FileSize,
    long KvPerToken, int Vocabulary, bool CanShare)
{
    public bool CanThink => Chat is 0 or 10;
    public bool LlamaOnly => Architecture == 13;
    public string Family => Architecture switch
    {
        0 => "Qwen3", 1 => "Qwen3 MoE", 3 => "Qwen2", 4 => "Qwen2 MoE", 5 => "Llama",
        6 => "Gemma", 7 => "Gemma 2", 8 => "Gemma 3", 9 => "Phi 3",
        10 => "Qwen3.5", 11 => "Qwen3.5 MoE", 12 => "Qwen4", 13 => "llama.cpp", _ => "GGUF"
    };

    public static ModelInfo Read(string path)
    {
        Native.CheckHardware();
        path = System.IO.Path.GetFullPath(path);
        long[] m = new long[13];
        byte[] name = new byte[1024], err = Native.Error();
        Native.Check(Native.sl_inspect(path, m, name, name.Length, err, err.Length), err);
        string title = string.Concat(Native.Text(name).Where(c => !char.IsControl(c))).Trim();
        return new(path, title.Length == 0 ? System.IO.Path.GetFileNameWithoutExtension(path) : title,
            (int)m[0], (int)m[1], (int)m[2], (int)m[3], (int)m[4], (int)m[5], m[6] != 0,
            (int)m[7], (int)m[8], m[9], m[10], (int)m[11], m[12] != 0);
    }
}

public enum GpuBackend { Auto = 1, Cuda, Vulkan }
public enum InferenceEngine { StellaLink, LlamaCpp }
public enum KvPolicy { Memory, Storage, Auto }
public sealed record MemoryPlan(long RamLimit, long Reserved, long GpuBytes, long GpuWeights, long RamWeights,
    long FileWeights, long GpuKv, long RamKv, long DiskKv, long DiskAllocated, int GpuLayers, int CpuLayers,
    long ExpertLimit, long ExpertBytes, long DirectRead, long GpuExpertCapacity, long GpuExpertBytes, long ActiveGpuKv);
public sealed record GraphicsInfo(string Name, bool Discrete, long Budget, string Version,
    string Api, string Capability = "")
{
    public static GraphicsInfo Detect(GpuBackend backend = GpuBackend.Auto)
    {
        Native.CheckHardware();
        long[] info = new long[4];
        var name = new byte[512];
        var err = Native.Error();
        if (backend != GpuBackend.Vulkan)
        {
            int ok = Native.sl_cuda(info, name, name.Length, err, err.Length);
            if (ok != 0) return new(Native.Text(name), true, info[0],
                $"{info[1]/1000}.{info[1]%1000/10}", "CUDA", $"{info[2]}.{info[3]}");
            if (backend == GpuBackend.Cuda) Native.Check(ok, err);
        }
        Native.Check(Native.sl_graphics(info, name, name.Length, err, err.Length), err);
        return new(Native.Text(name), info[1] == 1, info[0], $"{info[2]}.{info[3]}", "Vulkan");
    }
}

public sealed record InferenceOptions(int Context, int Threads, int CacheMiB = 0, KvPolicy Kv = KvPolicy.Auto,
    int Cut = 0, bool Suffix = false, bool PreferGpu = true, int VramMiB = 0, GpuBackend Backend = GpuBackend.Auto,
    InferenceEngine Engine = InferenceEngine.StellaLink, int RamMiB = 0, bool? CudaAllLayers = null);
public sealed record Sampling(int Limit = 512, float Temperature = .7f, float TopP = .9f, uint Seed = 42);
public sealed record Chunk(string Text, int Processed, int Prompt, int Generated, double TokensPerSecond);
public sealed record Usage(int Prompt, int Reused, int Generated, double PrefillMs, double FirstMs,
    double TokensPerSecond, bool Cancelled, bool Ended, long DiskBytes, long GpuBatches,
    long ExpertHits, long ExpertCalls, long ExpertReadBytes, long ExpertBytes,
    long GpuExpertHits, long GpuExpertCalls, long ExpertUploadBytes,
    double ExpertReadMs, double ExpertCopyMs, double RouteWaitMs, long LayerUploadBytes);

public interface ILayerExchange
{
    void Step(int position, int count, ReadOnlySpan<float> input, Span<float> lastRow);
}

internal sealed class NativeModel : SafeHandleZeroOrMinusOneIsInvalid
{
    public NativeModel() : base(true) { }
    protected override bool ReleaseHandle() { Native.sl_close(handle); return true; }
}

internal static class Native
{
    private const string Lib = "stella_native";
    private const CallingConvention Call = CallingConvention.Cdecl;

    public static void CheckHardware()
    {
        if (!Avx2.IsSupported || !Fma.IsSupported || !X86Base.IsSupported ||
            (X86Base.CpuId(1, 0).Ecx & (1 << 29)) == 0)
            throw new PlatformNotSupportedException("Windows x64 版需要支持 AVX2、FMA 和 F16C 的处理器");
    }
    internal static byte[] Error() => new byte[2048];
    internal static string Text(byte[] value)
    {
        int n = Array.IndexOf(value, (byte)0);
        return Encoding.UTF8.GetString(value, 0, n < 0 ? value.Length : n);
    }
    internal static void Check(int ok, byte[] error)
    {
        if (ok == 0) throw new InvalidOperationException(Text(error));
    }

    [UnmanagedFunctionPointer(Call)]
    internal delegate int Output(nint bytes, int length, int at, int prompt, int generated, double speed);
    [UnmanagedFunctionPointer(Call)]
    internal delegate int Exchange(int pos, int n, nint src, int length, nint dst, int returned);

    [DllImport(Lib, CallingConvention = Call, ExactSpelling = true)]
    internal static extern int sl_graphics([Out] long[] info, [Out] byte[] name, int nameCap, [Out] byte[] err, int cap);
    [DllImport(Lib, CallingConvention = Call, ExactSpelling = true)]
    internal static extern int sl_cuda([Out] long[] info, [Out] byte[] name, int nameCap, [Out] byte[] err, int cap);

    [DllImport(Lib, CallingConvention = Call, ExactSpelling = true, CharSet = CharSet.Unicode)]
    internal static extern int sl_inspect(string path, [Out] long[] info, [Out] byte[] name, int nameCap,
        [Out] byte[] err, int cap);
    [DllImport(Lib, CallingConvention = Call, ExactSpelling = true, CharSet = CharSet.Unicode)]
    internal static extern NativeModel sl_open_v2(string path, int context, int threads, int cache, int disk,
        int cut, int suffix, int gpu, int vramMiB, int engine, int chat, int ramMiB, int cudaAllLayers,
        [Out] long[] stats, [Out] byte[] err, int cap);
    [DllImport(Lib, CallingConvention = Call, ExactSpelling = true)]
    internal static extern int sl_memory(NativeModel model, [Out] long[] values, int count, [Out] byte[] err, int cap);
    [DllImport(Lib, CallingConvention = Call, ExactSpelling = true)]
    internal static extern int sl_generate_v2(NativeModel model, byte[] text, int length, int[] cuts, int count,
        int limit, float temp, uint seed, float topP, Output sink, Exchange? exchange, [Out] double[] metrics,
        int metricCount, [Out] byte[] err, int cap);
    [DllImport(Lib, CallingConvention = Call, ExactSpelling = true)]
    internal static extern unsafe int sl_suffix(NativeModel model, int pos, int n, float* input, int length,
        float* output, int returned, [Out] byte[] err, int cap);
    [DllImport(Lib, CallingConvention = Call, ExactSpelling = true)]
    internal static extern int sl_backend(NativeModel model, [Out] byte[] label, int length, [Out] byte[] err, int cap);
    [DllImport(Lib, CallingConvention = Call, ExactSpelling = true)]
    internal static extern int sl_reset(NativeModel model, [Out] byte[] err, int cap);
    [DllImport(Lib, CallingConvention = Call, ExactSpelling = true)]
    internal static extern void sl_cancel(NativeModel model, int cancel);
    [DllImport(Lib, CallingConvention = Call, ExactSpelling = true)]
    internal static extern void sl_close(nint model);
}

/// <summary>One session has one generation owner. Only cancellation crosses threads.</summary>
public sealed class ModelSession : IDisposable
{
    private readonly NativeModel handle;
    private string? digest;
    public string Fingerprint(CancellationToken token)
    {
        ObjectDisposedException.ThrowIf(handle.IsClosed, this);
        token.ThrowIfCancellationRequested();
        // The native session keeps the file open without write/delete sharing.
        // Reuse the hash only for this lifetime, never by filename or size.
        if (digest != null) return digest;
        using var file = new FileStream(Info.Path, FileMode.Open, FileAccess.Read, FileShare.Read,
            1024 * 1024, FileOptions.SequentialScan);
        if (file.Length != Info.FileSize) throw new InvalidDataException("GGUF 已变更，请重新选择");
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[1024 * 1024];
        int count;
        while ((count = file.Read(buffer)) != 0)
        {
            token.ThrowIfCancellationRequested();
            sha.AppendData(buffer, 0, count);
        }
        return digest = Convert.ToHexString(sha.GetHashAndReset()).ToLowerInvariant();
    }
    public ModelInfo Info { get; }
    public InferenceOptions Options { get; }
    public long Weights { get; }
    public long KvBytes { get; }
    public MemoryPlan? Memory
    {
        get
        {
            long[] v = new long[18];
            var err = Native.Error();
            Native.Check(Native.sl_memory(handle, v, v.Length, err, err.Length), err);
            return v[0] == 0 ? null : new(v[0], v[1], v[2], v[3], v[4], v[5], v[6],
                v[7], v[8], v[9], checked((int)v[10]), checked((int)v[11]), v[12], v[13], v[14], v[15], v[16], v[17]);
        }
    }
    public string Backend
    {
        get
        {
            byte[] label = new byte[1024], err = Native.Error();
            Native.Check(Native.sl_backend(handle, label, label.Length, err, err.Length), err);
            return Native.Text(label);
        }
    }

    public ModelSession(ModelInfo info, InferenceOptions options)
    {
        Native.CheckHardware();
        if (options.Context < 64 || options.Context > Math.Min(info.MaxContext, 16777216))
            throw new ArgumentException($"上下文应为 64 至 {Math.Min(info.MaxContext, 16777216)}");
        if (options.Cut != 0 && (!info.CanShare || options.Cut < 1 || options.Cut >= info.Layers)
            || options.Suffix && options.Cut == 0)
            throw new ArgumentException("当前模型或分层位置不支持协同推理");
        if (options.Engine == InferenceEngine.LlamaCpp && (options.Cut != 0 || options.Suffix))
            throw new ArgumentException("分层协同需要 StellaLink 引擎");
        if (info.LlamaOnly && options.Engine != InferenceEngine.LlamaCpp)
            throw new ArgumentException("请使用 llama.cpp 打开此模型");
        if (options.RamMiB is < 0 or > 4194304 or (> 0 and < 320))
            throw new ArgumentException("内存预算请填 0 或 320 至 4194304 MiB");
        if (options.Engine == InferenceEngine.LlamaCpp && options.Kv == KvPolicy.Storage)
            throw new ArgumentException("llama.cpp 使用内存或显存 KV，请关闭存储辅助");
        Info = info;
        Options = options;
        long[] stats = new long[2];
        var err = Native.Error();
        handle = Native.sl_open_v2(info.Path, options.Context, options.Threads, options.CacheMiB,
            (int)options.Kv, options.Cut, options.Suffix ? 1 : 0, options.PreferGpu ? (int)options.Backend : 0,
            options.VramMiB, (int)options.Engine, info.Chat, options.RamMiB,
            (options.CudaAllLayers ?? (info.Experts>0 || options.Backend==GpuBackend.Cuda)) ? 1 : 0,
            stats, err, err.Length);
        Native.Check(handle.IsInvalid ? 0 : 1, err);
        Weights = stats[0];
        KvBytes = options.Engine == InferenceEngine.LlamaCpp ? checked(info.KvPerToken*options.Context) : stats[1];
    }

    public unsafe Usage Generate(Prompt prompt, Sampling options, Action<Chunk> emit,
                                CancellationToken token = default, ILayerExchange? worker = null)
    {
        if (Options.Suffix || (Options.Cut != 0) != (worker != null))
            throw new InvalidOperationException("模型和协同连接不匹配");
        token.ThrowIfCancellationRequested();
        Native.sl_cancel(handle, 0);
        using var registration = token.Register(() => Native.sl_cancel(handle, 1));
        var decoder = Encoding.UTF8.GetDecoder();
        var buffer = new char[256];
        Exception? failure = null;
        int Output(nint p, int len, int at, int total, int generated, double speed)
        {
            if (failure != null || token.IsCancellationRequested) return 0;
            try
            {
                if (len + 2 > buffer.Length) buffer = new char[checked(len + 2)];
                int chars = decoder.GetChars(new ReadOnlySpan<byte>((void*)p, len), buffer, false);
                emit(new Chunk(new string(buffer, 0, chars), at, total, generated, speed));
                return token.IsCancellationRequested ? 0 : 1;
            }
            catch (Exception e) { failure = e; return 0; }
        }
        int Exchange(int pos, int n, nint src, int length, nint dst, int returned)
        {
            try
            {
                token.ThrowIfCancellationRequested();
                worker!.Step(pos, n, new ReadOnlySpan<float>((void*)src, length),
                    new Span<float>((void*)dst, returned));
                return 1;
            }
            catch (Exception e) { failure = e; return 0; }
        }
        var m = new double[21];
        var err = Native.Error();
        int ok = Native.sl_generate_v2(handle, prompt.Bytes, prompt.Bytes.Length, prompt.Cuts, prompt.Cuts.Length,
            options.Limit, options.Temperature, options.Seed, options.TopP, Output, worker == null ? null : Exchange,
            m, m.Length, err, err.Length);
        if (token.IsCancellationRequested && (failure != null || ok == 0))
            throw new OperationCanceledException(token);
        if (failure != null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(failure).Throw();
        Native.Check(ok, err);
        return new Usage((int)m[0], (int)m[1], (int)m[2], m[3], m[4], m[5], m[6] != 0, m[7] != 0,
            (long)m[8], (long)m[9], (long)m[10], (long)m[11], (long)m[12], (long)m[13],
            (long)m[14], (long)m[15], (long)m[16], m[17], m[18], m[19], (long)m[20]);
    }

    public unsafe void Suffix(int pos, int count, ReadOnlySpan<float> input, Span<float> output)
    {
        if (!Options.Suffix) throw new InvalidOperationException("需要后段会话");
        var err = Native.Error();
        fixed (float* src = input, dst = output)
            Native.Check(Native.sl_suffix(handle, pos, count, src, input.Length, dst, output.Length,
                err, err.Length), err);
    }

    public void Reset()
    {
        var err = Native.Error();
        Native.Check(Native.sl_reset(handle, err, err.Length), err);
    }
    public void Dispose() => handle.Dispose();
}
