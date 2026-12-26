using System.Text;

namespace StellaLink.Core;

// Field order is the image worker v1 protocol, shared with Android.
public enum ImageSlot { Main, ClipL, ClipG, T5, Llm, Vae, Lora }
public enum ImageDevice { Auto, Cuda, Vulkan, Cpu }

public sealed record ImagePreset(string Key, string Name, int Steps, double Cfg, params ImageSlot[] Required)
{
    public bool Split => Required.Length != 0;
    public IEnumerable<ImageSlot> Options => Enum.GetValues<ImageSlot>().Where(slot =>
        slot is ImageSlot.Main or ImageSlot.Vae or ImageSlot.Lora ||
        Required.Contains(slot) || Key == "custom" || Key == "sd3" && slot == ImageSlot.T5);

    public static IReadOnlyList<ImagePreset> All { get; } =
    [
        new("sd", "SD 1 / 2 / XL  ·  整合包", 20, 7),
        new("turbo", "SD Turbo / XL Turbo  ·  整合包", 4, 1),
        new("turbo-unet", "SD Turbo  ·  分组件", 4, 1, ImageSlot.ClipL, ImageSlot.Vae),
        new("unet", "SD  ·  分组件", 20, 7, ImageSlot.ClipL, ImageSlot.Vae),
        new("sdxl", "SDXL  ·  分组件", 25, 6, ImageSlot.ClipL, ImageSlot.ClipG, ImageSlot.Vae),
        new("flux", "FLUX.1 Dev", 20, 1, ImageSlot.ClipL, ImageSlot.T5, ImageSlot.Vae),
        new("schnell", "FLUX.1 Schnell", 4, 1, ImageSlot.ClipL, ImageSlot.T5, ImageSlot.Vae),
        new("sd3", "SD 3 / 3.5", 25, 4.5, ImageSlot.ClipL, ImageSlot.ClipG, ImageSlot.Vae),
        new("zimage", "Z-Image Turbo", 9, 1, ImageSlot.Llm, ImageSlot.Vae),
        new("qwen", "Qwen Image", 25, 4, ImageSlot.Llm, ImageSlot.Vae),
        new("flux2", "FLUX.2", 20, 1, ImageSlot.Llm, ImageSlot.Vae),
        new("custom", "自定义分组件", 20, 5, ImageSlot.Vae)
    ];

    public string Label(ImageSlot slot) => slot switch
    {
        ImageSlot.Main => Split ? "扩散模型" : "主模型",
        ImageSlot.ClipL when Key == "turbo-unet" => "文本编码器",
        ImageSlot.ClipL => "CLIP-L", ImageSlot.ClipG => "CLIP-G", ImageSlot.T5 => "T5-XXL",
        ImageSlot.Llm => "LLM", ImageSlot.Vae => "VAE", ImageSlot.Lora => "LoRA",
        _ => throw new ArgumentOutOfRangeException(nameof(slot))
    };
}

public sealed record ImageJob(ImagePreset Preset, IReadOnlyDictionary<ImageSlot, string> Files, string Prompt,
    string Negative = "", ImageDevice Device = ImageDevice.Auto, int Width = 512, int Height = 512,
    int Steps = 20, double Cfg = 7, int? Seed = null, string Sampler = "", string Scheduler = "",
    int Threads = 6, bool Tiled = true, double LoraScale = 1, int RamMiB = 0, int VramMiB = 0)
{
    public static IReadOnlyList<string> Samplers { get; } =
        ["", "euler", "euler_a", "heun", "dpm++2m", "dpm++2m_sde", "lcm", "ddim_trailing"];
    public static IReadOnlyList<string> Schedulers { get; } =
        ["", "discrete", "karras", "exponential", "ays", "simple", "sgm_uniform", "lcm", "flux", "flux2"];

    public void Validate()
    {
        if (!ImagePreset.All.Contains(Preset) || !Enum.IsDefined(Device) ||
            !Samplers.Contains(Sampler) || !Schedulers.Contains(Scheduler)) throw new ArgumentException("请选择可用的生成参数。");
        if (string.IsNullOrWhiteSpace(Prompt)) throw new ArgumentException("请输入画面描述。");
        if (new[] { Prompt, Negative }.Any(t => t.Length > 8000 || t.Contains('\0')))
            throw new ArgumentException("每段提示词最多 8000 字，不能含空字符。");
        if (Width is < 128 or > 2048 || Width % 16 != 0 || Height is < 128 or > 2048 || Height % 16 != 0)
            throw new ArgumentException("宽和高应为 128 至 2048 之间的 16 的倍数。");
        if (Steps is < 1 or > 150 || Seed < 0 || Threads is < 1 or > 128)
            throw new ArgumentException("步数 1 至 150，线程 1 至 128，种子 0 至 2147483647 或留空。");
        if (!double.IsFinite(Cfg) || Cfg is < 0 or > 30 || !double.IsFinite(LoraScale) || LoraScale is < -2 or > 2)
            throw new ArgumentException("CFG 应为 0 至 30，LoRA 强度应为 -2 至 2。");
        if (RamMiB < 0 || VramMiB < 0) throw new ArgumentException("内存和显存预算请填写非负整数，留空自动。");
        foreach (var slot in Preset.Required.Prepend(ImageSlot.Main))
            if (string.IsNullOrWhiteSpace(Files.GetValueOrDefault(slot))) throw new ArgumentException("请选择" + Preset.Label(slot) + "。");
        foreach (var (slot, path) in Files)
        {
            if (!Preset.Options.Contains(slot)) throw new ArgumentException("该模型不使用所选组件。");
            if (!Path.IsPathFullyQualified(path) || path.StartsWith(@"\\", StringComparison.Ordinal) ||
                !ImageWeights.Supported(path) || path.Contains('\0') || Encoding.UTF8.GetByteCount(path) > 32768)
                throw new ArgumentException("请选择本地完整的 GGUF 或 SafeTensors 文件。");
        }
    }

    internal byte[] Packet(string backend, int seed, string? folder = null)
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        writer.Write(0x50494c53);
        writer.Write(1);
        static int Hundredths(double value) => (int)Math.Round(value * 100, MidpointRounding.AwayFromZero);
        int[] settings = [Width, Height, Steps, seed, Hundredths(Cfg), Threads, folder != null ? 2 : Preset.Split ? 1 : 0,
            RamMiB, backend == "cpu" ? 0 : VramMiB, Tiled ? 1 : 0, Hundredths(LoraScale), Preset.Key == "flux" ? 350 : 0];
        foreach (int value in settings) writer.Write(value);
        foreach (string text in Enum.GetValues<ImageSlot>().Select(s => s == ImageSlot.Main && folder != null ? folder : Files.GetValueOrDefault(s, ""))
            .Concat([Prompt.Trim(), Negative.Trim(), backend, Sampler, Scheduler]))
        {
            var bytes = Encoding.UTF8.GetBytes(text);
            writer.Write(bytes.Length);
            writer.Write(bytes);
        }
        return stream.ToArray();
    }
}

public sealed record ImageProgress(string Stage, int Done = 0, int Total = 0);
public sealed record ImageResult(byte[] Rgb, int Width, int Height, int Seed, string Backend, TimeSpan Duration);
