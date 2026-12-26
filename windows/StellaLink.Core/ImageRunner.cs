using System.Buffers.Binary;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

namespace StellaLink.Core;

/// <summary>One request per worker. CUDA and Vulkan use their own mutually isolated GGML builds.</summary>
public sealed class ImageRunner
{
    private readonly string images;
    public ImageRunner() : this(Path.Combine(AppContext.BaseDirectory, "image")) { }
    internal ImageRunner(string directory) => images = Path.GetFullPath(directory);

    public Task<ImageResult> GenerateAsync(ImageJob job, IProgress<ImageProgress>? progress, CancellationToken token)
    {
        var snapshot = job with { Files = new Dictionary<ImageSlot, string>(job.Files) };
        return Task.Run(() => RunAsync(snapshot, progress, token), token);
    }

    private async Task<ImageResult> RunAsync(ImageJob job, IProgress<ImageProgress>? progress, CancellationToken token)
    {
        job.Validate();
        var watch = Stopwatch.StartNew();
        var seed = job.Seed ?? RandomNumberGenerator.GetInt32(int.MaxValue);
        progress?.Report(new("检查权重"));
        using var inputs = new InputFiles();
        await inputs.OpenAsync(job, token).ConfigureAwait(false);
        List<string> errors = [];
        foreach (var device in Devices(job.Device))
        {
            token.ThrowIfCancellationRequested();
            (string label, string backend) = device switch
            {
                ImageDevice.Cuda => ("CUDA", "cuda0"),
                ImageDevice.Vulkan => ("Vulkan", "vulkan0"),
                _ => ("CPU", "cpu")
            };
            try
            {
                progress?.Report(new((errors.Count != 0 ? "上一路径失败，尝试 " : "正在启动 ") + label));
                var path = Path.Combine(images, device == ImageDevice.Cuda ? "cuda" : "vulkan", "StellaImage.exe");
                var rgb = await GenerateOneAsync(path, job.Packet(backend, seed, inputs.Folder), job, label, progress, token)
                    .ConfigureAwait(false);
                return new(rgb, job.Width, job.Height, seed, (errors.Count != 0 ? "已回退至 " : "") + label, watch.Elapsed);
            }
            catch (Exception e) when (e is IOException or System.ComponentModel.Win32Exception or InvalidDataException)
            {
                token.ThrowIfCancellationRequested();
                errors.Add(label + "  ·  " + e.Message);
                if (e is InvalidDataException) break;
            }
        }
        throw new IOException(string.Join(Environment.NewLine, errors));
    }

    private static IEnumerable<ImageDevice> Devices(ImageDevice device)
    {
        if (device != ImageDevice.Auto) { yield return device; yield break; }
        string api;
        try { api = GraphicsInfo.Detect().Api; }
        catch { api = ""; }
        if (api == "CUDA") yield return ImageDevice.Cuda;
        if (api != "") yield return ImageDevice.Vulkan;
        yield return ImageDevice.Cpu;
    }

    private static async Task<byte[]> GenerateOneAsync(string executable, byte[] packet, ImageJob job, string label,
        IProgress<ImageProgress>? progress, CancellationToken token)
    {
        if (!File.Exists(executable)) throw new FileNotFoundException("缺少生图模块，请重新安装标准版。");
        var start = new ProcessStartInfo(executable)
        {
            WorkingDirectory = Path.GetDirectoryName(executable)!,
            UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true
        };
        // Load the bundled compute libraries, never a user-specified backend path.
        start.Environment.Remove("GGML_BACKEND_PATH");
        using var worker = Process.Start(start) ?? throw new IOException("无法启动生图模块。");
        void Kill()
        {
            try { if (!worker.HasExited) worker.Kill(); }
            catch (Exception ex) when (ex is InvalidOperationException or System.ComponentModel.Win32Exception) { }
        }
        using var cancellation = token.Register(Kill);
        var drain = worker.StandardError.BaseStream.CopyToAsync(Stream.Null, CancellationToken.None);
        try
        {
            await worker.StandardInput.BaseStream.WriteAsync(packet, token).ConfigureAwait(false);
            worker.StandardInput.Close();
            var output = worker.StandardOutput.BaseStream;
            byte[] header = new byte[16];
            while (true)
            {
                await output.ReadExactlyAsync(header, token).ConfigureAwait(false);
                int kind = Value(0), a = Value(4), b = Value(8), length = Value(12);
                int Value(int offset) => BinaryPrimitives.ReadInt32LittleEndian(header.AsSpan(offset));
                if (kind == 2 && a == job.Width && b == job.Height && length == a * b * 3)
                {
                    var rgb = new byte[length];
                    await output.ReadExactlyAsync(rgb, token).ConfigureAwait(false);
                    await worker.WaitForExitAsync(token).ConfigureAwait(false);
                    if (worker.ExitCode != 0) throw new IOException("生成进程异常退出。");
                    token.ThrowIfCancellationRequested();
                    return rgb;
                }
                if (kind is not (1 or 3) || length is < 0 or > 1024)
                    throw new InvalidDataException("生图模块返回的数据无效。");
                var text = new byte[length];
                await output.ReadExactlyAsync(text, token).ConfigureAwait(false);
                var value = Encoding.UTF8.GetString(text);
                if (kind == 3)
                {
                    string problem = string.Concat(value.Where(c => !char.IsControl(c))).Trim();
                    if (problem.Contains("cannot identify model family", StringComparison.OrdinalIgnoreCase))
                        throw new InvalidDataException("无法识别主模型。请核对整合包、分组件类型及必需的编码器。");
                    if (new[] { "denied", "unsupported model", "file", "invalid parameter", "tensor name" }
                        .Any(word => problem.Contains(word, StringComparison.OrdinalIgnoreCase)))
                        throw new InvalidDataException(problem);
                    throw new IOException(problem.Length == 0 ? "生成失败，请检查显存和所选组件。" : problem);
                }
                var stage = value switch
                {
                    "loading" => "载入权重", "sampling" => "采样", "vae_decode" => "解码图像",
                    "tiling" => "分块解码", "text_encode" => "编码文本", _ => "准备计算"
                };
                progress?.Report(new(label + "  ·  " + stage, a, b));
            }
        }
        catch (IOException e)
        {
            token.ThrowIfCancellationRequested();
            if (e is EndOfStreamException) throw new IOException("生图进程已退出，请检查驱动或降低分辨率。", e);
            throw;
        }
        finally
        {
            Kill();
            await worker.WaitForExitAsync(CancellationToken.None).ConfigureAwait(false);
            await drain.ConfigureAwait(false);
        }
    }

    // The Diffusers loader needs a directory with fixed relative names. Hard links
    // preserve the original weight files and require no second multi-GB allocation.
    private sealed class InputFiles : IDisposable
    {
        private readonly List<FileStream> handles = [];
        private readonly List<string> aliases = [];
        public string? Folder { get; private set; }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern bool CreateHardLinkW(string link, string existing, IntPtr security);

        public async Task OpenAsync(ImageJob job, CancellationToken token)
        {
            bool diffusers = false;
            foreach (var (slot, name) in job.Files)
            {
                token.ThrowIfCancellationRequested();
                var file = new FileStream(name, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete,
                    65536, FileOptions.Asynchronous);
                handles.Add(file);
                var unet = await ImageWeights.CheckAsync(file, name, token).ConfigureAwait(false);
                if (slot == ImageSlot.Main) diffusers = unet;
            }
            if (!diffusers) return;
            if (job.Preset.Key is not ("turbo-unet" or "unet" or "sdxl") ||
                job.Files.Any(p => p.Key != ImageSlot.Lora && !ImageWeights.IsSafeTensors(p.Value)))
                throw new InvalidDataException("Diffusers UNet 需选择 SD 或 SDXL 分组件，并配齐 SafeTensors 文本编码器和 VAE。");
            var main = job.Files[ImageSlot.Main];
            var parent = Path.GetTempPath();
            if (!string.Equals(Path.GetPathRoot(parent), Path.GetPathRoot(main), StringComparison.OrdinalIgnoreCase))
                parent = Path.GetDirectoryName(main)!;
            Folder = Path.Combine(parent, "StellaLink-Image-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Folder);
            foreach (var (slot, file) in job.Files)
            {
                if (slot == ImageSlot.Lora) continue;
                string relative = slot switch
                {
                    ImageSlot.Main => "unet/diffusion_pytorch_model.safetensors",
                    ImageSlot.ClipL => "text_encoder/model.safetensors",
                    ImageSlot.ClipG => "text_encoder_2/model.safetensors",
                    ImageSlot.Vae => "vae/diffusion_pytorch_model.safetensors",
                    _ => throw new InvalidDataException("不支持的 Diffusers 组件。")
                };
                var alias = Path.Combine(Folder, relative);
                Directory.CreateDirectory(Path.GetDirectoryName(alias)!);
                aliases.Add(alias);
                if ((File.GetAttributes(file) & FileAttributes.ReadOnly) != 0 || !CreateHardLinkW(alias, file, IntPtr.Zero))
                    throw new IOException("无法建立临时硬链接。请把 Diffusers 的各个组件放到同一可写 NTFS 分区，或改用整合包。");
            }
        }

        public void Dispose()
        {
            foreach (var file in handles) file.Dispose();
            if (Folder == null) return;
            foreach (var path in aliases)
            {
                try { File.Delete(path); Directory.Delete(Path.GetDirectoryName(path)!); }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
            }
            try { Directory.Delete(Folder); }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
        }
    }
}
