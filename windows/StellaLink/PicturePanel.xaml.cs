using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using Microsoft.Win32;
using StellaLink.Core;

namespace StellaLink;

internal sealed class PictureSettings
{
    public string Family { get; set; } = "sd";
    public Dictionary<string, Dictionary<ImageSlot, string>> Paths { get; set; } = [];
    public ImageDevice Device { get; set; }
    public bool Tiled { get; set; } = true;
    public int Threads { get; set; } = Math.Clamp(Environment.ProcessorCount / 2, 1, 8);
    public int Ram { get; set; }
    public int Vram { get; set; }
}

public partial class PicturePanel : UserControl
{
    private ProfileFile<PictureSettings>? store;
    private PictureSettings settings = new();
    private ImagePreset preset = ImagePreset.All[0];
    private ImageRunner engine = new();
    private string method = "", scheduler = "";
    private int? lastSeed;
    private bool blocked;
    private int serial;
    private Dictionary<ImageSlot,string> Files => settings.Paths[preset.Key];

    internal bool Running { get; private set; }
    internal Func<ImageRunner, ImageJob, IProgress<ImageProgress>, Task<ImageResult>>? Start { get; set; }
    internal event Action? Cancel;
    internal event Action? Back;
    internal event Action? Download;
    internal IReadOnlyList<ImageSlot> AvailableSlots => preset.Options.ToArray();
    internal string SlotLabel(ImageSlot slot) => preset.Label(slot);

    public PicturePanel()
    {
        InitializeComponent();
        Prompt.TextChanged += (_,_) => PromptHint.Visibility = Visible(Prompt.Text.Length == 0);
    }

    internal void Initialize(string directory, string? images)
    {
        engine = images == null ? new ImageRunner() : new ImageRunner(images);
        store = new(directory, "picture-settings-v1.dat");
        try
        {
            settings = store.Read();
            if (settings.Paths == null || settings.Paths.Any(entry => entry.Value == null)) throw new InvalidDataException();
        }
        catch { blocked = true; settings = new(); }
        (settings.Device switch
        {
            ImageDevice.Cuda => Cuda, ImageDevice.Vulkan => Vulkan, ImageDevice.Cpu => Cpu, _ => Auto
        }).IsChecked = true;
        Tiled.IsChecked = settings.Tiled;
        Threads.Text = Math.Clamp(settings.Threads, 1, 128).ToString();
        Vram.Text = settings.Vram > 0 ? settings.Vram.ToString() : "";
        Ram.Text = settings.Ram > 0 ? settings.Ram.ToString() : "";
        SelectPreset(ImagePreset.All.FirstOrDefault(p => p.Key == settings.Family) ?? ImagePreset.All[0]);
    }

    private ImageDevice Device => Cuda.IsChecked == true ? ImageDevice.Cuda :
        Vulkan.IsChecked == true ? ImageDevice.Vulkan : Cpu.IsChecked == true ? ImageDevice.Cpu : ImageDevice.Auto;
    private static Visibility Visible(bool value) => value ? Visibility.Visible : Visibility.Collapsed;
    private static string Choice(string text) => (text.Length == 0 ? "模型默认" : text) + "   ⌄";

    internal void SaveSettings()
    {
        if (blocked || store == null) return;
        settings.Device = Device;
        settings.Tiled = Tiled.IsChecked == true;
        if (int.TryParse(Threads.Text, out var t) && t is >= 1 and <= 128) settings.Threads = t;
        if (int.TryParse(Ram.Text, out var ram) && ram >= 0 || Ram.Text.Length == 0) settings.Ram = ram;
        if (int.TryParse(Vram.Text, out var vram) && vram >= 0 || Vram.Text.Length == 0) settings.Vram = vram;
        try { store.Write(settings); }
        catch { Error.Text = "无法保存本机生图设置。"; }
    }

    internal void Enter(bool apiLocked, bool busy)
    {
        Error.Text = apiLocked ? "正在提供 API 服务，关闭服务后可开始生图。" :
            busy ? "等待当前推理结束后即可生成。" : blocked ? "原设置无法读取，本次不会覆盖。" : "";
        Prompt.Focus();
    }

    internal void SelectPreset(ImagePreset value)
    {
        if (Running) return;
        preset = value;
        settings.Family = value.Key;
        settings.Paths.TryAdd(value.Key, []);
        FamilyText.Text = value.Name;
        Steps.Text = value.Steps.ToString();
        Cfg.Text = value.Cfg.ToString(CultureInfo.InvariantCulture);
        Sampler.Content = Choice(method = "");
        Schedule.Content = Choice(scheduler = "");
        LoraScale.Text = "1";
        RefreshFiles();
    }

    internal void SetFile(ImageSlot slot, string? path)
    {
        if (Running || !preset.Options.Contains(slot)) return;
        Error.Text = "";
        if (path == null) Files.Remove(slot);
        else if (ImageWeights.Supported(path) && File.Exists(path)) Files[slot] = Path.GetFullPath(path);
        else { Error.Text = "请选择完整且可访问的 GGUF 或 SafeTensors 文件。"; return; }
        RefreshFiles();
        SaveSettings();
    }

    internal void Offer(string path, ModelVariant file)
    {
        if (Running) return;
        var component = file.Path.Split('/').First().ToLowerInvariant();
        if (file.Repo.Id.Equals("stabilityai/sd-turbo",StringComparison.OrdinalIgnoreCase))
            SelectPreset(ImagePreset.All.Single(p => p.Key == (file.Path.Contains('/') ? "turbo-unet" : "turbo")));
        var suggested = component switch
        {
            "text_encoder" => ImageSlot.ClipL, "text_encoder_2" => ImageSlot.ClipG,
            "vae" => ImageSlot.Vae, "loras" => ImageSlot.Lora, _ => ImageSlot.Main
        };
        if (!preset.Options.Contains(suggested)) suggested = ImageSlot.Main;
        var slot = suggested;
        Dispatcher.BeginInvoke(() => Choose(ChooseMain, preset.Options, slot,
            s => "用作" + preset.Label(s), s => {
                SetFile(s,path);
                if (s != ImageSlot.Main && !preset.Required.Contains(s)) More.IsExpanded = true;
                Status.Text = "已选择" + preset.Label(s);
            }), DispatcherPriority.Loaded);
    }

    private void RefreshFiles()
    {
        var name = Files.GetValueOrDefault(ImageSlot.Main);
        ModelText.Text = name == null ? "选择" + preset.Label(ImageSlot.Main) + "文件" : Path.GetFileName(name);
        ChooseMain.ToolTip = name ?? "支持 GGUF 和 SafeTensors";
        Required.Children.Clear();
        Optional.Children.Clear();
        foreach (var slot in preset.Options.Skip(1))
        {
            bool needed = preset.Required.Contains(slot);
            var file = Files.GetValueOrDefault(slot);
            var row = new DockPanel { Margin = new Thickness(0,8,0,0) };
            if (file != null)
            {
                var clear = new Button { Content = "\uE711", Style = (Style)FindResource("IconButton"),
                    ToolTip = "移除 " + preset.Label(slot) };
                clear.Click += (_,_) => SetFile(slot,null);
                DockPanel.SetDock(clear,Dock.Right);
                row.Children.Add(clear);
            }
            var pick = new Button
            {
                Style = (Style)FindResource("Picker"),
                ToolTip = file ?? "选择 " + preset.Label(slot),
                Content = new TextBlock { Text = preset.Label(slot) + "     " + (file == null ?
                    (needed ? "选择文件" : "可选") : Path.GetFileName(file)), TextTrimming = TextTrimming.CharacterEllipsis }
            };
            pick.Click += (_,_) => Pick(slot);
            row.Children.Add(pick);
            (needed ? Required : Optional).Children.Add(row);
        }
        LoraGroup.Visibility = Visible(Files.ContainsKey(ImageSlot.Lora));
        ComponentsHint.Text = preset.Key switch
        {
            "sd" => "整合包需内含文本编码器和 VAE。支持 GGUF 和 SafeTensors。",
            "turbo" or "turbo-unet" => "建议 1 至 4 步，CFG 为 1 时反向提示词不生效。",
            "sd3" => "T5-XXL 可在下方附加权重中选择。",
            "custom" => "请在下方附加权重中补齐编码器。",
            _ => "请选择同一模型对应的组件。实际兼容性取决于权重版本。"
        };
    }

    private static void Choose<T>(Button source, IEnumerable<T> options, T current, Func<T,string> label, Action<T> select)
    {
        var menu = new ContextMenu { PlacementTarget = source, Placement = PlacementMode.Bottom, MinWidth = source.ActualWidth };
        foreach (var item in options)
        {
            var option = new MenuItem { Header = label(item), IsChecked = EqualityComparer<T>.Default.Equals(item,current),
                FontSize = 13, Padding = new Thickness(8,6,12,6) };
            option.Click += (_,_) => select(item);
            menu.Items.Add(option);
        }
        menu.IsOpen = true;
    }
    private void FamilyClicked(object sender, RoutedEventArgs e) => Choose(Family, ImagePreset.All, preset,
        p => p.Name, p => { SelectPreset(p); SaveSettings(); });
    private void SamplerClicked(object sender, RoutedEventArgs e) => Choose(Sampler, ImageJob.Samplers, method,
        s => s == "" ? "模型默认" : s, s => Sampler.Content = Choice(method = s));
    private void ScheduleClicked(object sender, RoutedEventArgs e) => Choose(Schedule, ImageJob.Schedulers, scheduler,
        s => s == "" ? "模型默认" : s, s => Schedule.Content = Choice(scheduler = s));
    private void SizesClicked(object sender, RoutedEventArgs e)
    {
        string[] choices = ["384 × 384","512 × 512","512 × 768","768 × 512","768 × 768",
            "832 × 1216","1216 × 832","1024 × 1024","1344 × 768","768 × 1344"];
        Choose(Sizes, choices, PixelsX.Text + " × " + PixelsY.Text, s => s, s =>
        {
            string[] sides = s.Split(" × ");
            PixelsX.Text = sides[0]; PixelsY.Text = sides[1];
        });
    }
    private void SwapSize(object sender,RoutedEventArgs e) => (PixelsX.Text, PixelsY.Text) = (PixelsY.Text, PixelsX.Text);
    private void Pick(ImageSlot slot)
    {
        var picker = new OpenFileDialog { Title = "选择" + preset.Label(slot),
            Filter = "生图权重 (*.gguf, *.safetensors)|*.gguf;*.safetensors", CheckFileExists = true };
        if (Files.TryGetValue(slot,out var name)) picker.InitialDirectory = Path.GetDirectoryName(name);
        if (picker.ShowDialog(Window.GetWindow(this)) == true) SetFile(slot,picker.FileName);
    }
    private void MainClicked(object sender,RoutedEventArgs e) => Pick(ImageSlot.Main);
    private void OverFile(object sender,DragEventArgs e)
    {
        if (!e.Data.GetDataPresent(DataFormats.FileDrop)) return;
        e.Effects = Running ? DragDropEffects.None : DragDropEffects.Copy;
        e.Handled = true;
    }
    private void DropFile(object sender,DragEventArgs e)
    {
        if (e.Data.GetData(DataFormats.FileDrop) is not string[] paths) return;
        e.Handled = true;
        if (paths.Length == 1) SetFile(ImageSlot.Main, paths[0]);
        else Error.Text = "一次拖入一个主模型，其他组件请分别选择。";
    }
    private void DownloadClicked(object sender,RoutedEventArgs e) => Download?.Invoke();
    private void BackClicked(object sender,RoutedEventArgs e) { SaveSettings(); Back?.Invoke(); }
    private void ReuseClicked(object sender,RoutedEventArgs e) => Seed.Text = lastSeed?.ToString() ?? "";

    private ImageJob Read()
    {
        static int Number(TextBox box, string name, bool optional = false)
        {
            if (optional && string.IsNullOrWhiteSpace(box.Text)) return 0;
            if (int.TryParse(box.Text.Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out var value)) return value;
            throw new ArgumentException("请为" + name + "填写非负整数。");
        }
        static double Real(TextBox box, string name)
        {
            if (double.TryParse(box.Text.Trim(), NumberStyles.AllowDecimalPoint | NumberStyles.AllowLeadingSign,
                CultureInfo.InvariantCulture, out var value)) return value;
            throw new ArgumentException("请为" + name + "填写有效数字。");
        }
        return new ImageJob(preset, Files, Prompt.Text, Negative.Text, Device, Number(PixelsX,"宽度"), Number(PixelsY,"高度"),
            Number(Steps,"步数"), Real(Cfg,"CFG"), string.IsNullOrWhiteSpace(Seed.Text) ? null : Number(Seed,"种子"),
            method, scheduler, Number(Threads,"CPU 线程"), Tiled.IsChecked == true,
            Files.ContainsKey(ImageSlot.Lora) ? Real(LoraScale,"LoRA 强度") : 1, Number(Ram,"内存预算",true), Number(Vram,"显存预算",true));
    }

    private void SetRunning(bool value)
    {
        Running = value;
        Options.IsEnabled = BackButton.IsEnabled = FindModel.IsEnabled = Reuse.IsEnabled = !value;
        RenderLabel.Text = value ? "停止生成" : "生成图像";
        RenderButton.Background = value ? new SolidColorBrush(Color.FromRgb(163,68,92)) : (Brush)FindResource("Night");
        RenderButton.ToolTip = value ? "停止  Esc" : "生成图像  Ctrl+Enter";
        Star.Visibility = Visible(!value);
        Progress.Visibility = Visible(value);
        Progress.IsIndeterminate = value;
    }

    private async void RenderClicked(object sender,RoutedEventArgs e)
    {
        if (Running) { Cancel?.Invoke(); return; }
        await RenderAsync();
    }
    internal async Task RenderAsync()
    {
        if (Running || Start == null) return;
        Error.Text = Status.Text = "";
        var tick = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(500) };
        try
        {
            var job = Read();
            job.Validate();
            SaveSettings();
            int ticket = ++serial;
            SetRunning(true);
            var watch = System.Diagnostics.Stopwatch.StartNew();
            string current = "准备计算";
            void Update() => Status.Text = $"{current}   ·   {watch.Elapsed.TotalSeconds:F0} s";
            tick.Tick += (_,_) => Update();
            tick.Start();
            Update();
            var updates = new Progress<ImageProgress>(p =>
            {
                if (!Running || serial != ticket) return;
                current = p.Stage + (p.Total > 0 ? $"   {p.Done} / {p.Total}" : "");
                Progress.IsIndeterminate = p.Total <= 0;
                Progress.Value = p.Total <= 0 ? 0 : Math.Clamp((double)p.Done / p.Total, 0, 1);
                Update();
            });
            var result = await Start(engine, job, updates);
            var source = BitmapSource.Create(result.Width, result.Height, 96, 96, PixelFormats.Rgb24,
                null, result.Rgb, result.Width * 3);
            source.Freeze();
            Output.Source = source;
            Empty.Visibility = Visibility.Collapsed;
            lastSeed = result.Seed;
            Detail.Text = $"{result.Backend}   ·   {result.Width} × {result.Height}   ·   {job.Steps} 步   ·   种子 {result.Seed}   ·   {result.Duration.TotalSeconds:F1} s";
            Status.Text = "";
            Save.IsEnabled = true;
            Reuse.Visibility = Visibility.Visible;
        }
        catch (OperationCanceledException) { Status.Text = "已停止"; }
        catch (Exception ex) { Status.Text = ""; Error.Text = ex.Message; }
        finally { tick.Stop(); SetRunning(false); }
    }

    internal void SavePng(string path)
    {
        if (Output.Source is not BitmapSource bitmap) throw new InvalidOperationException("请先生成一张图。");
        if (!string.Equals(Path.GetExtension(path), ".png", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("请用 .png 扩展名保存图片。");
        var encoder = new PngBitmapEncoder();
        encoder.Frames.Add(BitmapFrame.Create(bitmap));
        var temporary = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(path))!, Guid.NewGuid().ToString("N") + ".tmp");
        try
        {
            using (var file = new FileStream(temporary,FileMode.CreateNew,FileAccess.Write)) encoder.Save(file);
            File.Move(temporary,path,true);
        }
        finally { if (File.Exists(temporary)) File.Delete(temporary); }
    }
    private void SaveClicked(object sender,RoutedEventArgs e)
    {
        var dialog = new SaveFileDialog { Filter = "PNG 图片|*.png", DefaultExt = ".png",
            FileName = $"StellaLink-{DateTime.Now:yyyyMMdd-HHmmss}-{lastSeed}.png", OverwritePrompt = true };
        if (dialog.ShowDialog(Window.GetWindow(this)) != true) return;
        try { SavePng(dialog.FileName); Error.Text = ""; if (!Running) Status.Text = "图片已保存"; }
        catch (Exception ex) { Error.Text = "保存失败，" + ex.Message; }
    }
}
