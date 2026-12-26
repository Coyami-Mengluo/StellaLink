using System.ComponentModel;
using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using Microsoft.Win32;
using StellaLink.Core;

namespace StellaLink;

public partial class MainWindow : Window
{
    private readonly HistoryStore storage;
    private readonly Journal journal;
    private readonly Runner runner = new();
    private Chat chat = new();
    private ModelInfo? model;
    private readonly Dictionary<GpuBackend, string> graphics = [];
    private GpuBackend SelectedGpu => Cuda.IsChecked == true ? GpuBackend.Cuda :
        Vulkan.IsChecked == true ? GpuBackend.Vulkan : GpuBackend.Auto;
    private bool PreferGpu => Cpu.IsChecked != true;
    private bool Llama => LlamaEngine.IsChecked == true;
    private KvPolicy SelectedKv => Disk.IsChecked == true ? KvPolicy.Storage :
        RamKv.IsChecked == true ? KvPolicy.Memory : KvPolicy.Auto;
    private CancellationTokenSource? task;
    private bool ready, closing, saveBlocked;
    private bool updatingCudaOption;
    private bool Busy => task != null;
    private bool Paired => Shared.IsChecked == true;

    public MainWindow() : this(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "StellaLink")) { }

    internal MainWindow(string store, HttpMessageHandler? hubHandler = null, HttpMessageHandler? updatesHandler = null, string? imageDir = null)
    {
        InitializeComponent();
        storage = new HistoryStore(store);
        try { journal = storage.Read(); }
        catch
        {
            journal = new Journal();
            saveBlocked = true;
            Warn("未能读取电脑上的对话记录。本次不会覆盖原文件。");
        }
        var work = SystemParameters.WorkArea;
        Width = Math.Min(Width, work.Width * .96);
        Height = Math.Min(Height, work.Height * .96);
        Frame.SizeChanged += (_,e) => { if (e.WidthChanged) LayoutPanes(); };
        LayoutPanes();
        StateChanged += (_, _) =>
        {
            bool maximized = WindowState == WindowState.Maximized;
            Frame.Margin = maximized ? new Thickness(SystemParameters.WindowResizeBorderThickness.Left +
                SystemParameters.WindowNonClientFrameThickness.Left) : default;
            Maximize.Content = maximized ? "\uE923" : "\uE922";
        };
        Threads.Text = Math.Clamp(journal.Threads, 1, ProcessorLimit).ToString();
        journal.MigrateTokens();
        Vram.Text = journal.Vram.ToString();
        Ram.Text = journal.Ram.ToString();
        AutoExperts.IsChecked = journal.AutoExperts;
        CudaAllLayers.IsChecked = journal.CudaAllLayers;
        Cache.Text = journal.ExpertMiB.ToString();
        ExpertLimit.Visibility = Visible(!journal.AutoExperts);
        Temperature.Text = journal.Temperature.ToString("0.###", CultureInfo.InvariantCulture);
        (journal.Kv == KvPolicy.Storage ? Disk : journal.Kv == KvPolicy.Memory ? RamKv : AutoKv).IsChecked = true;
        if (!journal.UseGpu) Cpu.IsChecked = true;
        else if (journal.Backend == GpuBackend.Cuda) Cuda.IsChecked = true;
        else if (journal.Backend == GpuBackend.Vulkan) Vulkan.IsChecked = true;
        Browser.Back += ExitBrowser;
        Browser.Badge += UpdateBadge;
        Browser.OpenModel = async path => { CloseOverlay(); await SelectModelAsync(path); };
        Browser.CanOpen = () => !Busy && !closing && !Api.Locked;
        Browser.Initialize(store, hubHandler);
        Pictures.Initialize(store, imageDir);
        Pictures.Start = StartPictureAsync;
        Pictures.Cancel += Stop;
        Pictures.Back += CloseOverlay;
        Pictures.Download += () => Overlay(true,false,fromPicture:true);
        Browser.OpenPicture = (path,file) => { Overlay(false,false,pictures:true); Pictures.Offer(path,file); };
        Updates.Back += CloseOverlay;
        Updates.CanInstall = () => !Busy && !Browser.Downloading && !Api.Locked && !closing;
        Updates.Ready += visible => UpdateDot.Visibility = Visible(visible);
        Updates.Initialize(store,updatesHandler);
        Api.Initialize(store,runner,ReadTarget,()=>!Busy && !closing);
        Api.Back += CloseOverlay;
        Api.Changed += () =>
        {
            ApiChip.Text = Api.Server!=null ? "运行中" : "";
            ToolbarApi.Content = Api.Server!=null ? "API 运行中" : "API 服务";
            ApiLockHint.Visibility = Visible(Api.Locked);
            SetBusy(Busy);
        };
        Api.RouteChanged += route=> { if (!Busy && Api.Server!=null) DisplayRoute(route); };
        Api.ChooseModel += () => { CloseOverlay(); PickClicked(this,new RoutedEventArgs()); };
        ready = true;
        RefreshModel();
        RefreshChats();
        UpdateMode();
        UpdateInput();
        Threads.TextChanged += SettingsChanged;
        Cache.TextChanged += SettingsChanged;
        AutoExperts.Checked += ExpertChanged;
        AutoExperts.Unchecked += ExpertChanged;
        CudaAllLayers.Checked += StreamChanged;
        CudaAllLayers.Unchecked += StreamChanged;
        Loaded += async (_, _) => { Input.Focus(); await DetectGraphics(); await Updates.CheckIfDueAsync(); };
    }

    private static int ProcessorLimit => Math.Clamp(Environment.ProcessorCount, 1, 256);
    private static Visibility Visible(bool show) => show ? Visibility.Visible : Visibility.Collapsed;
    private static string Size(long bytes) => bytes >= 1L << 30 ? $"{bytes / 1073741824.0:F2} GiB" :
        bytes >= 1L << 20 ? $"{bytes / 1048576.0:F1} MiB" : $"{bytes / 1024.0:F1} KiB";
    private static Brush ColorBrush(string value) => (Brush)new BrushConverter().ConvertFromString(value)!;
    private void Warn(string? text)
    {
        AlertText.Text = text ?? "";
        Alert.Visibility = Visible(!string.IsNullOrWhiteSpace(text));
    }
    private void Dismiss(object sender, RoutedEventArgs e) => Warn(null);
    private void Status(string text, string color = "#8B93A8", string? detail = null)
    {
        StatusDot.Fill = ColorBrush(color);
        StatusText.Text = text;
        StatusChip.ToolTip = detail ?? text;
    }
    private void Save()
    {
        if (saveBlocked) return;
        journal.UseGpu = PreferGpu;
        journal.Backend = SelectedGpu;
        journal.Kv = SelectedKv;
        journal.AutoExperts = AutoExperts.IsChecked==true;
        if (int.TryParse(Cache.Text, out int experts) && experts is >= 0 and <= 65536) journal.ExpertMiB = experts;
        if (int.TryParse(Ram.Text, out int ram) && ram is 0 or (>= 320 and <= 4194304)) journal.Ram = ram;
        if (int.TryParse(Vram.Text, out int vram) && vram is >= 0 and <= 1048576) journal.Vram = vram;
        RememberTokens();
        if (int.TryParse(Threads.Text, out int t) && t >= 1 && t <= ProcessorLimit) journal.Threads = t;
        if (float.TryParse(Temperature.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var temp)
            && temp is >= 0 and <= 2) journal.Temperature = temp;
        try { storage.Write(journal); }
        catch { Warn("未能保存本地记录。请检查 Windows 账户与可用磁盘空间。"); }
    }

    private CancellationTokenSource BeginTask(string message)
    {
        task = new CancellationTokenSource();
        Warn(null);
        SetBusy(true);
        Status("准备中", "#9584EC");
        RunHint.Text = message;
        return task;
    }
    private void EndTask()
    {
        task?.Dispose();
        task = null;
        SetBusy(false);
        if (closing) Close();
        else if (!OverlayVisible) Input.Focus();
    }
    private void SetBusy(bool busy)
    {
        NewChat.IsEnabled = HistoryList.IsEnabled = Examples.IsEnabled = !busy;
        ResumeModel.IsEnabled = !busy && !Api.Locked;
        OpenModel.IsEnabled = ModelMenu.IsEnabled = WelcomePick.IsEnabled =
            ModeButton.IsEnabled = Settings.IsEnabled = !busy && !Api.Locked;
        RecentModels.IsEnabled = !busy && !Api.Locked && journal.Recent.Count != 0;
        SendLabel.Text = busy ? "停止" : "发送";
        SendGlyph.Text = busy ? "\uE71A" : "\uE74A";
        Send.ToolTip = busy ? "停止  Esc" : "发送  Enter";
        Send.Background = busy ? ColorBrush("#A3445C") : (Brush)FindResource("Night");
        UpdateInput();
    }
    private void Stop()
    {
        if (task == null || task.IsCancellationRequested) return;
        task.Cancel();
        RunHint.Text = "正在停止…";
        Send.IsEnabled = false;
    }
    private bool waitingForTransfer;
    private async void OnClosing(object? sender, CancelEventArgs e)
    {
        if (waitingForTransfer) { e.Cancel = true; return; }
        closing = true;
        if (Busy) { Stop(); e.Cancel = true; return; }
        if (Browser.Downloading || Updates.Downloading || Api.Locked)
        {
            e.Cancel = true;
            waitingForTransfer = true;
            Surface.IsEnabled = false;
            Browser.Pause();
            Updates.Cancel();
            await Task.WhenAll(Browser.Running,Updates.Running,Api.StopAsync());
            waitingForTransfer = false;
            _ = Dispatcher.BeginInvoke(Close);
            return;
        }
        Browser.Shutdown();
        Pictures.SaveSettings();
        Updates.Shutdown();
        PhoneKey.Clear();
        Save();
        runner.Dispose();
    }

    internal async Task SelectModelAsync(string path)
    {
        if (Busy || Api.Locked) return;
        var operation = BeginTask("正在读取 GGUF…");
        try
        {
            var info = await Task.Run(() => ModelInfo.Read(path), operation.Token);
            operation.Token.ThrowIfCancellationRequested();
            await Task.Run(runner.Unload);
            RememberTokens();
            model = info;
            journal.Recent.RemoveAll(p => p.Equals(info.Path, StringComparison.OrdinalIgnoreCase));
            journal.Recent.Insert(0, info.Path);
            if (journal.Recent.Count > 12) journal.Recent.RemoveRange(12, journal.Recent.Count - 12);
            RestoreTokens();
            if (!info.CanShare) Local.IsChecked = true;
            Cut.Maximum = Math.Max(1, info.Layers-1);
            Cut.Value = Math.Max(1, info.Layers/2);
            RunHint.Text = "";
            RefreshModel();
            Save();
        }
        catch (OperationCanceledException) { RunHint.Text = "已取消"; IdleStatus(); }
        catch (Exception e) { Warn(e.Message); RunHint.Text = ""; IdleStatus(); }
        finally { EndTask(); }
    }

    private async void PickClicked(object sender, RoutedEventArgs e)
    {
        if (Busy || Api.Locked) return;
        var pick = new OpenFileDialog { Title = "打开本地模型", Filter = "单文件模型 (*.gguf)|*.gguf", CheckFileExists = true };
        if (pick.ShowDialog(this) == true) await SelectModelAsync(pick.FileName);
    }
    private async void FileDropped(object sender, DragEventArgs e)
    {
        if (Busy || Api.Locked || OverlayVisible || !e.Data.GetDataPresent(DataFormats.FileDrop)) return;
        e.Handled = true;
        if (e.Data.GetData(DataFormats.FileDrop) is string[] { Length: 1 } files &&
            files[0].EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            await SelectModelAsync(files[0]);
        else Warn("请一次拖入一个完整的 GGUF 文件");
    }
    private void RecentClicked(object sender, RoutedEventArgs e)
    {
        var list = new ContextMenu { PlacementTarget = RecentModels };
        foreach (string path in journal.Recent)
        {
            var item = new MenuItem { Header = Path.GetFileName(path).Replace("_", "__"), ToolTip = path };
            item.Click += async (_, _) => await SelectModelAsync(path);
            list.Items.Add(item);
        }
        list.Items.Add(new Separator());
        var clear = new MenuItem {Header = "清空最近列表（保留文件）"};
        clear.Click += (_, _) => { journal.Recent.Clear(); journal.Tokens.Clear(); RecentModels.IsEnabled = false; LastModel(); Save(); };
        list.Items.Add(clear);
        list.IsOpen = true;
    }
    private void LastModel()
    {
        string? path = journal.Recent.FirstOrDefault();
        ResumeModel.Visibility = Visible(model == null && path != null);
        LastName.Text = Path.GetFileNameWithoutExtension(path);
        ResumeModel.ToolTip = path;
    }
    private async void ResumeClicked(object sender, RoutedEventArgs e)
    {
        if (journal.Recent.FirstOrDefault() is string path) await SelectModelAsync(path);
    }
    private async void UnloadClicked(object sender, RoutedEventArgs e)
    {
        if (Busy || Api.Locked) return;
        BeginTask("释放权重和缓存…");
        try
        {
            await Task.Run(runner.Unload);
            RememberTokens();
            model = null;
            RestoreTokens();
            RunHint.Text = "";
            RefreshModel();
        }
        finally { EndTask(); }
    }
    private void IdleStatus()
    {
        if (model == null) Status("未载入");
        else if (!runner.Loaded) Status("待加载", "#8B7DDD");
        else Status(DeviceLabel(Backend.Text), "#29A489", Backend.Text);
    }
    private void RefreshModel()
    {
        ModelName.Text = model == null ? "选择模型" : Path.GetFileNameWithoutExtension(model.Path);
        ModelMenu.ToolTip = model?.Path ?? "打开 GGUF";
        ModelDetail.Text = model == null ? "尚未打开文件" :
            $"{model.Family}  ·  {model.Layers} 层  ·  {Size(model.FileSize)}\n{Path.GetFileName(model.Path)}";
        Backend.Text = model == null ? "发送消息时加载模型" : "模型已选择，发送消息时加载";
        Allocation.Visibility = Visibility.Collapsed;
        RemoteStatus.Text = "";
        Unload.Visibility = Visible(model != null);
        Thinking.IsEnabled = model?.CanThink == true;
        if (!Thinking.IsEnabled) Thinking.IsChecked = false;
        Thinking.ToolTip = Thinking.IsEnabled ? "显示模型的思考过程" : "所选模型需支持思考开关";
        bool forced = model?.LlamaOnly == true;
        StellaEngine.IsEnabled = !forced;
        (forced || journal.Engine == InferenceEngine.LlamaCpp ? LlamaEngine : StellaEngine).IsChecked = true;
        ApplyEngine();
        RecentModels.IsEnabled = journal.Recent.Count != 0 && !Busy;
        WelcomeTitle.Text = model == null ? "选择一个模型开始对话" : "今天想聊些什么？";
        LastModel();
        WelcomeText.Text = model == null ? "搜索公开模型，或拖入本地 GGUF 文件。" : ModeSummary();
        WelcomeActions.Visibility = Visible(model == null);
        Examples.Visibility = Visible(model != null);
        IdleStatus();
        RefreshView();
        DeviceHintText();
        LayerSummary();
    }
    private void ApplyEngine()
    {
        if (Llama) Local.IsChecked = true;
        EngineHint.Visibility = Visible(Llama);
        EngineHint.Text = model?.LlamaOnly == true
            ? "此模型仅可使用 llama.cpp，在电脑本地运行。"
            : "使用内存或显存缓存。分层协同请选 StellaLink。";
        Shared.IsEnabled = !Llama && (model?.CanShare ?? true);
        Shared.ToolTip = Llama ? "分层协同请选 StellaLink" :
            Shared.IsEnabled ? "两台设备运行同一个模型" : "此架构暂不支持分层协同";
        CachePanel.Visibility = Visible(!Llama && model?.Experts > 0);
        KvPanel.Visibility = Visible(!Llama);
        StorageHint();
    }
    private void StorageChanged(object sender, RoutedEventArgs e)
    {
        if (!ready) return;
        StorageHint();
        SettingsChanged(sender,e);
    }
    private void ExpertChanged(object sender, RoutedEventArgs e)
    {
        ExpertLimit.Visibility = Visible(AutoExperts.IsChecked!=true);
        SettingsChanged(sender,e);
    }
    private void StreamChanged(object sender, RoutedEventArgs e)
    {
        if(updatingCudaOption || model==null) return;
        if(model.Experts>0) journal.CudaAllLayers=CudaAllLayers.IsChecked==true;
        else journal.DenseAllLayers=CudaAllLayers.IsChecked==true;
        DeviceHintText();
        SettingsChanged(sender,e);
    }
    private void StorageHint()
    {
        KvHint.Text = SelectedKv switch {
            KvPolicy.Storage => "CPU 缓存写入临时文件，卸载时删除。权重仍可使用显存与内存。",
            KvPolicy.Memory => "CPU 缓存只用内存，放不下时提示。权重仍可按需读取。",
            _ => "权重优先放入显存，再用内存。其余按需读取，KV 放不下时用磁盘。"
        };
    }
    private void EngineChanged(object sender, RoutedEventArgs e)
    {
        if (!ready) return;
        if (model?.LlamaOnly != true)
            journal.Engine = Llama ? InferenceEngine.LlamaCpp : InferenceEngine.StellaLink;
        ApplyEngine();
        UpdateMode();
        SettingsChanged(sender, e);
    }
    private string ModeSummary() => $"{model?.Family}  ·  {model?.Layers} 层  ·  " +
        (Paired ? "电脑和手机协同计算" : "电脑本地推理");

    private void UpdateMode()
    {
        SharePanel.Visibility = Visible(Paired);
        ModeLabel.Text = Paired ? "分层协同" : "电脑本地";
        ModeIcon.Text = Paired ? "\uE71B" : "\uE7F8";
        if (model != null) WelcomeText.Text = ModeSummary();
        LayerSummary();
        DeviceHintText();
    }
    internal async Task DetectGraphics()
    {
        var api = SelectedGpu;
        if (!PreferGpu || graphics.ContainsKey(api)) return;
        try
        {
            var gpu = await Task.Run(() => GraphicsInfo.Detect(api));
            var capability = gpu.Capability.Length == 0 ? "" : $"  ·  SM {gpu.Capability}";
            graphics[api] = gpu.Name + $"\n{gpu.Api} {gpu.Version}{capability}  ·  约 {Size(gpu.Budget)} 可用";
        }
        catch (Exception e) { graphics[api] = e.Message + "。加载时将尝试其他可用路径。"; }
        if (!Busy && SelectedGpu == api) DeviceHintText();
    }
    private void DeviceHintText()
    {
        VramPanel.Visibility = Visible(PreferGpu && (Llama || model?.Architecture != 12));
        StreamPanel.Visibility = Visible(!Llama && PreferGpu && SelectedGpu != GpuBackend.Vulkan &&
            model is {Architecture:>=0 and <=9 and not 2} &&
            (SelectedGpu==GpuBackend.Cuda || !graphics.TryGetValue(SelectedGpu,out var device) || device.Contains("CUDA ")));
        if(model!=null)
        {
            updatingCudaOption=true;
            CudaAllLayers.IsChecked=model.Experts>0 ? journal.CudaAllLayers :
                journal.DenseAllLayers ?? SelectedGpu==GpuBackend.Cuda;
            updatingCudaOption=false;
        }
        StreamHint.Text = CudaAllLayers.IsChecked==true
            ? model?.Experts>0 ? "显存保留常用专家，其余从内存或磁盘调入。速度受读取和传输影响。"
                : "显存不足时逐层调入。稠密模型每步都要传输权重，可能比混合计算慢。"
            : "优先整层常驻显存。放不下的层交给 CPU 计算。";
        var detected = graphics.GetValueOrDefault(SelectedGpu) ?? "正在检测显卡…";
        DeviceHint.Text = Cpu.IsChecked == true ? (Llama ? "自动选择兼容的 CPU 指令集。" : "使用 AVX2 与 FMA，在 CPU 上执行。") :
            !Llama && model?.Architecture == 12 ? "Qwen4 当前使用 CPU。" :
            detected;
    }
    private void LayerSummary()
    {
        if (!ready) return;
        int cut = (int)Cut.Value;
        bool supported = !Llama && model?.CanShare == true;
        Cut.IsEnabled = Probe.IsEnabled = supported;
        LeftLabel.Text = supported ? $"电脑  {cut} 层" : "电脑";
        RightLabel.Text = supported ? $"手机  {model!.Layers - cut} 层" : "手机";
        LayerEstimate.Text = "打开支持分层的 GGUF 后可调整";
        TokenHint();
        if (supported && int.TryParse(Context.Text, out var tokens) && tokens >= 64 && tokens <= model!.MaxContext)
        {
            long layer = model.KvPerToken * tokens / model.Layers;
            LayerEstimate.Text = $"电脑执行第 1–{cut} 层和输出层，手机执行第 {cut+1}–{model.Layers} 层。\n" +
                $"KV 上限  {Size(layer*cut)}  /  {Size(layer*(model.Layers-cut))}";
        }
    }
    private void SettingsChanged(object sender, RoutedEventArgs e)
    {
        if (!ready || Busy) return;
        RemoteStatus.Text = "";
        if (runner.Loaded) Status("设置待应用", "#8882D6", "下一次推理使用新设置");
    }
    private void ModeChanged(object sender, RoutedEventArgs e)
    {
        if (ready) { UpdateMode(); SettingsChanged(sender,e); }
    }
    private async void DeviceChanged(object sender, RoutedEventArgs e)
    {
        if (ready) { DeviceHintText(); SettingsChanged(sender,e); await DetectGraphics(); }
    }
    private void CutChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (ready) { SettingsChanged(sender,e); LayerSummary(); }
    }
    private void ContextChanged(object sender, TextChangedEventArgs e) { LayerSummary(); SettingsChanged(sender,e); }
    private void Paste(object sender, RoutedEventArgs e)
    {
        try
        {
            var value = Clipboard.GetText().Trim();
            switch (((Button)sender).Tag)
            {
                case "url": PhoneUrl.Text = value; break;
                case "pin": Pin.Text = value; break;
                case "key": PhoneKey.Password = value; break;
            }
        }
        catch { Warn("剪贴板无法读取，请手动输入"); }
    }
    private void PickCert(object sender, RoutedEventArgs e)
    {
        var pick = new OpenFileDialog { Filter = "服务证书 (*.pem)|*.pem", Title = "选择手机本次导出的证书" };
        if (pick.ShowDialog(this) != true) return;
        try
        {
            if (new FileInfo(pick.FileName).Length > 65536) throw new InvalidDataException();
            Pin.Text = PhoneEndpoint.FingerprintFromPem(File.ReadAllText(pick.FileName));
        }
        catch { Warn("证书无效，请从手机重新导出本次服务的 PEM 文件"); }
    }

    private void WindowKey(object sender, KeyEventArgs e)
    {
        if (OverlayVisible)
        {
            if (e.Key == Key.Escape)
            {
                if (Pictures.Running) Stop();
                else if (Browser.Visibility == Visibility.Visible) ExitBrowser();
                else CloseOverlay();
                e.Handled = true;
            }
            else if (Pictures.Visibility == Visibility.Visible && e.Key == Key.Enter && Keyboard.Modifiers == ModifierKeys.Control)
            {
                e.Handled = true;
                if (!Busy) _ = Pictures.RenderAsync();
            }
            return;
        }
        if (e.Key == Key.Escape && Busy) { Stop(); e.Handled = true; return; }
        if ((Keyboard.Modifiers & ModifierKeys.Control) == 0) return;
        switch (e.Key)
        {
            case Key.D: DownloadClicked(sender,e); break;
            case Key.I: PictureClicked(sender,e); break;
            case Key.N when !Busy: NewClicked(sender, e); break;
            case Key.O when !Busy: PickClicked(sender, e); break;
            case Key.OemComma: OptionsClicked(sender, e); break;
            default: return;
        }
        e.Handled = true;
    }
    private void EditorKey(object sender, KeyEventArgs e)
    {
        if (e.Key != Key.Enter || (Keyboard.Modifiers & ModifierKeys.Shift) != 0) return;
        e.Handled = true;
        if (!Busy && Send.IsEnabled) SendClicked(sender, e);
    }
    private void InputChanged(object sender, TextChangedEventArgs e) { if (ready) UpdateInput(); }
    private void UpdateInput()
    {
        Placeholder.Visibility = Visible(Input.Text.Length == 0);
        Send.IsEnabled = Busy || !string.IsNullOrWhiteSpace(Input.Text);
    }
    private void ExampleClicked(object sender, RoutedEventArgs e)
    {
        Input.Text = (string)((Button)sender).Tag;
        Input.SelectionStart = Input.Text.Length;
        Input.Focus();
    }
    private bool OverlayVisible => Browser.Visibility == Visibility.Visible || Pictures.Visibility == Visibility.Visible ||
        Updates.Visibility == Visibility.Visible || Api.Visibility == Visibility.Visible;
    private void UpdateBadge(string text)
    {
        RailProgress.Text = text;
        ToolbarProgress.Text = text == "" ? "下载模型" : text;
        ToolbarHub.Visibility = Visible(!OverlayVisible && Rail.Visibility == Visibility.Collapsed);
    }
    private bool returnToPicture;
    private void ExitBrowser() => Overlay(false,false,pictures:returnToPicture);
    private void Overlay(bool browser, bool updates, bool api = false, bool pictures = false, bool fromPicture = false)
    {
        if (Pictures.Running) return;
        returnToPicture = browser && fromPicture;
        Browser.GoBack.ToolTip = returnToPicture ? "返回图像生成  Esc" : "返回对话  Esc";
        Pictures.Visibility = Visible(pictures);
        Browser.Visibility = Visible(browser);
        Updates.Visibility = Visible(updates);
        Api.Visibility = Visible(api);
        Rail.IsEnabled = ChatArea.IsEnabled = OptionsPane.IsEnabled = !OverlayVisible;
        NavToggle.Visibility = ToolbarSettings.Visibility = Visible(!OverlayVisible);
        ToolbarPictures.Visibility = ToolbarApi.Visibility = ToolbarUpdates.Visibility = ToolbarHub.Visibility = Visible(!OverlayVisible && Rail.Visibility == Visibility.Collapsed);
        UpdateTitle();
        if (browser) Browser.Enter(fromPicture);
        else if (updates) Updates.Enter();
        else if (api) Api.Enter(model);
        else if (pictures) Pictures.Enter(Api.Locked, Busy);
        else Input.Focus();
    }
    private void CloseOverlay() => Overlay(false,false);
    private void DownloadClicked(object sender,RoutedEventArgs e) => Overlay(true,false);
    private void ApiClicked(object sender,RoutedEventArgs e) => Overlay(false,false,true);
    private void PictureClicked(object sender,RoutedEventArgs e) => Overlay(false,false,pictures:true);
    private async Task<ImageResult> StartPictureAsync(ImageRunner engine, ImageJob job, IProgress<ImageProgress> progress)
    {
        if (closing || Busy) throw new InvalidOperationException("请先停止当前推理。");
        if (Api.Locked) throw new InvalidOperationException("请先关闭 API 服务。");
        var source = BeginTask("准备生成图像…");
        try
        {
            await Task.Run(runner.Unload);
            Backend.Text = model == null ? "发送消息时加载模型" : "模型已选择，发送消息时加载";
            Allocation.Visibility = Visibility.Collapsed;
            RemoteStatus.Text = "";
            return await engine.GenerateAsync(job, progress, source.Token);
        }
        finally
        {
            RunHint.Text = "";
            IdleStatus();
            EndTask();
        }
    }
    private void UpdatesClicked(object sender,RoutedEventArgs e) => Overlay(false,true);
    private void UpdateTitle()
    {
        string page = Pictures.Visibility == Visibility.Visible ? "图像生成" : Api.Visibility == Visibility.Visible ? "API 服务" :
            Browser.Visibility == Visibility.Visible ? "模型中心" : "应用更新";
        PageTitle.Text = OverlayVisible ? (Rail.Visibility == Visibility.Visible ? "" : "StellaLink   /   ") + page : chat.Title;
    }
    // Preserve the user's panel choices across resizes. Only the most recently opened
    // side panel needs to stay visible when the chat column would become too narrow.
    private bool wantRail = true, wantOptions = true, railFirst;
    private void LayoutPanes()
    {
        bool compact = (Frame.ActualWidth > 0 ? Frame.ActualWidth : Width) < 1070;
        bool left = wantRail && (!compact || !wantOptions || railFirst);
        bool right = wantOptions && (!compact || !wantRail || !railFirst);
        RailColumn.Width = new GridLength(left ? 220 : 0);
        Rail.Visibility = BrandPane.Visibility = Visible(left);
        ToolbarPictures.Visibility = ToolbarApi.Visibility = ToolbarUpdates.Visibility = ToolbarHub.Visibility = Visible(!left && !OverlayVisible);
        OptionsColumn.Width = new GridLength(right ? 312 : 0);
        OptionsPane.Visibility = Visible(right);
        UpdateTitle();
    }
    private void ShowOptions(bool show)
    {
        wantOptions = show;
        if (show) railFirst = false;
        LayoutPanes();
    }
    private void RailClicked(object sender, RoutedEventArgs e)
    {
        wantRail = Rail.Visibility != Visibility.Visible;
        if (wantRail) railFirst = true;
        LayoutPanes();
    }
    private void OptionsClicked(object sender, RoutedEventArgs e) => ShowOptions(OptionsColumn.Width.Value == 0);
    private void ShowMode(object sender, RoutedEventArgs e) { ShowOptions(true); SettingsScroll.ScrollToTop(); }
    private void MinClicked(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;
    private void MaxClicked(object sender, RoutedEventArgs e) =>
        WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;
    private void CloseClicked(object sender, RoutedEventArgs e) => Close();
}
