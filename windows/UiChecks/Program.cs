using System.IO;
using System.Net;
using System.Net.Http;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using StellaLink;
using StellaLink.Core;

internal static partial class Program
{
    private sealed class ManifestFeed(string file) : HttpMessageHandler
    {
        public int Requests;
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request,CancellationToken token)
        {
            Requests++;
            if (request.RequestUri?.AbsolutePath.EndsWith("/windows-x64.json",StringComparison.Ordinal)!=true)
                throw new Exception("unexpected download");
            return Task.FromResult(File.Exists(file)
                ? new HttpResponseMessage(HttpStatusCode.OK){Content=new ByteArrayContent(File.ReadAllBytes(file))}
                : new HttpResponseMessage(HttpStatusCode.NotFound));
        }
    }
    private static void Check(bool ok, string message)
    {
        if (!ok) throw new Exception(message);
        Console.WriteLine("PASS " + message);
    }

    private static async Task Capture(MainWindow window, string file, int width = 1236, int height = 790)
    {
        var root = window.Frame;
        var size = new Size(width, height);
        root.Measure(size);
        root.Arrange(new Rect(size));
        root.UpdateLayout();
        await Dispatcher.Yield(DispatcherPriority.ApplicationIdle);
        root.UpdateLayout();
        var render = new RenderTargetBitmap(width, height, 96, 96, PixelFormats.Pbgra32);
        render.Render(root);
        var png = new PngBitmapEncoder();
        png.Frames.Add(BitmapFrame.Create(render));
        using var stream = File.Create(file);
        png.Save(stream);
    }

    private static async Task Test(string path, string folder, bool large)
    {
        Directory.CreateDirectory(folder);
        var profile = Path.Combine(folder, Guid.NewGuid().ToString("N"));
        string manifest=Environment.GetEnvironmentVariable("STELLALINK_TEST_MANIFEST")??"";
        var feed=new ManifestFeed(manifest);
        var win = new MainWindow(profile,updatesHandler:feed);
        Check(File.Exists(Path.Combine(AppContext.BaseDirectory,"llama","ggml-cuda.dll")), "standard CUDA module is packaged");
        await win.DetectGraphics();
        await Capture(win, Path.Combine(folder,"start.png"));
        Check(win.Rail.Visibility==Visibility.Visible && win.AutoContext.Visibility==Visibility.Visible,
            "wide startup shows model-aware placeholders");
        await Capture(win,Path.Combine(folder,"start-compact.png"),900,570);
        Check(win.Rail.Visibility==Visibility.Collapsed && win.ToolbarApi.Visibility==Visibility.Visible,
            "compact window keeps API and download shortcuts");
        Click(win.NavToggle);
        Check(win.Rail.Visibility==Visibility.Visible && win.OptionsPane.Visibility==Visibility.Collapsed,
            "compact navigation and options share space");
        await Capture(win,Path.Combine(folder,"start-wide.png"));
        Check(win.Rail.Visibility==Visibility.Visible && win.OptionsPane.Visibility==Visibility.Visible,
            "resize restores both panels");
        Click(win.AppUpdates);
        await Capture(win, Path.Combine(folder,"updates.png"));
        Check(win.Updates.VersionText.Text.Contains(WindowsUpdate.Current) && win.Updates.AutoCheck.IsChecked!=true,
            "show actual version, no network on a new profile");
        Check(feed.Requests==0,"opening settings does not trigger update network access");
        Click(win.Updates.Check);
        await win.Updates.Running;
        Check(feed.Requests==1 && (manifest.Length==0 ? win.Updates.UpdateDetail.Text.Contains("暂未提供") :
            win.Updates.Result.Text.Contains("最新版本")), "explicit check displays verified version or missing channel");
        Click(win.Updates.BackButton);
        Click(win.DownloadModel);
        await Capture(win, Path.Combine(folder,"browse-empty.png"));
        Check(!win.Browser.Download.IsEnabled && win.Browser.Query.Text.Length==0,"no curated downloads on startup");
        Click(win.Browser.GoBack);
        Check(win.Gpu.IsChecked==true && win.Shared.IsChecked!=true, "GPU and local by default");
        await win.SelectModelAsync(path);
        Check(win.Alert.Visibility!=Visibility.Visible, "read model in window");
        int maximum=ModelInfo.Read(path).MaxContext;
        Check(win.Context.Text==maximum.ToString() && win.Limit.Text=="0" && win.ContextHint.Text.Contains("KV"),
            "new file uses actual GGUF context and all available output");
        if(large)
        {
            Check(win.StreamPanel.Visibility==Visibility.Visible && win.CudaAllLayers.IsChecked==true,
                "CUDA expert streaming on by default for supported MoE");
            win.Cpu.IsChecked=true;
            Check(win.StreamPanel.Visibility==Visibility.Collapsed,"CPU hides CUDA expert controls");
            win.Cuda.IsChecked=true;
            await win.DetectGraphics();
            win.LlamaEngine.IsChecked=true;
            Check(win.StreamPanel.Visibility==Visibility.Collapsed,"llama.cpp hides StellaLink controls");
            win.StellaEngine.IsChecked=true;
            Check(win.StreamPanel.Visibility==Visibility.Visible,"restore expert controls");
            win.Temperature.Text="0";
            win.Limit.Text="24";
            win.Input.Text="请用一句中文回答：中国的首都是哪里？";
            await Capture(win,Path.Combine(folder,"moe-settings.png"));
            await win.RunAsync(false);
            Console.WriteLine(win.Backend.Text);
            Console.WriteLine(win.AlertText.Text);
            Check(win.Alert.Visibility!=Visibility.Visible && win.StatusText.Text=="CUDA" &&
                win.ComputeLayers.Text.Contains("CUDA 48 层") && win.Capacity.Text.Contains("显存专家") &&
                win.GpuShare.Width.Value>0 && win.RamShare.Width.Value>0 && win.FileShare.Width.Value>0,
                "CUDA 48 layers and three weight tiers visible together");
            var answer=new HistoryStore(profile).Read().Chats.Single().Turns.Last();
            Console.WriteLine(answer.Note);
            Check(answer.Text.Contains("北京") && answer.Note?.Contains("显存命中")==true,"real MoE answer and metrics");
            win.SettingsScroll.ScrollToEnd();
            await Capture(win,Path.Combine(folder,"moe.png"));
            await Capture(win,Path.Combine(folder,"moe-small.png"),964,625);
            win.CudaAllLayers.IsChecked=false;
            win.Close();
            var restore=new MainWindow(profile);
            Check(restore.CudaAllLayers.IsChecked==false,"remember manual mixed path");
            restore.Close();
            return;
        }
        Check(win.StreamPanel.Visibility==Visibility.Visible && win.CudaAllLayers.IsChecked==false &&
              win.StreamHint.Text.Contains("常驻"), "automatic dense policy avoids repeated transfers");
        Check(win.Thinking.IsEnabled, "thinking control");
        await Capture(win, Path.Combine(folder,"loaded.png"));
        win.Context.Text=(maximum+1).ToString();
        win.Input.Text="检查上下文";
        await win.RunAsync(false);
        Check(win.AlertText.Text.Contains(maximum.ToString()) && win.Messages.Children.Count==0, "oversize context rejected before generation");
        Click(win.UseMaximum);
        win.Limit.Text=maximum.ToString();
        await win.RunAsync(false);
        Check(win.AlertText.Text.Contains("输出上限") && win.Messages.Children.Count==0,"limit validated against current context");
        Click(win.UseRemaining);
        Check(win.Limit.Text=="0" && win.Context.Text==maximum.ToString(),"restore automatic token settings");
        win.Temperature.Text="0";
        win.Limit.Text="40";
        win.Input.Text="请用一句中文回答：中国的首都是哪里？";
        await win.RunAsync(false);
        await Capture(win, Path.Combine(folder,"chat.png"));
        Console.WriteLine(win.AlertText.Text);
        var preferred = GraphicsInfo.Detect().Api;
        Check(win.Backend.Text.StartsWith(preferred) && win.StatusText.Text.Contains(preferred) &&
              win.Messages.Children.Count==2, "native GPU generation through WPF " + preferred);
        Check(win.Alert.Visibility!=Visibility.Visible, "chat saved");
        var journal = new HistoryStore(profile).Read();
        Check(journal.Chats.Single().Turns.Last().Text.Contains("北京"), "history round trip");
        await ApiWindowTest(win,profile,folder);
        win.Shared.IsChecked=true;
        await Capture(win, Path.Combine(folder,"split.png"));
        win.SettingsScroll.ScrollToEnd();
        await Capture(win, Path.Combine(folder,"small.png"), 964, 625);
        win.SettingsScroll.ScrollToTop();
        win.PhoneKey.Password="sk-sl-"+new string('A',43);
        win.PhoneUrl.Text="http://192.168.0.1:8080/v1";
        await win.RunAsync(true);
        Check(win.Alert.Visibility==Visibility.Visible && win.AlertText.Text.Contains("HTTPS"), "invalid settings blocked");
        win.Local.IsChecked=true;
        await win.SwitchChat(new Chat());
        Check(win.Messages.Children.Count==0, "new conversation");
        var previous = (DockPanel)win.HistoryList.Children[0];
        ((Button)previous.Children[1]).RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        for (int i=0; i<500 && win.Messages.Children.Count!=2; i++) await Task.Delay(10);
        Check(win.Messages.Children.Count==2, "restore conversation");
        win.Vulkan.IsChecked=true;
        await win.DetectGraphics();
        win.Input.Text="回答一加一等于几。";
        await win.RunAsync(false);
        Check(win.Backend.Text.StartsWith("Vulkan") && win.StatusText.Text=="Vulkan","manual Vulkan selection");
        win.Cpu.IsChecked=true;
        Check(win.VramPanel.Visibility==Visibility.Collapsed, "CPU mode hides GPU limit");
        win.Cuda.IsChecked=true;
        await win.DetectGraphics();
        Check(win.VramPanel.Visibility==Visibility.Visible,"CUDA mode shows GPU limit");
        Check(win.CudaAllLayers.IsChecked==true && win.StreamHint.Text.Contains("逐层"),
            "explicit CUDA mode offers all-layer dense computation");
        win.Disk.IsChecked=true;
        win.Shared.IsChecked=true;
        win.LlamaEngine.IsChecked=true;
        Check(win.Local.IsChecked==true && !win.Shared.IsEnabled && win.KvPanel.Visibility==Visibility.Collapsed,
            "llama.cpp stays local and ignores hidden disk setting");
        win.Input.Text="中国的首都是哪里？只回答城市名。";
        await win.RunAsync(false);
        Console.WriteLine(win.AlertText.Text);
        Check(win.StatusText.Text=="CUDA · llama.cpp" && win.Messages.Children.Count==6 &&
              new HistoryStore(profile).Read().Chats.Single().Turns.Last().Text.Contains("北京"),
              "continue same conversation in llama.cpp CUDA");
        await Capture(win, Path.Combine(folder,"llama.png"));
        win.StellaEngine.IsChecked=true;
        Check(win.Shared.IsEnabled && win.KvPanel.Visibility==Visibility.Visible && win.Disk.IsChecked==true,
            "switch back restores available StellaLink settings");
        win.Input.Text="请用一句话说明北京在哪里。";
        await win.RunAsync(false);
        Check(win.StatusText.Text=="CUDA" && win.Messages.Children.Count==8, "return to StellaLink CUDA");
        win.AutoKv.IsChecked=true;
        win.CudaAllLayers.IsChecked=false;
        win.Vram.Text="360";
        win.Ram.Text="384";
        win.Context.Text="2048";
        win.Input.Text="中国的首都是哪里？只回答城市名。";
        await win.RunAsync(false);
        Check(win.StatusText.Text=="CUDA + CPU" && win.Allocation.Visibility==Visibility.Visible &&
              win.GpuShare.Width.Value>0 && win.RamShare.Width.Value>0 && win.FileShare.Width.Value>0 &&
              win.Capacity.Text.Contains("临时文件已用") && win.Messages.Children.Count==10,
              "show three-tier allocation after real inference");
        win.SettingsScroll.ScrollToEnd();
        await Capture(win,Path.Combine(folder,"tiers.png"));
        win.LlamaEngine.IsChecked=true;
        win.Close();
        var reopened = new MainWindow(profile);
        Check(reopened.PhoneKey.Password=="", "credentials absent after restart");
        Check(reopened.HistoryList.Children.Count==1 && new HistoryStore(profile).Read().Chats.Single().Turns.Count==10,
            "continuing a chat keeps its history in one entry");
        Check(reopened.Cuda.IsChecked==true,"restore selected API");
        Check(new HistoryStore(profile).Read() is {DenseAllLayers:false, CudaAllLayers:true},
            "remember the dense choice separately from MoE");
        Check(reopened.AutoKv.IsChecked==true && reopened.Vram.Text=="360" && reopened.Ram.Text=="384",
              "restore automatic storage policy and both memory budgets");
        Check(reopened.LlamaEngine.IsChecked==true && !reopened.Shared.IsEnabled, "restore selected engine");
        Check(reopened.ResumeModel.Visibility==Visibility.Visible && reopened.LastName.Text==Path.GetFileNameWithoutExtension(path),
            "last model shortcut on returning home");
        await Capture(reopened,Path.Combine(folder,"welcome-back.png"));
        Click(reopened.ResumeModel);
        using var restoreTimeout=new CancellationTokenSource(TimeSpan.FromSeconds(20));
        while(!reopened.Settings.IsEnabled) await Task.Delay(20,restoreTimeout.Token);
        Check(reopened.Context.Text=="2048" && reopened.Limit.Text=="40","per-file limits restored from the Windows profile");
        reopened.Close();
        var pending = Reply.Parse("<think>过程</thi",true,true);
        Check(!pending.Complete && pending.Body=="" && pending.Thought=="过程", "streamed delimiter");
        var done = Reply.Parse("过程</think>\n\n正文",true,false);
        Check(done.Complete && done.Body=="正文" && done.Thought=="过程", "implicit thought boundary");
    }

    [STAThread]
    public static int Main(string[] args)
    {
        var app = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown };
        app.Resources = new ResourceDictionary {Source=new Uri("/StellaLink;component/Theme.xaml",UriKind.Relative)};
        var ui = Dispatcher.CurrentDispatcher;
        int exit = 1;
        ui.InvokeAsync(async () =>
        {
            try
            {
                if (args[0]=="--images") await PictureTest(args[1],args[2],args.ElementAtOrDefault(3));
                else if (args[0]=="--image-device") await ImageDeviceTest(args[1],args[2]);
                else if (args[0]=="--image-hub") await ImageHubTest(args[1]);
                else if (args[0]=="--live-browser") await BrowserTest(args[1],args[2]);
                else if (args[0]=="--resume-browser") await ResumeChecked(args[1],args[2],args[3]);
                else await Test(args[0], args[1], args.Contains("--large"));
                exit = 0;
            }
            catch(Exception e) { Console.Error.WriteLine(e); }
            finally { ui.InvokeShutdown(); }
        });
        Dispatcher.Run();
        return exit;
    }
}
