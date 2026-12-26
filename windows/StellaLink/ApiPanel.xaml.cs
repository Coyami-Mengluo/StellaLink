using System.Globalization;
using System.IO;
using System.Net.NetworkInformation;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using Microsoft.Win32;
using StellaLink.Core;

namespace StellaLink;

internal sealed class ApiPreferences
{
    public string Key {get;set;}="";
    public int Port {get;set;}=8080;
}

public partial class ApiPanel : UserControl
{
    private Runner runner=null!;
    private Func<ApiTarget> target=null!;
    private Func<bool> available=null!;
    private ProfileFile<ApiPreferences> store=null!;
    private ApiPreferences prefs=new();
    private ModelInfo? model;
    private readonly DispatcherTimer monitor=new() { Interval=TimeSpan.FromSeconds(4) };
    private bool initialized,transition;
    private Task pending=Task.CompletedTask;
    private string recent="";
    internal ApiServer? Server { get; private set; }
    internal event Action? Back,ChooseModel,Changed;
    internal event Action<Route>? RouteChanged;
    internal bool Locked => transition || Server!=null;
    internal Task Pending => pending;

    public ApiPanel() => InitializeComponent();

    internal void Initialize(string directory,Runner engine,Func<ApiTarget> read,Func<bool> idle)
    {
        runner=engine; target=read; available=idle;
        store=new ProfileFile<ApiPreferences>(directory,"api-v1.dat");
        try { prefs=store.Read(); }
        catch { Notice.Text="无法恢复此前的 API 设置，启动时将生成新的访问密钥。"; }
        Port.Text=prefs.Port.ToString();
        monitor.Tick+=async (_,_) =>
        {
            if (transition || Server==null) return;
            bool valid;
            try { valid=Server.NetworkAvailable; }
            catch (NetworkInformationException) { valid=false; }
            if (valid) return;
            await StopAsync();
            Notice.Text="所选局域网已断开，服务已关闭。";
        };
        initialized=true;
        Render();
    }

    internal void Enter(ModelInfo? info)
    {
        model=info;
        if (!Locked && Lan.IsChecked==true) RefreshNetwork();
        BackButton.Focus();
        Render();
    }

    private void ModeChanged(object sender,RoutedEventArgs e)
    {
        if (!initialized) return;
        Https.IsChecked=Lan.IsChecked==true;
        if (Lan.IsChecked==true) RefreshNetwork();
        Render();
    }
    private void TlsChanged(object sender,RoutedEventArgs e) { if (initialized) Render(); }
    private void RefreshClicked(object sender,RoutedEventArgs e) => RefreshNetwork();

    private void RefreshNetwork()
    {
        try
        {
            var selected=(Adapter.SelectedItem as ApiAddress)?.Address;
            var addresses=ApiAddress.Lan();
            Adapter.ItemsSource=addresses;
            Adapter.SelectedItem=addresses.FirstOrDefault(a=>a.Address.Equals(selected)) ?? addresses.FirstOrDefault();
            Notice.Text=addresses.Count==0 ? "没有找到可用的局域网 IPv4 地址，请连接可信网络后刷新。" : "";
        }
        catch (NetworkInformationException)
        {
            Adapter.ItemsSource=null;
            Notice.Text="无法读取局域网地址。";
        }
    }

    private void Render()
    {
        bool local=Local.IsChecked==true, tls=Https.IsChecked==true, online=Server!=null;
        Controls.IsEnabled=!Locked;
        NetworkPanel.Visibility=local ? Visibility.Collapsed : Visibility.Visible;
        ScopeHint.Text=local ? "仅此电脑能访问。其他设备使用时请选择局域网。" :
            tls ? "仅允许同一子网的设备访问。请在客户端信任本次导出的证书。" :
            "HTTP 会明文传输密钥和消息。仅限可信的私人网络。";
        ScopeHint.Foreground=(Brush)FindResource(!local && !tls?"Primary":"Quiet");
        TargetName.Text=model==null ? "尚未选择模型" : $"{model.Family}   ·   {model.Layers} 层";
        TargetDetail.Text="使用当前模型和推理设置。";
        if (model!=null)
        {
            try
            {
                var info=target();
                TargetDetail.Text=$"{(info.Options.Engine==InferenceEngine.LlamaCpp?"llama.cpp":"StellaLink")}   ·   "+
                    (info.Phone==null?"电脑本地":"分层协同")+$"   ·   {info.Options.Context:N0} token";
            }
            catch (ArgumentException) { TargetDetail.Text="请先检查推理设置。"; }
        }
        else TargetDetail.Text="打开模型后，即可供其他应用调用。";
        Toggle.IsEnabled=!transition;
        ToggleText.Text=transition?"请稍候…":online?"关闭服务":model==null?"选择模型":"开启服务";
        Toggle.Background=online ? (Brush)new BrushConverter().ConvertFromString("#A3445C")! : (Brush)FindResource("Night");
        Url.Text=Server?.Url ?? "启动后显示地址";
        Masked.Text=string.IsNullOrEmpty(prefs.Key)?"首次启动时生成":"sk-sl-••••••••••••••••";
        Identifier.Text=model==null?"未选择模型":Path.GetFileNameWithoutExtension(model.Path);
        CopyId.IsEnabled=model!=null;
        CopyUrl.IsEnabled=online;
        CopySecret.IsEnabled=!string.IsNullOrEmpty(prefs.Key);
        Rotate.IsEnabled=CopySecret.IsEnabled && !Locked;
        Rotate.ToolTip=Locked?"关闭服务后可重置密钥":"旧密钥将立即失效";
        CertBox.Visibility=Server?.PublicCertificate!=null ? Visibility.Visible : Visibility.Collapsed;
        CertBox.ToolTip=Server?.Fingerprint;
        Badge.Text=transition?"切换中":online?local?"本机运行中":"局域网运行中":"已关闭";
        Dot.Fill=online?Brushes.SeaGreen:(Brush)FindResource("Faint");
        ActivityCard.Visibility=online ? Visibility.Visible : Visibility.Collapsed;
        AgentStats.Visibility=online ? Visibility.Visible : Visibility.Collapsed;
        AccessHint.Text="密钥由当前 Windows 账户加密保存。请求不会写入聊天历史。" +
            (online?" 关闭服务后可更换模型、调整参数或重置密钥。":" 关闭应用时会停止服务。");
    }
    private void BackClicked(object sender,RoutedEventArgs e) => Back?.Invoke();
    private void CancelClicked(object sender,RoutedEventArgs e) => Server?.CancelCurrent();
    private void ToggleClicked(object sender,RoutedEventArgs e)
    {
        if (transition) return;
        if (Server!=null) { _=StopAsync(); return; }
        if (model==null) { ChooseModel?.Invoke(); return; }
        if (!available()) { Notice.Text="请等当前任务结束再开启 API 服务。"; return; }
        if (Lan.IsChecked==true && Https.IsChecked!=true && MessageBox.Show(Window.GetWindow(this),
            "局域网 HTTP 会明文传输访问密钥、消息和工具结果。确认只在可信网络中使用？",
            "开启局域网 HTTP",MessageBoxButton.YesNo,MessageBoxImage.Warning,MessageBoxResult.No)!=MessageBoxResult.Yes) return;
        pending=ChangeServerAsync(true);
    }

    internal async Task StopAsync()
    {
        if (transition) await pending;
        if (Server!=null && !transition) { pending=ChangeServerAsync(false); await pending; }
    }

    private async Task ChangeServerAsync(bool start)
    {
        transition=true;
        Notice.Text="";
        Render();
        Changed?.Invoke();
        try
        {
            if (!start)
            {
                monitor.Stop();
                if (Server is ApiServer old)
                {
                    Server=null;
                    await old.DisposeAsync();
                }
                return;
            }
            var info=target();
            if (!int.TryParse(Port.Text,NumberStyles.None,CultureInfo.InvariantCulture,out int port) || port is <1024 or >65535)
                throw new ArgumentException("请输入 1024 至 65535 之间的端口。");
            var address=Local.IsChecked==true?ApiAddress.Loopback:
                Adapter.SelectedItem as ApiAddress ?? throw new ArgumentException("请选择可用的内网地址。");
            bool tls=Https.IsChecked==true;
            prefs.Port=port;
            if (string.IsNullOrEmpty(prefs.Key)) prefs.Key=ApiServer.NewKey();
            store.Write(prefs);
            var api=await Task.Run(()=>new ApiServer(runner,info,address,port,tls,prefs.Key));
            try
            {
                api.Activity+=a=>Dispatcher.InvokeAsync(()=>Activity(api,a));
                await api.StartAsync();
                Server=api;
            }
            catch { await api.DisposeAsync(); throw; }
            recent="";
            Activity(api,new(false,0,0,"等待请求"));
            if (!address.Local) monitor.Start();
        }
        catch (Exception ex)
        {
            Notice.Text=ex is IOException ? "无法启用服务，请检查端口占用、网络地址和本地写入权限。" :
                ex is ArgumentException or InvalidOperationException ? ex.Message : "API 服务切换失败，请检查网络后重试。";
        }
        finally
        {
            transition=false;
            Render();
            Changed?.Invoke();
        }
    }

    private void Activity(ApiServer sender,ApiActivity activity)
    {
        if (sender!=Server) return;
        CancelGeneration.IsEnabled=activity.Generating;
        ActivityText.Text=activity.Detail;
        AgentStats.Text=$"已请求 {activity.Calls} 次调用   ·   已收到 {activity.Results} 条结果";
        if (activity.Route!=null)
        {
            RouteChanged?.Invoke(activity.Route);
            if (activity.Result!=null) recent=activity.Detail;
        }
        Stats.Text=$"已完成 {activity.Completed}   ·   排队 {activity.Queued} / 4"+(recent.Length>0?"   ·   "+recent:"");
    }

    private void CopyClicked(object sender,RoutedEventArgs e)
    {
        string? value=(((Button)sender).Tag as string) switch {
            "url"=>Server?.Url,"id"=>Identifier.Text,"key"=>prefs.Key,"pin"=>Server?.Fingerprint,_=>null };
        if (string.IsNullOrWhiteSpace(value)) return;
        try { Clipboard.SetText(value);Notice.Text="已复制到剪贴板。"; }
        catch { Notice.Text="剪贴板不可用，请稍后再试。"; }
    }
    private void RotateClicked(object sender,RoutedEventArgs e)
    {
        if (Locked || MessageBox.Show(Window.GetWindow(this),"确认重置访问密钥？已有客户端需要重新配置。",
            "重置密钥",MessageBoxButton.YesNo,MessageBoxImage.Question,MessageBoxResult.No)!=MessageBoxResult.Yes) return;
        var updated=new ApiPreferences {Port=prefs.Port,Key=ApiServer.NewKey()};
        try { store.Write(updated);prefs=updated;Notice.Text="已重置密钥。";Render(); }
        catch { Notice.Text="未能保存新密钥。"; }
    }
    private void ExportClicked(object sender,RoutedEventArgs e)
    {
        if (Server?.PublicCertificate is not string pem) return;
        var dialog=new SaveFileDialog { Title="导出本次公开证书",Filter="PEM 证书 (*.pem)|*.pem",FileName="StellaLink-Windows.pem" };
        if (dialog.ShowDialog(Window.GetWindow(this))!=true) return;
        try { File.WriteAllText(dialog.FileName,pem); Notice.Text="已导出公开证书。下次启动服务后请重新导出。"; }
        catch { Notice.Text="无法保存证书，请更换位置。"; }
    }
}
