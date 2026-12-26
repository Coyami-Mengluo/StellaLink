using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Windows;
using System.Windows.Controls;
using StellaLink.Core;

namespace StellaLink;

internal sealed class UpdatePreferences
{
    public bool Automatic { get; set; }
    public DateTimeOffset? LastAttempt { get; set; }
    public DateTimeOffset? LastSuccess { get; set; }
}

public partial class UpdatePanel : UserControl
{
    private WindowsUpdate client = null!;
    private ProfileFile<UpdatePreferences> prefs = null!;
    private UpdatePreferences settings = new();
    private WindowsRelease? release;
    private CancellationTokenSource? request;
    private bool cached;
    private string folder = "";
    internal bool Downloading => request != null;
    internal Task Running { get; private set; } = Task.CompletedTask;
    internal Func<bool>? CanInstall { get; set; }
    internal event Action<bool>? Ready;
    internal event Action? Back;

    public UpdatePanel() => InitializeComponent();

    internal void Initialize(string store,HttpMessageHandler? handler)
    {
        client = new WindowsUpdate(handler);
        folder = Path.Combine(store,"Updates");
        prefs = new ProfileFile<UpdatePreferences>(store,"updates-v1.dat");
        try { settings = prefs.Read(); }
        catch { settings = new(); }
        AutoCheck.IsChecked = settings.Automatic;
        VersionText.Text = $"Windows x64    ·    标准版    ·    {WindowsUpdate.Current}";
        UpdateDetail.Text = "从 Coyami-Mengluo/StellaLink 获取当前版本对应的更新，核对清单签名和安装包 SHA-256。";
        InstallHint.Text = File.Exists(Path.Combine(AppContext.BaseDirectory,"installed.txt")) ?
            "安装时将退出 StellaLink，保留对话、模型和设置。" :
            "当前为免安装版。更新会启动安装向导，原解压目录保留。安装版会沿用此账户的对话和设置。";
        ShowLast();
    }

    private void ShowLast() => Last.Text = settings.LastSuccess is DateTimeOffset t ?
        $"上次检查  {t.ToLocalTime():yyyy-MM-dd HH:mm}" : "尚未成功检查过更新";
    internal void Enter() => BackButton.Focus();
    private void BackClicked(object sender,RoutedEventArgs e) => Back?.Invoke();
    private void PreferenceClicked(object sender,RoutedEventArgs e)
    {
        settings.Automatic = AutoCheck.IsChecked == true;
        SavePrefs();
    }
    private void SavePrefs()
    {
        try { prefs.Write(settings); }
        catch { Last.Text = "无法保存更新设置。"; }
    }

    internal Task CheckIfDueAsync()
    {
        if (settings.Automatic && request == null && release == null &&
            (settings.LastAttempt == null || DateTimeOffset.UtcNow - settings.LastAttempt >= TimeSpan.FromDays(1)))
            Running = ExecuteAsync();
        return Running;
    }

    internal void Cancel() => request?.Cancel();
    internal void Shutdown() { Cancel(); client.Dispose(); }
    private void CheckClicked(object sender,RoutedEventArgs e)
    {
        if (request != null) { Cancel(); return; }
        if (cached && CanInstall?.Invoke() != true)
        {
            Result.Text = "请先结束推理、关闭 API 并暂停模型下载";
            return;
        }
        if (cached && MessageBox.Show(Window.GetWindow(this),"确认退出 StellaLink 并启动更新安装向导？",
            "安装更新", MessageBoxButton.OKCancel,MessageBoxImage.Question,MessageBoxResult.Cancel) != MessageBoxResult.OK)
            return;
        Running = ExecuteAsync();
    }

    private async Task ExecuteAsync()
    {
        using var current = new CancellationTokenSource();
        request = current;
        ActionText.Text = "取消";
        bool install = cached;
        bool started = false;
        try
        {
            if (release == null)
            {
                settings.LastAttempt = DateTimeOffset.UtcNow;
                SavePrefs();
                Result.Text = "正在检查更新…";
                UpdateDetail.Text = "正在读取 Windows 签名更新清单。";
                release = await client.CheckAsync(current.Token);
                settings.LastSuccess = DateTimeOffset.UtcNow;
                SavePrefs();
                ShowLast();
                Ready?.Invoke(release != null);
                if (release == null)
                {
                    Result.Text = "已是当前最新版本";
                    UpdateDetail.Text = "此 Windows 版本暂无可用更新。";
                }
                else
                {
                    Result.Text = "可更新至 " + release.Version;
                    UpdateDetail.Text = $"清单签名已验证    ·    安装包 {ModelBrowser.FileSize(release.Bytes)}";
                }
            }
            else if (!cached)
            {
                var update = release;
                Result.Text = $"正在下载 {update.Version}";
                Meter.Value = 0;
                Meter.Visibility = Visibility.Visible;
                var progress = new Progress<long>(received =>
                {
                    if (request != current) return;
                    Meter.Value = 100d*received/update.Bytes;
                    UpdateDetail.Text = $"{ModelBrowser.FileSize(received)} / {ModelBrowser.FileSize(update.Bytes)}    ·    {Meter.Value:F1}%";
                });
                await client.DownloadAsync(update,folder,progress,current.Token);
                cached = true;
                Result.Text = $"{update.Version} 已准备好";
                UpdateDetail.Text = "SHA-256 校验通过。安装前将再次核验。";
            }
            else
            {
                Result.Text = "正在复核安装包…";
                using var verified = await client.LockVerifiedAsync(release,folder,current.Token);
                current.Token.ThrowIfCancellationRequested();
                if (CanInstall?.Invoke() != true) throw new InvalidOperationException("请先结束推理、关闭 API 并暂停模型下载。");
                var start = new ProcessStartInfo(verified.Name) { UseShellExecute=false, WorkingDirectory=folder };
                start.ArgumentList.Add("/NORESTART");
                using var process = Process.Start(start) ?? throw new IOException("没有启动安装向导。");
                started = true;
            }
        }
        catch (OperationCanceledException)
        {
            Result.Text = current.IsCancellationRequested ? "已取消" : "连接超时";
            UpdateDetail.Text = "可以稍后重试。";
        }
        catch (Exception e)
        {
            if (install && e is IOException or InvalidDataException) cached = false;
            Result.Text = install ? "未能启动更新" : release == null ? "未能检查更新" : "下载失败";
            UpdateDetail.Text = e is HttpRequestException ? "无法连接 GitHub，请检查网络或系统代理。" : e.Message;
        }
        finally
        {
            Meter.Visibility = Visibility.Collapsed;
            ActionText.Text = cached ? "安装更新" : release == null ? "检查更新" : "下载更新";
            request = null;
        }
        if (started) Window.GetWindow(this)?.Close();
    }
}
