using System.IO;
using System.Net.Http;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using Microsoft.Win32;
using StellaLink.Core;

namespace StellaLink;

public partial class ModelBrowser : UserControl
{
    private ModelHub hub = null!;
    private CancellationTokenSource? queryRequest, directoryRequest;
    private bool ready, selecting;
    private readonly List<string?> pages = [null];
    private string? next;
    private string lastQuery = "";
    private IReadOnlyList<ModelVariant> variants = [];
    private ModelSource Source => Face.IsChecked == true ? ModelSource.HuggingFace : ModelSource.ModelScope;
    private int Workers => One.IsChecked == true ? 1 : Eight.IsChecked == true ? 8 : 4;
    internal event Action? Back;
    internal event Action<string>? Badge;
    internal Func<string,Task>? OpenModel { get; set; }
    internal Action<string,ModelVariant>? OpenPicture { get; set; }
    private bool ImageMode => ImageKind.IsChecked == true;
    internal Func<bool>? CanOpen { get; set; }

    public ModelBrowser() => InitializeComponent();

    internal void Initialize(string directory,HttpMessageHandler? handler)
    {
        hub = new ModelHub(handler);
        LoadState(directory);
        (state.Source == ModelSource.HuggingFace ? Face : Scope).IsChecked = true;
        (state.Workers == 8 ? Eight : state.Workers == 1 ? One : Four).IsChecked = true;
        ready = true;
        UpdateSelection();
        RenderJobs();
    }

    internal void Enter(bool images = false)
    {
        if (ImageMode != images)
        {
            selecting = true;
            (images ? ImageKind : ChatKind).IsChecked = true;
            selecting = false;
            OnlyGguf.IsChecked = !images;
            ClearResults();
        }
        if (images) Explore.IsChecked = true;
        if (state.Entries.Any(j=>!j.Completed)) Transfers.IsChecked = true;
        if (Transfers.IsChecked == true && !Downloading && state.Entries.All(j=>j.Completed)) Badge?.Invoke("");
        if (Explore.IsChecked == true) Query.Focus();
        else GoBack.Focus();
    }

    private async void KindChanged(object sender,RoutedEventArgs e)
    {
        if (!ready || selecting) return;
        OnlyGguf.IsChecked = !ImageMode;
        Explore.IsChecked = true;
        ClearResults();
        if (Query.Text.Trim().Length != 0) await SearchAsync();
    }

    private static Visibility Visible(bool show) => show ? Visibility.Visible : Visibility.Collapsed;
    internal static string FileSize(long n) => n >= 1L << 30 ? $"{n/1073741824d:F2} GiB" :
        n >= 1L << 20 ? $"{n/1048576d:F1} MiB" : $"{n/1024d:F1} KiB";
    private static string Number(long n) => n >= 10000 ? $"{n / 10000d:0.#} 万" : $"{n:N0}";
    private static string Error(Exception e) => e switch {
        HttpRequestException { StatusCode:null } => "连接失败，请检查网络和系统代理后重试。",
        UnauthorizedAccessException => "没有写入权限，请选择其他保存位置。",
        OperationCanceledException => "已取消。",
        _ => e.Message
    };
    private void Notify(string? message)
    {
        NoticeText.Text = message ?? "";
        Notice.Visibility = Visible(message != null);
    }
    private void DismissClicked(object sender,RoutedEventArgs e) => Notify(null);
    private void BackClicked(object sender,RoutedEventArgs e) => Back?.Invoke();
    private void ExploreClicked(object sender,RoutedEventArgs e) => Explore.IsChecked = true;

    private void TabChanged(object sender,RoutedEventArgs e)
    {
        if (!ready) return;
        bool jobs = Transfers.IsChecked == true;
        if (jobs && !Downloading && state.Entries.All(j=>j.Completed)) Badge?.Invoke("");
        JobsPanel.Visibility = Visible(jobs);
        SearchPanel.Visibility = Visible(!jobs);
        if (!jobs) Query.Focus();
    }

    private static string DisplayPath(string path)
    {
        string home=Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        return home.Length>0 && path.StartsWith(home+"\\",StringComparison.OrdinalIgnoreCase)
            ? "~"+path[home.Length..] : path;
    }
    private sealed record RepositoryRow(Repository Repo)
    {
        public string Id => Repo.Id;
        public string Detail => Repo.Downloads == 0 && Repo.Likes == 0 && Repo.License.Length == 0 ?
            "直接打开仓库" : $"{Number(Repo.Downloads)} 下载   ·   {Number(Repo.Likes)} 喜欢" +
            (Repo.License.Length > 0 ? "   ·   " + Repo.License : "");
    }

    private sealed record FileRow(ModelVariant Variant)
    {
        public string Name => Variant.SafeTensors ? Variant.Path : Variant.Name;
        public string Tooltip => Variant.Path + "\n" + $"{Variant.Size:N0} 字节" + (Variant.VerifiedSource ?
            "\n下载后按仓库 SHA-256 校验" : "\n仓库摘要不全，仅校验已提供的摘要、文件长度和索引");
        public string Size => FileSize(Variant.Size);
        public string Quant => Variant.Quant;
        public string Detail => !Variant.Complete ? $"分片不完整或超限  {Variant.Parts.Length}/{Variant.Expected}" :
            (Variant.Projector ? "视觉投影附件" : Variant.Expected > 1 ? $"{Variant.Expected} 片自动合并" : "单文件") +
            (Variant.VerifiedSource ? "  ·  SHA-256" : "  ·  摘要不全") +
            (Variant.Path != Variant.Name ? "  ·  " + Variant.Path[..^(Variant.Name.Length+1)] : "");
    }

    private void SearchClicked(object sender,RoutedEventArgs e) => StartQuery();
    private void QueryKey(object sender,KeyEventArgs e)
    {
        if (e.Key == Key.Enter) { e.Handled = true; StartQuery(); }
    }
    private async void StartQuery()
    {
        if (queryRequest != null) { queryRequest.Cancel(); return; }
        await SearchAsync();
    }
    private async void SourceChanged(object sender,RoutedEventArgs e)
    {
        if (!ready || selecting) return;
        state.Source = Source;
        SaveState();
        if (Query.Text.Trim().Length != 0 && !Query.Text.Contains("://")) await SearchAsync();
        else ClearResults();
    }

    private async void FilterClicked(object sender,RoutedEventArgs e)
    {
        if (ready && Query.Text.Trim().Length != 0) await SearchAsync();
    }
    private async void PreviousClicked(object sender,RoutedEventArgs e)
    {
        if (pages.Count > 1) await SearchAsync(pages.Count - 2);
    }
    private async void NextClicked(object sender,RoutedEventArgs e)
    {
        if (next != null) await SearchAsync(pages.Count);
    }

    private void ClearResults()
    {
        directoryRequest?.Cancel();
        queryRequest?.Cancel();
        next = null;
        Previous.IsEnabled = Next.IsEnabled = false;
        Repositories.ItemsSource = null;
        variants = [];
        RepoHeading.Text = "模型仓库";
        NoRepos.Text = "输入关键词搜索公开仓库\n也可以粘贴链接直接打开";
        NoRepos.Visibility = Visibility.Visible;
        SearchStatus.Text = "";
        PageNumber.Text = "1";
        QuantFilter.Clear();
        ShowFiles();
    }

    internal async Task SearchAsync(int page = -1)
    {
        string query = Query.Text.Trim();
        if (query.Length == 0) { Notify("请输入模型名称、作者/仓库名或公开仓库链接。"); Query.Focus(); return; }
        if (page < 0 || lastQuery != query) { pages.Clear(); pages.Add(null); page = 0; }
        string? cursor = page == pages.Count ? next : pages[page];
        ClearResults();
        using var request = new CancellationTokenSource();
        queryRequest = request;
        Notify(null);
        SearchLabel.Text = "取消";
        NoRepos.Text = "正在搜索…";
        try
        {
            var results = await hub.SearchAsync(Source,query,OnlyGguf.IsChecked == true,Latest.IsChecked == true,cursor,request.Token);
            request.Token.ThrowIfCancellationRequested();
            lastQuery = query;
            if (page == pages.Count) pages.Add(cursor);
            if (pages.Count > page+1) pages.RemoveRange(page+1,pages.Count-page-1);
            next = results.Next;
            PageNumber.Text = (page+1).ToString();
            Previous.IsEnabled = page > 0;
            Next.IsEnabled = next != null;
            selecting = true;
            try
            {
                var rows = results.Repositories.Select(r=>new RepositoryRow(r)).ToArray();
                if (rows.Length > 0)
                {
                    (rows[0].Repo.Source == ModelSource.ModelScope ? Scope : Face).IsChecked = true;
                    state.Source = Source;
                }
                Repositories.ItemsSource = rows;
                RepoHeading.Text = $"模型仓库  ·  {rows.Length}";
                SearchStatus.Text = results.Total is long total ? $"共 {total:N0} 个匹配仓库" : "公开仓库";
                NoRepos.Visibility = Visible(rows.Length == 0);
                NoRepos.Text = "没有可读的匹配仓库\n可以更换关键词、来源或关闭 GGUF 筛选";
                if (rows.Length != 0) { Repositories.SelectedIndex = 0; Repositories.ScrollIntoView(rows[0]); }
            }
            finally { selecting = false; }
        }
        catch (Exception ex)
        {
            if (queryRequest == request)
            {
                NoRepos.Text = request.IsCancellationRequested ? "搜索已取消" : Error(ex);
                NoRepos.Visibility = Visibility.Visible;
            }
            return;
        }
        finally
        {
            if (queryRequest == request) { queryRequest = null; SearchLabel.Text = "搜索"; }
        }
        if (Repositories.SelectedItem is RepositoryRow row) await ListFilesAsync(row.Repo);
    }

    private async void RepoChanged(object sender,SelectionChangedEventArgs e)
    {
        if (ready && !selecting && Repositories.SelectedItem is RepositoryRow row) await ListFilesAsync(row.Repo);
    }
    private async Task ListFilesAsync(Repository repo)
    {
        directoryRequest?.Cancel();
        using var request = new CancellationTokenSource();
        directoryRequest = request;
        variants = [];
        ShowFiles("正在读取仓库目录…");
        try
        {
            var all = await hub.FilesAsync(repo,request.Token,ImageMode);
            request.Token.ThrowIfCancellationRequested();
            variants = all;
            ShowFiles();
        }
        catch (Exception e) { if (!request.IsCancellationRequested) ShowFiles(Error(e)); }
        finally { if (directoryRequest == request) directoryRequest = null; }
    }

    private void FileFilterChanged(object sender,TextChangedEventArgs e)
    {
        if (!ready) return;
        FilterPrompt.Visibility = Visible(QuantFilter.Text.Length == 0);
        if (directoryRequest == null) ShowFiles();
    }
    private void ShowFiles(string? message = null)
    {
        string term = QuantFilter.Text.Trim();
        var matches = variants.Where(v=>v.Path.Contains(term,StringComparison.OrdinalIgnoreCase) ||
            v.Quant.Contains(term,StringComparison.OrdinalIgnoreCase)).Select(f=>new FileRow(f)).ToArray();
        Files.ItemsSource = matches;
        var title = ImageMode ? "生图权重" : "GGUF 文件";
        FileHeading.Text = title + (matches.Length == 0 ? "" : $"  ·  {matches.Length}");
        NoFiles.Visibility = Visible(matches.Length == 0);
        NoFiles.Text = message ?? (Repositories.SelectedItem == null ? ImageMode ?
            "可选 GGUF 或单文件 SafeTensors\n分组件模型需分别下载主模型、编码器和 VAE" :
            "选择左侧仓库，查看文件大小和量化版本" : variants.Count == 0 ?
            (ImageMode ? "此仓库没有完整的 GGUF 或 SafeTensors 文件" : "此仓库没有可下载的 GGUF 文件") :
            "没有符合筛选条件的文件");
        // Never start or choose a large transfer on behalf of the user.
        UpdateSelection();
    }

    private void FolderClicked(object sender,RoutedEventArgs e)
    {
        var picker = new OpenFolderDialog { Title = "选择模型保存位置", Multiselect = false };
        if (Directory.Exists(state.Folder)) picker.InitialDirectory = state.Folder;
        if (picker.ShowDialog(Window.GetWindow(this)) == true) SetFolder(picker.FolderName);
    }
    internal void SetFolder(string folder)
    {
        state.Folder = Path.GetFullPath(folder);
        SaveState();
        UpdateSelection();
    }

    private void WorkersChanged(object sender,RoutedEventArgs e)
    {
        if (!ready) return;
        state.Workers = Workers;
        SaveState();
    }
    private void FileChanged(object sender,SelectionChangedEventArgs e) { if (ready) UpdateSelection(); }
    private void UpdateSelection()
    {
        var item = (Files.SelectedItem as FileRow)?.Variant;
        long? free = null;
        try
        {
            var drive = Path.GetPathRoot(state.Folder);
            if (drive != null && !drive.StartsWith(@"\\") && new DriveInfo(drive) is { DriveType: DriveType.Fixed } info)
                free = info.AvailableFreeSpace;
        }
        catch (Exception e) when (e is ArgumentException or IOException or UnauthorizedAccessException) { }
        Location.Text = DisplayPath(state.Folder);
        Location.ToolTip = state.Folder;
        Summary.Text = item == null ? (ImageMode ? "选择生图模型或组件" : "选择要下载的 GGUF 文件") :
            !item.Complete ? "分片不全或总大小超限，无法下载" : item.Projector ? "视觉投影附件不能单独对话" :
            $"{item.Quant}  ·  {FileSize(item.Size)}" + (item.Expected > 1 ? $"  ·  {item.Expected} 片合并为一份" : "") +
            (!item.VerifiedSource ? "  ·  仓库摘要不全" : "");
        if (free.HasValue) Summary.Text += $"    /    磁盘可用 {FileSize(free.Value)}";
        Summary.ToolTip = item?.Name ?? Summary.Text;
        bool fits = free == null || item == null || free >= item.Size;
        Download.IsEnabled = item?.Complete == true && fits && active == null && stateWritable;
        DownloadLabel.Text = !fits ? "空间不足" : active != null ? "已有任务运行中" : "开始下载";
    }
}
