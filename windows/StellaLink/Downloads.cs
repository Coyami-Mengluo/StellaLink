using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using StellaLink.Core;

namespace StellaLink;

internal sealed class DownloadState
{
    public ModelSource Source { get; set; }
    public string Folder { get; set; } = "";
    public int Workers { get; set; } = 4;
    public List<DownloadEntry> Entries { get; set; } = [];
}

internal sealed class DownloadEntry(DownloadJob job)
{
    public DownloadJob Job { get; } = job;
    public long Bytes { get; set; }
    public long Total { get; set; } = job.Variant.Size;
    public bool Completed { get; set; }
    public bool ForImage { get; set; }
    [JsonIgnore] public string? Problem { get; set; }
}

public partial class ModelBrowser
{
    private DownloadState state = new();
    private ProfileFile<DownloadState> shelf = null!;
    private bool stateWritable = true;
    private CancellationTokenSource? transfer;
    private DownloadEntry? active;
    private ProgressBar? activeBar;
    private TextBlock? activeText;
    internal bool Downloading => active != null;
    internal IReadOnlyList<DownloadEntry> Entries => state.Entries;
    internal Task Running { get; private set; } = Task.CompletedTask;

    [DllImport("shell32.dll")]
    private static extern int SHGetKnownFolderPath(in Guid id,uint flags,IntPtr token,out IntPtr path);
    private static string DefaultFolder()
    {
        var id = new Guid("374DE290-123F-4565-9164-39C4925E467B");
        int result = SHGetKnownFolderPath(id,0,IntPtr.Zero,out var ptr);
        string? downloads;
        try { downloads = result == 0 ? Marshal.PtrToStringUni(ptr) : null; }
        finally { Marshal.FreeCoTaskMem(ptr); }
        return Path.Combine(downloads ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),"Downloads"),"StellaLink");
    }

    private void LoadState(string directory)
    {
        shelf = new ProfileFile<DownloadState>(directory,"downloads-v1.dat");
        try
        {
            state = shelf.Read();
            foreach (var item in state.Entries)
                if (item.Job == null || item.Job.Id == Guid.Empty) throw new InvalidDataException();
        }
        catch
        {
            state = new();
            stateWritable = false;
            Notify("无法读取下载记录，已停用写入以保护现有进度。");
        }
        if (string.IsNullOrWhiteSpace(state.Folder)) state.Folder = DefaultFolder();
    }

    private bool SaveState()
    {
        if (!stateWritable) return false;
        try { shelf.Write(state); return true; }
        catch { Notify("保存下载记录失败，请检查本地可用空间与权限。"); return false; }
    }

    private void DownloadClicked(object sender,RoutedEventArgs e)
    {
        if (active != null || Files.SelectedItem is not FileRow row || !Download.IsEnabled) return;
        Notify(null);
        try
        {
            var previous = state.Entries.FirstOrDefault(j => !j.Completed &&
                j.Job.Folder.Equals(state.Folder,StringComparison.OrdinalIgnoreCase) &&
                j.Job.Variant.Repo.Source == row.Variant.Repo.Source && j.Job.Variant.Repo.Id == row.Variant.Repo.Id &&
                j.Job.Variant.Path == row.Variant.Path && j.Job.Variant.Parts.SequenceEqual(row.Variant.Parts));
            Transfers.IsChecked = true;
            if (previous != null) { Resume(previous); return; }
            var entry = new DownloadEntry(DownloadJob.Create(row.Variant,state.Folder)) { ForImage = ImageMode };
            state.Entries.Insert(0,entry);
            if (!SaveState()) { state.Entries.Remove(entry); return; }
            Resume(entry);
        }
        catch (Exception ex) { Notify(Error(ex)); }
    }
    internal void Resume(DownloadEntry entry)
    {
        if (active != null || entry.Completed || !stateWritable || !state.Entries.Contains(entry)) return;
        Running = TransferAsync(entry);
    }
    internal void Pause() => transfer?.Cancel();

    private async Task TransferAsync(DownloadEntry entry)
    {
        using var cancel = new CancellationTokenSource();
        transfer = cancel;
        active = entry;
        entry.Problem = null;
        int workers = Workers;
        Notify(null);
        UpdateSelection();
        RenderJobs();
        var progress = new Progress<TransferProgress>(value =>
        {
            if (transfer == cancel) ShowProgress(entry,value);
        });
        var downloader = new ModelDownload(hub);
        try
        {
            await Task.Run(() => downloader.RunAsync(entry.Job,workers,progress,cancel.Token));
            entry.Completed = true;
            entry.Bytes = entry.Total = new FileInfo(entry.Job.Output).Length;
            foreach (var old in state.Entries.Where(i=>i.Completed).Skip(32).ToArray()) state.Entries.Remove(old);
        }
        catch (OperationCanceledException) when (cancel.IsCancellationRequested) { }
        catch (Exception e) { entry.Problem = Error(e); }
        finally
        {
            if (!entry.Completed && downloader.Checkpoint is { } saved)
            {
                entry.Bytes = saved.Bytes;
                entry.Total = saved.Total;
            }
            active = null;
            transfer = null;
            SaveState();
            UpdateSelection();
            RenderJobs();
            bool seen = Visibility == Visibility.Visible && Transfers.IsChecked == true;
            Badge?.Invoke(entry.Completed ? seen ? "" : "已完成" : entry.Problem != null ? "需重试" : "已暂停");
        }
    }

    private static string Eta(double seconds) => seconds > TimeSpan.FromDays(90).TotalSeconds ? "超过 90 天" :
        seconds >= 3600 ? $"{(int)seconds/3600} 小时 {(int)seconds%3600/60} 分" :
        seconds >= 60 ? $"{(int)seconds/60} 分 {(int)seconds%60} 秒" : $"{Math.Max(1,(int)Math.Ceiling(seconds))} 秒";

    private void ShowProgress(DownloadEntry item, TransferProgress value)
    {
        double fraction = value.Total <= 0 ? 0 : Math.Clamp((double)value.Bytes/value.Total,0,1);
        if (value.Stage is TransferStage.Downloading or TransferStage.Sequential)
        {
            item.Bytes = value.Bytes;
            item.Total = value.Total;
        }
        var label = value.Stage switch {
            TransferStage.Preparing => "读取文件索引",
            TransferStage.Verifying => item.Job.Variant.VerifiedSource ? "校验 SHA-256" : "检查文件",
            TransferStage.Sequential => "顺序下载 · 此来源无法续传",
            TransferStage.Completed => "已完成",
            _ => "下载中"
        };
        if (activeBar != null) activeBar.Value = 100*fraction;
        if (activeText != null)
        {
            string rate = value.BytesPerSecond < 1 ? "" : $"   ·   {FileSize((long)value.BytesPerSecond)}/s" +
                (fraction < 1 ? $"   ·   约剩 {Eta((value.Total-value.Bytes)/value.BytesPerSecond)}" : "");
            activeText.Text = $"{label}   {fraction:P1}    {FileSize(value.Bytes)} / {FileSize(value.Total)}" + rate;
        }
        Badge?.Invoke(value.Stage == TransferStage.Verifying ? "校验中" :
            value.Stage == TransferStage.Preparing ? "准备中" : $"{fraction:P0}");
    }

    private void RenderJobs()
    {
        JobList.Children.Clear();
        NoJobs.Visibility = Visible(state.Entries.Count == 0);
        Transfers.Content = state.Entries.Count == 0 ? "下载任务" : $"下载任务  {state.Entries.Count}";
        activeBar = null;
        activeText = null;
        foreach (var item in state.Entries.OrderByDescending(i=>i==active).ThenBy(i=>i.Completed))
        {
            bool running = active == item;
            var content = new StackPanel();
            var card = new Border {
                Padding = new Thickness(20,16,20,15), BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(13), BorderBrush = (Brush)FindResource("Line"),
                Child = content, Margin = new Thickness(0,0,0,12)
            };
            var row = new DockPanel();
            var actions = new StackPanel { Orientation=Orientation.Horizontal };
            void Add(string label,Action click,bool primary = false,bool enabled = true)
            {
                var button = new Button { Content = label, Style = (Style)FindResource(primary ? "Action" : "Outline"),
                    Padding=new Thickness(13,7,13,7), Margin=new Thickness(8,0,0,0), IsEnabled=enabled, FontSize=13 };
                button.Click += (_,_)=>click();
                actions.Children.Add(button);
            }
            if (running) Add("暂停",Pause);
            else
            {
                if (item.Completed)
                {
                    Add("打开文件夹",()=>Reveal(item.Job));
                    bool image = item.ForImage || item.Job.Variant.SafeTensors || ImageMode;
                    if (image || !item.Job.Variant.Projector)
                        Add(image ? "用于生图" : "打开模型",()=>Open(item,image),true);
                }
                else Add("继续下载",()=>Resume(item),true,active==null);
                Add("移除",()=>Remove(item));
            }
            DockPanel.SetDock(actions,Dock.Right);
            row.Children.Add(actions);
            var description = new StackPanel();
            description.Children.Add(new TextBlock { Text=item.Job.FileName,ToolTip=item.Job.Output,FontWeight=FontWeights.SemiBold,
                FontSize=15,TextTrimming=TextTrimming.CharacterEllipsis });
            var repo = item.Job.Variant.Repo;
            description.Children.Add(new TextBlock { Text = (repo.Source==ModelSource.ModelScope ? "魔搭" : "Hugging Face") +
                "   /   " + repo.Id + "   ·   " + item.Job.Variant.Quant, Margin=new Thickness(0,5,0,0), FontSize=12,
                TextTrimming=TextTrimming.CharacterEllipsis,Foreground=(Brush)FindResource("Quiet") });
            row.Children.Add(description);
            content.Children.Add(row);
            if (!item.Completed)
            {
                var bar = new ProgressBar { Style=(Style)FindResource("ProgressLine"), Margin=new Thickness(0,16,0,0),
                    Value=item.Total > 0 ? Math.Clamp(100d*item.Bytes/item.Total,0,100) : 0 };
                content.Children.Add(bar);
                if (running) activeBar = bar;
            }
            var status = new TextBlock {
                Text=item.Problem ?? (running ? "准备下载…" : item.Completed ? "已完成   ·   " + FileSize(item.Total) +
                    (item.Job.Variant.VerifiedSource ? "   ·   SHA-256 校验通过" : "   ·   已检查长度与索引，仓库摘要不全") +
                    (item.Job.Variant.Expected > 1 ? $"   ·   已合并 {item.Job.Variant.Expected} 片" : "") :
                    $"已暂停   ·   可续传 {FileSize(item.Bytes)} / {FileSize(item.Total)}"),
                Style=(Style)FindResource("Hint"), Margin=new Thickness(0,9,0,0), Foreground=item.Problem != null ?
                    Brushes.Sienna : item.Completed ? (Brush)new BrushConverter().ConvertFromString("#16735D")! : (Brush)FindResource("Quiet") };
            if (running) activeText = status;
            content.Children.Add(status);
            content.Children.Add(new TextBlock { Text=DisplayPath(item.Job.Output),ToolTip=item.Job.Output,FontSize=12,
                Margin=new Thickness(0,4,0,0),TextTrimming=TextTrimming.CharacterEllipsis,Foreground=(Brush)FindResource("Quiet") });
            JobList.Children.Add(card);
        }
    }

    private async void Open(DownloadEntry item,bool image)
    {
        if (!File.Exists(item.Job.Output)) { Notify("找不到这份文件，可能已移动或删除。"); return; }
        if (image) { OpenPicture?.Invoke(item.Job.Output,item.Job.Variant); return; }
        if (CanOpen?.Invoke() == false) { Notify("请先结束推理并关闭 API 服务，再更换模型。"); return; }
        if (OpenModel != null) await OpenModel(item.Job.Output);
    }
    private void Reveal(DownloadJob job)
    {
        try
        {
            if (!Directory.Exists(job.Folder)) throw new DirectoryNotFoundException("下载目录不存在。");
            Process.Start(new ProcessStartInfo(job.Folder) { UseShellExecute = true, Verb = "open" });
        }
        catch (Exception e) { Notify(Error(e)); }
    }
    private void Remove(DownloadEntry item)
    {
        if (active == item) return;
        if (!item.Completed)
        {
            if (MessageBox.Show(Window.GetWindow(this),"移除下载任务并删除未完成的临时数据？已下载完成的模型会保留。",
                "移除任务",MessageBoxButton.OKCancel,MessageBoxImage.Question,MessageBoxResult.Cancel) != MessageBoxResult.OK) return;
            try { item.Job.DiscardPartial(); }
            catch (Exception e) { Notify(Error(e)); return; }
        }
        state.Entries.Remove(item);
        SaveState();
        RenderJobs();
        if (state.Entries.Count == 0 && active == null) Badge?.Invoke("");
    }

    internal void Shutdown()
    {
        queryRequest?.Cancel();
        directoryRequest?.Cancel();
        transfer?.Cancel();
        hub.Dispose();
    }
}
