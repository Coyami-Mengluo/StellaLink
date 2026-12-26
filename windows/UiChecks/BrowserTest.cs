using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Threading;
using StellaLink;
using StellaLink.Core;

internal static partial class Program
{
    private static void Click(Button button)
    {
        if (!button.IsEnabled) throw new InvalidOperationException("Disabled: " + button.Name);
        button.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
    }

    private static async Task BrowserTest(string folder,string tiny)
    {
        folder = Path.GetFullPath(folder);
        Directory.CreateDirectory(folder);
        var profile = Path.Combine(folder,Guid.NewGuid().ToString("N"));
        string location = Path.Combine(profile,"测试模型");
        var win = new MainWindow(profile);
        Click(win.WelcomeDownload);
        var browser = win.Browser;
        Check(browser.Visibility == Visibility.Visible && !browser.Download.IsEnabled, "open hub on welcome screen");
        await Capture(win,Path.Combine(folder,"browse-empty.png"));
        browser.Query.Text = "Qwen3-0.6B";
        await browser.SearchAsync();
        Check(browser.Repositories.Items.Count > 0, "repository search through WPF");
        await Capture(win,Path.Combine(folder,"browse-results.png"));
        var alternate = browser.Repositories.Items.Cast<object>().FirstOrDefault(row =>
            row.ToString()!.Contains("unsloth/Qwen3-0.6B-GGUF",StringComparison.OrdinalIgnoreCase));
        if (alternate != null)
        {
            browser.Repositories.SelectedItem = alternate;
            using var limit=new CancellationTokenSource(TimeSpan.FromSeconds(60));
            while (browser.Files.Items.Count==0 && browser.NoFiles.Text.Contains("正在读取"))
                await Task.Delay(20,limit.Token);
            if (browser.Files.Items.Count>1)
            {
                var q4=browser.Files.Items.Cast<object>().FirstOrDefault(row=>row.ToString()!.Contains("Q4_K_M"));
                browser.Files.SelectedItem=q4??browser.Files.Items[1];
                Check(browser.Download.IsEnabled,"browse and select a quantization from multiple choices");
                await Capture(win,Path.Combine(folder,"browse-quant.png"));
            }
        }
        browser.SetFolder(location);
        if (browser.Files.Items.Count != 1 || !browser.Files.Items[0].ToString()!.Contains("Qwen/Qwen3-0.6B-GGUF"))
        {
            browser.Query.Text = "Qwen/Qwen3-0.6B-GGUF";
            await browser.SearchAsync();
        }
        Check(browser.Files.Items.Count == 1, "load official GGUF choices " + browser.NoFiles.Text);
        browser.QuantFilter.Text = "q4";
        Check(browser.Files.Items.Count == 0 && !browser.Download.IsEnabled, "empty quant filter disables download");
        browser.QuantFilter.Text = "q8";
        browser.Files.SelectedIndex = 0;
        Check(browser.Download.IsEnabled && browser.Summary.Text.Contains("Q8_0"),"select Q8_0 by quant name");
        await Capture(win,Path.Combine(folder,"browse-compact.png"),900,570);
        Click(browser.Download);
        using var deadline = new CancellationTokenSource(TimeSpan.FromMinutes(14));
        while (browser.Downloading && browser.Entries[0].Bytes < 72L*1024*1024)
            await Task.Delay(110,deadline.Token);
        Console.WriteLine(browser.Entries[0].Problem);
        Check(browser.Downloading, "live four-connection transfer makes progress");
        await Capture(win,Path.Combine(folder,"downloading.png"));
        Click(browser.GoBack);
        Check(browser.Visibility==Visibility.Collapsed && browser.Downloading && win.RailProgress.Text.Length > 0,
            "background download remains visible in chat");
        await Capture(win,Path.Combine(folder,"download-chat.png"));
        win.Close();
        await browser.Running.WaitAsync(deadline.Token);
        Check(browser.Entries[0].Bytes>0 && browser.Entries[0].Bytes%(16<<20)==0,
            "paused Windows download reports only saved ranges");
        await Dispatcher.Yield(DispatcherPriority.ApplicationIdle);
        await ResumeChecked(folder,tiny,profile);
    }

    private static async Task ResumeChecked(string folder,string tiny,string profile)
    {
        using var deadline = new CancellationTokenSource(TimeSpan.FromMinutes(14));
        string location = Path.GetFullPath(Path.Combine(profile,"测试模型"));
        var restored = new MainWindow(profile);
        Click(restored.DownloadModel);
        var resumed = restored.Browser;
        Console.WriteLine($"restored {resumed.Entries.Count}, jobs {resumed.Transfers.IsChecked}, {resumed.NoticeText.Text}");
        Check(resumed.Entries.Count==1 && !resumed.Downloading && resumed.Transfers.IsChecked==true &&
            !resumed.Entries[0].Completed && resumed.Entries[0].Bytes>0 &&
            resumed.Entries[0].Job.Folder==location, "exit pauses and relaunch restores task without network");
        await Capture(restored,Path.Combine(folder,"paused.png"));
        resumed.Resume(resumed.Entries[0]);
        await resumed.Running.WaitAsync(deadline.Token);
        var entry = resumed.Entries[0];
        Console.WriteLine(entry.Problem);
        Check(entry.Completed && File.Exists(entry.Job.Output) && Directory.GetFiles(location).Length == 1,
            "resume to one real GGUF, verified, no temporary files");
        await Capture(restored,Path.Combine(folder,"completed.png"));
        var card=(StackPanel)((Border)resumed.JobList.Children[0]).Child;
        var menu=(StackPanel)((DockPanel)card.Children[0]).Children[0];
        Click((Button)menu.Children[1]);
        while (!restored.Settings.IsEnabled) await Task.Delay(20, deadline.Token);
        Check(resumed.Visibility==Visibility.Collapsed && restored.ModelName.Text.Contains("Qwen3-0.6B") &&
              restored.Context.Text=="40960" && restored.Limit.Text=="0","open completed GGUF and follow its context");
        restored.Limit.Text="36";
        restored.Temperature.Text="0";
        restored.Input.Text="中国的首都是哪里？只回答城市名。";
        await restored.RunAsync(false);
        Check(new HistoryStore(profile).Read().Chats.Single().Turns.Last().Text.Contains("北京"),
            "downloaded model generates a Chinese answer");
        await Capture(restored,Path.Combine(folder,"download-chat-done.png"));
        restored.Context.Text="12288";
        await restored.SelectModelAsync(Path.Combine(tiny,"stories15M-q8_0.gguf"));
        Check(restored.Context.Text=="128" && restored.Limit.Text=="0" && restored.ContextChoices.Children.Count==0,
            "3-part merged model uses exact 128-token limit");
        restored.Context.Text="100";
        await Capture(restored,Path.Combine(folder,"short-model.png"));
        await restored.SelectModelAsync(Path.Combine(tiny,"stories260K.gguf"));
        Check(restored.Context.Text=="2048" && restored.Limit.Text=="0","llama.cpp model uses 2,048-token limit");
        await restored.SelectModelAsync(entry.Job.Output);
        Check(restored.Context.Text=="12288" && restored.Limit.Text=="36","restores Qwen custom settings on return");
        restored.Close();
        var third = new MainWindow(profile);
        await third.SelectModelAsync(Path.Combine(tiny,"stories15M-q8_0.gguf"));
        Check(third.Context.Text=="100" && third.Limit.Text=="0","short context survives restart independently");
        Click(third.UseMaximum);
        Check(third.Context.Text=="128", "restore exact nonstandard model limit");
        third.Close();
    }
}
