using System.Globalization;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Threading;
using StellaLink.Core;

namespace StellaLink;

public partial class MainWindow
{
    private bool follow = true;
    private Style Theme(string key) => (Style)FindResource(key);
    private Brush Paint(string key) => (Brush)FindResource(key);

    private void RefreshChats()
    {
        HistoryList.Children.Clear();
        EmptyHistory.Visibility = Visible(journal.Chats.Count == 0);
        foreach (var saved in journal.Chats)
        {
            var row = new DockPanel { Margin = new Thickness(0, 1, 0, 3) };
            var remove = new Button
            {
                Style = Theme("IconButton"), Content = "\uE74D", ToolTip = "删除这条对话",
                FontSize = 13, Width = 28, Visibility = Visibility.Hidden
            };
            remove.Click += (_, _) =>
            {
                if (Busy || MessageBox.Show(this, "删除这条本地对话及其记录？", "删除对话",
                        MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes) return;
                journal.Chats.Remove(saved);
                Save();
                if (saved == chat) _ = SwitchChat(new Chat());
                else RefreshChats();
            };
            row.MouseEnter += (_, _) => remove.Visibility = Visibility.Visible;
            row.MouseLeave += (_, _) => remove.Visibility = Visibility.Hidden;
            DockPanel.SetDock(remove, Dock.Right);
            row.Children.Add(remove);
            var open = new Button
            {
                Content = new TextBlock { Text = saved.Title, TextTrimming = TextTrimming.CharacterEllipsis,
                    FontSize = 13, Foreground = saved == chat ? Paint("Primary") : Paint("Ink") },
                HorizontalContentAlignment = HorizontalAlignment.Stretch, ToolTip = saved.Title,
                Background = saved == chat ? Paint("Lilac") : Brushes.Transparent, Padding = new Thickness(9, 10, 7, 10)
            };
            open.Click += async (_, _) => { if (!Busy && saved != chat) await SwitchChat(saved); };
            row.Children.Add(open);
            HistoryList.Children.Add(row);
        }
        UpdateTitle();
    }

    private async void NewClicked(object sender, RoutedEventArgs e) => await SwitchChat(new Chat());
    internal async Task SwitchChat(Chat conversation)
    {
        if (Busy) return;
        using var lease = Api.Server?.TryLocal();
        if (Api.Locked && lease == null) { Warn("API 正在工作，请稍后切换对话。"); return; }
        BeginTask("正在清理上下文…");
        try
        {
            await Task.Run(runner.Reset);
        }
        catch (Exception ex)
        {
            runner.Unload();
            Warn(ex.Message);
        }
        finally
        {
            chat = conversation;
            RefreshChats();
            Messages.Children.Clear();
            Input.Clear();
            foreach (var turn in chat.Turns)
            {
                if (turn.User) ShowQuestion(turn.Text);
                else ShowReply().Update(new Reply(turn.Thought, turn.Text, true), turn.Note);
            }
            RefreshView();
            RunHint.Text = "";
            follow = true;
            ChatScroll.ScrollToEnd();
            IdleStatus();
            EndTask();
        }
    }
    private void RefreshView() => Welcome.Visibility = Visible(Messages.Children.Count == 0);
    private void ChatScrolled(object sender, ScrollChangedEventArgs e)
    {
        if (e.OriginalSource != ChatScroll) return;
        if (e.ExtentHeightChange == 0 && e.VerticalChange != 0)
            follow = e.ExtentHeight - e.ViewportHeight - e.VerticalOffset < 35;
        if (follow && e.ExtentHeightChange > 0) ChatScroll.ScrollToEnd();
        JumpButton.Visibility = Visible(!follow && ChatScroll.ScrollableHeight > 0);
    }
    private void JumpClicked(object sender, RoutedEventArgs e) { follow = true; ChatScroll.ScrollToEnd(); }
    private TextBox TextArea(string value = "") => new()
    {
        Style = Theme("Plain"), IsReadOnly = true, Text = value, Cursor = Cursors.IBeam,
        IsUndoEnabled = false, IsTabStop = false, BorderThickness = default,
        HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled
    };

    private void ShowQuestion(string text)
    {
        var content = TextArea(text);
        var bubble = new Border
        {
            CornerRadius = new CornerRadius(14,14,3,14), HorizontalAlignment = HorizontalAlignment.Right,
            Margin = new Thickness(40,4,0,23), Background = Paint("Lilac"), Padding = new Thickness(15,10,15,11),
            Child = content
        };
        Messages.Children.Add(bubble);
        RefreshView();
    }

    internal sealed class AnswerBlock(TextBox body, TextBox thought, Expander folding, TextBlock footer, Button copy)
    {
        private bool? previous;
        internal void Update(Reply value, string? note = null)
        {
            bool reasoning = value.Thought != null && !value.Complete;
            if (reasoning != previous) folding.IsExpanded = reasoning;
            previous = reasoning;
            folding.Visibility = Visible(value.Thought != null);
            folding.Header = reasoning ? "思考中" : "思考过程";
            SetText(thought, value.Thought ?? "");
            SetText(body, value.Body);
            body.Visibility = Visible(value.Body.Length > 0);
            copy.Visibility = Visible(value.Body.Length > 0);
            footer.Text = note ?? "";
        }
        private static void SetText(TextBox box, string text)
        {
            if (box.Text == text) return;
            if (text.StartsWith(box.Text, StringComparison.Ordinal)) box.AppendText(text[box.Text.Length..]);
            else box.Text = text;
        }
    }

    private AnswerBlock ShowReply()
    {
        var panel = new StackPanel { Margin = new Thickness(0, 0, 0, 27) };
        var head = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0,0,0,9) };
        head.Children.Add(new Image { Source = (ImageSource)FindResource("Brand"), Width = 24, Height = 24, Margin = new Thickness(0,0,9,0) });
        head.Children.Add(new TextBlock { Text = "StellaLink", FontWeight = FontWeights.SemiBold, FontSize = 15 });
        panel.Children.Add(head);
        var body = TextArea();
        var thought = TextArea();
        thought.Foreground = Paint("Quiet");
        thought.FontSize = 14;
        thought.Margin = new Thickness(8,5,0,4);
        var fold = new Expander { Header = "思考中", Foreground = Paint("Quiet"), Content = thought,
            Visibility = Visibility.Collapsed, Margin = new Thickness(0,0,0,9), FontSize = 13 };
        panel.Children.Add(fold);
        panel.Children.Add(body);
        var row = new DockPanel { Margin = new Thickness(0,9,0,0) };
        var footer = new TextBlock { Style = Theme("Hint"), Text = "准备中…" };
        var copy = new Button { Style = Theme("IconButton"), Content = "\uE8C8", ToolTip = "复制回答",
            Height = 25, FontSize = 14, Visibility = Visibility.Collapsed };
        copy.Click += (_, _) =>
        {
            try { Clipboard.SetText(body.Text); RunHint.Text = "已复制回答"; }
            catch { Warn("暂时无法写入剪贴板，请重试"); }
        };
        DockPanel.SetDock(copy, Dock.Right);
        row.Children.Add(copy);
        row.Children.Add(footer);
        panel.Children.Add(row);
        Messages.Children.Add(panel);
        return new AnswerBlock(body, thought, fold, footer, copy);
    }

    private static int Number(TextBox box, int low, int high, string label)
    {
        if (int.TryParse(box.Text.Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out int n) && n >= low && n <= high)
            return n;
        box.Focus(); box.SelectAll();
        throw new ArgumentException($"{label}请填写 {low} 至 {high} 的整数");
    }
    private static string DeviceLabel(string device)
    {
        var api = device.StartsWith("CUDA", StringComparison.Ordinal) ? "CUDA" :
            device.StartsWith("Vulkan", StringComparison.Ordinal) ? "Vulkan" : "CPU";
        var label = api != "CPU" && device.Contains("+ CPU") ? api + " + CPU" : api;
        return device.Contains("· llama.cpp ·") ? label + " · llama.cpp" : label;
    }
    private void DisplayRoute(Route route)
    {
        Backend.Text = route.Device + $"\n电脑权重 {Size(route.Weights)}  ·  KV 上限 {Size(route.Kv)}";
        Allocation.Visibility = Visible(route.Memory != null);
        if (route.Memory is MemoryPlan m)
        {
            GridLength Share(long bytes) => new((double)bytes / Math.Max(1,route.Weights),GridUnitType.Star);
            GpuShare.Width = Share(m.GpuWeights);
            RamShare.Width = Share(m.RamWeights + m.ExpertBytes);
            FileShare.Width = Share(m.FileWeights - m.ExpertBytes);
            string api = route.Device.StartsWith("CUDA",StringComparison.Ordinal) ? "CUDA" : "Vulkan";
            ComputeLayers.Text = m.GpuLayers==0 ? $"计算分配   CPU {m.CpuLayers} 层" :
                $"计算分配   {api} {m.GpuLayers} 层  ·  CPU {m.CpuLayers} 层";
            GpuAmount.Text = $"显存   {Size(m.GpuWeights)}";
            RamAmount.Text = $"内存   {Size(m.RamWeights + m.ExpertBytes)}";
            FileAmount.Text = $"按需读取   {Size(m.FileWeights - m.ExpertBytes)}";
            Capacity.Text = (m.GpuExpertCapacity>0 ? $"显存专家 {Size(m.GpuExpertBytes)} / {Size(m.GpuExpertCapacity)}\n" : "") +
                (m.ExpertLimit>0 ? $"内存专家 {Size(m.ExpertBytes)} / {Size(m.ExpertLimit)}\n" : "") +
                $"内存预算 {Size(m.RamLimit)}，预留 {Size(m.Reserved - m.ExpertLimit)}" +
                (m.GpuKv>0 ? $"\n显存 KV  {Size(m.ActiveGpuKv)}" +
                    (m.ActiveGpuKv<m.GpuKv ? $"  ·  完整上下文需 {Size(m.GpuKv)}" : "") : "") +
                (m.RamKv+m.DiskKv>0 ? $"\nCPU 侧 KV  内存 {Size(m.RamKv)}  ·  磁盘 {Size(m.DiskKv)}" : "") +
                (m.DiskKv>0 ? $"\n临时文件已用 {Size(m.DiskAllocated)}" : "");
        }
        var label = DeviceLabel(route.Device);
        bool gpu = !label.StartsWith("CPU", StringComparison.Ordinal);
        if (route.Other != "")
        {
            RemoteStatus.Text = $"手机已验证  ·  {route.Other}  ·  权重 {Size(route.OtherWeights)}\n手机 KV 上限 {Size(route.OtherKv)}";
            Status(label + "  +  手机 " + route.Other, "#219C8D", Backend.Text + "\n" + RemoteStatus.Text);
        }
        else Status(label,
            gpu ? "#259F83" : "#9180DE", Backend.Text);
        if (PreferGpu && (!gpu || route.Device.Contains("回退原因", StringComparison.Ordinal)))
            DeviceHint.Text = route.Device.Contains("回退原因", StringComparison.Ordinal) ? route.Device :
                !Llama && model?.Architecture == 12 ? "Qwen4 当前使用 CPU。" : "此模型的当前配置使用 CPU。";
    }
    private void ClosedLink()
    {
        if (Paired) Status("等待协同", "#9285D3", "下次发送消息时重新连接");
    }

    private async void ProbeClicked(object sender, RoutedEventArgs e) => await RunAsync(true);
    private async void SendClicked(object sender, RoutedEventArgs e)
    {
        if (Busy) { Stop(); return; }
        await RunAsync(false);
    }

    private ApiTarget ReadTarget()
    {
        var info = model ?? throw new ArgumentException("请先打开一个本地模型。");
        int context = Number(Context, 64, info.MaxContext, "上下文");
        var options = new InferenceOptions(context, Number(Threads, 1, ProcessorLimit, "线程数"),
            !Llama && info.Experts > 0 ? (AutoExperts.IsChecked==true ? -1 : Number(Cache, 0, 65536, "专家缓存")) : 0,
            Llama ? KvPolicy.Memory : SelectedKv,
            Paired ? (int)Cut.Value : 0, PreferGpu:PreferGpu, Backend:SelectedGpu,
            VramMiB:VramPanel.Visibility == Visibility.Visible ? Number(Vram,0,1048576,"显存预算") : 0,
            Engine:Llama ? InferenceEngine.LlamaCpp : InferenceEngine.StellaLink,
            RamMiB:Number(Ram,0,4194304,"内存预算"), CudaAllLayers:CudaAllLayers.IsChecked==true);
        if (options.RamMiB is > 0 and < 320) throw new ArgumentException("内存预算请填 0 或至少 320 MiB");
        if (!float.TryParse(Temperature.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var temperature)
            || !float.IsFinite(temperature) || temperature is < 0 or > 2)
            throw new ArgumentException("温度请填写 0 至 2 之间的数字");
        var sample = new Sampling(Number(Limit, 0, context - 1, "输出上限"), temperature, Seed:(uint)Random.Shared.Next());
        var phone = Paired ? new PhoneEndpoint(PhoneUrl.Text, Pin.Text, PhoneKey.Password) : null;
        return new ApiTarget(info,options,sample,phone);
    }

    internal async Task RunAsync(bool probe)
    {
        if (Busy) return;
        var info = model;
        if (info == null)
        {
            Warn("先选择一个本地 GGUF 文件，输入的内容会保留。");
            return;
        }
        var text = Input.Text.Trim();
        if (!probe && text.Length == 0) return;
        InferenceOptions options;
        PhoneEndpoint? phone;
        Sampling sample;
        bool thinking = info.CanThink && Thinking.IsChecked == true;
        try
        {
            var settings = ReadTarget();
            options = settings.Options;
            sample = settings.Sampling;
            phone = settings.Phone;
        }
        catch (ArgumentException ex)
        {
            ShowOptions(true);
            Warn(ex.Message);
            return;
        }
        using var lease = Api.Server?.TryLocal();
        if (Api.Locked && lease == null) { Warn("API 正在工作，请稍后重试。"); return; }
        var operation = BeginTask(probe ? "正在验证…" : "准备模型…");
        var token = operation.Token;
        AnswerBlock? reply = null;
        int originalRows = Messages.Children.Count;
        var turns = new List<Turn>(chat.Turns);
        if (!probe)
        {
            turns.Add(new Turn(true, text));
            Input.Clear();
            ShowQuestion(text);
            reply = ShowReply();
            follow = true;
            ChatScroll.ScrollToEnd();
        }
        if (phone != null) RemoteStatus.Text = "正在准备连接…";
        var gate = new object();
        var raw = new StringBuilder();
        Chunk? part = null;
        bool dirty = false;
        var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(55) };
        void Stage(string stage) => Dispatcher.BeginInvoke(() =>
        {
            if (operation != task || token.IsCancellationRequested) return;
            RunHint.Text = stage;
            if (probe) RemoteStatus.Text = stage;
        }, DispatcherPriority.DataBind);
        void RouteReady(Route route) => Dispatcher.BeginInvoke(() =>
        {
            if (operation == task) DisplayRoute(route);
        }, DispatcherPriority.DataBind);
        void Emit(Chunk c)
        {
            lock (gate) { raw.Append(c.Text); part = c; dirty = true; }
        }
        void Tick()
        {
            string content;
            Chunk delta;
            lock (gate)
            {
                if (!dirty || part == null || token.IsCancellationRequested) return;
                delta = part;
                content = raw.ToString();
                dirty = false;
            }
            RunHint.Text = delta.Generated == 0 ? $"处理输入  {delta.Processed}/{delta.Prompt}" :
                delta.Generated == 1 ? "已生成首字" : $"{delta.Generated} token  ·  {delta.TokensPerSecond:F1} token/s";
            reply?.Update(Reply.Parse(content, thinking, true), delta.Generated == 0 ? "读取上下文…" : "正在生成…");
            if (follow) ChatScroll.ScrollToEnd();
        }
        timer.Tick += (_, _) => Tick();
        timer.Start();
        string note = "";
        try
        {
            var result = await Task.Run(() =>
            {
                var input = probe ? null : Prompt.Encode(info, turns, thinking);
                return runner.Execute(info, options, phone, input, sample, Stage, RouteReady, Emit, token);
            }, token);
            DisplayRoute(result.Route);
            if (result.Usage is Usage usage)
            {
                note = (usage.Cancelled ? "已停止  ·  " : usage.Ended ? "" :
                    usage.Prompt + usage.Generated >= options.Context ? "上下文已满  ·  " : "达到输出上限  ·  ") +
                    (Llama ? "llama.cpp" : "StellaLink") + $"  ·  {usage.Generated} token";
                if (usage.Generated > 0) note += $"  ·  首字 {usage.FirstMs/1000:F2} s";
                if (usage.Generated > 1) note += $"  ·  {usage.TokensPerSecond:F1} token/s";
                if (usage.GpuExpertCalls > 0)
                    note += $"  ·  显存命中 {100.0*usage.GpuExpertHits/usage.GpuExpertCalls:F0}%  ·  累计调入 {Size(usage.ExpertUploadBytes)}";
                else if (usage.LayerUploadBytes > 0) note += $"  ·  累计调入 {Size(usage.LayerUploadBytes)}";
                else if (usage.ExpertCalls > 0) note += $"  ·  专家命中 {100.0*usage.ExpertHits/usage.ExpertCalls:F0}%";
                if (result.ExchangedBatches > 0) note += $"  ·  协同 {Size(result.WireBytes)}";
                RunHint.Text = usage.Cancelled ? "已停止" : $"上下文 {usage.Prompt+usage.Generated:N0} / {options.Context:N0}";
                if (!usage.Cancelled && raw.Length == 0) Warn("模型已结束，未生成可显示的内容。");
            }
            else
            {
                RemoteStatus.Text += "\n测试向量往返成功，可发送消息。";
                RunHint.Text = "连接验证通过";
            }
        }
        catch (Exception e)
        {
            bool cancelled = token.IsCancellationRequested;
            note = cancelled ? "已停止" : "生成中断";
            RunHint.Text = note;
            if (!cancelled) Warn(e.Message);
            if (phone != null) RemoteStatus.Text = cancelled ? "已取消" : "本轮协同未完成";
            IdleStatus();
            ClosedLink();
        }
        finally
        {
            timer.Stop();
            if (!probe && reply != null)
            {
                var final = Reply.Parse(raw.ToString(), thinking, false);
                if (!string.IsNullOrWhiteSpace(final.Body) || !string.IsNullOrWhiteSpace(final.Thought))
                {
                    if (!final.Complete && final.Body == "") note = "思考尚未结束  ·  " + note;
                    reply.Update(final, note);
                    chat.Model = info.Name;
                    chat.Turns.Add(new Turn(true,text));
                    chat.Turns.Add(new Turn(false,final.Body,final.Thought,note));
                    journal.Chats.Remove(chat);
                    journal.Chats.Insert(0, chat);
                    RefreshChats();
                    Save();
                }
                else
                {
                    while (Messages.Children.Count > originalRows) Messages.Children.RemoveAt(originalRows);
                    if (string.IsNullOrEmpty(Input.Text)) Input.Text = text;
                    RefreshView();
                }
                if (follow) ChatScroll.ScrollToEnd();
            }
            EndTask();
        }
    }
}
