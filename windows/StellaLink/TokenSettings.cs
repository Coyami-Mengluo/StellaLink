using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;

namespace StellaLink;

public partial class MainWindow
{
    private void RememberTokens()
    {
        if (model == null || !journal.Recent.Contains(model.Path)) return;
        var old = journal.Tokens.GetValueOrDefault(model.Path) ?? new TokenSettings();
        int maximum = model.MaxContext;
        int context = int.TryParse(Context.Text, out int c) && c >= 64 && c <= maximum
            ? c : old.ForModel(maximum).Context;
        int output = int.TryParse(Limit.Text, out int n) && n >= 0 && n < context
            ? n : old.ForModel(context).Limit;
        journal.Tokens[model.Path] = new(context == maximum ? 0 : context, output);
        foreach (var path in journal.Tokens.Keys.Where(p => !journal.Recent.Contains(p)).ToArray())
            journal.Tokens.Remove(path);
    }

    private void RestoreTokens()
    {
        ContextChoices.Children.Clear();
        TokenFields.IsEnabled = model != null;
        if (model == null)
        {
            Context.Clear();
            Limit.Clear();
            return;
        }
        int maximum = model.MaxContext;
        var saved = (journal.Tokens.GetValueOrDefault(model.Path) ?? new TokenSettings()).ForModel(maximum);
        Context.Text = saved.Context.ToString();
        Limit.Text = saved.Limit.ToString();
        // Offer short contexts as well as the exact GGUF limit, including non-powers of two.
        for (int n = maximum <= 4096 ? 256 : 4096; n < maximum; n *= 2)
        {
            int value = n;
            var button = new Button {
                Content = n < 1024 ? n.ToString() : $"{n/1024}K", Tag = n,
                Style = (Style)FindResource("Outline"), FontSize = 12, Padding = new Thickness(8,3,8,3),
                Margin = new Thickness(0,3,5,1), ToolTip = $"上下文 {n:N0} token"
            };
            button.Click += (_,_) => SetContext(value);
            ContextChoices.Children.Add(button);
        }
        TokenHint();
    }

    private void SetContext(int n)
    {
        Context.Text = n.ToString();
        FitOutput();
    }

    private void FitOutput()
    {
        if (model != null && int.TryParse(Context.Text, out int c) && c >= 64 && c <= model.MaxContext &&
            int.TryParse(Limit.Text, out int n) && n >= c)
            Limit.Text = (c - 1).ToString();
    }

    private void ContextCommitted(object sender, KeyboardFocusChangedEventArgs e) => FitOutput();
    private void UseMaximumClicked(object sender, RoutedEventArgs e)
    {
        if (model != null) SetContext(model.MaxContext);
    }
    private void UseRemainingClicked(object sender, RoutedEventArgs e) => Limit.Text = "0";

    private void TokenHint()
    {
        AutoContext.Visibility = Visible(model == null);
        AutoOutput.Visibility = Visible(model == null || Limit.Text == "0");
        AutoOutput.HorizontalAlignment = model == null ? HorizontalAlignment.Left : HorizontalAlignment.Right;
        ContextHint.Foreground = (Brush)FindResource("Quiet");
        if (model == null)
        {
            ContextHint.Text = "选择模型后，自动使用模型上限和剩余输出空间。";
            return;
        }
        bool valid = int.TryParse(Context.Text, out int n) && n >= 64 && n <= model.MaxContext;
        foreach (Button button in ContextChoices.Children)
            button.Background = (Brush)FindResource(valid && (int)button.Tag == n ? "Lilac" : "Field");
        if (!valid || !int.TryParse(Limit.Text, out int output) || output < 0 || output >= n)
        {
            ContextHint.Foreground = ColorBrush("#AA384B");
            ContextHint.Text = !valid ? $"上下文范围为 64 至 {model.MaxContext:N0} token。" :
                $"输出范围为 0 至 {n-1:N0}，填 0 按剩余空间生成。";
            return;
        }
        var kv = model.KvPerToken > 0 && model.KvPerToken <= long.MaxValue / n
            ? $"\n当前长度的 KV 约 {Size(model.KvPerToken*n)}。" : "";
        ContextHint.Text = $"模型上限 {model.MaxContext:N0} token。{kv}\n" +
            (output == 0 ? "输出为 0，使用扣除输入和历史后的剩余空间。" :
             $"输出最多 {output:N0} token，受剩余空间限制。") +
            (Paired ? "\n协同时还需满足手机当前的上下文上限。" : "");
    }
}
