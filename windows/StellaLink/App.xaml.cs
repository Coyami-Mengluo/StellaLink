using System.IO;
using System.Windows;

namespace StellaLink;

public partial class App : Application
{
    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        var window = new MainWindow();
        MainWindow = window;
        window.Show();
        var model = e.Args.FirstOrDefault(a => a.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase));
        if (model != null && File.Exists(model)) _ = window.SelectModelAsync(model);
    }
}
