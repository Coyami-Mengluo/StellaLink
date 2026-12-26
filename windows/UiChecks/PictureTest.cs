using System.IO;
using System.Windows;
using System.Windows.Media.Imaging;
using StellaLink;
using StellaLink.Core;

internal static partial class Program
{
    // Run the worker shipped in a portable build, including on machines without CUDA.
    private static async Task ImageDeviceTest(string path, string name)
    {
        if (!Enum.TryParse<ImageDevice>(name, true, out var device) || device == ImageDevice.Auto)
            throw new ArgumentException("Expected Cuda, Vulkan or Cpu");
        var image = new ImageRunner();
        var job = new ImageJob(ImagePreset.All.Single(p => p.Key == "sd"),
            new Dictionary<ImageSlot,string> { [ImageSlot.Main] = Path.GetFullPath(path) },
            "illustration of a red fox on a green hill, starry sky", Device: device,
            Width: 256, Height: 256, Steps: 3, Seed: 42);
        using var limit = new CancellationTokenSource(TimeSpan.FromMinutes(10));
        var result = await image.GenerateAsync(job,null,limit.Token);
        Check(result.Backend.Equals(device.ToString(),StringComparison.OrdinalIgnoreCase) &&
              result.Rgb.Length == 256*256*3 && result.Rgb.Distinct().Count() > 80 && result.Seed == 42,
              $"explicit {result.Backend} image, {result.Duration.TotalSeconds:F1} seconds");
    }

    private static async Task ImageHubTest(string folder)
    {
        Directory.CreateDirectory(folder);
        var profile = Path.Combine(folder,Guid.NewGuid().ToString("N"));
        var win = new MainWindow(profile);
        Click(win.PictureLaunch);
        Click(win.Pictures.FindModel);
        var hub = win.Browser;
        Check(hub.ImageKind.IsChecked==true && hub.OnlyGguf.IsChecked==false, "image hub lists both file formats");
        hub.SetFolder(Path.Combine(profile,"生图下载"));
        hub.Query.Text="https://huggingface.co/stabilityai/sd-turbo";
        await hub.SearchAsync();
        Check(hub.Files.Items.Count>=6,"real SD Turbo repository  " + hub.NoFiles.Text + " " + hub.NoRepos.Text);
        hub.QuantFilter.Text="vae/diffusion_pytorch_model.fp16.";
        Check(hub.Files.Items.Count==1,"select a specific component using its repository path");
        hub.Files.SelectedIndex=0;
        Check(hub.Download.IsEnabled, "component selection enables download");
        await Capture(win,Path.Combine(folder,"images-hub.png"));
        Click(hub.Download);
        await hub.Running.WaitAsync(TimeSpan.FromMinutes(8));
        var item=hub.Entries.Single();
        Check(item.Completed && item.ForImage && item.Job.Variant.SafeTensors &&
            item.Job.FileName=="vae-diffusion_pytorch_model.fp16.safetensors",
            "model verified, no text-model import  " + item.Problem);
        await using(var file=File.OpenRead(item.Job.Output))
        {
            var hash=Convert.ToHexString(await System.Security.Cryptography.SHA256.HashDataAsync(file));
            Check(hash=="3E4C08995484EE61270175E9E7A072B66A6E4EEB5F0C266667FE1F45B90DAF9A","published VAE hash matches");
        }
        await Capture(win,Path.Combine(folder,"images-downloaded.png"),900,570);
        Click(hub.GoBack);
        Check(win.Pictures.Visibility==Visibility.Visible,"return from hub to image controls");
        win.Close();
    }

    private static async Task PictureTest(string path, string folder, string? modules)
    {
        Directory.CreateDirectory(folder);
        string profile = Path.Combine(folder,Guid.NewGuid().ToString("N"));
        string root = Path.GetDirectoryName(Path.GetFullPath(path))!;
        var win = new MainWindow(profile, imageDir:modules);
        var panel = win.Pictures;
        await Capture(win,Path.Combine(folder,"home.png"));
        Click(win.PictureLaunch);
        await Capture(win,Path.Combine(folder,"pictures-empty.png"));
        Check(panel.Visibility == Visibility.Visible && !panel.Save.IsEnabled, "picture studio starts without a model and preview");
        Click(panel.FindModel);
        Check(win.Browser.ImageKind.IsChecked==true && win.Browser.OnlyGguf.IsChecked==false,"open image search from studio");
        Click(win.Browser.GoBack);
        Check(panel.Visibility == Visibility.Visible,"back to image studio");
        await panel.RenderAsync();
        Check(panel.Error.Text.Contains("画面描述") && !panel.Running, "empty input rejected");
        const string prompt = "a small red fox sitting on a grassy hill, stars at night, watercolor illustration";
        panel.Prompt.Text = prompt;
        panel.Negative.Text = "blur";
        panel.Seed.Text = "42";
        panel.PixelsX.Text = "513";
        panel.SetFile(ImageSlot.Main, path);
        await panel.RenderAsync();
        Check(panel.Error.Text.Contains("16") && !panel.Running, "misaligned size rejected");
        panel.PixelsX.Text = "512";
        panel.Steps.Text = "16";
        panel.Auto.IsChecked = true;
        var running = panel.RenderAsync();
        await Task.Delay(450);
        await Capture(win,Path.Combine(folder,"pictures-busy.png"),900,570);
        Check(panel.Running && !panel.Options.IsEnabled && !panel.BackButton.IsEnabled, "busy form locked until result " + panel.Error.Text);
        await running;
        Check(panel.Error.Text.Length == 0 && panel.Detail.Text.StartsWith("CUDA") && panel.Save.IsEnabled,
            "automatic GPU selection  " + panel.Detail.Text + panel.Error.Text);
        string png = Path.Combine(folder,"StellaLink-Windows-SD15.png");
        panel.SavePng(png);
        await Capture(win,Path.Combine(folder,"pictures-sd.png"));
        ValidatePng(png);
        var sentinel = Path.Combine(profile, "keep.gguf");
        File.WriteAllText(sentinel, "keep");
        bool protectedFile = false;
        try { panel.SavePng(sentinel); }
        catch (ArgumentException) { protectedFile = File.ReadAllText(sentinel) == "keep"; }
        Check(protectedFile, "saving a picture cannot overwrite model files");
        var old = panel.Output.Source;
        panel.Seed.Clear();
        Click(panel.Reuse);
        Check(panel.Seed.Text == "42", "reuse actual seed");
        panel.Steps.Text = "100";
        var stop = panel.RenderAsync();
        await Task.Delay(600);
        Click(panel.RenderButton);
        await stop.WaitAsync(TimeSpan.FromSeconds(12));
        Check(!panel.Running && panel.Status.Text.Contains("停止") && old == panel.Output.Source,
            "cancel owned process, preserve last preview");
        var invalid = Path.Combine(profile,"invalid.safetensors");
        File.WriteAllBytes(invalid, new byte[100]);
        panel.SetFile(ImageSlot.Main,invalid);
        await panel.RenderAsync();
        Check(panel.Error.Text.Contains("SafeTensors") && old == panel.Output.Source, "invalid weights rejected before native load");
        panel.SetFile(ImageSlot.Main,path);
        foreach (var preset in ImagePreset.All)
        {
            panel.SelectPreset(preset);
            Check(preset.Required.All(panel.AvailableSlots.Contains), "picker components  " + preset.Key);
        }
        panel.SelectPreset(ImagePreset.All.Single(p => p.Key=="turbo-unet"));
        panel.SetFile(ImageSlot.Main,Path.Combine(root,"unet","diffusion_pytorch_model.fp16.safetensors"));
        panel.SetFile(ImageSlot.ClipL,Path.Combine(root,"text_encoder","model.fp16.safetensors"));
        await panel.RenderAsync();
        Check(panel.Error.Text.Contains("VAE"),"missing required component identified");
        panel.SetFile(ImageSlot.Vae,Path.Combine(root,"vae","diffusion_pytorch_model.fp16.safetensors"));
        panel.Negative.Clear();
        panel.Cuda.IsChecked = true;
        panel.Prompt.Text = "watercolor landscape painting of a red fox sitting in a field of wildflowers, forest and mountains at dusk, blue sky, detailed, vibrant colors";
        await panel.RenderAsync();
        Check(panel.Error.Text.Length==0 && panel.Detail.Text.StartsWith("CUDA") && panel.Output.Source != old,
            "real split U-Net, CLIP and VAE  " + panel.Detail.Text + panel.Error.Text);
        png = Path.Combine(folder,"StellaLink-Windows-Turbo.png");
        panel.SavePng(png);
        ValidatePng(png);
        await Capture(win,Path.Combine(folder,"pictures-turbo.png"));
        panel.More.IsExpanded = true;
        panel.InputsScroll.ScrollToEnd();
        await Capture(win,Path.Combine(folder,"pictures-compact.png"),900,570);
        Click(panel.BackButton);
        Check(panel.Visibility == Visibility.Collapsed, "return to chat");
        win.Close();
        var restored = new MainWindow(profile,imageDir:modules);
        Click(restored.PictureLaunch);
        Check(restored.Pictures.Cuda.IsChecked == true && restored.Pictures.FamilyText.Text.Contains("Turbo") &&
            restored.Pictures.Prompt.Text == "" && restored.Pictures.ModelText.Text.EndsWith("safetensors"),
            "remember device and file choices without retaining prompts");
        restored.Close();

        static void ValidatePng(string file)
        {
            using var s = File.OpenRead(file);
            var frame = BitmapFrame.Create(s,BitmapCreateOptions.None,BitmapCacheOption.OnLoad);
            Check(frame.PixelWidth == 512 && frame.PixelHeight == 512 && s.Length > 8192,
                "saved PNG decodes at requested resolution");
            int stride = (frame.PixelWidth * frame.Format.BitsPerPixel + 7) / 8;
            var pixels = new byte[stride * frame.PixelHeight];
            frame.CopyPixels(pixels,stride,0);
            Check(pixels.Distinct().Count() > 80, "nonblank output");
        }
    }
}
