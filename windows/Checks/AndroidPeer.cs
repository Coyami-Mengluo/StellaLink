using System.Diagnostics;
using StellaLink.Core;

/// <summary>Opt-in test runner. ADB carries an ephemeral test pairing only.
/// All inference traffic travels over the physical LAN with production TLS.</summary>
internal static class AndroidPeer
{
    internal static async Task Run(string[] args, int start, int calls, bool gpu, Action<PhoneEndpoint> run)
    {
        if (start + 3 >= args.Length || !int.TryParse(args[start+3], out int port) || port is < 1 or > 65535)
            throw new ArgumentException("--phone <adb.exe> <device serial> <ADB server port> [--phone-gpu]");
        var adb = new ProcessStartInfo(args[start+1])
        {
            UseShellExecute=false, CreateNoWindow=true, RedirectStandardOutput=true
        };
        foreach (string arg in new[]{"-P",port.ToString(),"-s",args[start+2],"shell","am","instrument","-w","-r",
            "-e","peer","windows","-e","device",gpu?"gpu":"cpu","-e","tool_fixture","yes",
            "-e","exchanges",calls.ToString(),"-e","class","io.stellalink.app.LayerPhoneTest",
            "io.stellalink.app.tooltest.test/androidx.test.runner.AndroidJUnitRunner"})
            adb.ArgumentList.Add(arg);
        using var process = Process.Start(adb) ?? throw new IOException("Cannot start ADB");
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(3));
        bool connected = false, passed = false;
        const string record = "INSTRUMENTATION_STATUS: test_pair=";
        while (await process.StandardOutput.ReadLineAsync(timeout.Token) is string line)
        {
            if (line.StartsWith(record, StringComparison.Ordinal))
            {
                string[] fields = line[record.Length..].Split(' ');
                if (connected || fields.Length != 3) throw new InvalidDataException("Unexpected test pairing");
                connected = true;
                run(new PhoneEndpoint(fields[0],fields[1],fields[2]));
            }
            else if (line.StartsWith("OK (1 test)",StringComparison.Ordinal)) passed = true;
            else if ((line.StartsWith("INSTRUMENTATION_STATUS: stack=") ||
                line.StartsWith("INSTRUMENTATION_STATUS: phase=") ||
                line.StartsWith("INSTRUMENTATION_RESULT: shortMsg=")) && !line.Contains("sk-sl-"))
                Console.WriteLine(line);
        }
        await process.WaitForExitAsync(timeout.Token);
        if (!connected || !passed || process.ExitCode != 0) throw new Exception("Android worker test not completed");
        Console.WriteLine("PASS Android verified external LAN operations and stopped the listener");
    }
}
