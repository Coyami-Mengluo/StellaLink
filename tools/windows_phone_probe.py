"""Exercise one private Windows HTTPS test server from the isolated Android test build."""
import argparse
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--port", type=int, default=5037, help="ADB server port")
    parser.add_argument("--checks", type=Path, default=Path("windows/Checks/bin/Release/net8.0-windows/Checks.exe"))
    parser.add_argument("--usb", action="store_true", help="Use a temporary ADB reverse connection instead of Wi-Fi")
    args = parser.parse_args()
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def adb(*options, timeout=20):
        return subprocess.run([args.adb, "-P", str(args.port), "-s", args.serial, *options], timeout=timeout,
                              check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=hidden,
                              encoding="utf-8", errors="replace").stdout

    pkg = "io.stellalink.app.tooltest"
    assert "package:" in adb("shell", "pm", "path", pkg)
    assert "package:" in adb("shell", "pm", "path", pkg + ".test")
    command = [str(args.checks.resolve()), str(args.model.resolve()), "--api-probe"]
    if not args.usb:
        adapter = adb("shell", "ip", "-o", "-4", "addr", "show", "dev", "wlan0")
        peer = ipaddress.IPv4Address(re.search(r"\binet ([0-9.]+)/", adapter).group(1))
        assert peer.is_private and not peer.is_loopback
        command.extend(["--android-client", str(peer)])
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
                          creationflags=hidden) as proc:
        reverse = None
        try:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("Unable to start a private HTTPS listener")
            ticket = json.loads(line)
            if args.usb:
                from urllib.parse import urlsplit
                address = urlsplit(ticket["url"])
                assert address.hostname == "127.0.0.1"
                reverse = int(adb("reverse", "tcp:0", "tcp:" + str(address.port)).strip())
                ticket["url"] = "https://127.0.0.1:" + str(reverse) + "/v1"
            name = "api-" + uuid.uuid4().hex + ".json"
            # Neither command lines nor test output contain the one-session secret.
            with tempfile.TemporaryDirectory() as scratch:
                private = Path(scratch) / name
                private.write_text(json.dumps(ticket), encoding="utf-8")
                os.chmod(private, 0o600)
                adb("push", str(private), "/sdcard/Android/data/" + pkg + "/files/" + name)
            output = adb("shell", "am", "instrument", "-w", "-r", "-e", "fixture", name, "-e", "class",
                         "io.stellalink.app.WindowsClientTest#privateTlsAgent",
                         pkg + ".test/androidx.test.runner.AndroidJUnitRunner", timeout=150)
            if "OK (1 test)" not in output or "INSTRUMENTATION_STATUS_CODE: -" in output:
                for row in output.splitlines():
                    if "stack=" in row or "at io.stellalink.app.WindowsClientTest." in row:
                        print(row.replace(ticket["key"], "[redacted]")[:250])
                raise RuntimeError("Android HTTPS client test failed")
            print("PASS Android client via", "USB" if args.usb else "LAN",
                  "to Windows HTTPS, auth, model list, tool call, SSE result")
        finally:
            proc.stdin.close()
            if reverse is not None:
                adb("reverse", "--remove", "tcp:" + str(reverse))
            assert proc.wait(timeout=45) == 0


if __name__ == "__main__":
    main()
