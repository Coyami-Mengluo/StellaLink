"""Exercise the Windows API over loopback HTTPS using the same SDK cycles as Android."""
import argparse
import hashlib
import http.client
import json
import ssl
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from lan_agent_probe import agent_cycles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--checks", type=Path, default=Path("windows/Checks/bin/Release/net8.0-windows/Checks.exe"))
    parser.add_argument("--llama", action="store_true")
    args = parser.parse_args()
    cmd = [str(args.checks.resolve()), str(args.model.resolve()), "--api-probe"]
    if args.llama:
        cmd.append("--llama")
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8") as process:
        try:
            ticket = json.loads(process.stdout.readline())
            url = urlsplit(ticket["url"])
            assert url.scheme == "https" and url.hostname == "127.0.0.1" and url.path == "/v1" and url.port
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.load_verify_locations(cadata=ticket["certificate"])
            probe = http.client.HTTPSConnection(url.hostname, url.port, context=ctx, timeout=10)
            try:
                probe.connect()
                assert hashlib.sha256(probe.sock.getpeercert(binary_form=True)).hexdigest().upper() == ticket["sha256"]
            finally:
                probe.close()
            for complex_request in (False, True):
                agent_cycles(ticket, ctx, complex_request)
        finally:
            process.stdin.close()
            assert process.wait(timeout=60) == 0


if __name__ == "__main__":
    main()
