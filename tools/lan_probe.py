"""One HTTPS/SSE request to the phone. No model files or inference on this machine.

For developers with both Android packages installed, a trusted USB connection
and the Qwen3 0.6B Q8_0 model already imported in StellaLink. The test-only
runner supplies a one-time certificate and key over USB. It verifies the
chat came from a different IP. Never write its raw status stream to a log.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import ipaddress
import json
import ssl
import subprocess
import sys
from urllib.parse import urlsplit


def chat(ticket: dict) -> None:
    url = urlsplit(ticket["url"])
    ip = ipaddress.IPv4Address(url.hostname)
    private_lans = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    if (url.scheme != "https" or url.path != "/v1" or url.username or not url.port
            or not any(ip in ipaddress.ip_network(net) for net in private_lans)):
        raise ValueError("Expected an IPv4 LAN endpoint")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_verify_locations(cadata=ticket["certificate"])
    conn = http.client.HTTPSConnection(str(ip), url.port, context=ctx, timeout=12)
    try:
        conn.connect()
        cert = conn.sock.getpeercert(binary_form=True)
        if hashlib.sha256(cert).hexdigest().upper() != ticket["sha256"]:
            raise ValueError("Certificate mismatch")
        if conn.sock.getsockname()[0] == str(ip):
            raise ValueError("Expected a separate client")
        conn.sock.settimeout(45)
        print("Direct LAN connection with verified certificate:", conn.sock.version(), flush=True)
        payload = {"model": ticket["model"], "temperature": 0, "max_tokens": 24,
                   "messages": [{"role": "user", "content": "中国的首都是哪里？"}],
                   "stream": True, "stream_options": {"include_usage": True}}
        conn.request("POST", "/v1/chat/completions", json.dumps(payload).encode("utf-8"),
                     {"Content-Type": "application/json", "Authorization": "Bearer " + ticket["key"]})
        reply = conn.getresponse()
        if reply.status != 200 or not reply.getheader("Content-Type", "").startswith("text/event-stream"):
            raise ValueError("Unexpected HTTP response: " + str(reply.status))
        parts, usage, done, count, finish = [], {}, False, 0, ""
        for packet in reply:
            if not packet.startswith(b"data: "):
                continue
            if packet.strip() == b"data: [DONE]":
                done = True
                break
            data = json.loads(packet[6:])
            if data.get("model") != ticket["model"] or data.get("object") != "chat.completion.chunk":
                raise ValueError("Unexpected SSE content")
            if data.get("usage"):
                usage = data["usage"]
            for choice in data["choices"]:
                count += 1
                parts.append(choice["delta"].get("content", ""))
                finish = choice["finish_reason"] or finish
        text = "".join(parts)
        if ("北京" not in text or not done or finish != "stop"
                or usage.get("completion_tokens", 0) <= 0):
            raise ValueError("Invalid answer or incomplete response")
        print("HTTP 200 SSE", count, "events plus usage and [DONE]", usage)
        print("Phone answer:", text)
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", default="adb")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cmd = [args.adb, "-d", "shell", "am", "instrument", "-w", "-r",
           "-e", "class", "io.stellalink.app.LanPhoneTest#pairedClient",
           "-e", "paired", "yes", "io.stellalink.app.test/androidx.test.runner.AndroidJUnitRunner"]
    connected = verified = False
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        for line in proc.stdout:
            prefix = b"INSTRUMENTATION_STATUS: ephemeral="
            if line.startswith(prefix) and not connected:
                try:
                    chat(json.loads(base64.b64decode(line[len(prefix):].strip(), validate=True)))
                    connected = True
                except Exception as error:
                    # Do not print any part of the pairing material.
                    print("Client error:", type(error).__name__, getattr(error, "errno", ""),
                          getattr(error, "verify_message", ""), flush=True)
            if line.strip() == b"INSTRUMENTATION_STATUS_CODE: 0":
                verified = True
        code = proc.wait()
    if code or not (verified and connected):
        print("Failed: check the active Wi-Fi, client isolation, imported model and test packages.")
        return 1
    print("PASS: Android confirmed a different client IP and closed the temporary listener.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
