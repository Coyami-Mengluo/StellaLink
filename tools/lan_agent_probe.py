"""Real OpenAI Python SDK non-streaming and SSE tool cycles over verified phone HTTPS.

Requires openai + httpx and a USB-authorized phone with the matching test package.
No inference, model copy, arbitrary tool execution or persistent credentials on this computer.
The test-only pairing data is kept in memory and never printed or saved.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import ipaddress
import json
from pathlib import Path
import ssl
import subprocess
import sys
from urllib.parse import urlsplit


def agent(ticket: dict, complex_request: bool = False) -> None:
    url = urlsplit(ticket["url"])
    ip = ipaddress.IPv4Address(url.hostname)
    if (url.scheme != "https" or url.path != "/v1" or url.username or not url.port
            or not any(ip in ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))):
        raise ValueError("Expected phone LAN HTTPS endpoint")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_verify_locations(cadata=ticket["certificate"])
    probe = http.client.HTTPSConnection(str(ip), url.port, context=ctx, timeout=10)
    try:
        probe.connect()
        if hashlib.sha256(probe.sock.getpeercert(binary_form=True)).hexdigest().upper() != ticket["sha256"]:
            raise ValueError("Certificate fingerprint mismatch")
        if probe.sock.getsockname()[0] == str(ip):
            raise ValueError("Expected a different client IP")
    finally:
        probe.close()
    agent_cycles(ticket, ctx, complex_request)


def agent_cycles(ticket: dict, ctx: ssl.SSLContext, complex_request: bool) -> None:
    """Send the same OpenAI SDK conversation to a verified phone or Windows test endpoint."""
    import httpx
    from openai import OpenAI

    tools = [{"type": "function", "function": {
        "name": "lookup_weather", "description": "Read current weather and observation code for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    }}]
    if complex_request:
        fixture = Path(__file__).resolve().parent.parent / "app/src/androidTest/assets/agent-complex-request.json"
        tools = json.loads(fixture.read_text(encoding="utf-8"))["tools"]
    expected = tools[0]["function"]["name"]
    with OpenAI(base_url=ticket["url"], api_key=ticket["key"], max_retries=0,
                http_client=httpx.Client(verify=ctx, trust_env=False, timeout=300)) as client:
        assert client.models.list().data[0].id == ticket["model"]
        if "cache_probe_messages" in ticket:
            probe = client.chat.completions.create(model=ticket["model"],
                messages=ticket["cache_probe_messages"], temperature=0, max_tokens=3)
            assert probe.usage.prompt_tokens_details.cached_tokens == 0
            print("Phone -> external PC same-prefix isolation PASS", flush=True)
        ids = set()
        for streaming in (False, True):
            messages = [{"role": "user", "content":
                         f"Call {expected} for Paris with only the city argument. Then report its temperature and observation code. Do not guess."}]

            def request(choice):
                print("SDK request", "SSE" if streaming else "JSON", "choice="+choice,
                      "messages="+str(len(messages)), flush=True)
                kwargs = dict(model=ticket["model"], messages=messages, tools=tools, tool_choice=choice,
                              temperature=0, max_tokens=256, stream=streaming)
                if not streaming:
                    result = client.chat.completions.create(**kwargs).choices[0]
                    return result.message.model_dump(exclude_none=True), result.finish_reason
                kwargs["stream_options"] = {"include_usage": True}
                content, calls, reason, usage = [], {}, None, None
                with client.chat.completions.create(**kwargs) as events:
                    for event in events:
                        if event.usage:
                            usage = event.usage
                        for item in event.choices:
                            reason = item.finish_reason or reason
                            content.append(item.delta.content or "")
                            for part in item.delta.tool_calls or []:
                                call = calls.setdefault(part.index, {"id": "", "type": "function",
                                                                      "function": {"name": "", "arguments": ""}})
                                call["id"] += part.id or ""
                                if part.function:
                                    call["function"]["name"] += part.function.name or ""
                                    call["function"]["arguments"] += part.function.arguments or ""
                assert usage and usage.completion_tokens > 0
                message = {"role": "assistant", "content": "".join(content)}
                assert "<tool_call" not in message["content"]
                if calls:
                    message["tool_calls"] = [calls[i] for i in sorted(calls)]
                return message, reason

            message, reason = request("required")
            assert reason == "tool_calls", reason
            assert len(message["tool_calls"]) == 1
            call = message["tool_calls"][0]
            assert call["id"].startswith("call_") and call["id"] not in ids
            ids.add(call["id"])
            assert call["function"]["name"] == expected
            assert json.loads(call["function"]["arguments"])["city"].lower() == "paris"
            if complex_request:
                call["cache_control"] = {"type": "ephemeral"}
                call["function"]["x-client"] = {"source": "agent-fixture"}
            messages.append(message)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({
                "city": "Paris", "temperature_c": 29, "observation_code": "ZX-731"})})
            final, reason = request("none")
            assert reason == "stop" and not final.get("tool_calls")
            assert "29" in final["content"] and "731" in final["content"]
            print("SDK Agent PASS", "complex" if complex_request else "basic",
                  "SSE" if streaming else "JSON", "tool_calls -> tool -> stop", flush=True)
        if "return_prime_messages" in ticket:
            prime = client.chat.completions.create(model=ticket["model"],
                messages=ticket["return_prime_messages"], temperature=0, max_tokens=1)
            # This prime comes from the same external client as the preceding
            # Agent turn. A dense model may legitimately reuse a short common
            # template prefix. The subsequent *different* handset peer must miss.
            reused = prime.usage.prompt_tokens_details.cached_tokens
            assert 0 <= reused < prime.usage.prompt_tokens
            print("External prime complete; fixture checks phone cache isolation", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--isolated", action="store_true", help="Use the disposable .tooltest fixture package")
    parser.add_argument("--complex", action="store_true", help="Send the deep, multi-tool Agent schema and nested extensions")
    parser.add_argument("--qwen4", action="store_true", help="Explicitly load the handset's Qwen4-35B-A3B UD-IQ1_M fixture")
    parser.add_argument("--qwen4-storage", action="store_true", help="Require Qwen4 native K/V and QSA storage in the isolated fixture")
    args = parser.parse_args()
    if args.qwen4_storage and not (args.qwen4 and args.isolated):
        parser.error("--qwen4-storage requires --qwen4 --isolated")
    package = "io.stellalink.app" + (".tooltest" if args.isolated else "")
    cmd = [args.adb, "-d", "shell", "am", "instrument", "-w", "-r", "-e", "class",
           "io.stellalink.app.LanPhoneTest#pairedAgentClient", "-e", "paired_agent", "yes"]
    if args.isolated:
        cmd += ["-e", "tool_fixture", "yes"]
    if args.qwen4:
        cmd += ["-e", "agent_qwen4", "yes"]
    if args.qwen4_storage:
        cmd += ["-e", "qwen4_storage", "yes"]
    cmd += [package + ".test/androidx.test.runner.AndroidJUnitRunner"]
    connected = verified = False
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        for line in proc.stdout:
            prefix = b"INSTRUMENTATION_STATUS: ephemeral="
            if line.startswith(prefix) and not connected:
                try:
                    if args.isolated:
                        # MIUI may keep the no-Activity instrumentation process behind the launcher.
                        # Bring only the disposable test package forward before a timed model request.
                        subprocess.run([args.adb, "-d", "shell", "am", "start", "-n",
                                        package + "/io.stellalink.app.MainActivity"],
                                       capture_output=True, check=True, timeout=20)
                    agent(json.loads(base64.b64decode(line[len(prefix):].strip(), validate=True)), args.complex)
                    connected = True
                except Exception as error:
                    # Never echo API errors/request objects that may carry pairing material.
                    print("Client error:", type(error).__name__, flush=True)
                    code = getattr(error, "code", None)
                    if code in {"tool_choice_not_satisfied", "parallel_tool_calls_not_satisfied",
                                "too_many_tool_calls", "unavailable", "generation_failed", "inference_error",
                                "server_error", "reset_failed", "device_busy", "client_too_slow"}:
                        print("Server error code:", code, flush=True)
                    if args.isolated:
                        subprocess.run([args.adb, "-d", "shell", "am", "force-stop", package],
                                       capture_output=True, timeout=20)
                    proc.terminate()
                    break
            if line.strip() == b"INSTRUMENTATION_STATUS_CODE: 0":
                verified = True
        code = proc.wait()
    if code or not (verified and connected):
        print("FAIL: check LAN reachability, test packages and the selected imported model fixture.")
        return 1
    print("PASS: phone confirmed external Agent requests, optional peer isolation, and closed the listener.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
