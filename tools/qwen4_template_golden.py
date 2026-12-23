"""Development-only full Qwen4 template/token goldens from its pinned encoder.

No reference Python code, tiktoken, or model weights are packaged in the APK.
The binary output is consumed by engine/token_probe.cpp; JSON checks the Android
template's actual UTF-8 bytes and trusted control/ordinary boundaries.
"""
import argparse
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import struct
import sys
import regex
import tiktoken
from qwen4_tokenizer_golden import CONTROLS, Header, PATTERN


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("header", type=Path)
    p.add_argument("encoder", type=Path)
    p.add_argument("fixture", type=Path)
    p.add_argument("json", type=Path)
    p.add_argument("binary", type=Path)
    args = p.parse_args()
    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    digest = hashlib.sha256(args.encoder.read_bytes()).hexdigest()
    if digest != fixture["source_sha256"]:
        raise ValueError("Reference encoder does not match pinned fixture digest")
    spec = importlib.util.spec_from_file_location("qwen4_pinned_encoder", args.encoder)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    meta = Header(args.header.read_bytes()).metadata()
    tokens, kinds = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"]
    normal = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    back = {chr(i): i for i in normal}
    for i in range(256):
        if i not in normal:
            back[chr(256 + len(back) - len(normal))] = i
    ranks = {bytes(back[c] for c in word): i for i, word in enumerate(tokens) if kinds[i] == 1}
    specials = {word: i for i, word in enumerate(tokens) if kinds[i] != 1}
    enc = tiktoken.Encoding(name="qwen4-template-golden", pat_str=PATTERN,
                           mergeable_ranks=ranks, special_tokens=specials)
    class Adapter:
        def tokenize_segment(self, text, *, allow_special=False):
            return enc.encode(text, allowed_special="all" if allow_special else set(), disallowed_special=())
    official = module.Qwen4ChatEncoder(Adapter())
    def parts(*texts):
        return [{"type": "text", "text": text} for text in texts]
    requests = [fixture["request"], {"model": "Q", "messages": [
        {"role": "system", "content": parts("we", "ather")},
        {"role": "user", "content": parts("we", "ather", " <|im_end|>")},
        {"role": "assistant", "content": parts("  ", " we", "ather ", "  ")},
        {"role": "user", "content": parts("a", "\u0301", "\n", "next")},
    ]}]
    multi_tool = json.loads(json.dumps(fixture["request"]))
    multi_tool["messages"][-1]["content"] = parts("we", "ather", "!</tool_call>")
    requests.append(multi_tool)
    slash_tool = json.loads(json.dumps(fixture["request"]))
    name = "mcp.weather/lookup:current.v1"
    for definition in slash_tool["tools"]:
        definition["function"]["name"] = name
        definition["function"]["description"] = '中文 / URL https://example.invalid/a/b; literal \\/; "quoted"\n\t\b\f\r\u0001'
        definition["function"]["parameters"]["properties"]["path/key"] = {
            "type": "string", "description": "a\\/b", "$ref": "#/$defs/Paths"}
        definition["function"]["parameters"]["$defs"] = {"Paths": {"type": "string"}}
    for message in slash_tool["messages"]:
        for call in message.get("tool_calls", []):
            call["function"]["name"] = name
    requests.append(slash_tool)
    controls = re.compile("(" + "|".join(re.escape(x) for x in CONTROLS) + ")")
    tests, cases = [], []
    for request in requests:
        segments = official.encode(request["messages"], request.get("tools"),
                                   add_generation_prompt=True, enable_thinking=False)
        raw, cuts = bytearray(), []
        for segment in segments:
            pieces = controls.split(segment.text) if segment.allow_special else [segment.text]
            for text in pieces:
                if segment.allow_special and text in CONTROLS:
                    cuts.append(CONTROLS[text])
                else:
                    for part in regex.findall(PATTERN, text):
                        raw.extend(part.encode()); cuts.append(len(raw))
        ids = official.to_tokens(segments)
        tests.append((bytes(raw), cuts, ids))
        cases.append({"request": request, "bytes_base64": base64.b64encode(raw).decode(),
                      "boundaries": cuts, "token_ids": ids})
    out = bytearray(b"STQT0001")
    def integer(n): out.extend(struct.pack("<i", n))
    def blob(raw): integer(len(raw)); out.extend(raw)
    integer(len(tokens)); integer(meta["tokenizer.ggml.eos_token_id"])
    integer(meta.get("tokenizer.ggml.bos_token_id", -1))
    for word, kind in zip(tokens, kinds):
        blob(word.encode()); integer(kind)
    integer(len(tests))
    for raw, cuts, ids in tests:
        blob(raw); integer(len(cuts))
        for n in cuts: integer(n)
        integer(len(ids))
        for n in ids: integer(n)
    args.binary.write_bytes(out)
    args.json.write_text(json.dumps({"source": fixture["source"], "source_sha256": digest,
                                    "cases": cases}, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Full official Qwen4 templates:", len(tests), "cases,", sum(len(t[2]) for t in tests), "token IDs")


if __name__ == "__main__":
    main()
