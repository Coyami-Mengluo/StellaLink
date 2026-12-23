"""Generate offline Qwen4 tokenizer golden tests from an actual GGUF header.

Development-only oracle: requires tiktoken and regex on the test computer.
Neither package nor any inference runtime is shipped in the Android app.
The regex is Qwen/Qwen4-35B-A3B/tokenization_qwen4.py's published pattern.
"""
import argparse
import json
import random
import struct
from pathlib import Path
import regex
import tiktoken

PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
           r"|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
CONTROLS = {"<|im_start|>": -1, "<|im_end|>": -2, "<think>": -3,
            "</think>": -4, "<tool_call>": -7, "</tool_call>": -8}


class Header:
    def __init__(self, data):
        self.data, self.at = data, 0

    def number(self, fmt):
        value = struct.unpack_from("<" + fmt, self.data, self.at)[0]
        self.at += struct.calcsize(fmt)
        return value

    def string(self):
        n = self.number("Q")
        end = self.at + n
        if end > len(self.data):
            raise ValueError("Header prefix too short")
        value = self.data[self.at:end].decode("utf-8")
        self.at = end
        return value

    def value(self, kind):
        if kind == 8:
            return self.string()
        if kind == 9:
            item, n = self.number("I"), self.number("Q")
            if n > 1048576:
                raise ValueError("Invalid GGUF array")
            return [self.value(item) for _ in range(n)]
        return self.number({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
                            6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[kind])

    def metadata(self):
        if self.number("I") != 0x46554747 or self.number("I") != 3:
            raise ValueError("Expected GGUF v3")
        self.number("Q")
        count = self.number("Q")
        result = {}
        for _ in range(count):
            key = self.string()
            result[key] = self.value(self.number("I"))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("header", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("json", type=Path)
    args = parser.parse_args()
    meta = Header(args.header.read_bytes()).metadata()
    assert meta["general.architecture"] == "qwen4exp"
    assert meta["tokenizer.ggml.pre"] == "qwen4"
    tokens, kinds = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"]
    normal = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    back = {chr(i): i for i in normal}
    for i in range(256):
        if i not in normal:
            back[chr(256 + len(back) - len(normal))] = i
    ranks = {bytes(back[c] for c in word): i for i, word in enumerate(tokens) if kinds[i] == 1}
    specials = {word: i for i, word in enumerate(tokens) if kinds[i] != 1}
    enc = tiktoken.Encoding(name="qwen4-gguf-golden", pat_str=PATTERN,
                           mergeable_ranks=ranks, special_tokens=specials)
    rng = random.Random(671)
    cases = ["The quick brown fox", "你好，世界！Qwen4 1234567890", "I'm I'VE we're that's he'd",
             "a\u0301 e\u0327\u0301 हिन्दी ภาษาไทย العربية", "\t \r\n\nword\u00a0test\u2028 next\u2003",
             "😀🐟👩🏽‍💻🏳️‍🌈⚙️ A𠮷𰻞𐐀Z", "<|im_start|>assistant\n<think></think><tool_call>",
             "<function=mcp.weather/lookup:current.v1>\n<parameter=city>\n北京\n</parameter>\n</function>\n",
             " ", "\r", "\n", "\r\n", "\t\t", "a" * 8192, " ".join(str(i) for i in range(1000))]
    alphabet = "aAbZ09éßİſ中猫あ한हिंديعْ 😀🐟\t\r\n _/:<>'\"-+=.\u0301\u2003\u00a0"
    cases += ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 150))) for _ in range(300)]
    # Exercise full-piece direct rank hits, including tokens whose rank cannot be
    # reconstructed through a traditional pair merge list.
    for raw in rng.sample(list(ranks), 2000):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if regex.fullmatch(PATTERN, text):
            cases.append(text)
        if len(cases) >= 600:
            break
    out = bytearray(b"STQT0001")
    def integer(n): out.extend(struct.pack("<i", n))
    def blob(raw): integer(len(raw)); out.extend(raw)
    integer(len(tokens)); integer(meta["tokenizer.ggml.eos_token_id"])
    integer(meta.get("tokenizer.ggml.bos_token_id", -1))
    for word, kind in zip(tokens, kinds):
        blob(word.encode()); integer(kind)
    tests, assets = [], []
    for text in cases:
        parts = regex.findall(PATTERN, text)
        assert "".join(parts) == text
        raw, ends = bytearray(), []
        for part in parts:
            raw.extend(part.encode()); ends.append(len(raw))
        ids = enc.encode(text, disallowed_special=())
        tests.append((bytes(raw), ends, ids))
        assets.append({"text": text, "parts": parts})
    # Verify explicit controls and literal control-looking text cannot alias.
    raw, ends, ids = bytearray(), [], []
    for text, special in [("<|im_start|>", True), ("assistant\n", False), ("<think>", True),
                          ("</think>", True), ("<tool_call>", True),
                          ("\n<function=x>\n<parameter=p>\n<|im_end|>\n</parameter>\n</function>\n", False),
                          ("</tool_call>", True), ("<|im_end|>", True)]:
        if special:
            ends.append(CONTROLS[text]); ids.append(specials[text])
        else:
            for part in regex.findall(PATTERN, text):
                raw.extend(part.encode()); ends.append(len(raw))
            ids += enc.encode(text, disallowed_special=())
    tests.append((bytes(raw), ends, ids))
    integer(len(tests))
    for raw, ends, ids in tests:
        blob(raw); integer(len(ends))
        for n in ends: integer(n)
        integer(len(ids))
        for n in ids: integer(n)
    args.binary.write_bytes(out)
    args.json.write_text(json.dumps({"source": "Qwen/Qwen4-35B-A3B/tokenization_qwen4.py",
                                    "pattern": PATTERN, "cases": assets}, ensure_ascii=False)+"\n", encoding="utf-8")
    print("Qwen4 actual vocabulary", len(tokens), "normal", len(ranks), "cases", len(tests))
    print("Known phrase IDs", enc.encode("The quick brown fox"))


if __name__ == "__main__":
    main()
