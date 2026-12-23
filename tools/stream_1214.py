"""Stream the Unsloth UD-IQ1_S checkpoint over USB, without PC weight files.

Requires Python 3.10+, curl, and an authorized Android device with adb.
Names, lengths and SHA-256 digests are pinned to the public ModelScope snapshot.
All inference, tensor inspection and final file verification run on the phone.
"""
from __future__ import annotations

import argparse
import datetime
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

NAME = "DeepSeek-V4.1-Flash-1214-UD-IQ1_S"
BASE = "https://www.modelscope.cn/models/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/master/UD-IQ1_S/"
DIRECTORY = f"/sdcard/Download/StellaLink/{NAME}"
MERGED = DIRECTORY+".gguf"
MERGED_SIZE = 232979609344
# Measured on Android after a byte comparison with all five verified source files.
MERGED_SHA256 = "1a57d8725793eb35fe77f49d16a1af2d5fce545113b5d378f2fb97d51a6cf7a9"
FILES = [
    (5782365, "db57d7c49eae10aeb69c8b15ebfe103716b22e8bebe247de19456f3396f8c6e8"),
    (49120285760, "ca57e3c3ff9bb4181b349c55e8da6ccba8ee25fa8ae5366801a3c35d227a95c5"),
    (48899707968, "dc2afbeda2a6ffc1fa8a214efd8517c7f0a709885e1ae9cd8357dc29183231ce"),
    (24358546240, "389ee98fcaa99d103585c9bd869b8fbf9469b968697466a9b74333a79948481c"),
    (110595290592, "64315411878314acf0910127e2c8693ad854d37517953218bf9570ac8bff5371"),
]
LAYER_ZERO_END = 3884952896
CHUNK = 256 * 1024 * 1024


def log(*message):
    print(datetime.datetime.now().isoformat(timespec="seconds"), *message, flush=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


class USB:
    def __init__(self, adb, serial):
        self.adb = [adb, "-s", serial] if serial else [adb, "-d"]

    def run(self, command, timeout=90):
        return subprocess.run(self.adb + ["shell", "-T", command], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, timeout=timeout, check=True).stdout.decode().strip()

    def size(self, path):
        return int(self.run(f"if [ -f {path} ]; then stat -c %s {path}; else echo -1; fi"))

    def wait_position(self, path, expected):
        # exec-in may return a few milliseconds before the last FUSE writes
        # become visible to a different 'stat' process on the device.
        for delay in (0, .15, .35, .75, 1):
            time.sleep(delay)
            size = self.size(path)
            if size >= expected:
                return size
        return size

    def fetch(self, filename, dest, start, stop, total):
        # curl emits each redirect's response headers followed by the final body.
        # The binary stream stays in an OS pipe. Validate the HTTP range before
        # opening the adb writer and never replace an existing complete file.
        size = stop-start
        args = ["curl.exe" if os.name == "nt" else "curl", "-q", "-fsSL", "--proto", "=https",
                "--proto-redir", "=https", "--connect-timeout", "25", "--max-time", "420",
                "--speed-limit", "1024", "--speed-time", "70", "-H", "Accept-Encoding: identity",
                "--max-filesize", str(size), "--range", f"{start}-{stop-1}", "-D", "-", BASE+filename]
        with subprocess.Popen(args, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL) as http:
            try:
                for _ in range(16):
                    status = http.stdout.readline(16384).decode("latin-1").strip()
                    if not status.startswith("HTTP/"):
                        raise OSError("no HTTP response")
                    code = int(status.split()[1])
                    headers = {}
                    for _ in range(256):
                        row = http.stdout.readline(65536).decode("latin-1").strip()
                        if not row:
                            break
                        k, _, value = row.partition(":")
                        headers[k.lower()] = value.strip()
                    if code == 206:
                        break
                    if not (100 <= code < 200 or 300 <= code < 400 or
                            (code == 200 and "connection established" in status.lower())):
                        raise OSError(f"server did not honor byte range (HTTP {code})")
                expected = f"bytes {start}-{stop-1}/{total}"
                if headers.get("content-range", "").lower() != expected:
                    raise OSError("range mismatch, refused to append")
                if headers.get("content-encoding", "identity") != "identity":
                    raise OSError("unexpected transfer encoding")
                if start:
                    cmd = f'test "$(stat -c %s {dest})" = {start} && cat >> {dest}'
                else:
                    cmd = f'test ! -s {dest} && cat >> {dest}'
                # Passing a buffered stdout straight to adb would lose the first
                # bytes already consumed by readline's read-ahead. Pump explicitly.
                # exec-in uses binary stdin on Windows. adb shell may stop on 0x1a.
                with subprocess.Popen(self.adb + ["exec-in", cmd], stdin=subprocess.PIPE) as writer:
                    left = size
                    while left:
                        chunk = http.stdout.read(min(left, 1024*1024))
                        if not chunk:
                            break
                        writer.stdin.write(chunk)
                        left -= len(chunk)
                    writer.stdin.close()
                    if writer.wait(timeout=90) != 0:
                        raise OSError("USB writer exited")
                if http.wait(timeout=15) != 0 or left:
                    raise OSError(f"short transfer by {left} bytes")
            finally:
                if http.poll() is None:
                    http.kill()

    def verify(self, path, sha):
        log("verifying on device", path.rsplit("/", 1)[-1])
        actual = self.run(f"sha256sum {path}", timeout=3600).split()[0]
        require(actual == sha, f"checksum mismatch: {actual}, retained for diagnosis")
        log("verified", actual)

    def transfer(self, part, limit):
        size, sha = FILES[part-1]
        target = min(limit, size)
        filename = f"{NAME}-{part:05d}-of-00005.gguf"
        path = shlex.quote(DIRECTORY+"/"+filename)
        partial = path+".stellalink-part"
        if self.size(path) >= 0:
            require(self.size(path)==size, "a different file already exists")
            self.verify(path, sha)
            return
        start = max(0,self.size(partial))
        require(start<=size, "oversized partial file")
        log(f"shard {part}/5 transfer {start} -> {target} of {size}")
        then = time.monotonic()
        offset = start
        retries = 0
        while offset < target:
            stop = min(offset+CHUNK,target)
            try:
                self.fetch(filename,partial,offset,stop,size)
                current = self.wait_position(partial,stop)
                if current != stop:
                    raise OSError(f"device length {current}, expected {stop}")
            except (OSError,subprocess.SubprocessError) as exc:
                retries += 1
                log("transfer interrupted", type(exc).__name__,str(exc)[:160])
                if retries > 12:
                    raise
                time.sleep(min(2**retries,45))
                current = max(0,self.size(partial))
                require(offset<=current<=stop, "partial file changed unexpectedly")
            else:
                retries = 0
            offset = current
            speed = (offset-start)/max(time.monotonic()-then,0.001)/1e6
            log(f"shard={part} bytes={offset}/{size} {offset/size:.2%} {speed:.2f} MB/s")
        if target==size:
            self.verify(partial,sha)
            self.run(f"test ! -e {path} && mv -n {partial} {path}")
            require(self.size(path)==size, "rename failed")
            log("ready",filename)
        else:
            log("layer zero range staged on device")

    def execute(self, full):
        self.run("mkdir -p "+shlex.quote(DIRECTORY))
        free = int(self.run(f"df -k {DIRECTORY}").splitlines()[-1].split()[3])*1024
        needed = 0
        parts = list(range(1,6)) if full else [1,2]
        for i in parts:
            path = shlex.quote(f"{DIRECTORY}/{NAME}-{i:05d}-of-00005.gguf")
            available = max(self.size(path),self.size(path+".stellalink-part"),0)
            required = FILES[i-1][0] if full or i==1 else LAYER_ZERO_END
            needed += max(0,required-available)
        require(free > needed+4*1024**3, "insufficient free phone storage")
        for part in parts:
            self.transfer(part, FILES[part-1][0] if full else LAYER_ZERO_END)

    def merge(self, binaries):
        """Only the Android executables see payload bytes. Never replace an existing target."""
        target = shlex.quote(MERGED)
        partial = target+".stellalink-merge"
        require(self.size(target)<0, "a merged file already exists")
        paths = [shlex.quote(f"{DIRECTORY}/{NAME}-{i:05d}-of-00005.gguf") for i in range(1,6)]
        for path, (size, _) in zip(paths, FILES):
            require(self.size(path)==size, "shard missing or truncated")
        tempdir = self.run("mktemp -d /data/local/tmp/stellalink-join.XXXXXXXX")
        require(re.fullmatch(r"/data/local/tmp/stellalink-join\.[a-zA-Z0-9]+",tempdir), "invalid scratch directory")
        for tool in ("stella-join","stella-deep"):
            subprocess.run(self.adb+["push",str(binaries/tool),tempdir+"/"+tool],check=True)
        self.run(f"chmod 700 {tempdir}/stella-join {tempdir}/stella-deep")
        def device(*words):
            subprocess.run(self.adb+["shell","-T"," ".join(words)],stdin=subprocess.DEVNULL,check=True)
        log("merging on device, followed by a full byte comparison")
        device(tempdir+"/stella-join","merge",partial,*paths)
        require(self.size(partial)==MERGED_SIZE, "unexpected merged GGUF length")
        device(tempdir+"/stella-deep","inspect",partial)
        digest = self.run(f"sha256sum {partial}",timeout=3600).split()[0]
        require(digest == MERGED_SHA256, "merged checksum mismatch, keeping sources and temporary file")
        log("merged SHA-256",digest)
        self.run(f"test ! -e {target} && mv -n {partial} {target}")
        require(self.size(target)==MERGED_SIZE and self.size(partial)<0, "could not finalize merged GGUF")
        log("single GGUF ready",MERGED)
        # Only the two binaries just pushed to our private scratch directory.
        self.run(f"rm {tempdir}/stella-join {tempdir}/stella-deep && rmdir {tempdir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adb",default="adb")
    parser.add_argument("--serial",help="use this phone only")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full",action="store_true",help="download and verify all staging shards")
    mode.add_argument("--single",action="store_true",help="download, verify, merge and inspect one GGUF on Android")
    parser.add_argument("--bin-dir",type=Path,default=Path(".runtime/phone"),
                        help="folder containing the arm64 stella-join and stella-deep tools")
    args=parser.parse_args()
    usb=USB(args.adb,args.serial)
    if args.single:
        require(all((args.bin_dir/n).is_file() for n in ("stella-deep","stella-join")),
                "compile the Android phone tools first")
        require(usb.size(MERGED)<0,"a merged GGUF already exists, refusing to overwrite")
    usb.execute(args.full or args.single)
    if args.single:
        usb.merge(args.bin_dir)
