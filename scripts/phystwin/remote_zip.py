"""List or extract selected ZIP members through HTTP byte ranges."""

import argparse
import io
import os
from pathlib import Path
import urllib.request
import zipfile


class RemoteZip(io.RawIOBase):
    def __init__(self, url, read_ahead=1 << 20):
        self.url = url
        self.read_ahead = read_ahead
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            self.size = int(response.headers.get("x-linked-size") or response.headers["Content-Length"])
        self.position = 0
        self.cache_start = -1
        self.cache = b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_SET:
            self.position = offset
        elif whence == os.SEEK_CUR:
            self.position += offset
        elif whence == os.SEEK_END:
            self.position = self.size + offset
        else:
            raise ValueError("invalid seek mode")
        if not 0 <= self.position <= self.size:
            raise ValueError("seek outside archive")
        return self.position

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.position
        out = bytearray()
        while n and self.position < self.size:
            if not self.cache_start <= self.position < self.cache_start + len(self.cache):
                start = self.position
                end = min(self.size - 1, start + max(n, self.read_ahead) - 1)
                request = urllib.request.Request(
                    self.url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(request, timeout=120) as response:
                    if response.status != 206:
                        raise RuntimeError(f"server ignored byte range: HTTP {response.status}")
                    self.cache = response.read()
                self.cache_start = start
            take = min(n, self.cache_start + len(self.cache) - self.position)
            begin = self.position - self.cache_start
            out.extend(self.cache[begin:begin + take])
            self.position += take
            n -= take
        return bytes(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", help="URL of a ZIP archive")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--name", action="append", default=[],
                        help="Exact archive member; may be repeated")
    parser.add_argument("--names-file", type=Path,
                        help="Text file with one exact archive member per line")
    parser.add_argument("--basename", action="append", default=[],
                        help="Select members with this basename within --prefix")
    parser.add_argument("--extract-to", type=Path)
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip files already present with expected uncompressed size")
    parser.add_argument("--max-bytes", type=int, default=5_000_000_000)
    parser.add_argument("--read-ahead-mb", type=int, default=1,
                        help="HTTP range cache size in MiB; useful for many adjacent ZIP members")
    args = parser.parse_args()
    requested = set(args.name)
    if args.names_file:
        requested.update(line.strip() for line in args.names_file.read_text().splitlines()
                         if line.strip() and not line.startswith("#"))
    if not 1 <= args.read_ahead_mb <= 64:
        raise ValueError("--read-ahead-mb must be between 1 and 64")
    with zipfile.ZipFile(RemoteZip(args.archive, args.read_ahead_mb << 20)) as archive:
        selected = [item for item in archive.infolist()
                    if item.filename in requested] if requested else [
                        item for item in archive.infolist()
                        if item.filename.startswith(args.prefix)
                        and (not args.basename or Path(item.filename).name in args.basename)]
        if requested and len(selected) != len(requested):
            raise RuntimeError("one or more requested archive members were not found")
        total = sum(item.file_size for item in selected if not item.is_dir())
        compressed = sum(item.compress_size for item in selected if not item.is_dir())
        print(f"members={len(selected)} uncompressed={total} compressed={compressed}")
        for item in selected:
            print(item.filename, item.file_size, item.compress_size)
        if args.extract_to:
            if compressed > args.max_bytes:
                raise RuntimeError(f"selected compressed data exceeds limit: {compressed}")
            destination = args.extract_to.resolve()
            for item in selected:
                target = (destination / item.filename).resolve()
                if not target.is_relative_to(destination):
                    raise RuntimeError(f"unsafe archive path: {item.filename}")
                if item.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if args.skip_existing and target.is_file() and target.stat().st_size == item.file_size:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as source, target.open("wb") as output:
                    while chunk := source.read(1 << 20):
                        output.write(chunk)


if __name__ == "__main__":
    main()
