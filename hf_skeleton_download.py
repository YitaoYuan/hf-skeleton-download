#!/usr/bin/env python3
"""Download model files, replacing safetensors payloads with dummy bytes."""

import argparse
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
import ctypes
import errno
import fnmatch
import http.client
import json
import mmap
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


BLOCK_SIZE = 8 << 20
MAX_HEADER_SIZE = 100_000_000  # safetensors' header-size limit


def parse_fill(value):
    if value in ("ftruncate", "fallocate"):
        return value
    try:
        return int(value, 0) & 0xff
    except ValueError:
        raise argparse.ArgumentTypeError("fill must be ftruncate, fallocate, or an integer (e.g. 0, 255, 0xff)") from None


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, url):
        redirected = super().redirect_request(request, response, code, message, headers, url)
        if redirected is not None:
            old = urllib.parse.urlsplit(request.full_url)
            new = urllib.parse.urlsplit(redirected.full_url)
            if (old.scheme, old.netloc) != (new.scheme, new.netloc):
                redirected.remove_header("Authorization")
        return redirected


def default_token():
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    hf_home = Path(os.environ.get("HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "huggingface")).expanduser()
    token_path = Path(os.environ.get("HF_TOKEN_PATH", hf_home / "token")).expanduser()
    try:
        return token_path.read_text().strip() or None
    except FileNotFoundError:
        return None


class HubClient:
    def __init__(self, endpoint, token, timeout):
        self.endpoint = endpoint.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.opener = urllib.request.build_opener(SafeRedirectHandler())

    def open(self, url, byte_range=None):
        headers = {"User-Agent": "hf-skeleton-download/0.1", "Accept-Encoding": "identity"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        if byte_range is not None:
            headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
        return self.opener.open(urllib.request.Request(url, headers=headers), timeout=self.timeout)

    def model_info(self, repo_id, revision):
        repo = urllib.parse.quote(repo_id, safe="/")
        revision = urllib.parse.quote(revision, safe="")
        with self.open(f"{self.endpoint}/api/models/{repo}/revision/{revision}?blobs=true") as response:
            return json.load(response)

    def file_url(self, repo_id, commit, filename):
        return (f"{self.endpoint}/{urllib.parse.quote(repo_id, safe='/')}/resolve/"
                f"{urllib.parse.quote(commit, safe='')}/{urllib.parse.quote(filename, safe='/')}")

    def read_range(self, url, start, length):
        with self.open(url, (start, start + length - 1)) as response:
            if response.status == 206:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", response.headers.get("Content-Range", ""))
                if not match or int(match[1]) != start or int(match[2]) != start + length - 1:
                    raise ValueError("Server returned an unexpected byte range")
                total = None if match[3] == "*" else int(match[3])
            elif response.status == 200:
                # Some servers ignore Range. Consume only the requested prefix
                # and close the response before downloading the weight payload.
                total = response.headers.get("Content-Length")
                total = int(total) if total is not None else None
                if len(response.read(start)) != start:
                    raise EOFError("File ends before the requested header range")
            else:
                raise ValueError(f"Unexpected HTTP status {response.status}")
            data = response.read(length)
            if len(data) != length:
                raise EOFError("Incomplete safetensors header")
            return data, total


def retry(operation):
    for attempt in range(3):
        try:
            return operation()
        except urllib.error.HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise
            error.close()
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead, EOFError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


def pwrite_all(fd, buffer, offset):
    completed = 0
    with memoryview(buffer) as view:
        while completed < len(view):
            # Rewriting an incomplete page keeps retry addresses and sizes aligned.
            start = completed // mmap.PAGESIZE * mmap.PAGESIZE
            with view[start:] as remaining:
                written = os.pwrite(fd, remaining, offset + start)
            if start + written <= completed:
                raise OSError(errno.EIO, "pwrite made no progress")
            completed = start + written


def fallocate(fd, offset, length):
    libc = ctypes.CDLL(None, use_errno=True)
    allocate = libc.fallocate64
    allocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong]
    allocate.restype = ctypes.c_int
    if allocate(fd, 0, offset, length) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def write_skeleton(client, url, output, expected_size, fill, io_depth, stop):
    prefix, total = client.read_range(url, 0, 8)
    header_size = struct.unpack("<Q", prefix)[0]
    if not 2 <= header_size <= MAX_HEADER_SIZE:
        raise ValueError(f"Invalid safetensors header length: {header_size}")
    if expected_size is not None and 8 + header_size > expected_size:
        raise ValueError("Safetensors header extends beyond the file")
    raw_header, second_total = client.read_range(url, 8, header_size)
    metadata = json.loads(raw_header)
    if not isinstance(metadata, dict):
        raise ValueError("Safetensors header must be a JSON object")
    payload_size = 0
    for name, tensor in metadata.items():
        if name == "__metadata__":
            continue
        offsets = tensor.get("data_offsets") if isinstance(tensor, dict) else None
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(offset) is not int for offset in offsets)
                or not 0 <= offsets[0] <= offsets[1]):
            raise ValueError(f"Invalid data_offsets for tensor {name!r}")
        payload_size = max(payload_size, offsets[1])
    file_size = 8 + header_size + payload_size
    for reported_size in (expected_size, total, second_total):
        if reported_size is not None and reported_size != file_size:
            raise ValueError("Safetensors data offsets do not match the remote file size")
    if stop.is_set():
        raise CancelledError()
    fd = output.fileno()
    header = prefix + raw_header
    padded_header_size = (len(header) + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
    byte = fill if isinstance(fill, int) else 0
    block = bytes([byte]) * BLOCK_SIZE
    # Anonymous mmap supplies a page-aligned address for O_DIRECT.
    with mmap.mmap(-1, padded_header_size) as header_buffer:
        if byte:
            for offset in range(0, padded_header_size, BLOCK_SIZE):
                header_buffer[offset:offset + BLOCK_SIZE] = block
        header_buffer[:len(header)] = header
        pwrite_all(fd, header_buffer, 0)

    if isinstance(fill, int) and file_size > padded_header_size:
        block_count = (file_size - padded_header_size + BLOCK_SIZE - 1) // BLOCK_SIZE
        workers = min(io_depth, block_count)
        with mmap.mmap(-1, BLOCK_SIZE) as payload_buffer:
            if byte:
                payload_buffer[:] = block

            def write_blocks(worker):
                for offset in range(padded_header_size + worker * BLOCK_SIZE,
                                    file_size, workers * BLOCK_SIZE):
                    if stop.is_set():
                        raise CancelledError()
                    pwrite_all(fd, payload_buffer, offset)

            with ThreadPoolExecutor(max_workers=io_depth) as pool:
                futures = [pool.submit(write_blocks, worker) for worker in range(workers)]
                try:
                    for future in as_completed(futures):
                        future.result()
                except BaseException:
                    stop.set()
                    raise
    elif fill == "fallocate" and file_size > padded_header_size:
        fallocate(fd, padded_header_size, file_size - padded_header_size)
    if stop.is_set():
        raise CancelledError()
    # Trim the final aligned write, or extend with holes for ftruncate mode.
    os.ftruncate(fd, file_size)
    return file_size


def write_original(client, url, output, expected_size):
    with client.open(url) as response:
        shutil.copyfileobj(response, output, BLOCK_SIZE)
        size = output.tell()
        length = response.headers.get("Content-Length")
        for reported in (expected_size, int(length) if length is not None else None):
            if reported is not None and size != reported:
                raise EOFError("Downloaded file length does not match the remote file")
        return size


def atomic_write(path, writer, direct=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".skeleton-", delete=False) as output:
            temporary = Path(output.name)
            if direct:
                with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_DIRECT), "wb", buffering=0) as direct_output:
                    result = writer(direct_output)
            else:
                result = writer(output)
        temporary.replace(path)
        return result
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def local_path(root, filename):
    relative = PurePosixPath(filename)
    if not filename or relative.is_absolute() or ".." in relative.parts or "\\" in filename:
        raise ValueError(f"Unsafe repository filename: {filename!r}")
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Repository filename escapes the output directory: {filename!r}")
    return path


def download(args):
    client = HubClient(args.endpoint, args.token, args.timeout)
    info = retry(lambda: client.model_info(args.repo_id, args.revision))
    commit = info["sha"]  # Pin every file to the same snapshot, even if the branch moves.
    siblings = {item["rfilename"]: item for item in info["siblings"]}
    for filename in args.filenames:
        if filename not in siblings:
            raise ValueError(f"File does not exist in the repository: {filename}")
    selected = sorted(name for name in (args.filenames or siblings)
                      if (not args.include or any(fnmatch.fnmatchcase(name, p) for p in args.include))
                      and not any(fnmatch.fnmatchcase(name, p) for p in args.exclude))
    root = Path(args.local_dir or args.repo_id.rsplit("/", 1)[-1]).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    state_path = local_path(root, ".cache/hf-skeleton-download/state.json")
    try:
        state = json.loads(state_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        state = {}
    source = [client.endpoint, args.repo_id, commit]
    if state.get("source") != source:
        state = {"source": source, "files": {}}
    reported_files = 0
    progress_lock = threading.Lock()

    def report(action, filename):
        nonlocal reported_files
        with progress_lock:
            reported_files += 1
            print(f"[{reported_files}/{len(selected)}] {action} {filename}", file=sys.stderr)

    pending = []
    for filename in selected:
        if filename.startswith(".cache/hf-skeleton-download/"):
            raise ValueError("Repository file conflicts with the local download cache")
        path = local_path(root, filename)
        skeleton = filename.endswith(".safetensors")
        fill = args.fill if skeleton else None
        record = state["files"].get(filename)
        if not args.force_download and record and path.is_file():
            stat = path.stat()
            if (record["fill"] == fill and record["size"] == stat.st_size
                    and record["mtime_ns"] == stat.st_mtime_ns):
                report("cached", filename)
                continue
        pending.append((filename, path, skeleton))

    skeleton_count = sum(skeleton for _, _, skeleton in pending)
    per_file_depth = (args.io_depth + skeleton_count - 1) // skeleton_count if skeleton_count else 1
    if skeleton_count:
        print(f"Writing {skeleton_count} safetensors files concurrently, io_depth={per_file_depth} per file", file=sys.stderr)
    stop = threading.Event()

    def download_file(item):
        filename, path, skeleton = item
        if stop.is_set():
            raise CancelledError()
        size = siblings[filename].get("size")
        url = client.file_url(args.repo_id, commit, filename)
        report("skeleton" if skeleton else "download", filename)

        def write(output):
            if skeleton:
                return write_skeleton(client, url, output, size, args.fill, per_file_depth, stop)
            return write_original(client, url, output, size)

        size = retry(lambda: atomic_write(path, write, direct=skeleton))
        return filename, {"fill": args.fill if skeleton else None, "size": size, "mtime_ns": path.stat().st_mtime_ns}

    # Start all pending safetensors files together. Each owns its pwrite pool.
    pending.sort(key=lambda item: not item[2])
    with ThreadPoolExecutor(max_workers=max(1, skeleton_count)) as files:
        futures = [files.submit(download_file, item) for item in pending]
        try:
            for future in as_completed(futures):
                try:
                    filename, record = future.result()
                except CancelledError:
                    continue  # Another file's failure is reported by its own future.
                state["files"][filename] = record
                atomic_write(state_path, lambda output: output.write(json.dumps(state).encode()))
        except BaseException:
            stop.set()
            for future in futures:
                future.cancel()
            raise
    return root


def main():
    parser = argparse.ArgumentParser(
        description="Download Hugging Face models with original safetensors headers and dummy weights.",
        epilog="All other files are downloaded unchanged. Default output: ./<model-name>.")
    parser.add_argument("repo_id", help="Model repository, e.g. Qwen/Qwen3-4B")
    parser.add_argument("filenames", nargs="*", help="Optional exact repository paths")
    parser.add_argument("--revision", default="main", help="Branch, tag or commit (default: main)")
    parser.add_argument("--local-dir", help="Destination directory")
    parser.add_argument("--include", nargs="+", default=[], help="Include quoted glob patterns")
    parser.add_argument("--exclude", nargs="+", default=[], help="Exclude quoted glob patterns")
    parser.add_argument("--fill", type=parse_fill, default="0xff", metavar="MODE_OR_INTEGER",
                        help="ftruncate (sparse, reads as zero), fallocate (preallocated, reads as zero), "
                             "or an integer byte value with memset semantics (default: 0xff)")
    parser.add_argument("--io-depth", type=int, default=64,
                        help="Write depth shared among pending safetensors files, rounded up per file (default: 64)")
    parser.add_argument("--force-download", action="store_true", help="Replace files even when the local cache matches")
    parser.add_argument("--token", default=None, help="HF access token (otherwise use environment or saved HF token)")
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    parser.add_argument("--timeout", type=float, default=60, help="Network timeout in seconds (default: 60)")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.io_depth <= 0:
        parser.error("--io-depth must be positive")
    if not hasattr(os, "O_DIRECT") or not hasattr(os, "pwrite"):
        parser.error("safetensors writing requires Linux O_DIRECT and pwrite support")
    try:
        if args.token is None:
            args.token = default_token()
        root = download(args)
    except urllib.error.HTTPError as error:
        print(f"error: Hugging Face returned HTTP {error.code} ({error.reason})", file=sys.stderr)
        return 1
    except (OSError, ValueError, EOFError, http.client.HTTPException) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    print(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
