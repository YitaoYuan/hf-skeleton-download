# hf-skeleton-download

Download Hugging Face models with original safetensors headers and dummy weights
for tests where weight values do not matter. Requires Python 3.9+ on 64-bit Linux
and uses only the standard library. The destination filesystem must support
`O_DIRECT`.

```bash
./hf_skeleton_download Qwen/Qwen3-4B --local-dir ./Qwen3-4B
./hf_skeleton_download Qwen/Qwen3-4B --local-dir ./Qwen3-4B --fill 0xff
```

The command downloads every repository file by default. Files other than
`.safetensors` are saved unchanged, including any alternative weight formats in
the repository. Each safetensors file keeps its exact original eight-byte length
prefix and JSON header, including padding. The payload is filled with the chosen
byte, and the logical file size matches the original.

`--fill` defaults to `0xff` and accepts three forms:

| Value | Payload creation |
| --- | --- |
| `ftruncate` | Extend the file with `os.ftruncate`. The payload reads as zero. After the aligned header write, the remaining payload uses sparse holes where supported. |
| `fallocate` | Preallocate the remaining payload with native Linux `fallocate64`, mode 0, through standard-library `ctypes`. The payload reads as zero. Requires filesystem support and space for the payload. |
| An integer, such as `0`, `42`, `255`, or `0xff` | Write the repeated byte in 8 MiB blocks using `O_DIRECT` and `pwrite`. Like C `memset`, the integer is converted to an unsigned byte (`value & 0xff`), so `-1` fills `0xff` and `256` fills `0x00`. |

Numeric `0` explicitly writes zero bytes. Changing fill modes regenerates the
safetensors files. Byte `0xff` may represent NaNs for floating-point tensors.

```bash
./hf_skeleton_download owner/model --fill ftruncate
./hf_skeleton_download owner/model --fill fallocate
./hf_skeleton_download owner/model --fill 0
./hf_skeleton_download owner/model --fill 0xff
```

## Direct writes and concurrency

The length prefix and original header are combined and padded to a multiple of
`BLOCK_SIZE` (8 MiB). Padding uses the numeric fill byte, or zero for `ftruncate`
and `fallocate`. Page-aligned memory from `mmap` supplies the write buffer.
Safetensors temporary files are opened with `O_DIRECT`, and the combined header
is written using `os.pwrite`.

For numeric fills, each subsequent write is one complete block, including the
last block. After all writes finish, `os.ftruncate` sets the exact original file
length. Header-only files and files smaller than one block follow the same rule.

All pending safetensors files are processed concurrently. `--io-depth` defaults
to 64. Each file owns a write thread pool with
`ceil(io_depth / number_of_pending_safetensors_files)` workers. For example, three
files each get 22 workers, allowing up to 66 payload writes in flight. Cached
files and ordinary files are excluded from this division. Each file uses at
most its assigned number of workers, and buffers are reused across writes.

```bash
./hf_skeleton_download owner/model --fill 0xff --io-depth 64 --local-dir ./model
```

`ftruncate` and `fallocate` perform an aligned header write followed by their
allocation operation. They do not submit payload-write tasks. Files are closed
before atomic replacement; the script does not call `fsync`.

## File selection and revisions

Arguments follow the model-download subset of `hf download`.

```bash
# Download specific files.
./hf_skeleton_download Qwen/Qwen3-4B config.json model.safetensors.index.json

# Filter repository paths using quoted glob patterns.
./hf_skeleton_download Qwen/Qwen3-4B --include '*.safetensors' '*.json'

# Ordinary .bin weights would otherwise be downloaded in full.
./hf_skeleton_download owner/model --exclude '*.bin' '*.h5'

# Resolve a branch, tag or commit to a fixed snapshot.
./hf_skeleton_download owner/model --revision my-tag --local-dir ./model
```

Without `--local-dir`, the destination is `./<model-name>`. All files in a run are
resolved against the same commit. Progress goes to stderr and the final directory
path goes to stdout.

Interactive terminals show one progress bar per file with bytes, percentage and
status. Safetensors progress counts logical bytes generated after successful
writes or allocation; ordinary files count downloaded bytes. Retries reset the
affected bar. Cached files show 100%. When the list exceeds the terminal height,
the live display prioritizes active files and prints all results at the end.
Redirected output emits one final progress line per file, without terminal
control sequences.

Use `HF_TOKEN`, a token saved by `hf auth login`, or `--token` for private or gated
repositories. `HF_HOME` and `HF_TOKEN_PATH` are honored. Mirrors can be selected
with `HF_ENDPOINT` or `--endpoint`.

```bash
HF_ENDPOINT=https://hf-mirror.com ./hf_skeleton_download Qwen/Qwen3-4B --local-dir ./Qwen3-4B
# Equivalent explicit option:
./hf_skeleton_download Qwen/Qwen3-4B --endpoint https://hf-mirror.com --local-dir ./Qwen3-4B
```

Completed files are tracked in `.cache/hf-skeleton-download/state.json` inside
the destination. Repeating a command skips matching completed files. A changed
revision, payload fill, file size or modification time causes the affected files
to be downloaded again. `--force-download` bypasses this check. Individual files
are replaced atomically, and interrupted files are retried from the beginning.

Model revisions and filters do not delete existing local files. Use a fresh
directory when you need an exact snapshot without older files.

## How it works

The script lists files through the Hugging Face model API. For safetensors, two
HTTP Range requests fetch the length prefix and header. If a server ignores
Range, the script reads only the header bytes and closes the response. The largest
tensor data offset determines payload length, which is checked against remote
file sizes. Tensor names, shapes, dtypes and offsets are preserved.

These files are intended for loading, layout and allocation tests. Sparse payloads
change storage behavior and are unsuitable for measuring real weight IO throughput.
