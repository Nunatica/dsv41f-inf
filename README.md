# dsv41f-inf

Highly experimental inference engine for DeepSeek V4.1 Flash.

## Target system

9900x (or any zen5 cpus such as 9800x3d) + 192GiB ddr5 5600mhz + 7900xtx (or nvidia gpus such 3090, 4090 which has at least 24gb vram, not tested), Also you need decent SSD for gguf and engram weights.

## Dependencies and setup

The launcher requires Linux (`/proc` and cgroup v2 are used for memory/swap checks), Bash, Python 3, and a HIP or CUDA GPU backend. Run the commands below from the repository root.

### Common build tools

- A C/C++ compiler with C++17 support (GCC/G++ is used on the target system).
- CMake **3.24 or newer** and Ninja.
- OpenMP headers/runtime for the CPU backend (provided by GCC/G++ on Ubuntu/Debian; Clang builds need the matching OpenMP development package).
- Python 3 for model inspection and the server launcher. These scripts use only the Python standard library; no `pip install` or virtual environment is required for serving.

On Ubuntu/Debian:

```bash
sudo apt update
sudo apt install build-essential cmake ninja-build python3
cmake --version  # Must be 3.24 or newer; upgrade if your distro ships an older version.
ninja --version
python3 --version
```

The llama.cpp source is included under `vendor/llama.cpp`. The provided build disables OpenSSL and uses the included `web/` assets, so no OpenSSL development package, Node.js, or npm install is needed for serving.

### AMD GPU (ROCm / HIP)

Install an AMD GPU driver compatible with your GPU and ROCm release, plus **ROCm/HIP 6.1 or newer**. The build requires the HIP compiler/device libraries and the **hipBLAS and rocBLAS development libraries**, including their CMake package files. HIP was tested on RX 7900 XTX with ROCm 7.14.1.

Configure AMD's package repository for your distribution and install the driver and HIP SDK. On Ubuntu/Debian, after configuring the repository:

```bash
sudo apt install rocm-hip-sdk
```

For the default `/opt/rocm` installation, expose the tools and check that ROCm can see your GPU:

```bash
export ROCM_PATH=/opt/rocm
export PATH="$ROCM_PATH/bin:$PATH"
hipcc --version
rocminfo
BACKEND=hip GPU_ARCH=gfx1100 ./build-engine.sh
```

`gfx1100` is the default target for the RX 7900 XTX. For another GPU, set `GPU_ARCH` to its ROCm architecture. If ROCm is installed elsewhere, set `ROCM_PATH`, add its `bin` directory to `PATH`, and set `HIP_COMPILER` to its `llvm/bin/clang++` path. Ensure your user has access to `/dev/kfd` and the GPU render devices if `rocminfo` cannot access the GPU.

### NVIDIA GPU (CUDA, untested)

Install a compatible NVIDIA driver and the full CUDA Toolkit, including **nvcc, CUDA runtime development files, and cuBLAS**. A driver-only installation does not provide the compiler or development libraries. Use a host GCC/G++ version supported by your CUDA Toolkit. NVIDIA execution has not been tested on this host.

For a toolkit installed at `/usr/local/cuda`:

```bash
export PATH="/usr/local/cuda/bin:$PATH"
nvidia-smi
nvcc --version
BACKEND=cuda GPU_ARCH=native ./build-engine.sh
```

The CUDA build defaults to `GPU_ARCH=native`, so the GPU should be visible during compilation. Set `GPU_ARCH` explicitly when needed. `build-engine.sh` otherwise selects HIP first if `hipcc` is on `PATH`, then CUDA if `nvcc` is available; use `BACKEND` to choose when both are installed. Use separate `BUILD_DIR` values when building both backends (and pass the same `BUILD_DIR` to `run-server.sh`).

### Model files and runtime requirements

Get the model from [icecubetr/DeepSeek-V4.1-Flash-1017-dsx-2.6bit](https://huggingface.co/icecubetr/DeepSeek-V4.1-Flash-1017-dsx-2.6bit) and place the GGUF and its original FP8 Engram `.safetensors` shards in `models/`. Keep the included `models/dsv41f.jinja` chat template in place.
Alternately, you can use high quality model near original from [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF). In this case, do not download 8th shard (DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00008-of-00009.gguf), because it is engram shard.

The launcher defaults to `MODEL=models/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf` and `DSV4F_ENGRAM_DIR=models/`, both resolved relative to the repository root. Format selection requires an exact first filename: `DeepSeek-V4.1-Flash-1017-dsx-2.6bit.gguf` or `DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf`. Set `MODEL` and `DSV4F_ENGRAM_DIR` before launching if your files are elsewhere, keeping these filenames. For UD-Q4_K_XL, supply shards 1–7 and 9; the missing Engram shard 8 is replaced by the original FP8 Engram `.safetensors` in `DSV4F_ENGRAM_DIR`. Missing other shards or incompatible original Engram tables are rejected. Use a fast SSD with enough space for both the GGUF and Engram weights; Engram rows are read during inference.

| Environment variable | Default | Meaning |
| --- | ---: | --- |
| `DSV4F_RAM_BUDGET_MIB` | `184320` | `0`: original resident loader (Engram excluded); positive: total process-tree RAM ceiling. |
| `DSV4F_ADAPTIVE_ROUTING` | `0` | `0`: off; `1`: persist decode expert counters and use history for RAM/VRAM preload and eviction. Mutually exclusive with pruning. |
| `DSV4F_ADAPTIVE_PRUNING` | `0` | `0`: off; `1..50`: target percentage of routed expert weight bytes to exclude, with per-layer selections based on historical usage per byte. Mutually exclusive with routing. |
| `DSV4F_RAM_PRELOAD` | `0` | `1`: preload experts at startup when the RAM budget is positive; `0`: disabled. |
| `DSV4F_EXPERT_CACHE_MIB` | `14336` | Existing aggregate VRAM expert-cache ceiling. |
| `DSV4F_TAIL_SKIP` | `0` | Skip missing experts selected only at zero-based top-k positions `>= R` across a small pass; `0` computes all routes. Approximate: changes output, without renormalizing the remaining weights. |
| `DSV4F_TAIL_SKIP_MAX_TOKENS` | `16` | Maximum pass size for tail skip. Currently the GPU service handles 1–4 tokens; streamed prefill is unchanged. |

```bash
./run-server.sh                          # Tiered mode, 180 GiB RAM ceiling
DSV4F_RAM_BUDGET_MIB=0 ./run-server.sh     # Resident model weights; Engram stays on SSD
DSV4F_RAM_BUDGET_MIB=131072 ./run-server.sh # Tiered mode, 128 GiB RAM ceiling
```
Resident loading (`DSV4F_RAM_BUDGET_MIB=0`) allocates host weights in batches and reads the previous batch with O_DIRECT while allocating the next, avoiding a second copy of the payload in the system page cache. Both resident and tiered launches use `--load-mode dio`; the RAM budget controls expert residency, independently of the disk I/O mode. GPU uploads finish before this host pipeline starts. Each tensor remains contiguous; a tensor larger than the configured batch size is loaded as one batch. Pruned resident expert planes remain omitted. `DSV4F_RAM_PRELOAD` has no effect with a zero RAM budget because retained weights are already loaded at startup.

With a positive budget, pruning also removes excluded expert planes from the tiered weight descriptors. RAM preload fills only retained experts, stopping when they are all resident or the cache ceiling is reached. The budget is an upper limit, not a target allocation. Packed expert IDs retain their original GGUF offsets, so preload and inference read the same retained weights without modifying model files.

`DSV4F_RAM_PREFILL_UBATCH` controls the tiered prefill batch/ubatch ceiling
(default `10240`, accepted range `32..16384`). Bounded Engram row/block batching
is enabled by default (`DSV4F_ENGRAM_PREFILL_IO=1`); set it to `0` to disable it.
Explicit ubatch overrides remain supported.
The first-prefill test at 128 GiB measured **133.58 → 180.48 tok/s** on
`PROMPT_TEST.md` when increasing ubatch from 4096 to 10240. 12288 exceeded
the tested 24-GB GPU's available VRAM. Engram batching did not materially
improve throughput. See [the first-prefill results and RAM accounting fix](docs/ENGRAM_UBATCH_FIRST_128G_TEST.md).

Optionally, you can get MTP drafter from [here](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF/tree/main/dspark). Place `dspark-xs2.bin` and `dspark-xs2.json` in `models/`, then run:

```bash
DSV4F_MTP=1 ./run-server.sh
```

`MTP_MODEL` overrides the binary path; `MTP_CONFIG` overrides the JSON manifest
(default: the same basename with `.json`). The engine loads text MTP tensors
only and excludes vision, aligner, image, and vision router biases. The target
embedding/output head are shared. The additional weights use about 4.09 GiB
of VRAM, reducing the space available for the target expert cache.
MTP defaults to off (`DSV4F_MTP=0`); keep it off for benchmarks unrelated to MTP.

`DSV4F_DRAFT_N_MAX=1..5` limits proposals (default 1), and
`DSV4F_DRAFT_P_MIN=0..1` truncates them at the confidence threshold (default 0.25).

MTP is disabled by default because it does not improve any speed for target system.

### Adaptive expert pruning

Target model is too large to load entirely into RAM on many systems. The high-quality Unsloth Q4 model requires approximately 277.5 GiB for its weights alone, excluding Engram, exceeding even this project's 192 GiB target system. Adaptive expert pruning helps address this by recording expert usage on representative workloads and excluding the least-used experts, substantially reducing resident memory requirements at a potential cost in output quality.

See [Adaptive expert pruning](./ADAPTIVE_EXPERT_PRUNING.md) for setup, routing and loading behavior, memory savings, and history-based setting recommendations.

### Looped transformer

You can enable looped transformer to improve output quality.
Set `DSV4F_LOOP=1` to enable it (default: `0`, off).

See [Looped transformer](./LOOPED_TRANSFORMER.md) for setup, runtime settings and detailed description.

### Mirrored expert reads

Set `DSV4F_MODEL_MIRRORING=1` to read tiered expert weights from multiple SSDs.
The engine and `run-server.sh` default to off. The local `run-server-opt.sh`
opts in and accepts `DSV4F_MODEL_MIRRORING=0 ./run-server-opt.sh` to disable it.

Place a JSON file beside the first GGUF supplied to the loader. Replace the
`.gguf` suffix with `.mirror.json`. When the GGUF is a symlink, use the
directory containing the link. Keys are the original shard basenames. Each
value lists additional byte-identical copies, with relative paths resolved
against the JSON directory. For example, a partial manifest can contain

```json
{
  "DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00007-of-00009.gguf": [
    "/mnt/second-ssd/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00007-of-00009.gguf"
  ]
}
```

The engine divides cold prefill and pipelined preload batches by byte count
between the original shard and its copies. Each extra copy has a persistent
reader thread that submits Linux AIO independently. The threads are reused
across shards. Adjacent planes can still merge into one read on each device.
The cache publishes a batch only after all readers finish successfully.

Decode batches use the same parallel readers. Individual decode cache misses
and background prefetches select the copy with the fewest outstanding bytes,
rotating between equally busy copies. This balances concurrent CPU/service
reads across shards. A single plane is read from one copy, so sequential
misses alternate devices without splitting or duplicating their payload.

Unlisted shards, resident loading and external Engram tables keep their
original paths. Look for `[dsv4f-mirror]`
in the startup log to see which expert replicas were opened.

Keep copies unchanged while serving. With mirroring enabled, a missing or
invalid manifest, an unreadable configured expert copy, or a failed sample
check stops loading. Startup compares file sizes and samples the beginning,
middle and end. Verify full copies separately when preparing them. With
mirroring off the engine does not open the manifest or any replica.

### Dynamic quantization with imatrix.

Get imatrix from [here](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/main/imatrix_unsloth.gguf_file) to build your model.

```bash
./run-server-fit.sh --dry-run # Inspect the exported model and resident launch command
./run-server-fit.sh           # Load DeepSeek-V4.1-Flash-1017-Pruned.gguf into resident memory
```

The server fit launcher defaults to the exported
`models/DeepSeek-V4.1-Flash-1017-Pruned.gguf` (`MODEL` can override the path).
It disables additional pruning, requantization and adaptive routing. Neither an
imatrix nor routing history is required to serve the exported model.
`DSV4F_RAM_BUDGET_MIB=0` is forced to select the resident loader, which reads all
retained experts at startup instead of using an evictable RAM/SSD cache. Zero
selects residency rather than imposing a process RAM ceiling. The regular
launcher's available-memory check and swap protection remain active.
Engram tables stay external; MTP defaults to off and pinned host weights default
to on.

To create the exported model from the original Q4 weights:

```bash
./export-model-fit.sh --dry-run /path/to/export/fit-model.gguf
./export-model-fit.sh /path/to/export/fit-model.gguf
# --output /path/to/export/fit-model.gguf is also accepted.
MODEL=/path/to/export/fit-model.gguf DSV4F_RAM_PRELOAD=1 ./run-server.sh
```

`export-model-fit.sh` applies 20% adaptive pruning using the original model's
nonzero routing history. It uses
`models/DeepSeek-V4.1-Flash-1017-unsloth-imatrix.gguf` by default and fits retained
experts to a 180 GiB target, reserving 8 GiB for runtime allocations. Q3_K is
preferred, with importance-weighted Q2_0 for some layers when necessary;
gate/up/down use the same format within each layer. If the pruned MXFP4 weights
already fit, they are preserved. Requantization introduces additional quality loss.
Override `MODEL`, `DSV4F_IMATRIX`,
`DSV4F_RAM_BUDGET_MIB` or `DSV4F_FIT_RESERVE_MIB` through the environment when
needed. Relative output paths are resolved against the caller's working
directory. Parent directories are created for an actual export; `--dry-run`
only prints the exact file size, expert bpw and largest tensor allocation.

The exporter converts and writes one expert tensor at a time, copies the other
text weights, and bounds dirty output file-cache memory. It needs room on disk
for the resulting GGUF (about 170.6 GiB with the current default plan). Existing
files are never replaced; the completed file is published atomically. Conversion
errors remove the temporary output. Conversion is repeated only when exporting,
so subsequent loads need neither the imatrix nor the original routing history.

The exported GGUF is intended for this engine. It embeds the original-to-packed
expert mappings, allowing the loader to reconstruct the pruning mask and preserve
the original router biases. Exported files may use any `.gguf` filename and
already contain normalized engine metadata. Keep `DSV4F_RAM_FIT=0` and
`DSV4F_ADAPTIVE_PRUNING=0` when loading them (the regular launcher's defaults).
Engram tables are excluded from the export and still require the original FP8
`.safetensors` via `DSV4F_ENGRAM_DIR`, which defaults to the project's `models/`.

## Build and run

After installing the dependencies and placing the model files:

```bash
./build-engine.sh
./run-server.sh
```

## Performance

| Implementation | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| dsv41f-inf (dsx 2.6bpw, full weights on ram) | 254.19 | 21.09 |
| dsv41f-inf (dsx 2.6bpw, 128 GiB budget, preload on) | 172.03 | 13.99 |
| dsv41f-inf (unsloth Q4_K_XL, 180 GiB budget, preload on) | 120.79 | 7.34 |
| llama.cpp | - | - |

Data was measured at target system. test was done with same prompt with PROMPT_TEST.md

## Credits
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Xolotl](https://github.com/Indras-Mirror/Xolotl)
- [dsx](https://github.com/lxe/dsx)

## License
Project itself is under MIT License. included llama.cpp source follows its own license.

## Disclaimer
This project is not intended to use for serious tasks. Use it at your own risk.
