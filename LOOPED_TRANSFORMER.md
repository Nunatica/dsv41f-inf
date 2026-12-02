# Looped transformer

The launchers support a local recurrent-depth adapter for DeepSeek V4.1.
See the [Looped DeepSeek-V4.1 article](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/)
and its [reference implementation](https://github.com/jasontitus/mlx-stq-trainer/tree/main/vllm_loop).

Get adapter file from [here](https://github.com/jasontitus/dsv41-loop-eval/releases).

## Setup and runtime settings

Run the commands below from the repository root.

Looping is disabled by default (`DSV4F_LOOP=0`). Set `DSV4F_LOOP=1` to enable it
with either `run-server-fit.sh` or `run-server.sh`. The fit launcher forwards
this switch; `run-server.sh` handles the related defaults and bundle validation.

When enabled, the adapter path defaults to `models/r5a-000300`. The engine reads the original
`loop.json`, entry and core/coda safetensors directly; no conversion or Python
packages are required. SHA256 and tensor geometry checks reject incompatible
or incomplete bundles.

```bash
./run-server-fit.sh                              # Stock mode, no adapter files required
DSV4F_LOOP=1 ./run-server-fit.sh --dry-run
DSV4F_LOOP=1 ./run-server-fit.sh                  # 2 passes, LoopCD off
DSV4F_LOOP=1 DSV4F_LOOP_PASSES=3 ./run-server-fit.sh
DSV4F_LOOP=1 DSV4F_LOOP_PASSES=2 DSV4F_LOOP_CD_OMEGA=0.3 ./run-server-fit.sh
DSV4F_LOOP=1 DSV4F_LOOP_PASSES=1 ./run-server-fit.sh # Stock graph/weights with bundle validation
DSV4F_LOOP=1 DSV4F_LOOP_DIR=/path/to/checkpoint ./run-server-fit.sh
```

`DSV4F_LOOP_PASSES` accepts `1..4` (default `2`; 4 reuses the last trained entry), and
`DSV4F_LOOP_CD_OMEGA` accepts `0..1` (default `0`, previous-pass reference).
With `DSV4F_LOOP=0`, the common launcher clears the related settings so an
inherited adapter path cannot enable looping implicitly.

## Execution

For R5-A, layers 24–35 repeat; pass 0 uses the frozen base, later passes use
core LoRA and gated workspace entry anchored at layer 24. Each pass restores
the anchor's HC pre state and owns independent local KV/rollback history.
Layers 36–39 use coda LoRA when depth exceeds one. LoopCD preserves each HC
stream's RMS and runs before the coda. Sessions include the bundle identity,
depth and LoopCD setting and reject mismatches.

## Precision and resource use

Adapter tensors and arithmetic use FP32 alongside this engine's existing
FP32 residual/projection path. The trained bundle came from MXFP4 weights;
the exported Q3_K/Q2_0 model has pruning and quantization differences, so the
article's quality/speed results do not establish parity for this engine.
Additional passes increase compute and KV/rollback memory. MTP remains off by
default; benchmarks unrelated to MTP must use `DSV4F_MTP=0`.

## Validation

Loop tests compare entry, LoopCD and every LoRA projection against independent
NumPy results on CPU/GPU, and check depths 1–4, ring rollback, session identity
and restoration across window sizes. CPU also checks prefill/decode parity.
The existing synthetic GPU graph shows drift across mixed prefill/decode
replays even without looping; GPU cache tests therefore use sequential decode.
One-pass stock comparison is bit-exact on CPU and uses relative RMSE on GPU
because independently allocated contexts can change FP16 reduction rounding.
