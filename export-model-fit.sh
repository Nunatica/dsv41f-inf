#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
usage() {
    cat <<'HELP'
Usage: ./export-model-fit.sh [--dry-run] OUTPUT.gguf
       ./export-model-fit.sh [--dry-run] --output OUTPUT.gguf

Export the run-server-fit.sh settings: adaptive pruning 20%, imatrix Q3_K/Q2_0
fit, and external Engram. Existing files are never overwritten.

Environment: MODEL, DSV4F_IMATRIX, DSV4F_ENGRAM_DIR, DSV4F_RAM_BUDGET_MIB
(default 184320), DSV4F_FIT_RESERVE_MIB (default 8192), DSV4F_CPU_THREADS,
BUILD_DIR and BUILD_JOBS. --dry-run plans only; it does not export weights.
HELP
}
output= dry_run=0
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry_run=1; shift ;;
        --output)
            [[ $# -ge 2 && -z $output ]] || { usage >&2; exit 2; }
            output=$2; shift 2 ;;
        --*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
        *) [[ -z $output ]] || { usage >&2; exit 2; }; output=$1; shift ;;
    esac
done
[[ -n $output ]] || { usage >&2; exit 2; }
[[ $output == *.gguf ]] || { echo 'Output path must end in .gguf.' >&2; exit 2; }
[[ $output == /* ]] || output="$PWD/$output"
[[ ! -e $output && ! -L $output ]] || { echo "Output already exists: $output" >&2; exit 1; }
export MODEL="${MODEL:-$ROOT/models/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf}"
export DSV4F_IMATRIX="${DSV4F_IMATRIX:-$ROOT/models/DeepSeek-V4.1-Flash-1017-unsloth-imatrix.gguf}"
export DSV4F_ENGRAM_DIR="${DSV4F_ENGRAM_DIR:-$ROOT/models}"
for name in MODEL DSV4F_IMATRIX DSV4F_ENGRAM_DIR; do
    [[ ${!name} == /* ]] || export "$name=$PWD/${!name}"
done
[[ -r $MODEL && -r $DSV4F_IMATRIX ]] || { echo 'MODEL and DSV4F_IMATRIX must be readable.' >&2; exit 1; }
export DSV4F_RAM_FIT=1 DSV4F_ADAPTIVE_PRUNING=20 DSV4F_ADAPTIVE_ROUTING=0 DSV4F_MTP=0
export DSV4F_RAM_BUDGET_MIB=${DSV4F_RAM_BUDGET_MIB:-184320}
export DSV4F_FIT_RESERVE_MIB=${DSV4F_FIT_RESERVE_MIB:-8192}
export DSV4F_CPU_THREADS=${DSV4F_CPU_THREADS:-12}
unset DSV4F_FIT_REPORT
for name in DSV4F_RAM_BUDGET_MIB DSV4F_FIT_RESERVE_MIB; do
    value=${!name}
    if [[ ! $value =~ ^[0-9]{1,8}$ ]] || ((10#$value < 1 || 10#$value > 16777216)); then
        echo "$name must be an integer in 1..16777216 MiB." >&2; exit 1
    fi
done
if ((10#$DSV4F_FIT_RESERVE_MIB >= 10#$DSV4F_RAM_BUDGET_MIB)); then
    echo 'Fit reserve must be smaller than the RAM budget.' >&2; exit 1
fi
export BUILD_DIR=${BUILD_DIR:-$ROOT/build}
[[ $BUILD_DIR == /* ]] || export BUILD_DIR="$PWD/$BUILD_DIR"
cd "$ROOT"
if [[ ! -f $BUILD_DIR/CMakeCache.txt && ! -x $BUILD_DIR/bin/dsv4f-export-fit ]]; then "$ROOT/build-engine.sh"; fi
if [[ -f $BUILD_DIR/CMakeCache.txt ]]; then
    cmake --build "$BUILD_DIR" --target dsv4f-export-fit -j "${BUILD_JOBS:-12}"
fi
args=(--model "$MODEL" --output "$output")
if ((dry_run)); then args+=(--dry-run); fi
exec "$BUILD_DIR/bin/dsv4f-export-fit" "${args[@]}"
