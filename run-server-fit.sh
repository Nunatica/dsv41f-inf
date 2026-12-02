#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"

# The exported GGUF already contains packed, quantized experts and their IDs.
export MODEL="${MODEL:-$ROOT/models/DeepSeek-V4.1-Flash-1017-Pruned.gguf}"
[[ -r "$MODEL" ]] || { echo "Cannot read exported model: $MODEL" >&2; exit 1; }
export DSV4F_ENGRAM_DIR="${DSV4F_ENGRAM_DIR:-$ROOT/models}"
export DSV4F_RAM_FIT=0
export DSV4F_ADAPTIVE_PRUNING=0
export DSV4F_ADAPTIVE_ROUTING=0
# Zero selects the resident loader: load all experts at startup, without an
# evictable RAM/SSD cache. run-server.sh retains O_DIRECT loading and swap protection.
export DSV4F_RAM_BUDGET_MIB=0
export DSV4F_RAM_PRELOAD=0
export DSV4F_PINNED_WEIGHTS=${DSV4F_PINNED_WEIGHTS:-1}
export DSV4F_MTP=${DSV4F_MTP:-0}

# Common launcher handles the adapter settings when explicitly enabled.
export DSV4F_LOOP=${DSV4F_LOOP:-0}

# This exported model has Q3_K/Q2_0 experts, with no PTQ1_0 tier. Reuse the
# entire aggregate ceiling instead of inheriting the DSX launcher's 8:1:5 split.
# 14 GiB defaults to 12 GiB Q3_K + 2 GiB Q2_0; physical VRAM/headroom/guard
# still constrain allocation. Preserve explicit per-format overrides, even zero.
export DSV4F_EXPERT_CACHE_MIB=${DSV4F_EXPERT_CACHE_MIB:-14336}
cache_budget_mib=$DSV4F_EXPERT_CACHE_MIB
if [[ ! $cache_budget_mib =~ ^[0-9]{1,14}$ ]] || ((10#$cache_budget_mib > 17592186044415)); then
    echo 'DSV4F_EXPERT_CACHE_MIB must be a nonnegative integer in MiB.' >&2; exit 1
fi
cache_budget_mib=$((10#$cache_budget_mib))
cache_q3_mib=$((cache_budget_mib * 6 / 7))
export DSV4F_V41_CACHE_Q3_MIB=${DSV4F_V41_CACHE_Q3_MIB-$cache_q3_mib}
export DSV4F_V41_CACHE_Q2_MIB=${DSV4F_V41_CACHE_Q2_MIB-$((cache_budget_mib - cache_q3_mib))}
export DSV4F_V41_CACHE_PTQ_MIB=${DSV4F_V41_CACHE_PTQ_MIB-0}

exec "$ROOT/run-server.sh" "$@"
