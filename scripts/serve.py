#!/usr/bin/env python3
"""Supervise resident or RAM-budgeted VRAM/RAM/direct-SSD inference."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen
from model_info import inspect, inspect_mtp, swap_protected, resident_pruned_bytes
from memory_budget import budget_bytes, memory_state, effective_budget


def proc_memory(pid):
    fields = {}
    for line in Path(f'/proc/{pid}/status').read_text().splitlines():
        if line.startswith(('VmRSS:', 'VmSwap:', 'VmLck:')):
            k, v, _ = line.split()
            fields[k.rstrip(':')] = int(v)*1024
    return fields


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--state-dir', type=Path, required=True)
    p.add_argument('--log-dir', type=Path, required=True)
    p.add_argument('command', nargs=argparse.REMAINDER)
    opts = p.parse_args()
    cmd = opts.command[1:] if opts.command[:1] == ['--'] else opts.command
    info = inspect(os.environ['MODEL'])
    if os.environ.get('DSV4F_MTP', '0') == '1':
        info['mtp'] = inspect_mtp(os.environ['MTP_MODEL'], os.environ.get('MTP_CONFIG'))
    if not swap_protected():
        raise RuntimeError('Swap protection is absent; refusing to start')
    mem = {k: int(v.split()[0])*1024 for k, v in (s.split(':', 1) for s in Path('/proc/meminfo').read_text().splitlines())}
    budget = budget_bytes()
    group = memory_state()
    requested_budget = budget
    budget = effective_budget(budget, group)
    child_env = os.environ.copy()
    if budget:
        child_env['DSV4F_RAM_BUDGET_MIB'] = str(budget // (1 << 20))
    pruning = int(os.environ.get('DSV4F_ADAPTIVE_PRUNING', '0'))
    fit = os.environ.get('DSV4F_RAM_FIT', '0') == '1'
    fit_report = opts.state_dir / f'resident-fit-{os.getpid()}.json'
    if fit:
        if not budget:
            raise RuntimeError('Resident RAM fit requires a positive enforced RAM budget')
        child_env['DSV4F_FIT_REPORT'] = str(fit_report.resolve())
        fit_report.unlink(missing_ok=True)
    skipped_bytes = resident_pruned_bytes(info, pruning) if not budget else 0
    info['resident_expert_bytes'] = info['expert_bytes'] - skipped_bytes
    info['pruned_expert_bytes'] = skipped_bytes
    resident_bytes = info['model_bytes'] - skipped_bytes + info.get('mtp', {}).get('model_bytes', 0)
    if not budget and mem['MemAvailable'] < resident_bytes + 2*(1<<30):
        raise RuntimeError(f"Need at least {(resident_bytes/(1<<30)+2):.1f} GiB available RAM for resident loading")
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    logfile = opts.log_dir/f'server-{stamp}.log'
    manifest = opts.state_dir/'server.json'
    host = os.environ.get('HOST', '127.0.0.1')
    if host in ('0.0.0.0', '::'):
        host = '127.0.0.1' if host == '0.0.0.0' else '[::1]'
    url = f"http://{host}:{os.environ.get('PORT', '8080')}"
    print(f"[dsv4f] {info['name']}: {info['model_bytes']/(1<<30):.2f} GiB in {len(info['shards'])} shards", flush=True)
    mode = f'VRAM/RAM/O_DIRECT SSD; process RAM cap={budget/(1<<30):.2f} GiB' if budget else 'resident loading (no mmap/lazy)'
    if fit:
        mode = f'imatrix resident RAM fit; Engram on O_DIRECT SSD; process RAM cap={budget/(1<<30):.2f} GiB'
    print(f'[dsv4f] swap forbidden; {mode}; log: {logfile}', flush=True)
    # Verbose GGUF tokenizer metadata can contain non-UTF-8 token bytes.
    child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding='utf-8', errors='replace', bufsize=1, env=child_env)
    def forward(sig, _):
        if child.poll() is None:
            child.send_signal(sig)
    signal.signal(signal.SIGINT, forward)
    signal.signal(signal.SIGTERM, forward)
    def copy_output():
        with logfile.open('w') as log:
            for line in child.stdout:
                log.write(line)
                log.flush()
                try:
                    print(line, end='', flush=True)
                except BrokenPipeError:
                    pass
    reader = threading.Thread(target=copy_output, daemon=True)
    reader.start()
    verified = False
    started = time.monotonic()
    try:
        while child.poll() is None:
            status = proc_memory(child.pid)
            if status.get('VmSwap', 0):
                raise RuntimeError('Server has swapped pages; stopping')
            if not verified:
                try:
                    with urlopen(url+'/health', timeout=1) as response:
                        health = json.load(response)
                    ready = health.get('status') == 'ok'
                except (URLError, TimeoutError, ValueError):
                    ready = False
                if ready:
                    if fit:
                        report = json.loads(fit_report.read_text())
                        if report['budget_bytes'] != budget or report['weight_bytes'] + report['reserve_bytes'] > budget:
                            raise RuntimeError('Resident RAM fit plan exceeds the effective budget')
                        if status.get('VmRSS', 0) < report['resident_expert_bytes'] * 0.97:
                            raise RuntimeError('Resident RAM fit weights are not fully resident')
                        info['resident_fit'] = report
                        info['resident_expert_bytes'] = report['resident_expert_bytes']
                        info['pruned_expert_bytes'] = info['expert_bytes'] - report['source_retained_expert_bytes']
                    if not budget and status.get('VmRSS', 0) < info['resident_expert_bytes']*0.97:
                        raise RuntimeError(f"Resident RSS {status.get('VmRSS',0)/(1<<30):.2f} GiB is smaller than active routed weights {info['resident_expert_bytes']/(1<<30):.2f} GiB")
                    verified = True
                    state = {**info, 'pid': child.pid, 'supervisor_pid': os.getpid(), 'url': url,
                             'log': str(logfile), 'command': cmd, 'memory': status,
                             'memory_budget_bytes': budget, 'requested_memory_budget_bytes': requested_budget, 'memory_tiers': 'resident-fit/engram-ssd' if fit else 'vram/ram/direct-ssd' if budget else 'resident',
                             'cgroup': memory_state(),
                             'engine_options': {k: child_env[k] for k in (
                                 'DSV4F_RAM_BUDGET_MIB', 'DSV4F_RAM_RESERVE_MIB', 'DSV4F_RAM_CACHE_MIB', 'DSV4F_RAM_UNLOCK_IO', 'DSV4F_RAM_PRELOAD', 'DSV4F_MODEL_MIRRORING', 'DSV4F_LOAD_PIPELINE_MIB', 'DSV4F_ADAPTIVE_ROUTING', 'DSV4F_ADAPTIVE_PRUNING',
                                 'DSV4F_RAM_FIT', 'DSV4F_IMATRIX', 'DSV4F_FIT_RESERVE_MIB',
                                 'DSV4F_LOOP', 'DSV4F_LOOP_DIR', 'DSV4F_LOOP_PASSES', 'DSV4F_LOOP_CD_OMEGA',
                                 'DSV4F_CPU_THREADS', 'DSV4F_VRAM_HEADROOM_MIB', 'DSV4F_VRAM_GUARD_MIB', 'DSV4F_EXPERT_CACHE_MIB',
                                 'DSV4F_WHOLE_EXPERT', 'DSV4F_BATCH_TRANSFERS', 'DSV4F_GPU_JOIN',
                                 'DSV4F_PINNED_COMPUTE', 'DSV4F_PINNED_WEIGHTS', 'DSV4F_EXPERT_GRAPHS', 'DSV4F_FUSED_HC_MIX',
                                 'DSV4F_KV_RESIDENT', 'DSV4F_MTP', 'MTP_MODEL', 'MTP_CONFIG', 'DSV4F_DRAFT_N_MAX', 'DSV4F_DRAFT_P_MIN',
                                 'DSV4F_GPU_SERVICE', 'DSV4F_GPU_WAIT', 'DSV4F_SKIP_NO_MISS', 'DSV4F_TAIL_SKIP', 'DSV4F_TAIL_SKIP_MAX_TOKENS', 'DSV4F_SERVICE_WAIT', 'DSV4F_SERVICE_CALLBACK_SPIN_US', 'DSV4F_SERVICE_IDLE_SPINS', 'DSV4F_SERVICE_PROFILE', 'DSV4F_CPU_SPIN_US', 'DSV4F_HC_WARP', 'DSV4F_HC_FULL', 'DSV4F_MXFP4_FUSED',
                                 'DSV4F_CPU_FAST_SYNC', 'DSV4F_CPU_PROFILE', 'DSV4F_CPU_PROFILE_TRACE', 'DSV4F_CPU_PROFILE_TRACE_TYPE', 'DSV4F_CPU_WORKER_PROFILE',
                                 'DSV4F_CPU_AFFINITY', 'DSV4F_CPU_SCHEDULE', 'DSV4F_CPU_ROW_CHUNK', 'DSV4F_CPU_MXFP4_ROWS', 'DSV4F_CPU_EXPERT_LEASE',
                                 'DSV4F_CPU_MXFP4_ISA', 'DSV4F_CPU_PTQ_ISA', 'DSV4F_CPU_PTQ_KERNEL', 'DSV4F_CPU_QUANT_ISA', 'DSV4F_CPU_Q3_K_KERNEL',
                                 'DSV4F_HC_POST_FULL',
                                 'DSV4F_PREFILL_STREAM', 'DSV4F_PREFILL_GROUP', 'DSV4F_PREFILL_GROUP_LEASE', 'DSV4F_PREFILL_BATCH_IO', 'DSV4F_PREFILL_IO_SORT', 'DSV4F_PREFILL_IO_PIPELINE', 'DSV4F_PREFILL_PINNED_STAGING', 'DSV4F_PREFILL_SCAN_CACHE', 'DSV4F_PREFILL_RAM_STATS', 'DSV4F_PREFILL_CACHE', 'DSV4F_PREFILL_CACHE_MIN_TOKENS', 'DSV4F_PREFILL_PROFILE',
                                 'DSV4F_PHASE_WORKSPACE', 'DSV4F_DECODE_BATCH', 'DSV4F_DECODE_UBATCH', 'DSV4F_RAM_PREFILL_UBATCH',
                                 'DSV4F_EXPERT_LOOKAHEAD', 'DSV4F_EXPERT_LOOKAHEAD_DEPTH', 'DSV4F_EXPERT_LOOKAHEAD_READ', 'DSV4F_EXPERT_LOOKAHEAD_SCORE', 'DSV4F_RAM_LOOKAHEAD', 'DSV4F_CACHE_POLICY', 'DSV4F_CACHE_DECAY_TOKENS', 'DSV4F_CACHE_REPLACE_RATIO', 'DSV4F_CACHE_TRACE',
                                 'DSV4F_PROFILE', 'DSV4F_SCHED_SUMMARY', 'DSV4F_STATIC_EXPERT_MAPS', 'DSV4F_INPUT_PROFILE', 'DSV4F_TIMELINE', 'DSV4F_TIMELINE_CONTROL',
                                 'DSV4F_V41_FQ_STORE_FUSED', 'DSV4F_V41_HC_MAT_SPLIT', 'DSV4F_V41_DIRECT_KV', 'DSV4F_V41_HISTORY_GPU', 'DSV4F_V41_COMPACT_KV', 'DSV4F_V41_MOE_OVERLAP',
                                 'DSV4F_V41_MOE_PIPELINE', 'DSV4F_V41_PTQ_DOT',
                                 'DSV4F_V41_CACHE_Q3_MIB', 'DSV4F_V41_CACHE_Q2_MIB', 'DSV4F_V41_CACHE_PTQ_MIB',
                                 'DSV4F_V41_SHARED_FUSED', 'GGML_HIP_Q8_TILE',
                                 'DSV4F_V41_ROUTE_FUSED', 'DSV4F_V41_ROUTER_FUSED', 'DSV4F_V41_ROUTE_FIRST', 'DSV4F_V41_ROUTE_PUBLISH_FUSED', 'DSV4F_V41_HC_POST_PRE_FUSED',
                                 'DSV4F_HIP_GRAPH_REBUILD',
                                 'DSV4F_ENGRAM_DIRECT_OUTPUT', 'DSV4F_ENGRAM_BUFFERED_IO', 'DSV4F_ENGRAM_GPU_FP8', 'DSV4F_ENGRAM_PREFILL_OVERLAP', 'DSV4F_ENGRAM_PREFETCH', 'DSV4F_ENGRAM_ASYNC_PROFILE', 'DSV4F_ENGRAM_OVERLAP', 'DSV4F_ENGRAM_DECODE', 'DSV4F_ENGRAM_CACHE_MIB', 'DSV4F_ENGRAM_DEDUP', 'DSV4F_ENGRAM_BATCH_IO', 'DSV4F_ENGRAM_PREFILL_IO', 'DSV4F_ENGRAM_PROFILE', 'DSV4F_ENGRAM_TRACE', 'GGML_CUDA_DISABLE_GRAPHS',
                                 'GGML_CUDA_GRAPH_OPT', 'GGML_CUDA_NO_PINNED',
                                 'GGML_HIP_SPARSE_FA', 'GGML_HIP_SPARSE_FA_DEBUG',
                                 'GGML_HIP_PREFILL_FA', 'GGML_HIP_PREFILL_FA_DEBUG', 'GGML_HIP_PREFILL_WMMA_OPT',
                                 'GGML_HIP_INDEXER_WMMA', 'GGML_HIP_PREFILL_FA_SPILL', 'GGML_HIP_Q2_MMQ_TUNE') if k in child_env},
                             'swap_protected': True, 'load_seconds': time.monotonic()-started}
                    temporary = manifest.with_suffix('.tmp')
                    temporary.write_text(json.dumps(state, indent=2))
                    temporary.replace(manifest)
                    print(f"[dsv4f] READY {url}; RSS={status['VmRSS']/(1<<30):.2f} GiB, swap=0", flush=True)
                elif time.monotonic()-started > float(os.environ.get('LOAD_TIMEOUT', '1800')):
                    raise RuntimeError('Model loading timed out')
            time.sleep(1 if not verified else 5)
        reader.join(timeout=2)
        return child.returncode
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if manifest.exists():
            try:
                if json.loads(manifest.read_text()).get('pid') == child.pid:
                    manifest.unlink()
            except (OSError, ValueError):
                pass
        if fit:
            fit_report.unlink(missing_ok=True)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError) as error:
        print(f'[dsv4f] {error}', file=sys.stderr)
        sys.exit(1)
