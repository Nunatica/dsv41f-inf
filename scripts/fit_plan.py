#!/usr/bin/env python3
"""Header-only, conservative preview of native resident-fit quantization."""
import json
import math
import os
from pathlib import Path
import re
import sys
from model_info import header, inspect, resident_pruning_plan


def preview(model, imatrix, budget_mib, reserve_mib, pruning=20):
    info = inspect(model)
    if info['format'] != 'ud-q4-k-xl':
        raise ValueError('RAM fit requires the native UD-Q4_K_XL model')
    pruning_plan = resident_pruning_plan(info, pruning)
    _, importance, _ = header(imatrix)
    importance = {name: (shape, typ) for name, shape, typ, _ in importance}
    sources = {}
    for path in info['shards']:
        _, tensors, _ = header(path)
        for name, shape, typ, _ in tensors:
            if re.fullmatch(r'blk\.\d+\.ffn_(gate|up|down)_exps\.weight', name):
                sources[name] = (shape, typ)
    groups = []
    for layer in pruning_plan['layers']:
        retained = len(layer['counts']) - len(layer['removed'])
        sizes = {'mxfp4': 0, 'q3_K': 0, 'q2_0': 0}
        for role in ('gate', 'up', 'down'):
            name = f"blk.{layer['layer']}.ffn_{role}_exps.weight"
            shape, typ = sources[name]
            if typ != 39 or len(shape) != 3 or shape[0] % 256:
                raise ValueError('RAM fit requires native MXFP4 expert tensors')
            counts = importance.get(name + '.counts')
            if (importance.get(name + '.in_sum2') != ([shape[0], shape[2]], 0) or
                    counts is None or counts[1] != 0 or math.prod(counts[0]) != shape[2]):
                raise ValueError('imatrix name/shape mismatch: ' + name)
            n = shape[0] * shape[1] * retained
            for fmt, block, size in (('mxfp4', 32, 17), ('q3_K', 256, 110), ('q2_0', 64, 18)):
                sizes[fmt] += n // block * size
        groups.append({'layer': layer['layer'], 'sizes': sizes, 'type': 'q3_K'})
    other = info['model_bytes'] - pruning_plan['original_bytes']
    ceiling = (budget_mib - reserve_mib) * (1 << 20) - other
    if ceiling <= 0:
        raise ValueError('RAM fit budget cannot cover non-expert weights and reserve')
    original = sum(g['sizes']['mxfp4'] for g in groups)
    used = sum(g['sizes']['q3_K'] for g in groups)
    if original <= ceiling:
        for g in groups:
            g['type'] = 'mxfp4'
        used = original
    elif used > ceiling:
        for g in sorted(groups, key=lambda g: g['sizes']['q3_K'] - g['sizes']['q2_0'], reverse=True):
            if used <= ceiling:
                break
            used -= g['sizes']['q3_K'] - g['sizes']['q2_0']
            g['type'] = 'q2_0'
        if used > ceiling:
            raise ValueError('RAM fit: retained experts cannot fit even in Q2_0; increase RAM budget')
    return {'budget_mib': budget_mib, 'reserve_mib': reserve_mib, 'pruning': pruning,
            'imatrix': str(Path(imatrix).resolve()), 'engram_resident': False,
            'source_retained_expert_bytes': original, 'resident_expert_bytes': used,
            'other_weight_bytes_upper_bound': other,
            'weight_bytes_upper_bound': used + other,
            'layers': [{'layer': g['layer'], 'type': g['type'], 'bytes': g['sizes'][g['type']]} for g in groups]}


if __name__ == '__main__':
    try:
        result = preview(sys.argv[1], sys.argv[2], int(os.environ['DSV4F_RAM_BUDGET_MIB']),
                         int(os.environ.get('DSV4F_FIT_RESERVE_MIB', '8192')),
                         int(os.environ.get('DSV4F_ADAPTIVE_PRUNING', '20')))
        print('Resident RAM fit (header estimate; native loader uses exact tensor payloads):')
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError) as error:
        print(f'[dsv4f-fit] {error}', file=sys.stderr)
        sys.exit(1)
