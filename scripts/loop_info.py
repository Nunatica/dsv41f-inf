#!/usr/bin/env python3
"""Validate a local sushi-dsv41-loop-v1 bundle before loading base weights."""
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys


def inspect_bundle(directory):
    path = Path(directory)
    meta = json.loads((path / 'loop.json').read_text())
    if meta['format'] != 'sushi-dsv41-loop-v1':
        raise ValueError('unsupported loop format')
    passes = os.environ.get('DSV4F_LOOP_PASSES', str(meta['passes']))
    if passes not in ('1', '2', '3', '4'):
        raise ValueError('DSV4F_LOOP_PASSES must be 1..4')
    omega = float(os.environ.get('DSV4F_LOOP_CD_OMEGA', '0'))
    if not math.isfinite(omega) or not 0 <= omega <= 1:
        raise ValueError('DSV4F_LOOP_CD_OMEGA must be finite in 0..1')
    for relative, expected in (
        ('entry.safetensors', meta['entry_sha256']),
        ('core/adapter.safetensors', meta['adapters']['core']['adapter_sha256']),
        ('coda/adapter.safetensors', meta['adapters']['coda']['adapter_sha256']),
    ):
        file = path / relative
        with file.open('rb') as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b''):
                digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f'SHA256 mismatch: {file}')
            stream.seek(0)
            header_size, = struct.unpack('<Q', stream.read(8))
            if header_size > min(16 << 20, file.stat().st_size - 8):
                raise ValueError(f'invalid safetensors header: {file}')
            header = json.loads(stream.read(header_size))
            for name, info in header.items():
                if name == '__metadata__':
                    continue
                begin, end = info['data_offsets']
                shape = info['shape']
                if (info['dtype'] != 'F32' or len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape)
                        or not 0 <= begin <= end <= file.stat().st_size - 8 - header_size
                        or end - begin != math.prod(shape) * 4):
                    raise ValueError(f'incompatible tensor: {name}')
    for role in ('core', 'coda'):
        cfg = json.loads((path / role / 'adapter_config.json').read_text())
        if (cfg['adapter_sha256'] != meta['adapters'][role]['adapter_sha256']
                or cfg['adapter_layers'] != meta['adapters'][role]['layers']
                or cfg['rank'] != meta['lora_rank']
                or cfg['alpha'] / cfg['rank'] != meta['lora_scale']):
            raise ValueError(f'incompatible {role} adapter config')
    return meta, int(passes), omega


if __name__ == '__main__':
    try:
        meta, passes, omega = inspect_bundle(sys.argv[1])
        print(f"Loop adapter: {Path(sys.argv[1]).resolve()} core={meta['core']} "
              f"passes={passes} LoopCD={omega:g} (FP32; pass 1 uses stock weights)")
    except (OSError, ValueError, KeyError, TypeError, IndexError, ZeroDivisionError, struct.error) as error:
        sys.exit(f'[dsv4f-loop] {error}')
