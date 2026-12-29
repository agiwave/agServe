#!/usr/bin/env python3
import sys, struct, numpy as np
sys.path.insert(0, 'tools')
from gguf_inspect import open_gguf, tbytes, TYPES

def read_tensor(f, data_start, t):
    name, be, bb = TYPES[t['type']]
    n = tbytes(t)
    f.seek(data_start + t['offset'])
    raw = f.read(n)
    if t['type'] == 0:
        return np.frombuffer(raw, dtype='<f4')
    if t['type'] == 1:
        return np.frombuffer(raw, dtype='<f2').astype(np.float32)
    if t['type'] == 30:
        u = np.frombuffer(raw, dtype='<u2').astype(np.uint32)
        return (u << 16).view(np.float32)
    if t['type'] == 8:
        a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        d = a[:, 0:2].copy().view('<f2').astype(np.float32)
        q = a[:, 2:].view(np.int8).astype(np.float32)
        return (q * d).reshape(-1)
    return None

p = sys.argv[1]
f, ver, meta, tensors, data_start = open_gguf(p)
for spec in sys.argv[2:]:
    # spec: exact name or substring
    for t in tensors:
        if t['name'] == spec or (spec.endswith('*') and t['name'].startswith(spec[:-1])) or ('*' in spec and spec.replace('*','') in t['name']):
            arr = read_tensor(f, data_start, t)
            if arr is None:
                print(t['name'], t['dims'], TYPES[t['type']][0], 'type', t['type'])
                continue
            print(t['name'], t['dims'], TYPES[t['type']][0], 'n=%d'%len(arr), 'mean=%.4f min=%.4f max=%.4f'%(arr.mean(), arr.min(), arr.max()), 'first=', np.round(arr[:8], 4))
