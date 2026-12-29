#!/usr/bin/env python3
import struct, sys, json, os

class R:
    def __init__(self, f):
        self.f = f
    def read(self, n):
        b = self.f.read(n)
        if len(b) != n: raise EOFError
        return b
    def u32(self): return struct.unpack('<I', self.read(4))[0]
    def u64(self): return struct.unpack('<Q', self.read(8))[0]
    def i32(self): return struct.unpack('<i', self.read(4))[0]
    def i64(self): return struct.unpack('<q', self.read(8))[0]
    def f32(self): return struct.unpack('<f', self.read(4))[0]
    def f64(self): return struct.unpack('<d', self.read(8))[0]
    def string(self):
        n = self.u64(); return self.read(n).decode('utf-8', 'replace')

def read_val(r, t):
    if t == 0: return r.read(1)[0]
    if t == 1: return r.read(1)[0]
    if t == 2: return struct.unpack('<H', r.read(2))[0]
    if t == 3: return struct.unpack('<h', r.read(2))[0]
    if t == 4: return r.u32()
    if t == 5: return r.i32()
    if t == 6: return r.f32()
    if t == 7: return bool(r.read(1)[0])
    if t == 8: return r.string()
    if t == 9:
        et = r.u32(); n = r.u64()
        return [read_val(r, et) for _ in range(n)]
    if t == 10: return r.u64()
    if t == 11: return r.i64()
    if t == 12: return r.f64()
    raise ValueError('meta type %d' % t)

TYPES = {0:('F32',1,4),1:('F16',1,2),2:('Q4_0',32,18),3:('Q4_1',32,20),6:('Q5_0',32,22),7:('Q5_1',32,24),
         8:('Q8_0',32,34),9:('Q8_1',32,36),10:('Q2_K',256,84),11:('Q3_K',256,110),12:('Q4_K',256,144),
         13:('Q5_K',256,176),14:('Q6_K',256,210),15:('Q8_K',256,292),16:('IQ2_XXS',256,66),17:('IQ2_XS',256,74),
         18:('IQ3_XXS',256,98),19:('IQ1_S',256,50),20:('IQ4_NL',32,18),21:('IQ3_S',256,110),22:('IQ2_S',256,82),
         23:('IQ4_XS',256,136),24:('I8',1,1),25:('I16',1,2),26:('I32',1,4),27:('I64',1,8),28:('F64',1,8),
         29:('IQ1_M',256,56),30:('BF16',1,2),31:('TQ1_0',256,54),32:('TQ2_0',256,66),34:('TQ1_0',256,54)}

def open_gguf(path):
    f = open(path, 'rb')
    r = R(f)
    magic = r.read(4)
    assert magic == b'GGUF', magic
    ver = r.u32()
    n_tensors = r.u64(); n_meta = r.u64()
    meta = {}
    for _ in range(n_meta):
        k = r.string(); t = r.u32(); v = read_val(r, t)
        meta[k] = v
    tensors = []
    for _ in range(n_tensors):
        name = r.string(); nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        ttype = r.u32(); off = r.u64()
        tensors.append({'name':name,'dims':dims,'type':ttype,'offset':off})
    align = meta.get('general.alignment', 32)
    data_start = ((f.tell() + align - 1)//align)*align
    return f, ver, meta, tensors, data_start

def tbytes(t):
    name, be, bb = TYPES[t['type']]
    elems = 1
    for d in t['dims']: elems *= d
    assert elems % be == 0, (t['name'], elems, be)
    return elems//be*bb

if __name__ == '__main__':
    p = sys.argv[1]
    f, ver, meta, tensors, data_start = open_gguf(p)
    print('ver', ver, 'tensors', len(tensors), 'meta', len(meta), 'data_start', data_start)
    cmd = sys.argv[2] if len(sys.argv) > 2 else 'meta'
    if cmd == 'meta':
        for k, v in meta.items():
            if isinstance(v, list):
                if len(v) > 80: print(k, '= list[%d]'%len(v), v[:10], '...')
                else: print(k, '=', v)
            elif isinstance(v, str) and len(v) > 200: print(k, '= str[%d]'%len(v))
            else: print(k, '=', v)
    elif cmd == 'tensors':
        pref = sys.argv[3] if len(sys.argv) > 3 else ''
        for t in tensors:
            if pref in t['name']:
                print(t['name'], t['dims'], TYPES[t['type']][0], tbytes(t), t['offset'])
    elif cmd == 'find':
        # find shard for tensor
        pass
