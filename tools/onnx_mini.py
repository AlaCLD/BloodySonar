"""Reads the parts of an ONNX file that matter here, without the onnx package."""
import struct, numpy as np

def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 127) << s; s += 7
        if c < 128: return r, i

def fields(b):
    i = 0
    while i < len(b):
        k, i = varint(b, i)
        f, w = k >> 3, k & 7
        if w == 0: v, i = varint(b, i)
        elif w == 1: v = b[i:i+8]; i += 8
        elif w == 2:
            n, i = varint(b, i); v = b[i:i+n]; i += n
        elif w == 5: v = b[i:i+4]; i += 4
        else: raise ValueError(w)
        yield f, w, v

def signed(v): return v - (1 << 64) if v >= 1 << 63 else v

def ints(vals):
    out = []
    for w, v in vals:
        if w == 0: out.append(signed(v))
        else:
            i = 0
            while i < len(v):
                x, i = varint(v, i); out.append(signed(x))
    return out

def tensor(b):
    dims, typ, name, raw, fl, i64, i32 = [], 1, '', None, [], [], []
    for f, w, v in fields(b):
        if f == 1: dims += ints([(w, v)])
        elif f == 2: typ = v
        elif f == 8: name = v.decode()
        elif f == 9: raw = v
        elif f == 4: fl += list(struct.unpack('<%df' % (len(v)//4), v))
        elif f == 7: i64 += ints([(w, v)])
        elif f == 5: i32 += ints([(w, v)])
    dt = {1: np.float32, 6: np.int32, 7: np.int64, 9: np.bool_, 10: np.float16, 11: np.float64}[typ]
    if raw is not None: a = np.frombuffer(raw, dt)
    else: a = np.array(fl or i64 or i32, dt)
    return name, a.reshape(dims)

def attr(b):
    name, val, il, fll = '', None, [], []
    for f, w, v in fields(b):
        if f == 1: name = v.decode()
        elif f == 2: val = struct.unpack('<f', v)[0]
        elif f == 3: val = signed(v)
        elif f == 4: val = v.decode('utf8', 'replace')
        elif f == 5: val = tensor(v)[1]
        elif f == 7: fll += list(struct.unpack('<%df' % (len(v)//4), v))
        elif f == 8: il += ints([(w, v)])
    return name, il or fll or val

class Node:
    def __init__(s, b):
        s.inp, s.out, s.name, s.op, s.attr = [], [], '', '', {}
        for f, w, v in fields(b):
            if f == 1: s.inp.append(v.decode())
            elif f == 2: s.out.append(v.decode())
            elif f == 3: s.name = v.decode()
            elif f == 4: s.op = v.decode()
            elif f == 5:
                k, x = attr(v); s.attr[k] = x

def vinfo(b):
    name, shape = '', []
    for f, w, v in fields(b):
        if f == 1: name = v.decode()
        elif f == 2:
            for f2, _, v2 in fields(v):
                if f2 == 1:
                    for f3, _, v3 in fields(v2):
                        if f3 == 2:
                            for f4, _, v4 in fields(v3):
                                if f4 == 1:
                                    d = '?'
                                    for f5, _, v5 in fields(v4): d = v5 if f5 == 1 else v5.decode()
                                    shape.append(d)
    return name, shape

class Graph:
    def __init__(s, path):
        s.nodes, s.init, s.inputs, s.outputs = [], {}, [], []
        for f, w, v in fields(open(path, 'rb').read()):
            if f == 7:
                for f2, w2, v2 in fields(v):
                    if f2 == 1: s.nodes.append(Node(v2))
                    elif f2 == 5:
                        n, t = tensor(v2); s.init[n] = t
                    elif f2 == 11: s.inputs.append(vinfo(v2))
                    elif f2 == 12: s.outputs.append(vinfo(v2))
