"""Packs the DeepFilterNet3 weights into one small file, laid out the way dsp/dfn.blood reads them.

usage: python convert_dfn.py <folder with enc/erb_dec/df_dec.onnx> <output file>
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from onnx_mini import Graph

src, out = sys.argv[1:3]
parts = []

class Net:
    def __init__(s, name):
        s.g = Graph(os.path.join(src, name))
        s.t = dict(s.g.init)
        for n in s.g.nodes:
            if n.op == 'Constant' and n.attr.get('value') is not None: s.t[n.out[0]] = n.attr['value']
        s.convs = [n for n in s.g.nodes if n.op in ('Conv', 'ConvTranspose')]
        s.eins = [n for n in s.g.nodes if n.op == 'Einsum']
        s.grus = [n for n in s.g.nodes if n.op == 'GRU']
        s.used = set()
    def w(s, node, i): s.used.add(node.inp[i]); return s.t[node.inp[i]]
    def conv(s, shape):
        """Next convolution; `shape` guards against reading the wrong one."""
        n = s.convs.pop(0); w = s.w(n, 1); assert list(w.shape) == shape, (n.name, w.shape, shape)
        return w, (s.w(n, 2) if len(n.inp) > 2 else None)
    def ein(s, shape):
        n = s.eins.pop(0); w = s.w(n, 1); assert list(w.shape) == shape, (n.name, w.shape); return w
    def gru(s, inp):
        n = s.grus.pop(0); W, R, B = s.w(n, 1), s.w(n, 2), s.w(n, 3)
        assert W.shape == (1, 768, inp) and R.shape == (1, 768, 256) and B.shape == (1, 1536) and n.attr['linear_before_reset'] == 1
        return W[0], R[0], B[0]

def put(name, a, shape):
    a = np.asarray(a, np.float32); assert list(a.shape) == shape, (name, a.shape, shape); parts.append((name, a))

def pointwise(n, name, c=64):
    w, b = n.conv([c, c, 1, 1]); put(name + '.pw', w[:, :, 0, 0].T, [c, c]); put(name + '.b', b, [c])
def sep(n, name):
    w, b = n.conv([64, 1, 1, 3]); assert b is None; put(name + '.dw', w[:, 0, 0].T, [3, 64]); pointwise(n, name)
def path(n, name):
    w, b = n.conv([64, 1, 1, 1]); put(name + '.w', w[:, 0, 0, 0], [64]); put(name + '.b', b, [64])
def gru(n, name):
    W, R, B = n.gru(256)
    # in slices of 64 outputs, each slice listed input by input
    cut = lambda m: m.reshape(12, 64, 256).transpose(0, 2, 1)
    put(name + '.w', cut(W), [12, 256, 64]); put(name + '.r', cut(R), [12, 256, 64])
    put(name + '.b', B.reshape(2, 12, 64), [2, 12, 64])

e = Net('enc.onnx')
w, b = e.conv([64, 1, 3, 3]); put('erb0.w', w[:, 0].transpose(1, 2, 0), [3, 3, 64]); put('erb0.b', b, [64])
sep(e, 'erb1'); sep(e, 'erb2'); sep(e, 'erb3')
w, b = e.conv([64, 1, 3, 3]); assert b is None; put('df0.w', w[:, 0].transpose(1, 2, 0), [3, 3, 64]); pointwise(e, 'df0')
sep(e, 'df1')
put('emb', e.ein([32, 96, 16]), [32, 96, 16]); put('enc.in', e.ein([16, 32, 16]), [16, 32, 16]); gru(e, 'enc.gru'); put('enc.out', e.ein([16, 16, 32]), [16, 16, 32])
m = [n for n in e.g.nodes if n.op == 'MatMul'][-1]; put('lsnr.w', e.w(m, 1)[:, 0], [512]); put('lsnr.b', e.t['lsnr_fc.0.bias'], [1])
mul, add = [n for n in e.g.nodes if n.op == 'Mul'][-1], [n for n in e.g.nodes if n.op == 'Add'][-1]
assert float(e.t[mul.inp[1]]) == 50 and float(e.t[add.inp[1]]) == -15

d = Net('erb_dec.onnx')
put('erb.in', d.ein([16, 32, 16]), [16, 32, 16]); gru(d, 'erb.gru0'); gru(d, 'erb.gru1'); put('erb.out', d.ein([16, 16, 32]), [16, 16, 32])
path(d, 'p3'); sep(d, 't3'); path(d, 'p2'); sep(d, 't2'); path(d, 'p1'); sep(d, 't1'); path(d, 'p0')
w, b = d.conv([1, 64, 1, 3]); put('mask.w', w[0, :, 0].T, [3, 64]); put('mask.b', b, [1])

f = Net('df_dec.onnx')
put('df.in', f.ein([8, 64, 32]), [8, 64, 32]); gru(f, 'df.gru0'); gru(f, 'df.gru1'); put('df.skip', f.ein([16, 32, 16]), [16, 32, 16])
w, b = f.conv([10, 32, 5, 1]); assert b is None; put('dfp.w', w[..., 0].transpose(2, 0, 1), [5, 10, 32]); pointwise(f, 'dfp', 10)
put('df.out', f.ein([16, 16, 60]), [16, 16, 60])

for n in (e, d, f): assert not n.convs and not n.eins and not n.grus, 'something was left out'
flat = np.concatenate([a.ravel() for _, a in parts]); half = flat.astype(np.float16)
assert np.isfinite(half).all()
open(out, 'wb').write(b'DFN3' + np.uint32(flat.size).tobytes() + half.tobytes())
print(f'{len(parts)} tensors, {flat.size} weights, {os.path.getsize(out)/1e6:.2f} MB; largest weight {np.abs(flat).max():.2f}, worst rounding {np.abs(half.astype(np.float32)-flat).max():.2e}')
