"""PBGIA generator in d dimensions with three update schedules sharing the same fixed points (n parallel to H):
  sync     : all sites at once (the published scheme)
  redblack : the two sublattices of the bipartite lattice in turn (one update = both colors)
  damped   : n <- normalize((1-g) n + g H/|H|), g = gamma
The source f may be binary (+-1) or continuous in [-1,1]; float32 for binary masks reproduces the published code."""
import numpy as np, scipy.ndimage as ndi

def init(f, w_init=2.3, dtype=np.float32):
    b = f > 0
    xi = ndi.distance_transform_edt(b) - ndi.distance_transform_edt(~b)
    s = np.tanh(xi / w_init).astype(dtype)
    d = f.ndim
    g = [(np.roll(s, -1, a) - np.roll(s, 1, a)) * dtype(0.5) for a in range(d)]
    nr = np.sqrt(sum(x * x for x in g))
    sc = np.sqrt(np.maximum(0, 1 - s * s)) / np.maximum(nr, 1e-12)
    return [x * sc for x in g], s

def field(v, s, f, J, D, h):
    d = s.ndim
    nb = lambda z: sum(np.roll(z, k, a) for a in range(d) for k in (1, -1))
    Hv = [J * nb(v[c]) + D * (np.roll(s, -1, c) - np.roll(s, 1, c)) * 0.5 for c in range(d)]
    Hs = J * nb(s) + h * f
    return Hv, Hs

def run(f, nsteps=30, J=1.0, D=1.0, h=2.0, mode='sync', gamma=0.5, w_init=2.3, dtype=np.float32, v=None, s=None):
    f = np.asarray(f, dtype)
    if s is None: v, s = init(f, w_init, dtype)
    d = f.ndim
    par = (np.indices(f.shape).sum(0) % 2).astype(bool)
    def apply(v, s, mask, g=1.0):
        Hv, Hs = field(v, s, f, J, D, h)
        H = np.sqrt(sum(x * x for x in Hv) + Hs * Hs); ok = H > 1e-12; Hm = np.maximum(H, 1e-12)
        nv = [x / Hm for x in Hv]; ns = Hs / Hm
        if g != 1.0:
            nv = [(1 - g) * a + g * b for a, b in zip(v, nv)]; ns = (1 - g) * s + g * ns
            nn = np.sqrt(sum(x * x for x in nv) + ns * ns); nn = np.maximum(nn, 1e-12)
            nv = [x / nn for x in nv]; ns = ns / nn
        sel = ok if mask is None else (ok & mask)
        return [np.where(sel, a, b) for a, b in zip(nv, v)], np.where(sel, ns, s)
    for _ in range(nsteps):
        if mode == 'sync':
            v, s = apply(v, s, None)
        elif mode == 'redblack':
            v, s = apply(v, s, ~par); v, s = apply(v, s, par)
        elif mode == 'damped':
            v, s = apply(v, s, None, gamma)
        else:
            raise ValueError(mode)
    return v, s

def gen_mask(mask, nsteps=30, D=1.0, h=2.0, mode='sync', **kw):
    return run(np.where(np.asarray(mask, bool), 1.0, -1.0), nsteps, D=D, h=h, mode=mode, **kw)
