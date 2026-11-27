"""3D version of t71: isotropic stencils for the generator and the readout, planar walls.

Exchange:  J1 on the 6 axial bonds, J2 on the 12 face diagonals. On the cubic lattice the anisotropic
           q^4 term cancels at J2/J1 = 1/2 (face diagonals only); stiffness kept at J1 + 4 J2 = 1
           (J1 = 1/3, J2 = 1/6).
DMI:       G_x s = 1/2 [S_y S_z (s_{x+1} - s_{x-1})], S = [a, 1-2a, a] transverse smoothing;
           a = 1/6 cancels the anisotropic q^3 term.
Readout:   the same smoothed difference with weight aR in the TV density.
Walls:     all primitive normals (p,q,r), 0 <= p <= q <= r <= 4, h/J = 2 (3D readout), on periodic L^3 boxes
           with L = 60, 90 or 120 so that walls are at least 9 voxels apart (L/(2|n|) >= 9); a 60^3 box for
           every normal let neighboring walls interact for |n| >= 5.
Normals:   angle between the principal axis of the wall-weighted tensor of v and the true normal.
"""
import json, math, os, time
import numpy as np, pandas as pd, scipy.ndimage as ndi

OUT = '/home/claude/work/manuscript_v2/data/revision2/isotropic/'
os.makedirs(OUT, exist_ok=True)
R = np.roll


def smooth(z, axes, a):
    if a == 0:
        return z
    for ax in axes:
        z = (1 - 2 * a) * z + a * (R(z, 1, ax) + R(z, -1, ax))
    return z


def grad(s, a):
    out = []
    for ax in range(3):
        d = 0.5 * (R(s, -1, ax) - R(s, 1, ax))
        out.append(smooth(d, [b for b in range(3) if b != ax], a))
    return out


def nbsum(z, J1, J2):
    tot = J1 * sum(R(z, k, ax) for ax in range(3) for k in (1, -1))
    if J2:
        for a in range(3):
            for b in range(a + 1, 3):
                for ka in (1, -1):
                    za = R(z, ka, a)
                    tot = tot + J2 * (R(za, 1, b) + R(za, -1, b))
    return tot


def relax(f, J1, J2, D, aD, h, tol=1e-8, nmax=3000):
    m = f > 0
    xi = ndi.distance_transform_edt(m) - ndi.distance_transform_edt(~m)
    s = np.tanh(xi / 2.3)
    g = grad(s, 0.0); nr = np.sqrt(sum(x * x for x in g)); sc = np.sqrt(np.maximum(0, 1 - s * s)) / np.maximum(nr, 1e-12)
    v = [x * sc for x in g]
    for it in range(1, nmax + 1):
        g = grad(s, aD)
        Hv = [nbsum(v[c], J1, J2) + D * g[c] for c in range(3)]
        Hs = nbsum(s, J1, J2) + h * f
        H = np.sqrt(sum(x * x for x in Hv) + Hs * Hs)
        nv = [x / H for x in Hv]; ns = Hs / H
        d = max(max(np.abs(a - b).max() for a, b in zip(nv, v)), np.abs(ns - s).max())
        v, s = nv, ns
        if d < tol:
            break
    return v, s, it


CONFIGS = {
    'current':      dict(J1=1.0, J2=0.0, aD=0.0, aR=0.0),
    'readout_iso':  dict(J1=1.0, J2=0.0, aD=0.0, aR=1 / 6),
    'dmi_iso':      dict(J1=1.0, J2=0.0, aD=1 / 6, aR=0.0),
    'exch_iso':     dict(J1=1 / 3, J2=1 / 6, aD=0.0, aR=0.0),
    'dmi_readout_iso': dict(J1=1.0, J2=0.0, aD=1 / 6, aR=1 / 6),
    'all_iso':      dict(J1=1 / 3, J2=1 / 6, aD=1 / 6, aR=1 / 6),
}
AA = {'current_aa': 'current', 'all_iso_aa': 'all_iso', 'dmi_readout_iso_aa': 'dmi_readout_iso'}


def normals_set(nmax=4):
    out = []
    for p in range(0, nmax + 1):
        for q in range(p, nmax + 1):
            for r in range(max(q, 1), nmax + 1):
                if math.gcd(math.gcd(p, q), r) == 1:
                    out.append((p, q, r))
    return out


def box(nn, sep=9):
    for L in (60, 90, 120):
        if L / (2 * nn) >= sep:
            return L
    return 120


def run(h=2.0, L=None, D=1.0, K=4):
    sub = (np.arange(K) + 0.5) / K - 0.5
    rows = []
    for (p, q, r) in normals_set():
        nvec = np.array([r, q, p], float)          # array order (z, y, x) <- normal (x=p, y=q, z=r)
        nn = np.linalg.norm(nvec)
        L = box(nn)
        z, y, x = np.indices((L, L, L)) + 0.5
        lin = lambda dz, dy, dx: ((p * (x + dx) + q * (y + dy) + r * (z + dz)) % L) < L / 2
        fb = np.where(lin(0, 0, 0), 1.0, -1.0)
        cov = np.zeros((L, L, L))
        for dz in sub:
            for dy in sub:
                for dx in sub:
                    cov += lin(dz, dy, dx)
        faa = 2 * cov / K ** 3 - 1
        cache = {}
        for name in list(CONFIGS) + list(AA):
            c = CONFIGS[AA.get(name, name)]
            f = faa if name in AA else fb
            key = (name in AA, c['J1'], c['J2'], c['aD'])
            if key not in cache:
                cache[key] = relax(f, c['J1'], c['J2'], D, c['aD'], h)
            v, s, N = cache[key]
            g = grad(s, c['aR']); w = 0.5 * np.sqrt(sum(t * t for t in g))
            T = np.array([[np.sum(w * v[i] * v[j]) for j in range(3)] for i in range(3)])
            e = np.linalg.eigh(T)[1][:, -1]
            dev = math.degrees(math.acos(min(1.0, abs(e @ nvec) / nn)))
            rows.append(dict(config=name, h=h, p=p, q=q, r=r, L=L, m=w.sum() / (2 * L * L * nn), dev_deg=dev, N=N))
        print((p, q, r), [round(rr['m'], 4) for rr in rows[-len(CONFIGS) - len(AA):]], flush=True)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    t0 = time.time()
    t = run()
    t.to_csv(OUT + 't72_planar3d.csv', index=False)
    summ = {}
    for name, g in t.groupby('config', sort=False):
        summ[name] = dict(m_mean=float(g.m.mean()), m_spread_pct=float(100 * (g.m.max() - g.m.min()) / g.m.mean()),
                          m_std_pct=float(100 * g.m.std() / g.m.mean()), dev_mean_deg=float(g.dev_deg.mean()),
                          dev_max_deg=float(g.dev_deg.max()), N=int(g.N.max()), n_normals=int(len(g)))
    json.dump(summ, open(OUT + 't72_planar3d.json', 'w'), indent=1)
    for k, v in summ.items():
        print(f"{k:14s} m_mean {v['m_mean']:.4f} spread {v['m_spread_pct']:.2f}% std {v['m_std_pct']:.2f}% "
              f"normal dev mean {v['dev_mean_deg']:.3f} max {v['dev_max_deg']:.3f} deg  N {v['N']}")
    print('time', round(time.time() - t0), 's')
