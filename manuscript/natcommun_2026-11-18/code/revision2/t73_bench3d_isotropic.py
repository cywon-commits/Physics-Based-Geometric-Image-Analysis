"""3D surface-area benchmark with isotropic DMI and readout stencils (J2 = 0, a_D = a_R = 1/6).

Protocol of the paper (t10_weighted.py + bench_run.py), applied to each stencil:
  generator h/J = 2, D/J = 1, N = 30 synchronous updates (fixed, not converged);
  m3bar = Voronoi-weighted mean of planar walls over the 41 primitive normals with |n|^2 <= 50;
  curvature law Delta(k) = b1 k + b2 k^2 + b3 k^3 from spheres (seed 11), k = 2/R;
  readout A = sum w / (m3bar + Delta(k_site)), k_site = |div n| of the sigma=1 smoothed field, clipped at 0.85;
  test set: 12 shapes x 7 families, flip rates 0, 0.2%, 1% (seeds of bench_run.py).
Planar walls: the paper used 60^3 boxes for all normals; walls of the highest-index normals are then only
4-5 voxels apart. Both box choices are reported ('L60' = paper, 'safe' = walls >= 9 voxels apart).
"""
import json, math, os, sys, time
import numpy as np, pandas as pd, scipy.ndimage as ndi
sys.path[:0] = ['/home/claude/work']
from bench_shapes import make3d, FAM3

OUT = '/home/claude/work/manuscript_v2/data/revision2/isotropic/'
R = np.roll
H, D, NSTEP, KMAX = 2.0, 1.0, 30, 0.85


def smooth(z, axes, a):
    for ax in axes:
        z = (1 - 2 * a) * z + a * (R(z, 1, ax) + R(z, -1, ax))
    return z


def grad(s, a):
    return [smooth(0.5 * (R(s, -1, ax) - R(s, 1, ax)), [b for b in range(3) if b != ax], a) if a else
            0.5 * (R(s, -1, ax) - R(s, 1, ax)) for ax in range(3)]


def generate(mask, aD, nsteps=NSTEP, w_init=2.3):
    b = np.asarray(mask, bool); f = np.where(b, 1.0, -1.0).astype(np.float32)
    xi = ndi.distance_transform_edt(b) - ndi.distance_transform_edt(~b)
    s = np.tanh(xi / w_init).astype(np.float32)
    g = grad(s, 0.0); nr = np.sqrt(sum(x * x for x in g)); sc = np.sqrt(np.maximum(0, 1 - s * s)) / np.maximum(nr, 1e-12)
    v = [x * sc for x in g]
    for _ in range(nsteps):
        gs = grad(s, aD)
        Hv = [sum(R(v[c], k, a) for a in range(3) for k in (1, -1)) + D * gs[c] for c in range(3)]
        Hs = sum(R(s, k, a) for a in range(3) for k in (1, -1)) + H * f
        Hn = np.sqrt(sum(x * x for x in Hv) + Hs * Hs); ok = Hn > 1e-12; Hm = np.maximum(Hn, 1e-12)
        v = [np.where(ok, x / Hm, y) for x, y in zip(Hv, v)]; s = np.where(ok, Hs / Hm, s)
    return s.astype(np.float64)


def tvw(s, aR):
    return 0.5 * np.sqrt(sum(x * x for x in grad(s, aR)))


def site_k(s):
    ss = ndi.gaussian_filter(s, 1.0, mode='wrap')
    g = [(R(ss, -1, a) - R(ss, 1, a)) * 0.5 for a in range(3)]
    nr = np.sqrt(sum(x * x for x in g)) + 1e-12
    n = [x / nr for x in g]
    return np.abs(-sum((R(n[a], -1, a) - R(n[a], 1, a)) * 0.5 for a in range(3)))


def readout(s, aR, mbar, b):
    k = np.clip(site_k(s), 0, KMAX)
    return float(np.sum(tvw(s, aR) / (mbar + b[0] * k + b[1] * k * k + b[2] * k ** 3)))


def normals41():
    cand = [(p, q, r) for p in range(0, 8) for q in range(0, p + 1) for r in range(0, q + 1)
            if p > 0 and math.gcd(math.gcd(p, q), r) == 1 and p * p + q * q + r * r <= 50]
    N = np.array(cand, float); N /= np.linalg.norm(N, axis=1)[:, None]
    u = np.random.default_rng(0).normal(size=(400000, 3)); u = np.sort(np.abs(u / np.linalg.norm(u, axis=1)[:, None]), axis=1)[:, ::-1]
    vw = np.bincount(np.argmax(u @ N.T, axis=1), minlength=len(cand)) / len(u)
    return cand, vw


def planar(aD, aR, boxmode):
    cand, vw = normals41(); m = []
    for (p, q, r) in cand:
        nn = math.sqrt(p * p + q * q + r * r)
        L = 60 if boxmode == 'L60' else int(30 * math.ceil(18 * nn / 30))
        L = max(L, 60)
        idx = np.indices((L,) * 3).astype(np.float64) + 0.5
        s = generate(((p * idx[0] + q * idx[1] + r * idx[2]) % L) < L / 2, aD)
        m.append(tvw(s, aR).sum() / (2 * L * L * nn))
    return float((vw * np.array(m)).sum()), m


def curvlaw(aD, aR, mbar):
    rng = np.random.default_rng(11); rows = []
    for d in (2, 3):                                   # keep the paper's RNG stream (2D disks drawn first)
        radii = [2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 16, 20, 28, 40] if d == 2 else [2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 13, 16, 20]
        for Rr in radii:
            for rep in range(6 if d == 2 else 3):
                n = int(2 * Rr + 24); c = n / 2 + rng.uniform(-.5, .5, d)
                if d == 2:
                    continue
                r = np.sqrt(sum((np.indices((n,) * 3)[a] - c[a]) ** 2 for a in range(3)))
                s = generate(r <= Rr, aD)
                rows.append((2 / Rr, tvw(s, aR).sum() / (4 * np.pi * Rr * Rr)))
    k, y = map(np.array, zip(*rows))
    return np.linalg.lstsq(np.c_[k, k * k, k ** 3], y - mbar, rcond=None)[0].tolist()


def test_set():
    seed = 20261118 + 7 * 38                           # 2D seeds come first in bench_run.py
    jobs = []
    for fam in FAM3:
        for split, nn in (('train', 3), ('test', 12)):
            for i in range(nn):
                seed += 1
                if split == 'test':
                    jobs.append((fam, i, seed))
    return jobs


if __name__ == '__main__':
    t0 = time.time()
    stencils = {'current': (0.0, 0.0), 'iso': (1 / 6, 1 / 6)}
    consts = {}
    for name, (aD, aR) in stencils.items():
        for box in ('L60', 'safe'):
            mbar, mlist = planar(aD, aR, box)
            b = curvlaw(aD, aR, mbar)
            consts[f'{name}_{box}'] = dict(aD=aD, aR=aR, mbar=mbar, b=b, m_planar=mlist)
            print(name, box, 'mbar', round(mbar, 5), 'b', np.round(b, 4), round(time.time() - t0), 's', flush=True)
    json.dump(consts, open(OUT + 't73_constants3d.json', 'w'), indent=1)
    rows = []
    for fam, i, seed in test_set():
        rng = np.random.default_rng(seed); m0, T, size = make3d(fam, rng)
        for p in (0.0, 0.002, 0.01):
            m = m0 ^ (rng.random(m0.shape) < p) if p > 0 else m0
            r = dict(family=fam, inst=i, noise=p, truth=T, size=size)
            for name, (aD, aR) in stencils.items():
                s = generate(m, aD)
                for box in ('L60', 'safe'):
                    c = consts[f'{name}_{box}']; r[f'{name}_{box}'] = readout(s, aR, c['mbar'], c['b'])
            rows.append(r)
        print(fam, i, round(time.time() - t0), 's', flush=True)
    t = pd.DataFrame(rows); t.to_csv(OUT + 't73_bench3d.csv', index=False)
    res = {}
    for col in [c for c in t.columns if c.startswith(('current', 'iso'))]:
        e = 100 * (t[col] / t.truth - 1).abs()
        res[col] = t.assign(e=e)[t.family != 'near_touch'].groupby(['noise', 'family']).e.mean().groupby('noise').mean().round(3).to_dict()
    json.dump({str(k): v for k, v in res.items()}, open(OUT + 't73_bench3d_summary.json', 'w'), indent=1)
    for k, v in res.items():
        print(k, v)
    print('time', round(time.time() - t0), 's')
