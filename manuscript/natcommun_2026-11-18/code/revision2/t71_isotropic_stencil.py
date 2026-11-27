"""Isotropic stencils for the generator and the readout (planar walls, 23 rational orientations).

Exchange:  J1 on axial bonds, J2 on diagonal bonds. J2/J1 = 1/4 cancels the anisotropic q^4 term;
           stiffness is kept fixed with J1 + 2 J2 = 1 (J1 = 2/3, J2 = 1/6).
DMI:       G_x s = 1/2[(1-2a)(s_{x+1,y}-s_{x-1,y}) + a sum_{+-}(s_{x+1,y+-1}-s_{x-1,y+-1})];
           a = 1/6 cancels the anisotropic q^3 term (diagonal/axial bond weight 1/4).
Readout:   the same smoothed difference with weight aR in the TV density and in nothing else.
Normals:   normal-angle bias from the wall-weighted tensor of v, as in t69.
Relaxation: synchronous updates to max|dn| < tol (converged fixed points).
Box: periodic 240^2 (walls >= 10.6 px apart); on 120^2 the smoothed readout stencils felt the
     neighboring wall at the highest-index orientations (up to 0.8% in m); the plain stencil did not.
"""
import json, math, os, sys, time
import numpy as np, pandas as pd, scipy.ndimage as ndi

OUT = '/home/claude/work/manuscript_v2/data/revision2/isotropic/'
os.makedirs(OUT, exist_ok=True)
R = np.roll


def grad(s, a):
    gx = 0.5 * ((1 - 2 * a) * (R(s, -1, 1) - R(s, 1, 1))
                + a * (R(R(s, -1, 1), 1, 0) - R(R(s, 1, 1), 1, 0) + R(R(s, -1, 1), -1, 0) - R(R(s, 1, 1), -1, 0)))
    gy = 0.5 * ((1 - 2 * a) * (R(s, -1, 0) - R(s, 1, 0))
                + a * (R(R(s, -1, 0), 1, 1) - R(R(s, 1, 0), 1, 1) + R(R(s, -1, 0), -1, 1) - R(R(s, 1, 0), -1, 1)))
    return gy, gx                                   # (row, col) components, like v = (vr, vc)


def nbsum(z, J1, J2):
    ax = R(z, 1, 0) + R(z, -1, 0) + R(z, 1, 1) + R(z, -1, 1)
    if J2 == 0:
        return J1 * ax
    dg = R(R(z, 1, 0), 1, 1) + R(R(z, 1, 0), -1, 1) + R(R(z, -1, 0), 1, 1) + R(R(z, -1, 0), -1, 1)
    return J1 * ax + J2 * dg


def relax(m, J1, J2, D, aD, h, tol=1e-9, nmax=4000):
    f = np.where(m, 1.0, -1.0)
    xi = ndi.distance_transform_edt(m) - ndi.distance_transform_edt(~m)
    s = np.tanh(xi / 2.3)
    gr, gc = grad(s, 0.0); nr = np.hypot(gr, gc); sc = np.sqrt(np.maximum(0, 1 - s * s)) / np.maximum(nr, 1e-12)
    vr, vc = gr * sc, gc * sc
    for it in range(1, nmax + 1):
        gr, gc = grad(s, aD)
        Hr = nbsum(vr, J1, J2) + D * gr
        Hc = nbsum(vc, J1, J2) + D * gc
        Hs = nbsum(s, J1, J2) + h * f
        H = np.sqrt(Hr * Hr + Hc * Hc + Hs * Hs)
        nvr, nvc, ns = Hr / H, Hc / H, Hs / H
        d = max(np.abs(nvr - vr).max(), np.abs(nvc - vc).max(), np.abs(ns - s).max())
        vr, vc, s = nvr, nvc, ns
        if d < tol:
            break
    return vr, vc, s, it


CONFIGS = {
    'current':        dict(J1=1.0, J2=0.0, aD=0.0, aR=0.0),
    'readout_iso':    dict(J1=1.0, J2=0.0, aD=0.0, aR=1 / 6),
    'readout_sobel':  dict(J1=1.0, J2=0.0, aD=0.0, aR=1 / 4),
    'exch_iso':       dict(J1=2 / 3, J2=1 / 6, aD=0.0, aR=0.0),
    'exch_dmi_iso':   dict(J1=2 / 3, J2=1 / 6, aD=1 / 6, aR=0.0),
    'dmi_readout_iso': dict(J1=1.0, J2=0.0, aD=1 / 6, aR=1 / 6),
    'all_iso':        dict(J1=2 / 3, J2=1 / 6, aD=1 / 6, aR=1 / 6),
}


def run(h, Lp=240, D=1.0):
    y, x = np.mgrid[:Lp, :Lp] + 0.5
    rows = []
    for p in range(0, 9):
        for q in range(1, 9):
            if p > q or math.gcd(p, q) != 1:
                continue
            m = ((-p * x + q * y) % Lp) < Lp / 2
            true = np.arctan2(q, -p); phi = np.arctan2(p, q)
            cache = {}
            for name, c in CONFIGS.items():
                key = (c['J1'], c['J2'], c['aD'])
                if key not in cache:
                    cache[key] = relax(m, c['J1'], c['J2'], D, c['aD'], h)
                vr, vc, s, N = cache[key]
                gr, gc = grad(s, c['aR']); w = 0.5 * np.hypot(gr, gc)
                Q = [(z * w).sum() for z in (vr * vr, vc * vc, vr * vc)]
                ph = 0.5 * np.arctan2(2 * Q[2], Q[1] - Q[0])
                rows.append(dict(config=name, h=h, p=p, q=q, phi=phi, m=w.sum() / (2 * Lp * np.hypot(p, q)),
                                 bias=np.angle(np.exp(2j * (ph - true))) / 2, N=N))
    return pd.DataFrame(rows)


def summarize(t):
    out = {}
    for (h, name), g in t.groupby(['h', 'config']):
        P = g.phi.to_numpy()
        S = np.c_[[np.sin(4 * j * P) for j in (1, 2, 3)]].T
        ab = np.linalg.lstsq(S, g.bias.to_numpy(), rcond=None)[0]
        A = np.c_[[np.cos(4 * j * P) for j in range(0, 4)]].T
        cm = np.linalg.lstsq(A, g.m.to_numpy(), rcond=None)[0]
        out[f'h{h}_{name}'] = dict(m_mean=float(g.m.mean()), m_spread_pct=float(100 * (g.m.max() - g.m.min()) / g.m.mean()),
                                   m_cos4=float(cm[1]), m_cos8=float(cm[2]), m_cos12=float(cm[3]),
                                   bias_a_deg=np.degrees(ab).tolist(), bias_max_deg=float(np.degrees(np.abs(g.bias).max())),
                                   N=int(g.N.max()))
    return out


if __name__ == '__main__':
    t0 = time.time()
    t = pd.concat([run(2.0), run(1.5)], ignore_index=True)
    t.to_csv(OUT + 't71_planar.csv', index=False)
    s = summarize(t)
    json.dump(s, open(OUT + 't71_planar.json', 'w'), indent=1)
    for k, v in s.items():
        print(f"{k:22s} m_mean {v['m_mean']:.4f} spread {v['m_spread_pct']:.2f}% cos4 {v['m_cos4']:+.5f} cos8 {v['m_cos8']:+.5f} "
              f"a1 {v['bias_a_deg'][0]:+.3f} a2 {v['bias_a_deg'][1]:+.3f} max|bias| {v['bias_max_deg']:.3f} N {v['N']}")
    print('time', round(time.time() - t0), 's')
