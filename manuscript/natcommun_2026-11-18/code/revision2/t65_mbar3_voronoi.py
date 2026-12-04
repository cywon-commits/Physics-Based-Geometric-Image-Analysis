"""Orientation average of the 3D planar metrication, m3_bar, from planar walls on periodic L^3 boxes with L=60, 90 or 120, the smallest
for which neighboring walls are at least nine voxels apart (t73_bench3d_isotropic.py).
Each primitive normal (p,q,r) in the fundamental wedge p>=q>=r>=0 is weighted by the solid angle of
its Voronoi cell on the unit sphere (Monte Carlo: uniform directions folded into the wedge and assigned
to the nearest normal). Reproduces the value used in the paper (1.0192). On 60^3 boxes for every normal
(data/revision2/t5_planes3d_L60.csv) the high-index walls interact and give 1.0160."""
import numpy as np, pandas as pd, sys
csv=sys.argv[1] if len(sys.argv)>1 else 'data/revision2/t5_planes3d.csv'
d=pd.read_csv(csv); P=d[['p','q','r']].to_numpy(float); P/=np.linalg.norm(P,axis=1,keepdims=True)
out=[]
for seed in range(5):
    rng=np.random.default_rng(seed); x=rng.normal(size=(2_000_000,3)); x/=np.linalg.norm(x,axis=1,keepdims=True)
    x=-np.sort(-np.abs(x),axis=1)                       # fold into the wedge |x|>=|y|>=|z|
    idx=np.argmax(x@P.T,axis=1); w=np.bincount(idx,minlength=len(P))/len(x)
    out.append(float(w@d.TV_per_area.to_numpy()))
print(f'normals: {len(P)}; m3_bar = {np.mean(out):.5f} +- {np.std(out):.1e} (5 seeds)')
