"""Interpolation-regularity check for the S^3 regular-value degree of the generated porous volume (and smooth controls)."""
import sys,json,numpy as np
from itertools import permutations
from scipy.optimize import nnls
sys.path[:0]=['/home/claude/work/manuscript_v2/code','/home/claude/work/manuscript_v2/code/revision2','/home/claude/work']
from new_quantitative_studies import shape3,generate3
from pbgia_s3_integer_degree import degree
rng=np.random.default_rng(6301)
targets=[t/np.linalg.norm(t) for t in rng.standard_normal((10,4))]
def hull_min_norm(n):
    """Minimum over all Freudenthal tetrahedra of the distance from 0 to the convex hull of the four vertex vectors."""
    shape=np.array(n.shape[:3]); origin=np.indices(tuple(shape-1)).reshape(3,-1).T; best=np.inf; ncand=0
    for perm in permutations(range(3)):
        off=np.zeros((4,3),int)
        for j,ax in enumerate(perm): off[j+1]=off[j]; off[j+1,ax]+=1
        V=np.stack([n[tuple((origin+o).T)] for o in off],1)            # (T,4 vertices,4 comps)
        G=np.einsum('tic,tjc->tij',V,V); mind=G.min(axis=(1,2))
        cand=np.nonzero(mind<0)[0]; ncand+=len(cand)                    # min pairwise dot >= 0 implies norm >= 1/2
        for t in cand:
            A=np.vstack([V[t].T,1e3*np.ones((1,4))]); b=np.r_[np.zeros(4),1e3]
            lam,_=nnls(A,b); best=min(best,float(np.linalg.norm(V[t].T@lam)))
    return best,ncand
out={}
for kind in ('porous','sphere','torus'):
    mask,_,_=shape3(68,kind); n=generate3(mask,30)
    res=[degree(n,target=tuple(t),boundary_report=False) for t in targets]
    degs=[r['integer_degree'] for r in res]; mh,nc=hull_min_norm(n)
    out[kind]=dict(degrees=degs,near_degenerate=[r['near_degenerate_tetrahedra'] for r in res],min_margin=min(r['min_barycentric_positive_coefficient'] for r in res),
                   min_interp_norm=mh,tets_with_antiparallel_vertices=nc)
    print(kind,out[kind],flush=True)
json.dump(out,open('/home/claude/work/data/t63_porous_regularity.json','w'),indent=1)
