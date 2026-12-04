"""Director defects of the synthetic fingerprint across Gaussian windows.
Minutiae reference: ends and branch points of the skeletons of both phases of the noise-free ridge field
(a ridge ending is a +1/2 end cap of the ridge and a -1/2 branch of the valley, and vice versa for a bifurcation).
Singular points: prescribed core (+1/2) and delta (-1/2)."""
import sys,json,numpy as np,scipy.ndimage as ndi,pandas as pd
sys.path[:0]=['/home/claude/work/manuscript_v2/code/revision2','/home/claude/work/manuscript_v2/code']
from dirscale import raw_tensor,qfield,charges
from skimage.morphology import skeletonize
D='/home/claude/work/manuscript_v2/data/revision2/fingerprint/'
z=np.load(D+'t67_fingerprint.npz'); meta=json.load(open(D+'t67_fingerprint.json'))
img,mask,ridge=z['img'],z['mask'],z['ridge']; lam=meta['lam']; core=meta['core']; delta=meta['delta']
inner=ndi.binary_erosion(mask,iterations=int(2.5*lam))
def endpoints(sk):
    nb=ndi.convolve(sk.astype(int),np.ones((3,3),int),mode='constant')-sk
    return np.argwhere(sk&(nb==1)), np.argwhere(sk&(nb>=3))
ref=[]
for ph in (ridge>0, ridge<=0):
    sk=skeletonize(ph&mask); e,b=endpoints(sk)
    ref+= [(r,c,+.5) for r,c in e]+[(r,c,-.5) for r,c in b]
ref=np.array([p for p in ref if inner[int(p[0]),int(p[1])]])
# merge branch-point pixel clusters
def merge(pts,rad=2.5):
    out=[]; used=np.zeros(len(pts),bool)
    for i,p in enumerate(pts):
        if used[i]: continue
        d=np.hypot(pts[:,0]-p[0],pts[:,1]-p[1]); g=(d<rad)&(pts[:,2]==p[2])&~used; used|=g; out.append(pts[g].mean(0))
    return np.array(out)
ref=merge(ref); sing=[(core[0],core[1],.5),(delta[0],delta[1],-.5)]
far=np.array([min(np.hypot(r-s[0],c-s[1]) for s in sing)>1.5*lam for r,c,_ in ref]); ref=ref[far]
R=raw_tensor(img); np.save(D+'t68_raw.npy',R)
rng=np.random.default_rng(0); rows=[]; dets={}
def match(det,ref,rad,sign=True):
    if len(det)==0 or len(ref)==0: return 0.0
    hit=0
    for r,c,k in det:
        d=np.hypot(ref[:,0]-r,ref[:,1]-c); ok=d<rad
        if sign: ok&=ref[:,2]==k
        hit+=ok.any()
    return hit/len(det)
for s in (1.5,2,3,4,6,8,10,12,16,20):
    q,_=qfield(R,s); k=charges(q); r,c=np.nonzero(k); keep=inner[r,c]&inner[np.minimum(r+1,k.shape[0]-1),np.minimum(c+1,k.shape[1]-1)]
    det=np.array([(rr+.5,cc+.5,k[rr,cc]) for rr,cc in zip(r[keep],c[keep])]) if keep.any() else np.zeros((0,3))
    dets[s]=det; rad=lam/2
    rnd=np.c_[np.argwhere(inner)[rng.choice(inner.sum(),len(det))] if len(det) else np.zeros((0,2)), det[:,2] if len(det) else []]
    flip=det.copy(); flip[:,2]*=-1 if len(det) else 1
    dcore=dict()
    for nm,(sr,sc,sk) in zip(('core','delta'),sing):
        cand=det[det[:,2]==sk] if len(det) else det
        dcore[nm]=float(np.min(np.hypot(cand[:,0]-sr,cand[:,1]-sc))) if len(cand) else np.nan
    rows.append(dict(sigma=s,n_plus=int((det[:,2]>0).sum()) if len(det) else 0,n_minus=int((det[:,2]<0).sum()) if len(det) else 0,
        net=float(det[:,2].sum()) if len(det) else 0.0,match_minutiae=match(det,ref,rad),match_random=match(rnd,ref,rad),match_flipped=match(flip,ref,rad),
        recall=match(ref,det,rad) if len(det) else 0.0,d_core=dcore['core'],d_delta=dcore['delta']))
t=pd.DataFrame(rows); t.to_csv(D+'t68_sigma.csv',index=False); print(t.round(3).to_string(index=False))
print('reference minutiae (+1/2 caps, -1/2 branches):',int((ref[:,2]>0).sum()),int((ref[:,2]<0).sum()),'lambda',lam)
np.save(D+'t68_ref.npy',ref); np.savez(D+'t68_dets.npz',**{f's{s}':v for s,v in dets.items()})
