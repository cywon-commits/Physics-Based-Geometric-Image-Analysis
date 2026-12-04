"""Red-black breaks covariance under odd translations (colors swap). Measure the effect: shift masks by one pixel."""
import sys,json,numpy as np,pandas as pd,scipy.ndimage as ndi
sys.path[:0]=['/home/claude/work','/home/claude/work/manuscript_v2/code/revision2','/home/claude/work/manuscript_v2/code']
import schemes as S, t23_aniso as A
from t22_select import split_shapes
from bench_shapes import make2d
L2=json.load(open('data/t25_law_h1.5.json')); A.NH=6
rows=[]
for fam,i,seed in split_shapes(2,'test')[::3]:
    rng=np.random.default_rng(seed); m0,Tr,_=make2d(fam,rng)
    for p in (0.0,0.01):
        m=m0^(rng.random(m0.shape)<p) if p>0 else m0
        for mode in ('sync','redblack'):
            for N in (15,30):
                a=S.gen_mask(m,N,h=1.5,mode=mode)[1].astype(float); b=np.roll(S.gen_mask(np.roll(m,1,1),N,h=1.5,mode=mode)[1].astype(float),-1,1)
                ea=A.estimate(2,a,0,L2['c'],L2['b']); eb=A.estimate(2,b,0,L2['c'],L2['b'])
                rows.append(dict(fam=fam,noise=p,mode=mode,N=N,maxds=float(np.abs(a-b).max()),sign_diff=int(((a>0)!=(b>0)).sum()),rel=abs(ea/eb-1)))
df=pd.DataFrame(rows); df.to_csv('data/t62b_shift.csv',index=False)
print(df.groupby(['mode','N','noise']).agg(maxds=('maxds','max'),sign_sites=('sign_diff','sum'),masks_with_sign_diff=('sign_diff',lambda x:(x>0).sum()),max_rel=('rel','max'),n=('rel','size')).to_string())
