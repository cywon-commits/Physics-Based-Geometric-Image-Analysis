"""Non-convergence audit: sites that do not settle (period-2 cycles of the synchronous update)."""
import sys,glob,numpy as np,pandas as pd,scipy.ndimage as ndi
sys.path[:0]=['/home/claude/work','/home/claude/work/manuscript_v2/code/revision2','/home/claude/work/manuscript_v2/code']
from real_image_examples import generate_field
from t22_select import gen, split_shapes
from bench_shapes import make2d
import t60_cells as T
from skimage.filters import threshold_otsu
def run(m,h,N=30):
    out=[generate_field(m,k,h=h) for k in (N,N+1,N+2,200,201)]
    s30,s31,s32,s200,s201=[o[2].astype(float) for o in out]
    d1=np.abs(s31-s30); d2=np.abs(s32-s30); d200=np.abs(s201-s200)
    bad=d1>1e-3
    return dict(n_bad=int(bad.sum()),frac_bad=float(bad.mean()),max_d1=float(d1.max()),max_d2=float(d2.max()),bad200=int((d200>1e-3).sum()),
                diff_vs200=float(np.abs(s30-s200).max()))
rows=[]
for fam,i,seed in split_shapes(2,'test'):
    rng=np.random.default_rng(seed); m0,Tr,_=make2d(fam,rng)
    for p in (0.0,0.002,0.01):
        m=m0^(rng.random(m0.shape)<p) if p>0 else m0
        for h in (1.5,2.0): rows.append(dict(set='bench2d',fam=fam,inst=i,noise=p,h=h,**run(m,h)))
for f in sorted(glob.glob(T.ROOT+'/test/images/*.tif')):
    I,L,_,_=T.base(f); m=np.pad(I>threshold_otsu(I),8,constant_values=False)
    rows.append(dict(set='cells_bin',fam=f.split('/')[-1][:8],inst=0,noise=0,h=1.5,**run(m,1.5)))
df=pd.DataFrame(rows); df.to_csv('data/t61_cycles.csv',index=False)
g=df.groupby(['set','noise','h']).agg(images=('n_bad','size'),with_cycle=('n_bad',lambda x:(x>0).sum()),sites_mean=('n_bad','mean'),sites_max=('n_bad','max'),
                                        max_d1=('max_d1','max'),max_d2=('max_d2','max'),still_at200=('bad200',lambda x:(x>0).sum()))
print(g.to_string())
