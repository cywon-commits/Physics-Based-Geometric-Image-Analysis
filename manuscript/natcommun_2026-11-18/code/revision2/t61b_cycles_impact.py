import sys,glob,zlib,numpy as np,pandas as pd,scipy.ndimage as ndi
sys.path[:0]=['/home/claude/work','/home/claude/work/manuscript_v2/code/revision2','/home/claude/work/manuscript_v2/code']
from real_image_examples import generate_field
from gray import gen_gray
import gray as G
import t60_cells as T, inspect
from skimage.filters import threshold_otsu
from t22_select import gen, split_shapes
from bench_shapes import make3d
from readout import boundary
print(inspect.signature(G.gen_gray))
rows=[]
for f in sorted(glob.glob(T.ROOT+'/test/images/*.tif')):
    I,L,ngt,merged=T.base(f); lo,hi,t=T.levels(I); P=8
    m=np.pad(I>threshold_otsu(I),P,constant_values=False); g=np.clip((np.pad(I,P,constant_values=lo)-lo)/(hi-lo),0,1)
    r=dict(img=f.split('/')[-1][:8],ngt=ngt)
    for N in (30,31,200,201):
        sb=generate_field(m,N,h=1.5)[2]; r[f'bin{N}']=ndi.label(sb>0)[1]
        sc=G.gen_gray(2*g-1,h=1.5,N=N) if 'N' in inspect.signature(G.gen_gray).parameters else None
        if sc is not None:
            sc=sc[2] if isinstance(sc,tuple) else sc; r[f'cont{N}']=ndi.label(sc>0)[1]
            if N in (30,31): r[f'cont_s{N}']=sc
    r['cont_bad']=int((np.abs(r.pop('cont_s31')-r.pop('cont_s30'))>1e-3).sum()) if 'cont_s30' in r else -1
    rows.append(r)
df=pd.DataFrame(rows); df.to_csv('data/t61b_cells_counts.csv',index=False)
for k in ('bin','cont'):
    if f'{k}30' in df:
        print(k,'images where count differs N30 vs N31:',(df[f'{k}30']!=df[f'{k}31']).sum(),' max |diff|',(df[f'{k}30']-df[f'{k}31']).abs().max(),
              ' mean count err N30 %.4f N31 %.4f N200 %.4f'%tuple(np.mean(np.abs(df[f'{k}{N}']/df.ngt-1)) for N in (30,31,200)))
print('continuous source: images with sites changing >1e-3 at N=30:',(df.cont_bad>0).sum(),'max sites',df.cont_bad.max())
# 3D benchmark
mx=0;cnt=0;dA=0
for fam,i,seed in split_shapes(3,'test'):
    rng=np.random.default_rng(seed); m0,Tr,_=make3d(fam,rng)
    for p in (0.0,0.01):
        m=m0^(rng.random(m0.shape)<p) if p>0 else m0; a=gen(3,m,1.0,2.0,30); b=gen(3,m,1.0,2.0,31)
        d=np.abs(a-b); mx=max(mx,d.max()); cnt+=int((d>1e-3).any()); dA=max(dA,abs(boundary(a)/boundary(b)-1))
print('3D benchmark: masks with sites changing >1e-3:',cnt,'of',2*len(split_shapes(3,'test')),' max|ds|',round(mx,4),' max rel change in area readout',dA)
