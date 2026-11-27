import sys,json,glob,zlib,numpy as np,pandas as pd,scipy.ndimage as ndi
from multiprocessing import Pool
sys.path[:0]=['/home/claude/work','/home/claude/work/manuscript_v2/code/revision2','/home/claude/work/manuscript_v2/code']
import schemes as S, t23_aniso as A, t60_cells as T
from t22_select import split_shapes
from bench_shapes import make2d,make3d
from readout import boundary
from skimage.filters import threshold_otsu
L2=json.load(open('data/t25_law_h1.5.json')); A.NH=6
def bench(dim):
    rows=[]
    for fam,i,seed in split_shapes(dim,'test'):
        rng=np.random.default_rng(seed); m0,Tr,_=(make2d if dim==2 else make3d)(fam,rng)
        for p in (0.0,0.002,0.01):
            m=m0^(rng.random(m0.shape)<p) if p>0 else m0
            for N in (8,10,15,20):
                s=S.gen_mask(m,N,h=1.5 if dim==2 else 2.0,mode='redblack')[1].astype(float)
                rows.append(dict(dim=dim,N=N,family=fam,noise=p,truth=Tr,est=A.estimate(2,s,0,L2['c'],L2['b']) if dim==2 else boundary(s)))
    return rows
def cells(a):
    f,cfg,noise=a; I0,L,ngt,merged=T.base(f); lo0,hi0,_=T.levels(I0)
    I=I0+np.random.default_rng(zlib.crc32(f.encode())).normal(0,noise*(hi0-lo0),I0.shape) if noise>0 else I0
    lo,hi,t=T.levels(I); P=8; crop=lambda z: z[P:-P,P:-P]; r=dict(img=f.split('/')[-1][:8],noise=noise,ngt=ngt,merged=merged)
    m0=np.pad(I>threshold_otsu(I),P,constant_values=False); g=np.clip((np.pad(I,P,constant_values=lo)-lo)/(hi-lo),0,1)
    for k,ff,dt in (('rbb',np.where(m0,1.0,-1.0),np.float32),('rbc',2*g-1,np.float64)):
        s=S.run(ff,30,h=1.5,mode='redblack',dtype=dt)[1]; r[k+'_n'],r[k+'_fp'],r[k+'_miss']=T.objs(crop(s)>0,L)
    return r
if __name__=='__main__':
    cfg=json.load(open('data/t60_cells_cfg.json')); te=sorted(glob.glob(T.ROOT+'/test/images/*.tif'))
    with Pool(2) as pool:
        C=pd.DataFrame(pool.map(cells,[(f,cfg,nz) for nz in (0.0,0.1,0.2) for f in te])); B=pd.DataFrame([x for rr in pool.map(bench,(2,3)) for x in rr])
    C.to_csv('data/t62c_cells_rb.csv',index=False); B.to_csv('data/t62c_bench_rbN.csv',index=False)
    for nz,Rn in C.groupby('noise'):
        for k in ('rbb','rbc'):
            e=np.abs(Rn[k+'_n']/Rn.ngt-1); em=np.abs(Rn[k+'_n']/Rn.merged-1)
            print(f'noise {nz} {k} err {100*e.mean():.1f} [{100*e.median():.1f}] | merged {100*em.mean():.1f} [{100*em.median():.1f}] | FP {Rn[k+"_fp"].mean():.1f} | missed {100*Rn[k+"_miss"].sum()/Rn.ngt.sum():.1f}')
    B['e']=100*(B.est/B.truth-1).abs(); nc=B[B.family!='near_touch']
    print(nc.groupby(['dim','N','noise','family']).e.mean().groupby(['dim','N','noise']).mean().unstack('noise').round(3).to_string())
