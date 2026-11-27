"""Compare update schedules: sync (published), red-black (semi-synchronous), damped (gamma=0.5)."""
import sys,json,glob,time,numpy as np,pandas as pd,scipy.ndimage as ndi
from multiprocessing import Pool
sys.path[:0]=['/home/claude/work','/home/claude/work/manuscript_v2/code/revision2','/home/claude/work/manuscript_v2/code']
import schemes as S, t23_aniso as A
from t22_select import split_shapes
from bench_shapes import make2d,make3d
from readout import boundary
from skimage.filters import threshold_otsu
import t60_cells as T
L2=json.load(open('data/t25_law_h1.5.json')); A.NH=6
MODES=['sync','redblack','damped']
def s_of(m,N,h,mode,dim):
    return S.gen_mask(m,N,h=h,mode=mode)[1].astype(np.float64)
def bench2(mode):
    rows=[]
    for fam,i,seed in split_shapes(2,'test'):
        rng=np.random.default_rng(seed); m0,Tr,_=make2d(fam,rng)
        for p in (0.0,0.002,0.01):
            m=m0^(rng.random(m0.shape)<p) if p>0 else m0
            for N in (30,60):
                s=s_of(m,N,1.5,mode,2); rows.append(dict(dim=2,mode=mode,N=N,family=fam,inst=i,noise=p,truth=Tr,est=A.estimate(2,s,0,L2['c'],L2['b'])))
    return rows
def bench3(mode):
    rows=[]
    for fam,i,seed in split_shapes(3,'test'):
        rng=np.random.default_rng(seed); m0,Tr,_=make3d(fam,rng)
        for p in (0.0,0.002,0.01):
            m=m0^(rng.random(m0.shape)<p) if p>0 else m0
            for N in (30,60):
                s=s_of(m,N,2.0,mode,3); rows.append(dict(dim=3,mode=mode,N=N,family=fam,inst=i,noise=p,truth=Tr,est=boundary(s)))
    return rows
def cells(mode):
    rows=[]
    for f in sorted(glob.glob(T.ROOT+'/test/images/*.tif')):
        I,L,ngt,merged=T.base(f); lo,hi,t=T.levels(I); P=8
        mb=np.pad(I>threshold_otsu(I),P,constant_values=False); g=np.clip((np.pad(I,P,constant_values=lo)-lo)/(hi-lo),0,1)
        r=dict(mode=mode,img=f.split('/')[-1][:8],ngt=ngt)
        for src,ff,dt in (('bin',np.where(mb,1.0,-1.0),np.float32),('cont',2*g-1,np.float64)):
            v,s30=S.run(ff,30,h=1.5,mode=mode,dtype=dt); v1,s31=S.run(ff,1,h=1.5,mode=mode,dtype=dt,v=v,s=s30)
            v2,s200=S.run(ff,170,h=1.5,mode=mode,dtype=dt,v=v,s=s30); v3,s201=S.run(ff,1,h=1.5,mode=mode,dtype=dt,v=v2,s=s200)
            r[src+'_bad30']=int((np.abs(s31-s30)>1e-3).sum()); r[src+'_bad200']=int((np.abs(s201-s200)>1e-3).sum()); r[src+'_maxd30']=float(np.abs(s31-s30).max())
            for N,ss in ((30,s30),(31,s31),(200,s200)): r[f'{src}_n{N}']=ndi.label(ss>0)[1]
        rows.append(r)
    return rows
if __name__=='__main__':
    out={}
    # A. checkerboard
    for dim,h in ((2,1.5),(2,2.0),(3,2.0)):
        n=16; cb=(np.indices((n,)*dim).sum(0)%2==0); fs=np.where(cb,1.0,-1.0)
        for mode in MODES:
            s30=S.gen_mask(cb,30,h=h,mode=mode)[1]; s31=S.gen_mask(cb,31,h=h,mode=mode)[1]
            out[f'cb_{dim}d_h{h}_{mode}']=dict(corr30=float(np.mean(s30*fs)),corr31=float(np.mean(s31*fs)),maxd=float(np.abs(s31-s30).max()))
    print(json.dumps(out,indent=0))
    # B. residual decay on clean ellipses (2D, h=1.5) and a weak uniform source
    from scipy.spatial import cKDTree
    def resid(v,s,f,h):
        Hv,Hs=S.field(v,s,f,1.0,1.0,h); H=np.sqrt(sum(x*x for x in Hv)+Hs*Hs)
        return np.sqrt(sum((a-b/H)**2 for a,b in zip(v,Hv))+(s-Hs/H)**2)
    rng=np.random.default_rng(55601); dec=[]
    for inst in range(12):
        n=128; t=rng.uniform(0,np.pi); R=float(np.exp(rng.uniform(np.log(6),np.log(26)))); ar=rng.uniform(1.5,3); a=min(R*np.sqrt(ar),50); b=R/np.sqrt(ar)
        y,x=np.mgrid[:n,:n]-(n-1)/2; c,s_=np.cos(t),np.sin(t); u=c*x+s_*y; vv=-s_*x+c*y; m=(u/a)**2+(vv/b)**2<=1; f=np.where(m,1.0,-1.0)
        for mode in MODES:
            v,s=S.init(f.astype(np.float64),dtype=np.float64)
            for N in range(1,61):
                v,s=S.run(f,1,h=1.5,mode=mode,dtype=np.float64,v=v,s=s)
                if N in (5,10,20,30,40,60):
                    w=np.abs(s)<0.95; dec.append(dict(inst=inst,mode=mode,N=N,res=float(resid(v,s,f,1.5)[w].mean())))
    dec=pd.DataFrame(dec); dec.to_csv('data/t62_decay.csv',index=False); print(dec.groupby(['mode','N']).res.mean().unstack(0).to_string())
    # weak uniform source with random initial noise: relaxation factor per update
    wk=[]
    for fval in (0.05,0.2,0.5,1.0):
        n=32; rng2=np.random.default_rng(3); f=np.full((n,n),fval)
        for mode in MODES:
            v,s=S.init(f,dtype=np.float64); v=[x+0.05*rng2.standard_normal(x.shape) for x in v]; nn=np.sqrt(sum(x*x for x in v)+s*s); v=[x/nn for x in v]; s=s/nn
            hist=[]
            for N in range(1,41):
                v,s=S.run(f,1,h=1.5,mode=mode,dtype=np.float64,v=v,s=s); hist.append(np.sqrt(sum((x*x).mean() for x in v)))
            rate=(hist[39]/hist[19])**(1/20); wk.append(dict(f=fval,mode=mode,rate=rate,pred_sync=4/(4+1.5*fval)))
    wk=pd.DataFrame(wk); wk.to_csv('data/t62_weak.csv',index=False); print(wk.pivot(index='f',columns='mode',values='rate').assign(pred=wk.groupby('f').pred_sync.first()).round(4).to_string())
    # F. timing
    rng=np.random.default_rng(3); m2,_,_=make2d('flower',rng); m3,_,_=make3d('torus',rng); tm={}
    for mode in MODES:
        t0=time.perf_counter(); [S.gen_mask(m2,30,h=1.5,mode=mode) for _ in range(10)]; tm[f'2d_{mode}']=1e3*(time.perf_counter()-t0)/10
        t0=time.perf_counter(); S.gen_mask(m3,30,h=2.0,mode=mode); tm[f'3d_{mode}']=1e3*(time.perf_counter()-t0)
    print('timing ms (N=30, incl. init):',{k:round(v,1) for k,v in tm.items()}); json.dump(dict(checker=out,timing=tm),open('data/t62_misc.json','w'),indent=1)
    with Pool(2) as pool:
        r2=pool.map(bench2,MODES); r3=pool.map(bench3,MODES); rc=pool.map(cells,MODES)
    B=pd.DataFrame([x for rr in r2+r3 for x in rr]); B.to_csv('data/t62_bench.csv',index=False)
    B['e']=100*(B.est/B.truth-1).abs(); nc=B[B.family!='near_touch']
    print(nc.groupby(['dim','N','noise','mode','family']).e.mean().groupby(['dim','N','noise','mode']).mean().unstack('mode').round(3).to_string())
    C=pd.DataFrame([x for rr in rc for x in rr]); C.to_csv('data/t62_cells.csv',index=False)
    for mode,c in C.groupby('mode'):
        msg=[]
        for src in ('bin','cont'):
            msg.append(f"{src}: imgs with bad sites N30 {(c[src+'_bad30']>0).sum()} N200 {(c[src+'_bad200']>0).sum()}, max sites {c[src+'_bad30'].max()}, count err N30/31/200 "+'/'.join(f"{100*np.mean(np.abs(c[f'{src}_n{N}']/c.ngt-1)):.2f}" for N in (30,31,200)))
        print(mode,' | '.join(msg))
