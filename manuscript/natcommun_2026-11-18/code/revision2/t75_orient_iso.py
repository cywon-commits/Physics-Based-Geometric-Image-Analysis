"""Local orientation with the isotropic chiral stencil (transverse average 1/6 in the chiral term).
(1) Binary: the t59 protocol (40 ellipses, 16 straight walls, 16 disks; band D<2; flip rates 0 and 1%),
    per-pixel spin and director q_sigma, standard vs isotropic chiral generator (N=30, h/J=1.5).
(2) Grayscale: the t50 suite (nine-texture rotation consistency and ground truth on the strata) with the
    |grad s|-weighted continuous source, standard vs isotropic chiral generator."""
import sys,json,csv,numpy as np,scipy.ndimage as ndi,pandas as pd
sys.path[:0]=['/home/claude/work','/home/claude/work/manuscript_v2/code','/home/claude/work/manuscript_v2/code/revision2']
from readout import tv_density
from t71_isotropic_stencil import relax, grad as igrad
from scipy.spatial import cKDTree
OUT='/home/claude/work/manuscript_v2/data/revision2/isotropic/'
A=json.load(open('/home/claude/work/manuscript_v2/data/revision2/nsteps/t59_bias.json'))['a']
def corr(ph,a): return ph-sum(a[j]*np.sin(4*(j+1)*ph) for j in range(len(a)))
def err_axial(ph,NR,NC,W):
    pt=np.arctan2(NR,NC); d=np.angle(np.exp(2j*(ph-pt)))/2; return np.degrees(np.sqrt(np.sum(W*d*d)/W.sum()))
def tensor_angle(vr,vc,w,sg):
    nn=vr*vr+vc*vc+1e-12; Q=[ndi.gaussian_filter(z*w,sg) for z in (vr*vr/nn,vc*vc/nn,vr*vc/nn)]; return 0.5*np.arctan2(2*Q[2],Q[1]-Q[0])
def binary():
    rows=[]; rng=np.random.default_rng(5901); n=128
    for shape in ('ellipse','line','disk'):
      for inst in range(40 if shape=='ellipse' else 16):
        yy,xx=np.mgrid[:n,:n]+0.0; sh=rng.uniform(-.5,.5,2); yy=yy-(n-1)/2-sh[0]; xx=xx-(n-1)/2-sh[1]
        if shape=='ellipse':
            t=rng.uniform(0,np.pi); R=float(np.exp(rng.uniform(np.log(6),np.log(26)))); ar=rng.uniform(1.5,3); aa=min(R*np.sqrt(ar),50); b=R/np.sqrt(ar)
        elif shape=='disk': t=0; aa=b=rng.uniform(10,40)
        else: t=rng.uniform(0,np.pi); aa=b=None
        c,s_=np.cos(t),np.sin(t)
        if shape=='line':
            m=(c*xx+s_*yy)<0; NC=-c*np.ones((n,n)); NR=-s_*np.ones((n,n)); D=np.abs(c*xx+s_*yy); D[(np.abs(xx)>45)|(np.abs(yy)>45)]=99; b=np.inf
        else:
            u=c*xx+s_*yy; v=-s_*xx+c*yy; m=(u/aa)**2+(v/b)**2<=1
            th=np.linspace(0,2*np.pi,20000,endpoint=False); bu=aa*np.cos(th); bv=b*np.sin(th); bx=c*bu-s_*bv; by=s_*bu+c*bv
            nu=-bu/aa**2; nv=-bv/b**2; nx=c*nu-s_*nv; ny=s_*nu+c*nv; nn_=np.hypot(nx,ny); nx/=nn_; ny/=nn_
            d,idx=cKDTree(np.c_[by,bx]).query(np.c_[yy.ravel(),xx.ravel()]); NR=ny[idx].reshape(n,n); NC=nx[idx].reshape(n,n); D=d.reshape(n,n)
        band=D<2
        for p in (0.0,0.01):
            mm=m^(rng.random(m.shape)<p) if p>0 else m
            for cfg,aD in (('standard',0.0),('chiral_iso',1/6)):
                vr,vc,s,_=relax(mm,1.0,0.0,1.0,aD,1.5,tol=0.0,nmax=30); w=tv_density(s); W=w*band; ph=np.arctan2(vr,vc)
                rows.append(dict(shape=shape,inst=inst,noise=p,b=b,config=cfg,method='pixel',sig=0,err=err_axial(ph,NR,NC,W)))
                if cfg=='standard': rows.append(dict(shape=shape,inst=inst,noise=p,b=b,config=cfg,method='pixel, corrected',sig=0,err=err_axial(corr(ph,A),NR,NC,W)))
                for sg in (1,2,4):
                    phs=tensor_angle(vr,vc,w,sg)
                    rows.append(dict(shape=shape,inst=inst,noise=p,b=b,config=cfg,method='director',sig=sg,err=err_axial(phs,NR,NC,W)))
                    if cfg=='standard': rows.append(dict(shape=shape,inst=inst,noise=p,b=b,config=cfg,method='director, corrected',sig=sg,err=err_axial(corr(phs,A),NR,NC,W)))
    df=pd.DataFrame(rows); df.to_csv(OUT+'t75_binary.csv',index=False); return df
def gen_gray_iso(f,nsteps=30,J=1.0,D=1.0,h=1.5,w_init=2.3,full=False,aD=1/6):
    f=np.asarray(f,np.float64); b=f>0
    xi=ndi.distance_transform_edt(b)-ndi.distance_transform_edt(~b); s=np.tanh(xi/w_init)
    dr=(np.roll(s,-1,0)-np.roll(s,1,0))*0.5; dc=(np.roll(s,-1,1)-np.roll(s,1,1))*0.5
    sc=np.sqrt(np.maximum(0,1-s*s))/np.maximum(np.sqrt(dr*dr+dc*dc),1e-12); vr=dr*sc; vc=dc*sc
    for _ in range(nsteps):
        gr,gc=igrad(s,aD)
        Hr=J*(np.roll(vr,-1,0)+np.roll(vr,1,0)+np.roll(vr,-1,1)+np.roll(vr,1,1))+D*gr
        Hc=J*(np.roll(vc,-1,0)+np.roll(vc,1,0)+np.roll(vc,-1,1)+np.roll(vc,1,1))+D*gc
        Hs=J*(np.roll(s,-1,0)+np.roll(s,1,0)+np.roll(s,-1,1)+np.roll(s,1,1))+h*f
        H=np.sqrt(Hr*Hr+Hc*Hc+Hs*Hs); ok=H>1e-12; Hm=np.maximum(H,1e-12)
        vr=np.where(ok,Hr/Hm,vr); vc=np.where(ok,Hc/Hm,vc); s=np.where(ok,Hs/Hm,s)
    return (vr,vc,s) if full else s
def raw_w(img,gen,smooth=.8,h=2.0):
    sm=ndi.gaussian_filter(img,smooth); lo,hi=np.quantile(sm,(.02,.98)); g=np.clip((sm-lo)/(hi-lo),0,1)
    vr,vc,s=gen(2*g-1,h=h,full=True); gs=np.hypot((np.roll(s,-1,0)-np.roll(s,1,0))/2,(np.roll(s,-1,1)-np.roll(s,1,1))/2)
    n2=vr*vr+vc*vc+1e-12; return np.stack([gs*vr*vr/n2,gs*vc*vc/n2,gs*vr*vc/n2])
def gray_job(a):
    import t48_hybrid as H
    from gray import gen_gray
    H.RAW.clear(); H.RAW.update({'cont_w1':lambda im:raw_w(im,gen_gray),'cont_w1_iso':lambda im:raw_w(im,gen_gray_iso)})
    return H.real_job(a) if isinstance(a,tuple) else H.lic_job(a)
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(2) as pool:
        real=[r for x in pool.map(gray_job,[(i,m) for i in range(9) for m in ('cont_w1','cont_w1_iso')]) for r in x]
        lic=[r for x in pool.map(gray_job,['cont_w1','cont_w1_iso']) for r in x]
    pd.DataFrame(real).to_csv(OUT+'t75_gray_real.csv',index=False); pd.DataFrame(lic).to_csv(OUT+'t75_gray_lic.csv',index=False)
    df=binary()
    print(df.groupby(['shape','noise','config','method','sig']).err.mean().round(2).unstack(['shape','noise']).to_string())
    r=pd.DataFrame(real); print(r.groupby(['method','sigma']).local_rot_err.mean().round(3).unstack())
    print(r.groupby(['image','method','sigma']).gt_err.mean().dropna().round(3).unstack())
    l=pd.DataFrame(lic); print(l.pivot(index='sigma',columns='method',values='matched'))
