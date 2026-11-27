"""Per-pixel wall-normal error with isotropic stencils.
Same 40 ellipses as t56b (band D<2 around the exact boundary, TV weights) and 24 straight walls as t58.
Configs change only the generator (exchange J2, chiral transverse smoothing aD); N=30 synchronous updates."""
import sys,numpy as np,scipy.ndimage as ndi,pandas as pd
sys.path[:0]=['/home/claude/work/manuscript_v2/code/revision2','/home/claude/work/manuscript_v2/code']
from real_image_examples import generate_field
from readout import tv_density
from t71_isotropic_stencil import relax
from scipy.spatial import cKDTree
CONF={'standard':dict(J1=1.0,J2=0.0,aD=0.0),'chiral_iso':dict(J1=1.0,J2=0.0,aD=1/6),
      'exch_iso':dict(J1=2/3,J2=1/6,aD=0.0),'exch_chiral_iso':dict(J1=2/3,J2=1/6,aD=1/6)}
def err_axial(ph,NR,NC,W):
    pt=np.arctan2(NR,NC); d=np.angle(np.exp(2j*(ph-pt)))/2; return np.degrees(np.sqrt(np.sum(W*d*d)/W.sum()))
def signed(ph,NR,NC,W):
    pt=np.arctan2(NR,NC); d=np.angle(np.exp(2j*(ph-pt)))/2; return d,W
def tensor_angle(vr,vc,w,sg):
    nn=vr*vr+vc*vc+1e-12; Q=[ndi.gaussian_filter(z*w,sg) for z in (vr*vr/nn,vc*vc/nn,vr*vc/nn)]; return 0.5*np.arctan2(2*Q[2],Q[1]-Q[0])
def fields(m,cfg,N=30):
    vr,vc,s,_=relax(m,cfg['J1'],cfg['J2'],1.0,cfg['aD'],1.5,tol=0.0,nmax=N); return vr,vc,s
rows=[]
rng=np.random.default_rng(55601); n=128
for inst in range(40):
    t=rng.uniform(0,np.pi); sh=rng.uniform(-.5,.5,2); R=float(np.exp(rng.uniform(np.log(6),np.log(26)))); ar=rng.uniform(1.5,3)
    a=min(R*np.sqrt(ar),50); b=R/np.sqrt(ar)
    y,x=np.mgrid[:n,:n]+0.0; y=y-(n-1)/2-sh[0]; x=x-(n-1)/2-sh[1]; c,s_=np.cos(t),np.sin(t); u=c*x+s_*y; v=-s_*x+c*y
    m0=(u/a)**2+(v/b)**2<=1
    th=np.linspace(0,2*np.pi,20000,endpoint=False); bu=a*np.cos(th); bv=b*np.sin(th); bx=c*bu-s_*bv; by=s_*bu+c*bv
    nu=-bu/a**2; nv=-bv/b**2; nx=c*nu-s_*nv; ny=s_*nu+c*nv; q=np.hypot(nx,ny); nx/=q; ny/=q
    d,idx=cKDTree(np.c_[by,bx]).query(np.c_[y.ravel(),x.ravel()]); NR=ny[idx].reshape(n,n); NC=nx[idx].reshape(n,n); band=d.reshape(n,n)<2
    for p in (0.0,0.01):
        m=m0^(rng.random(m0.shape)<p) if p>0 else m0
        vr,vc,s=[z.astype(float) for z in generate_field(m,30,h=1.5)]; w=tv_density(s); W=w*band
        rows.append(dict(shape='ellipse',inst=inst,noise=p,b=b,config='generate_field',pix=err_axial(np.arctan2(vr,vc),NR,NC,W),dir2=err_axial(tensor_angle(vr,vc,w,2),NR,NC,W)))
        for k,cfg in CONF.items():
            vr,vc,s=fields(m,cfg); w=tv_density(s); W=w*band
            rows.append(dict(shape='ellipse',inst=inst,noise=p,b=b,config=k,pix=err_axial(np.arctan2(vr,vc),NR,NC,W),dir2=err_axial(tensor_angle(vr,vc,w,2),NR,NC,W)))
rng=np.random.default_rng(5801); n=160
for inst in range(24):
    y,x=np.mgrid[:n,:n]+0.0; cy,cx=(n-1)/2+rng.uniform(-.5,.5,2); t=rng.uniform(0,np.pi/4)
    m=(x-cx)*np.cos(t)+(y-cy)*np.sin(t)<0; NR=-np.sin(t)*np.ones((n,n)); NC=-np.cos(t)*np.ones((n,n))
    core=(np.abs((x-cx)*np.cos(t)+(y-cy)*np.sin(t))<6)&(np.abs(x-cx)<40)&(np.abs(y-cy)<40)
    for k,cfg in CONF.items():
        vr,vc,s=fields(m,cfg); w=tv_density(s)*core
        ph=np.arctan2(vr,vc); pt=np.arctan2(NR,NC); dd=np.angle(np.exp(2j*(ph-pt)))/2
        mean=np.sum(w*dd)/w.sum()
        rows.append(dict(shape='line',inst=inst,noise=0,theta=np.degrees(t),config=k,pix=np.degrees(np.sqrt(np.sum(w*dd*dd)/w.sum())),
                         bias=np.degrees(mean),scatter=np.degrees(np.sqrt(np.sum(w*(dd-mean)**2)/w.sum()))))
df=pd.DataFrame(rows); df.to_csv('/home/claude/work/manuscript_v2/data/revision2/isotropic/t74_pixel_normal.csv',index=False)
e=df[df['shape']=='ellipse']; e=e.assign(big=e.b>=8)
print(e.groupby(['noise','big','config'])[['pix','dir2']].mean().round(2).to_string())
l=df[df['shape']=='line']; print(l.groupby('config')[['pix','scatter']].mean().round(2).to_string())
print(l.assign(ab=l.bias.abs()).groupby('config').ab.mean().round(2))
