"""Pooled directions with the isotropic chiral stencil (paired with the standard stencil on identical inputs).
(1) tilt: the t64b levelling test (Kodak #08 buildings, #16 horizon; rotations -20..20 deg), with
    standard stencil raw / standard + bias correction / isotropic stencil raw.
(2) axes: Gram-tensor axis of 2D ellipses and stadiums (24 poses each) and 3D ellipsoids and capsules
    (12 random orientations each), and wall-weighted covariance axis of the stadium."""
import sys,json,numpy as np,pandas as pd,scipy.ndimage as ndi
sys.path[:0]=['/home/claude/repo/Physics-Based-Geometric-Image-Analysis','/home/claude/work','/home/claude/work/manuscript_v2/code/revision2','/home/claude/work/manuscript_v2/code']
import pbgia
from readout import tv_density
OUT='/home/claude/work/manuscript_v2/data/revision2/isotropic/'
A=np.array(json.load(open('/home/claude/work/data/t59_bias.json'))['a'])
def gen(m,st): F=pbgia.relax(m,h=1.5,chiral_stencil=st); return [np.asarray(c,float) for c in F.v]+[np.asarray(F.s,float)]
def tilt_part():
    import t64_level as L
    def moments(g,roi,st,correct,cuts=(.15,.325,.5,.675,.85),smooth=0.8):
        sm=ndi.gaussian_filter(g,smooth); Z2=0j; Z4=0j
        for q in np.unique(np.quantile(sm[roi],cuts)):
            m=sm>q
            if m.mean()<.005 or m.mean()>.995: continue
            vr,vc,s=gen(m,st); amp=vr*vr+vc*vc; phi=np.arctan2(-vr,vc)
            if correct: phi=phi-sum(A[j]*np.sin(4*(j+1)*phi) for j in range(len(A)))
            Z2+=np.sum(roi*amp*np.exp(2j*phi)); Z4+=np.sum(roi*amp*amp*np.exp(4j*phi))
        return Z2,Z4
    rows=[]
    for idx,kind in ((8,'buildings'),(16,'horizon')):
        g=L.load(idx); roi=L.disk(g.shape)
        for th in np.arange(-20,20.1,2.5):
            r=L.rotate(g,th) if th!=0 else g
            rows.append(dict(image=idx,kind=kind,imposed=th,std_raw=L.tilt(*moments(r,roi,'standard',False),kind),
                 std_corr=L.tilt(*moments(r,roi,'standard',True),kind),iso_raw=L.tilt(*moments(r,roi,'isotropic',False),kind),
                 gradient=L.tilt(*L.grad_moments(r,roi=roi),kind)))
            print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(OUT+'t76_tilt.csv',index=False)
def axdiff(a,b): return abs(np.degrees(np.angle(np.exp(2j*(a-b)))/2))
def axes_part():
    rng=np.random.default_rng(7601); rows=[]; n=128
    for shape in ('ellipse','stadium'):
        for i in range(24):
            t=rng.uniform(0,np.pi); sh=rng.uniform(-.5,.5,2); y,x=np.mgrid[:n,:n]+0.0; y=y-(n-1)/2-sh[0]; x=x-(n-1)/2-sh[1]
            u=np.cos(t)*x+np.sin(t)*y; v=-np.sin(t)*x+np.cos(t)*y
            m=((u/36)**2+(v/18)**2<=1) if shape=='ellipse' else (np.hypot(np.clip(np.abs(u)-17,0,None),v)<=17)
            for st in ('standard','isotropic'):
                vr,vc,s=gen(m,st); T=np.array([[np.sum(vc*vc),np.sum(vc*vr)],[np.sum(vc*vr),np.sum(vr*vr)]])  # x=col,y=row
                w,V=np.linalg.eigh(T); e=V[:,0]; rows.append(dict(dim=2,shape=shape,inst=i,stencil=st,method='gram',err=axdiff(np.arctan2(e[1],e[0]),t)))
                wd=tv_density(s); mx=(wd*x).sum()/wd.sum(); my=(wd*y).sum()/wd.sum()
                C=np.array([[np.sum(wd*(x-mx)**2),np.sum(wd*(x-mx)*(y-my))],[np.sum(wd*(x-mx)*(y-my)),np.sum(wd*(y-my)**2)]])
                w,V=np.linalg.eigh(C); e=V[:,1]; rows.append(dict(dim=2,shape=shape,inst=i,stencil=st,method='covariance',err=axdiff(np.arctan2(e[1],e[0]),t)))
    n=68
    for shape in ('ellipsoid','capsule'):
        for i in range(12):
            ax=rng.normal(size=3); ax/=np.linalg.norm(ax); sh=rng.uniform(-.5,.5,3)
            P=np.stack(np.mgrid[:n,:n,:n]+0.0,-1)-(n-1)/2-sh; al=P@ax; perp=np.linalg.norm(P-al[...,None]*ax,axis=-1)
            m=((al/22)**2+(perp/11)**2<=1) if shape=='ellipsoid' else (np.hypot(np.clip(np.abs(al)-12,0,None),perp)<=10)
            for st in ('standard','isotropic'):
                F=pbgia.relax(m,chiral_stencil=st); v=[np.asarray(c,float) for c in F.v]
                T=np.array([[np.sum(v[a]*v[b]) for b in range(3)] for a in range(3)]); w,V=np.linalg.eigh(T); e=V[:,0]
                rows.append(dict(dim=3,shape=shape,inst=i,stencil=st,method='gram',err=np.degrees(np.arccos(min(1,abs(e@ax))))))
    pd.DataFrame(rows).to_csv(OUT+'t76_axes.csv',index=False)
if __name__=='__main__':
    {'tilt':tilt_part,'axes':axes_part}[sys.argv[1]]()
