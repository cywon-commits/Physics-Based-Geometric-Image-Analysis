"""Spin lattice finer than the pixel grid: the image enters as a superstructure of the fixed source.
Lattices: 'sq<n>' = square lattice with spacing a/n (source constant on n x n blocks);
          'r45'   = sqrt2 x sqrt2 R45 lattice, spacing a/sqrt2: pixel centres (source = pixel) + pixel corners
                    (source = mean of the four pixels).
Continuum scaling at fixed wall width in pixel units: D -> D a_s, h -> h a_s^2 (J fixed), a_s in pixels.
All runs: red-black schedule until lambda^(2N) < 1e-7 (converged).  Tests 1-3 of the extension note."""
import sys, math, json, numpy as np, pandas as pd, scipy.ndimage as ndi
OUT='/home/claude/work/manuscript_v2/data/revision2/superlattice/'
J,D0,H0=1.0,1.0,1.5
def lattice(kind,mask):
    m=np.asarray(mask,bool); f=np.where(m,1.0,-1.0)
    if kind.startswith('sq'):
        n=int(kind[2:]); F=np.kron(f,np.ones((n,n))); act=np.ones(F.shape,bool)
        offs=[(1,0),(0,1)]; par=(np.indices(F.shape).sum(0)%2).astype(bool); a_s=1.0/n
        basis=np.array([[1,0],[0,1]],float)          # lattice axes in (row,col) pixel components
        return dict(F=F,act=act,offs=offs,par=par,a_s=a_s,basis=basis,area=a_s**2,init_scale=n)
    if kind=='r45':
        L0,L1=f.shape; F=np.zeros((2*L0,2*L1))
        F[1::2,1::2]=f                                 # centres (odd,odd)
        F[0::2,0::2]=0.25*(f+np.roll(f,1,0)+np.roll(f,1,1)+np.roll(np.roll(f,1,0),1,1))   # corners (even,even)
        R,C=np.indices(F.shape); act=((R+C)%2==0); par=(R%2==1)&act
        return dict(F=F,act=act,offs=[(1,1),(1,-1)],par=par,a_s=1/np.sqrt(2),basis=np.array([[1,1],[1,-1]])/np.sqrt(2),area=0.5,init_scale=2)
def sh(z,o,sgn): return np.roll(z,(-sgn*o[0],-sgn*o[1]),(0,1))
def relax(L,h=H0,D=D0,tol=1e-7):
    F,act,offs=L['F'],L['act'],L['offs']; a_s=L['a_s']; hf=h*a_s**2; Df=D*a_s
    lam=4*J/(4*J+hf); N=int(math.ceil(1.3*math.log(tol)/(2*math.log(lam))))
    # initial state: smoothed sign field (converged result does not depend on it)
    xi=ndi.distance_transform_edt(F>0)-ndi.distance_transform_edt(F<=0); s=np.tanh(xi/(2.3*L['init_scale']))*act
    v=[np.zeros_like(s),np.zeros_like(s)]
    A=L['par']&act; B=(~L['par'])&act
    for it in range(N):
        for mask in (A,B):
            nb=lambda z: sum(sh(z,o,g) for o in offs for g in (1,-1))
            Hv=[J*nb(v[c])+Df*(sh(s,offs[c],1)-sh(s,offs[c],-1))*0.5 for c in range(2)]
            Hs=J*nb(s)+hf*F; Hm=np.sqrt(Hv[0]**2+Hv[1]**2+Hs**2); ok=mask&(Hm>1e-12); Hm=np.maximum(Hm,1e-12)
            v=[np.where(ok,Hv[c]/Hm,v[c]) for c in range(2)]; s=np.where(ok,Hs/Hm,s)
    return v,s,N
def readout(L,v,s):
    """TV density in pixel units per site, and the transverse spin in (row,col) pixel components."""
    offs=L['offs']; g=[(sh(s,o,1)-sh(s,o,-1))*0.5 for o in offs]
    grad_px=np.sqrt(g[0]**2+g[1]**2)/L['a_s']; w=0.5*grad_px*L['area']*L['act']
    B=L['basis']; vr=B[0,0]*v[0]+B[1,0]*v[1]; vc=B[0,1]*v[0]+B[1,1]*v[1]
    return w,vr,vc
KINDS=['sq1','sq2','sq3','r45']
def test1_2(Lp=120):
    y,x=np.mgrid[:Lp,:Lp]+0.5; rows=[]
    for p in range(0,9):
        for q in range(1,9):
            if p>q or math.gcd(p,q)!=1: continue
            m=((-p*x+q*y)%Lp)<Lp/2; true=np.arctan2(q,-p); phi=np.arctan2(p,q)
            for kind in KINDS:
                L=lattice(kind,m); v,s,N=relax(L); w,vr,vc=readout(L,v,s)
                length=2*Lp*np.hypot(p,q)                               # two walls per period box
                Q=[(z*w).sum() for z in (vr*vr,vc*vc,vr*vc)]; ph=0.5*np.arctan2(2*Q[2],Q[1]-Q[0])
                rows.append(dict(kind=kind,p=p,q=q,phi=phi,m=w.sum()/length,bias=np.angle(np.exp(2j*(ph-true)))/2,N=N))
            print(p,q,[round(r['m'],4) for r in rows[-4:]],flush=True)
    t=pd.DataFrame(rows); t.to_csv(OUT+'t69_planar.csv',index=False); summ={}
    for kind,g in t.groupby('kind'):
        P=g.phi.to_numpy(); A=np.c_[[np.cos(4*j*P) for j in (0,1,2,3)]].T; cm=np.linalg.lstsq(A,g.m.to_numpy(),rcond=None)[0]
        S=np.c_[[np.sin(4*j*P) for j in (1,2,3)]].T; ab=np.linalg.lstsq(S,g.bias.to_numpy(),rcond=None)[0]
        summ[kind]=dict(m_coef=cm.tolist(),m_aniso_pct=float(100*(g.m.max()-g.m.min())/g.m.mean()),bias_deg=np.degrees(ab).tolist(),
                        bias_max_deg=float(np.degrees(np.abs(g.bias).max())),N=int(g.N.iloc[0]))
    json.dump(summ,open(OUT+'t69_planar.json','w'),indent=1); return summ
def test3(summ,n=96,radii=(6,9,12,18,24),poses=12):
    rng=np.random.default_rng(6903); rows=[]
    for R in radii:
        for k in range(poses):
            c=n/2+rng.uniform(-.5,.5,2); y,x=np.mgrid[:n,:n]+0.5; m=(y-c[0])**2+(x-c[1])**2<=R*R
            for kind in KINDS:
                L=lattice(kind,m); v,s,N=relax(L); w,vr,vc=readout(L,v,s); cm=summ[kind]['m_coef']
                ph=np.arctan2(vr,vc); mloc=sum(cm[j]*np.cos(4*j*ph) for j in range(4))
                Pest=float(np.sum(w/np.where(w>0,mloc,1))); rows.append(dict(kind=kind,R=R,pose=k,err=Pest/(2*np.pi*R)-1))
        print('R',R,flush=True)
    t=pd.DataFrame(rows); t.to_csv(OUT+'t69_disks.csv',index=False)
    g=t.groupby(['kind','R']).err.agg(['mean','std']).reset_index(); g['bound']=1/(2*np.pi*g.R**2); g.to_csv(OUT+'t69_disks_summary.csv',index=False)
    return g
if __name__=='__main__':
    summ=test1_2(); print(json.dumps({k:dict(m_aniso_pct=round(v['m_aniso_pct'],3),bias_deg=[round(b,3) for b in v['bias_deg']],N=v['N']) for k,v in summ.items()},indent=0))
    print(test3(summ).round(5).to_string(index=False))
