"""Planar metrication m(phi) on the pixel grid and on the sqrt2 x sqrt2 R45 spin lattice at the reference
setting of main-text Fig. 4a (h/J=2, D/J=1, converged), for the R45 curve added to Fig. 4a.
Uses the lattice, relaxation and readout of t69_superlattice.py (continuum scaling h->h a_s^2, D->D a_s).
The pixel-grid curve reproduces t2_angle.csv (N=30, D=1) to 1e-4, so both curves share one protocol."""
import importlib.util, math, json, os, numpy as np, pandas as pd
here=os.path.dirname(os.path.abspath(__file__))
spec=importlib.util.spec_from_file_location('t69',os.path.join(here,'t69_superlattice.py')); t=importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
OUT='/home/claude/work/manuscript_v2/data/revision2/superlattice/'
Lp=120; y,x=np.mgrid[:Lp,:Lp]+0.5; rows=[]
for p in range(0,9):
    for q in range(1,9):
        if p>q or math.gcd(p,q)!=1: continue
        m=((-p*x+q*y)%Lp)<Lp/2; phi=np.degrees(np.arctan2(p,q))
        for kind in ('sq1','r45'):
            L=t.lattice(kind,m); v,s,N=t.relax(L,h=2.0,D=1.0,tol=1e-9); w,_,_=t.readout(L,v,s)
            rows.append(dict(kind=kind,p=p,q=q,phi_deg=phi,m=w.sum()/(2*Lp*np.hypot(p,q)),N=N))
d=pd.DataFrame(rows); d.to_csv(OUT+'t70_r45_planar_h2.csv',index=False)
t2=pd.read_csv('/home/claude/work/manuscript_v2/data/revision2/t2_angle.csv'); t2=t2[(t2.N==30)&(t2.D==1.0)]
chk=d[d.kind=='sq1'].merge(t2,on=['p','q']); dev=float((chk.m-chk.TV_per_len).abs().max())
summ={k:dict(mean=float(g.m.mean()),max=float(g.m.max()),spread_pct=float(100*(g.m.max()-g.m.min())/g.m.mean()),N=int(g.N.iloc[0])) for k,g in d.groupby('kind')}
summ['max_dev_sq1_vs_t2']=dev
json.dump(summ,open(OUT+'t70_r45_planar_h2.json','w'),indent=1); print(json.dumps(summ,indent=1))
