"""Automatic cross-check of key numbers in the Nature Communications draft against the data files.
For each entry: the value as printed in the manuscript, the value recomputed from data/revision2, and
whether they agree at the printed precision. Run from the manuscript_v2 directory."""
import json, re, numpy as np, pandas as pd
D='data/revision2/'
main=open('nc/nc_main.tex').read(); si=open('nc/nc_si.tex').read()
rows=[]
def chk(name, printed, value, nd, where):
    ok=abs(round(value,nd)-printed) <= 0.5*10**(-nd)+1e-12
    rows.append((name, printed, value, 'OK' if ok else 'MISMATCH', where))
NC=['disk','ellipse','flower','pair','ring','stadium','bumpy','capsule','ellipsoid','sphere','torus']
# --- Table 1, PBGIA 2D (selected readout)
t=pd.read_csv(D+'benchmark/bench_test2d_opt.csv'); t['e']=100*(t.PBGIA_opt/t.truth-1).abs()
for nz,pr in zip((0.0,0.002,0.01),(0.54,0.58,0.81)):
    v=t[(t.noise==nz)&(t.family!='near_touch')].groupby('family').e.mean().mean(); chk(f'Table 1 PBGIA 2D, flip {nz}',pr,v,2,'Table 1, abstract')
# --- Table 1, comparators and 3D PBGIA
s=pd.read_csv(D+'benchmark/bench_summary_family.csv'); s=s[s.family.isin(NC)]
def fam(dim,m,nz): return s[(s.dim==dim)&(s.method==m)&(s.noise==nz)].MARE.mean()
T={(3,'PBGIA'):(0.36,0.37,0.49),(2,'crofton_cal'):(0.81,106,539),(3,'mc_cal'):(0.35,96,508),(2,'gauss_cal'):(0.70,0.71,1.06),
   (3,'gauss_cal'):(0.56,0.76,10.1),(2,'median_crofton_cal'):(1.17,1.16,1.17),(3,'median_mc_cal'):(1.83,1.81,1.78)}
for (dim,m),prs in T.items():
    for nz,pr in zip((0.0,0.002,0.01),prs):
        nd=2 if pr<10 else (1 if pr!=int(pr) else 0); chk(f'Table 1 {m} {dim}D, flip {nz}',pr,fam(dim,m,nz),nd,'Table 1')
# --- paired differences (2D selected readout)
p=pd.read_csv(D+'benchmark/bench_paired_opt2d.csv')
r=p[(p.noise==0)&(p.comparator=='gauss_cal')].iloc[0]; chk('paired vs Gaussian, clean',-0.15,r['diff'],2,'main text'); chk('  lower',-0.22,r.lo,2,'main'); chk('  upper',-0.09,r.hi,2,'main')
r=p[(p.noise==0.01)&(p.comparator=='gauss_cal')].iloc[0]; chk('paired vs Gaussian, 1%',-0.25,r['diff'],2,'main text'); chk('  lower',-0.40,r.lo,2,'main'); chk('  upper',-0.11,r.hi,2,'main')
r=p[(p.noise==0.01)&(p.comparator=='PBGIA_h2')].iloc[0]; chk('h/J=1.5 vs 2 at 1%',-0.14,r['diff'],2,'main text')
# --- disks/spheres excluded
v=t[(t.noise==0)&(~t.family.isin(['near_touch','disk']))].groupby('family').e.mean().mean(); chk('2D without disks, PBGIA',0.59,v,2,'main text')
# --- metrication constants
c=json.load(open(D+'t10_constants.json')); chk('m2 bar',1.0189,c['m2_uniform'],4,'main text'); chk('m3 bar (t10)',1.0192,c['m3_uniform'],4,'main text')
# --- generator rate and residual
a=pd.read_csv(D+'nsteps/t56_nsteps_aux.csv'); a=a[(a.noise==0)&(a.method.isna())]
for N,pr,nd in ((20,1e-4,4),(30,6e-6,6)):
    v=a[a.N==N].res_wall.mean(); chk(f'wall residual N={N}',pr,v,nd,'main text')
# --- runtime
rt=json.load(open(D+'nsteps/t57_runtime.json'))
def tot(k,dim): 
    x=rt[k]; return x if isinstance(x,(int,float)) else x.get('mean',np.nan)
chk('runtime 2D N=30 incl. readout (ms)',12,rt['2d_gen_N30']+rt['2d_readout'],0,'main text')
chk('runtime 3D N=30 incl. readout (s)',0.32,(rt['3d_gen_N30']+rt['3d_readout'])/1000,2,'main text')
chk('runtime Gaussian+MS (ms)',0.4,rt['2d_gauss_ms'],1,'main text'); chk('runtime marching cubes (ms)',12,rt['3d_gauss_mc'],0,'main text')
# --- cells (red-black)
cr=pd.read_csv(D+'review/t62c_cells_rb.csv')
def ce(col,nz): x=cr[cr.noise==nz]; return 100*((x[col]-x.ngt).abs()/x.ngt).mean()
chk('cells binary source, raw',15.2,ce('rbb_n',0.0),1,'main text, Fig. 8'); chk('cells continuous, raw',18.1,ce('rbc_n',0.0),1,'main text')
chk('cells continuous, noise 0.2',17.4,ce('rbc_n',0.2),1,'main text')
x=cr[cr.noise==0]
chk('cells merged median, binary',5.6,100*np.median((x.rbb_n-x.merged).abs()/x.merged),1,'main text')
chk('cells merged median, continuous',5.3,100*np.median((x.rbc_n-x.merged).abs()/x.merged),1,'main text')
cc=pd.read_csv(D+'cells/t60_cells.csv'); x=cc[cc.noise==0]
chk('cells plain Otsu, raw',64,100*((x.otsu_n-x.ngt).abs()/x.ngt).mean(),0,'main text'); chk('cells plain Otsu, max fold',14,(x.otsu_n/x.ngt).max(),0,'main text')
chk('cells tuned pipeline, raw',16.0,100*((x.tuned_n-x.ngt).abs()/x.ngt).mean(),1,'main text')
chk('cells tuned merged median',4.2,100*np.median((x.tuned_n-x.merged).abs()/x.merged),1,'main text')
x=cc[cc.noise==0.2]; chk('cells tuned, noise 0.2',17.2,100*((x.tuned_n-x.ngt).abs()/x.ngt).mean(),1,'main text')
import subprocess
m3=subprocess.run(['python3','code/revision2/t65_mbar3_voronoi.py'],capture_output=True,text=True).stdout
chk('m3 bar from Voronoi weights (t65)',1.0192,float(m3.split('=')[1].split()[0]),4,'main text, SI')
out=pd.DataFrame(rows,columns=['quantity','printed','recomputed','status','where'])
print(out.to_string(index=False)); out.to_csv(D+'review/t66_number_audit.csv',index=False)
print('\nmismatches:',(out.status!='OK').sum(),'of',len(out))
