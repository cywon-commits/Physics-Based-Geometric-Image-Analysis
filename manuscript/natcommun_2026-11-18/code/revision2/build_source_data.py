"""Assemble the Source Data workbook for the main-text figures. Mirrors the figure scripts
(fig_quant.py, fig_bench.py, fig_defects.py, fig_topology3d.py, fig_magnetic.py); run from figures_src/."""
import sys,json,numpy as np,pandas as pd,scipy.ndimage as ndi,scipy.special as sp_
sys.path[:0]=['.','../code/revision2','../code','/home/claude/work','/home/claude/work/manuscript_v2/code']
import matplotlib; matplotlib.use('Agg')
from t1_wall import ode_profile
from readout import MBAR,m_of_k
from dirscale import qfield,defect_list
D='../data/revision2'; W='/home/claude/work/data/'
S={}   # sheet name -> (description, [(table title, DataFrame), ...])
def add(name,desc,*tabs): S[name]=(desc,list(tabs))
def defs_df(L): return pd.DataFrame([(float(r),float(c),float(k)) for r,c,k in L],columns=['row (pixel)','column (pixel)','charge k'])

# ---------------- Fig. 2
prof=[]
for k in (-1.0,0.0,1.0,2.0):
    U,Sv,_=ode_profile(k); m=(U>=-6)&(U<=6); prof.append(pd.DataFrame({f'u/ell (eta={k:g})':U[m],f's (eta={k:g})':Sv[m]}).reset_index(drop=True))
add('Fig2a','Fixed-point wall profiles s(u/ell) of the wall equation for four values of eta = cD/sqrt(Jh); plotted range |u/ell| <= 6.',('Profiles',pd.concat(prof,axis=1)))
r=pd.read_csv(f'{D}/t1_wall_collapse.csv'); ode=r[r.source=='ode']; lat=r[r.source=='lattice']
lt=pd.concat([lat[np.isclose(lat.h,h)].assign(hJ=h)[['hJ','kappa','width_sd_over_ell']] for h in (0.02,0.08,0.3,1.0,2.0)])
add('Fig2b','Wall width w/ell against eta: continuum ODE (line) and lattice fixed points (symbols) for five values of h/J.',
    ('Continuum ODE',ode[['kappa','width_sd_over_ell']].rename(columns={'kappa':'eta','width_sd_over_ell':'w/ell'})),
    ('Lattice',lt.rename(columns={'hJ':'h/J','kappa':'eta','width_sd_over_ell':'w/ell'})))
k=ode.kappa.values
add('Fig2c','Slope of the wall angle at the wall centre, |theta\'(0)| ell/sqrt(2), against eta: ODE and first-order result 1 - K eta with K = 2 sqrt(2)/15.',
    ('Curves',pd.DataFrame({'eta':k,'ODE':ode.center_slope_over.values,'1 - K eta':1-2*np.sqrt(2)/15*k})))
rules=pd.read_csv(f'{D}/t4_local_rules.csv'); rules=rules[~rules.hole]
feats=['single','domino','L-tromino','2x2','line1x9','plus','3x3']; names=['single','domino','L-tromino','2x2','1x9 line','plus','3x3']
zmin={'single':0,'domino':1,'L-tromino':1,'2x2':2,'line1x9':1,'plus':1,'3x3':2}; rows=[]
for f,nm in zip(feats,names):
    for h in (1.0,2.0,3.0,4.5):
        thr=4-2*zmin[f]; rows.append((nm,h,rules[(rules.h==h)&(rules.feature==f)].fraction_kept.iloc[0],'keep' if h>thr else ('marginal' if h==thr else 'erase')))
add('Fig2d','Fraction of isolated features kept by the generator, for seven feature shapes and four values of h/J, with the prediction of the sign rule.',
    ('Features',pd.DataFrame(rows,columns=['feature','h/J','fraction kept','sign-rule prediction'])))
n=pd.read_csv(f'{D}/t4_noise.csv'); n['shape']=n.R.astype(str)+'_'+n.theta.astype(str); rows=[]
for key,lb,mb in (('TV_N30','PBGIA, N=30',MBAR[2]),('TV_N0','distance-transform init (N=0)',MBAR[2]),('crofton','Crofton, raw',1),('crofton_median3','3x3 median + Crofton',1)):
    for p in (0.0,0.002,0.01,0.05):
        e=(n[n.noise==p].assign(e=lambda x:(x[key]/mb/x.P_true-1).abs()*100).groupby('shape').e.mean()); rows.append((lb,p,e.mean(),e.std(ddof=1)/np.sqrt(len(e)),len(e)))
add('Fig2e','Mean absolute relative error of the perimeter of stadiums against the salt-and-pepper flip rate (flip rate 0 is drawn at 0.0005 on the logarithmic axis). Error bars: s.e.m. over shapes.',
    ('MARE',pd.DataFrame(rows,columns=['method','flip rate','perimeter MARE (%)','s.e.m. (%)','number of shapes'])))
# ---------------- Fig. 3
a2=pd.read_csv(f'{D}/t2_angle.csv'); a2=a2[a2.N==30]; rows=[]; means=[]
for Dv,mb in ((0.0,1.0437),(1.0,MBAR[2])):
    q=a2[a2.D==Dv].sort_values('phi_deg'); rows+= [(f'D/J={Dv:g}',x,y) for x,y in zip(q.phi_deg,q.TV_per_len)]; means.append((f'D/J={Dv:g}',mb))
r45=pd.read_csv(f'{D}/superlattice/t70_r45_planar_h2.csv'); r45=r45[r45.kind=='r45'].sort_values('phi_deg')
rows+=[('D/J=1, sqrt2 x sqrt2 lattice',x,y) for x,y in zip(r45.phi_deg,r45.m)]; means.append(('D/J=1, sqrt2 x sqrt2 lattice',r45.m.mean()))
add('Fig3a','Total variation per unit length of a planar wall, m(phi), against the angle of the wall normal.',
    ('Points',pd.DataFrame(rows,columns=['series','wall normal angle phi (deg)','m(phi)'])),('Dotted lines (orientation mean)',pd.DataFrame(means,columns=['series','mean of m'])))
cf=pd.read_csv(f'{D}/t10_curvfit.csv')
for j,d in enumerate((2,3)):
    q=cf[cf.d==d].groupby('k')['uniform'].agg(['mean','std','count']).reset_index(); kk=np.linspace(0,q.k.max()*1.02,200)
    xl='curvature a*kappa = a/R' if d==2 else 'curvature 2a/R'
    add('Fig3'+'bc'[j],('Disks' if d==2 else 'Spheres')+': total variation divided by the true '+('perimeter' if d==2 else 'surface area')+' against curvature. Error bars: s.d. over instances.',
        ('Points',q.rename(columns={'k':xl,'mean':'I_TV / A_true (mean)','std':'s.d.','count':'instances'})),
        ('Fit m(kappa)',pd.DataFrame({xl:kk,'m(kappa)':m_of_k(kk,d)})),('Planar walls',pd.DataFrame({xl:[0.0],'m':[MBAR[d]]})))
# ---------------- Fig. 4
B=f'{D}/benchmark'; d=pd.read_csv(f'{B}/bench_raw.csv'); o=pd.read_csv(f'{B}/bench_test2d_opt.csv'); o['dim']=2; o['split']='test'
d=d.merge(o[['dim','split','family','inst','noise','PBGIA_opt']],on=['dim','split','family','inst','noise'],how='left'); CST=json.load(open(f'{B}/bench_constants.json')); gap=pd.read_csv(f'{B}/bench_gap.csv')
Lb=['PBGIA (constants from walls, disks, spheres)','Crofton (2D) / marching cubes (3D), calibrated','Gaussian + marching squares / cubes, calibrated','median filter + Crofton / marching cubes, calibrated']
def methods(dim):
    c=CST[str(dim)]['constants']; g=CST[str(dim)]['gauss_sigma']
    if dim==2: return [(Lb[0],'PBGIA_opt',1),(Lb[1],'crofton',c['crofton_cal']),(Lb[2],g,c['gauss_cal']),(Lb[3],'median_crofton',c['median_crofton_cal'])]
    return [(Lb[0],'PBGIA',1),(Lb[1],'mc',c['mc_cal']),(Lb[2],g,c['gauss_cal']),(Lb[3],'median_mc',c['median_mc_cal'])]
fams={2:['disk','ellipse','stadium','ring','flower','pair','near_touch'],3:['sphere','ellipsoid','capsule','torus','bumpy','pair','near_touch']}
for row,dim in enumerate((2,3)):
    te=d[(d.dim==dim)&(d.split=='test')]; t0=te[te.noise==0]; inst=[];mean=[];mare=[]
    for lb,col,kc in methods(dim):
        for f in fams[dim]:
            q=t0[t0.family==f]; e=(q[col]*kc/q.truth-1).abs()*100
            inst+=[(lb,f,i,v) for i,v in zip(q.inst,e)]; mean.append((lb,f,e.mean(),len(e)))
        for nz in (0,0.002,0.01):
            q=te[(te.noise==nz)&(te.family!='near_touch')]; mare.append((lb,nz,np.mean([((q[q.family==f][col]*kc/q[q.family==f].truth-1).abs()*100).mean() for f in fams[dim][:-1]])))
    what='2D perimeter' if dim==2 else '3D surface area'
    add('Fig4'+'ac'[row],f'{what}: absolute error of every test instance without noise (small symbols; values below 0.001% are drawn at 0.001%) and family means (large symbols).',
        ('Family means',pd.DataFrame(mean,columns=['method','family','mean |error| (%)','instances'])),('Instances',pd.DataFrame(inst,columns=['method','family','instance','|error| (%)'])))
    add('Fig4'+'bd'[row],f'{what}: mean absolute relative error against flip rate, averaged over the six families other than near touch (flip rate 0 is drawn at 0.0005).',
        ('MARE',pd.DataFrame(mare,columns=['method','flip rate','MARE (%)'])))
g=gap.groupby('gap').agg(p=('e_opt','mean'),ps=('e_opt','std'),c=('e_crofton','mean'),cs=('e_crofton','std'),conn=('connected','mean'),n=('e_opt','count')).reset_index()
add('Fig4e','Perimeter error of two disks of radius 12 pixels against the gap between them. Error bars: s.d. over placements. The shaded range marks gaps at which the raster of the two disks is connected in at least one placement.',
    ('Gap scan',g.rename(columns={'gap':'gap (pixels)','p':'PBGIA error (%)','ps':'PBGIA s.d. (%)','c':'Crofton raw error (%)','cs':'Crofton s.d. (%)','conn':'fraction of placements with merged raster','n':'placements'})))
# ---------------- Fig. 5
truth=[(110,100,+.5),(110,140,-.5),(220,110,+.5),(220,220,-.5)]
raw=np.load(W+'t15_lic_raw.npy'); tabs=[('Prescribed defects',defs_df(truth))]
for s in (8,20): q,_=qfield(raw,s); tabs.append((f'Detected defects, sigma={s}',defs_df(defect_list(q,24))))
add('Fig5ab','Synthetic texture with four prescribed half-integer defects (circles) and the defects of the PBGIA director (triangles) at two Gaussian windows. Positions in pixels of the image; the image and director field are generated by fig_defects.py.',*tabs)
t=pd.read_csv(f'{D}/t15_lic_sigma.csv'); t['n']=t.n_plus+t.n_minus
add('Fig5c','Number of detected defects against the Gaussian window sigma (zero counts are drawn at 0.5 on the logarithmic axis). Dashed lines: sigma = 0.4413 d for d = 40 and 110 pixels; dotted line: 4 prescribed defects.',
    ('Counts',t.pivot(index='sigma',columns='method',values='n').reset_index().rename(columns={'sigma':'sigma (pixels)','PBGIA':'PBGIA director','ST':'image structure tensor'})[['sigma (pixels)','PBGIA director','image structure tensor']]))
fp=np.load(f'{D}/fingerprint/t67_fingerprint.npz'); fmask=fp['mask']; fraw=np.load(f'{D}/fingerprint/t68_raw.npy'); fmeta=json.load(open(f'{D}/fingerprint/t67_fingerprint.json'))
finner=ndi.binary_erosion(fmask,iterations=int(2.5*fmeta['lam'])); Z=(118,258,104,244)
tabs=[('Prescribed singular points',defs_df([(fmeta['core'][0],fmeta['core'][1],.5),(fmeta['delta'][0],fmeta['delta'][1],-.5)]))]
for pn,s in zip('defg',(1.5,2,4,12)):
    q,_=qfield(fraw,s); dd=[(r_,c_,k_) for r_,c_,k_ in defect_list(q,2) if finner[int(r_),int(c_)]]
    if s<4: dd=[x for x in dd if Z[0]<=x[0]<Z[1] and Z[2]<=x[1]<Z[3]]
    tabs.append((f'Panel {pn}: detected defects, sigma={s:g}'+(' (inside the zoom window rows 118-258, columns 104-244)' if s<4 else ''),defs_df(dd)))
add('Fig5d-g','Synthetic fingerprint: defects of the PBGIA director at four Gaussian windows, in pixel coordinates of the full image. The image is generated by t67_fingerprint.py.',*tabs)
kc=pd.read_csv(f'{D}/t14_core.csv'); rho=np.linspace(0,3,200); x=rho**2/4
add('Fig5h','Amplitude of the smoothed director near a defect core, |q_sigma|/|q_0|, against rho = r/sigma.',
    ('Lattice',kc[kc.sigma.isin([4,8,16])][['sigma','rho','amp']].rename(columns={'sigma':'sigma (pixels)','amp':'|q_sigma|/|q_0|'})),
    ('Curves',pd.DataFrame({'rho':rho,'F(rho), exact':np.sqrt(np.pi/8)*rho*(sp_.i0e(x)+sp_.i1e(x)),'sqrt(pi/8) rho (drawn for rho < 0.9)':np.sqrt(np.pi/8)*rho})))
rr=pd.read_csv(f'{D}/t16_real_sigma.csv'); rr=rr[rr.method=='PBGIA']; A=271*271
show={'CC0 grass texture':'grass','Textile weave (synthetic)':'weave','CC0 retina vessel contrast':'retina','CC0 brick wall':'brick','Wood grain (synthetic)':'wood'}
q=rr[rr.image.isin(show)].assign(image=lambda x:x.image.map(show))[['image','sigma','n_defects']]
add('Fig5i','Defects of the PBGIA director in the 271 x 271 region of five textures against sigma (zero counts are drawn at 0.5), with the random-field law A/(4 pi sigma^2).',
    ('Counts',q.rename(columns={'sigma':'sigma (pixels)','n_defects':'defects in ROI'})),('Random-field law',pd.DataFrame({'sigma (pixels)':[2,16],'A/(4 pi sigma^2)':[A/(4*np.pi*4),A/(4*np.pi*256)]})))
# ---------------- Fig. 6
t2=pd.read_csv('../data/2d_spin_topology.csv'); t3=pd.read_csv('../data/3d_synthetic_validation.csv'); rows=[]
for pn,nm in zip('abcd',('one disk','two disks','annulus','disk + annulus')):
    c=t2[t2.case==(nm.replace('annulus','ring') if nm=='disk + annulus' else nm)]
    if len(c)==0: c=t2[t2.case==nm.replace('annulus','ring')]
    rows.append((pn,nm,'Q2',float(c.iloc[0].Q2_solid_angle),int(c.iloc[0].input_euler)))
for pn,kind,chi in zip('efgh',('sphere','torus','pair','porous'),(1,0,2,-5)): rows.append((pn,kind,'Q3',int(t3[t3.kind==kind].S3_integer_degree.iloc[0]),chi))
add('Fig6','Degree of the generated texture and Euler characteristic of the input domain for the eight shapes shown. The renderings are produced by fig_topology3d.py.',
    ('Degrees',pd.DataFrame(rows,columns=['panel','shape','degree','measured degree','Euler characteristic chi({s>0})'])))
# ---------------- Fig. 7
L=np.load(W+'t51_ltem.npz'); J=json.load(open(W+'t51_ltem.json')); Q=L['Qdom'][L['inside']]
cnt,edges=np.histogram(Q,bins=np.linspace(0.99,1.01,41))
add('Fig7c','Degree of each skyrmion domain of the Lorentz micrograph (interior domains), the histogram drawn, and the inset: number of domains against the cut quantile.',
    ('Summary',pd.DataFrame({'quantity':['domains','mean degree','s.d. of degree','sum of degrees (interior)','expected count, triangular lattice (inset dotted line)'],'value':[int(L['inside'].sum()),J['Q_per_domain_mean'],J['Q_per_domain_sd'],J['Q_total_inner'],J['expected_count_triangular']]})),
    ('Histogram',pd.DataFrame({'bin lower edge':edges[:-1],'bin upper edge':edges[1:],'domains':cnt})),
    ('Inset',pd.DataFrame(J['plateau']).iloc[:,:2].set_axis(['cut quantile','number of domains'],axis=1)),
    ('Degree per domain',pd.DataFrame({'degree':np.sort(Q)})))
Sz=np.load(f'{D}/t77_stripes_kronseder.npz'); T=pd.read_csv(f'{D}/t77_stripes_kronseder.csv'); nm='400 nm'
add('Fig7e','Half-integer defects of the PBGIA director on the stripe-domain image with 400 nm domain width (stripe period %.1f pixels), in pixel coordinates of the 254 x 254 panel. The director field is computed by t77_stripes_kronseder.py.'%float(Sz[nm+'|lam']),
    ('Defects',defs_df(Sz[nm+'|defs'])))
T=T[T.sigma_over_period==0.14]
def pooled(m,col):
    gq=T[T.method==m].groupby('radius_over_period'); return gq.apply(lambda q:(q[col]*q.n_det).sum()/q.n_det.sum())
f7=pd.DataFrame({'PBGIA director':pooled('PBGIA','precision'),'structure tensor':pooled('ST','precision'),'random positions':pooled('PBGIA','precision_random'),'signs exchanged':pooled('PBGIA','precision_sign_swapped')}).reset_index().rename(columns={'radius_over_period':'matching radius / stripe period'})
add('Fig7f','Fraction of detected defects that lie within the matching radius of a stripe end or branch point of the same sign, pooled over the three stripe-domain panels (window sigma = 0.14 stripe periods).',
    ('Pooled',f7),('Per panel',T.reset_index(drop=True)))
K=pd.read_csv(W+'t52_kerr.csv'); q=K[K.method.isin(['median_otsu','gauss_ms','PBGIA_bin'])].assign(pulse=lambda x:x.frame-9,method=lambda x:x.method.map({'median_otsu':'median + Otsu','gauss_ms':'Gaussian + MS','PBGIA_bin':'PBGIA (binary)'}))
add('Fig7i','Perimeter of the growing bubble domain against pulse number for the two Kerr sequences (sequence 0: solid lines; sequence 1: dashed lines) and three methods.',
    ('Perimeter',q[['method','seq','pulse','perim_um']].sort_values(['method','seq','pulse']).rename(columns={'seq':'sequence','pulse':'pulse number','perim_um':'perimeter (um)'})))
# ---------------- write the workbook
from openpyxl import Workbook
from openpyxl.styles import Font,Alignment,PatternFill
from openpyxl.utils import get_column_letter
def F(size=10,**k): return Font(name='Arial',size=size,**k)
wb=Workbook(); ws=wb.active; ws.title='README'
ws.cell(1,1,'Source Data').font=F(bold=True,size=14)
ws.cell(2,1,'Each sheet holds the values plotted in one panel (or group of panels) of a main-text figure; tables on a sheet are side by side.').font=F()
ws.cell(4,1,'Sheet').font=F(bold=True); ws.cell(4,2,'Content').font=F(bold=True)
for k,(name,(desc,tabs)) in enumerate(S.items()):
    ws.cell(5+k,1,name).font=F(); ws.cell(5+k,2,desc).font=F()
ws.column_dimensions['A'].width=14; ws.column_dimensions['B'].width=120
hf=PatternFill('solid',fgColor='DDE6F0')
for name,(desc,tabs) in S.items():
    ws=wb.create_sheet(name); ws.cell(1,1,'Fig. '+name[3:]).font=F(bold=True,size=12); ws.cell(2,1,desc).font=F(); col=1
    for title,df in tabs:
        ws.cell(4,col,title).font=F(bold=True)
        for j,h in enumerate(df.columns):
            c=ws.cell(5,col+j,str(h)); c.font=F(bold=True); c.fill=hf; c.alignment=Alignment(wrap_text=True,vertical='top')
            ws.column_dimensions[get_column_letter(col+j)].width=max(12,min(34,len(str(h))*0.9+2))
            for i,v in enumerate(df.iloc[:,j].tolist()):
                if isinstance(v,(np.floating,float)):
                    if np.isnan(v): continue
                    v=float(v)
                elif isinstance(v,np.integer): v=int(v)
                elif isinstance(v,np.bool_): v=bool(v)
                ws.cell(6+i,col+j,v).font=F()
        col+=len(df.columns)+1
    ws.freeze_panes='A6'
out=sys.argv[1] if len(sys.argv)>1 else '../source_data/PBGIA_Source_Data_rebuilt.xlsx'
wb.save(out); print('wrote',out,len(S),'sheets')
