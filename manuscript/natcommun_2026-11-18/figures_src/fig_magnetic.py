"""Magnetic-domain images: real LTEM skyrmion lattice and real Kerr bubble-growth sequences."""
import sys,json,glob,numpy as np,pandas as pd,scipy.ndimage as ndi
sys.path[:0]=['.','/home/claude/work','/home/claude/work/manuscript_v2/code']
from style import *
W='/home/claude/work/data/'; OUT='../figures'
L=np.load(W+'t51_ltem.npz'); J=json.load(open(W+'t51_ltem.json'))
K=pd.read_csv(W+'t52_kerr.csv'); KF=np.load(W+'t52_kerr_fields.npz')
fig=plt.figure(figsize=(FULL,6.9),layout='constrained'); gs=fig.add_gridspec(3,3)
r0,c0,w=380,380,220
a=fig.add_subplot(gs[0,0]); a.imshow(L['A'][r0:r0+w,c0:c0+w],cmap='gray'); a.set_title('LTEM, Néel skyrmion lattice',fontsize=7); noaxis(a); imlabel(a,'a')
b=fig.add_subplot(gs[0,1]); M=L['M'][r0:r0+w,c0:c0+w]; b.imshow(M,cmap='gray'); b.contour(L['s'][r0:r0+w,c0:c0+w],[0],colors=[C['pbgia']],linewidths=0.8)
b.set_title('integrated $m_z$; PBGIA wall $s=0$',fontsize=7); noaxis(b); imlabel(b,'b')
c=fig.add_subplot(gs[0,2]); Q=L['Qdom'][L['inside']]
c.hist(Q,bins=np.linspace(0.99,1.01,41),color=C['pbgia']); c.set_xlabel('degree per skyrmion domain'); c.set_ylabel('domains'); label(c,'c')
c.text(0.97,0.97,f"{int(L['inside'].sum())} domains\n$Q$ = {J['Q_per_domain_mean']:.4f}({int(round(J['Q_per_domain_sd']*1e4))})\n$\\Sigma Q$ = {J['Q_total_inner']:.1f}",transform=c.transAxes,va='top',ha='right',fontsize=7)
ci=c.inset_axes([0.2,0.2,0.24,0.34]); pl=np.array(J['plateau']); ci.plot(pl[:,0],pl[:,1],'o-',color=C['pbgia'],ms=2.5,lw=0.8)
ci.axhline(J['expected_count_triangular'],color=C['theory'],ls=':',lw=0.7); ci.set_xlabel('cut quantile',fontsize=7,labelpad=0); ci.set_xticks([0.5,0.8],['0.5','0.8']); ci.set_yticks([500,1000]); ci.tick_params(labelsize=7); ci.grid(False)
D=KF['1_18_D']; s=KF['1_18_s']
d=fig.add_subplot(gs[2,0]); d.imshow(D[150:870,420:900],cmap='gray',vmin=np.percentile(D,1),vmax=np.percentile(D,99)); d.set_title('Kerr difference image (raw)',fontsize=7); noaxis(d); imlabel(d,'g')
e=fig.add_subplot(gs[2,1]); e.imshow(ndi.gaussian_filter(D,2.0)[150:870,420:900],cmap='gray'); e.contour(s[150:870,420:900],[0],colors=[C['pbgia']],linewidths=0.9)
e.set_title('PBGIA wall after $\\sigma$ from the sign rule',fontsize=7); noaxis(e); imlabel(e,'h')
f=fig.add_subplot(gs[2,2])
for m,lb,col,mk,fc in (('median_otsu','median + Otsu',C['prev'],'d',C['prev']),('gauss_ms','Gaussian + MS',C['conv'],'^',C['conv']),('PBGIA_bin','PBGIA (binary)',C['pbgia'],'o',C['pbgia'])):
    for sq,ls in ((0,'-'),(1,'--')):
        q=K[(K.method==m)&(K.seq==sq)]; f.plot(q.frame-9,q.perim_um,marker=mk,ls=ls,color=col,mfc=fc,ms=3,lw=0.9,label=lb if sq==0 else None)
f.set_xlabel('pulse number'); f.set_ylabel('perimeter ($\\mu$m)'); f.set_ylim(0,870); f.legend(fontsize=7,loc='lower right',handlelength=1.4,borderaxespad=0.3); label(f,'i')
# ---- stripe domains of Fe/Ni/Cu(001) (row 2): Kronseder et al., Nat. Commun. 6, 6832 (2015), Fig. 3a (CC BY 4.0)
S=np.load('../data/revision2/t77_stripes_kronseder.npz'); T=pd.read_csv('../data/revision2/t77_stripes_kronseder.csv')
name='400 nm'; p=S[name+'|p']; dd=S[name+'|defs']; th=S[name+'|normal_angle']; lam=float(S[name+'|lam']); n_=p.shape[0]
x=fig.add_subplot(gs[1,0]); x.imshow(p,cmap='gray'); x.set_title('PEEM, stripe domains',fontsize=7); noaxis(x); imlabel(x,'d')
y=fig.add_subplot(gs[1,1]); y.imshow(p,cmap='gray',alpha=0.3,vmin=p.min(),vmax=p.max()); st_=max(3,int(round(lam/4.5)))
yy_,xx_=np.mgrid[st_//2:n_:st_,st_//2:n_:st_]; t_=th[yy_,xx_]; dx_=-np.sin(t_)*0.42*st_; dy_=np.cos(t_)*0.42*st_   # stripe direction = normal + 90 deg
y.plot(np.stack([xx_-dx_,xx_+dx_]).reshape(2,-1),np.stack([yy_-dy_,yy_+dy_]).reshape(2,-1),color=C['pbgia'],lw=0.5)
for rr,cc,kk in dd: y.plot(cc,rr,'^' if kk>0 else 'v',ms=3.8,mfc='#ffd21f' if kk>0 else '#22c7d6',mec='k',mew=0.5)
y.set_xlim(-.5,n_-.5); y.set_ylim(n_-.5,-.5); y.set_title('PBGIA director and $\\pm\\frac{1}{2}$ defects',fontsize=7); noaxis(y); imlabel(y,'e')
z=fig.add_subplot(gs[1,2]); T=T[T.sigma_over_period==0.14]
def pooled(m,col):
    g=T[T.method==m].groupby('radius_over_period'); return g.apply(lambda q:(q[col]*q.n_det).sum()/q.n_det.sum())
for m,col,mk,lb in (('PBGIA',C['pbgia'],'o','PBGIA director'),('ST',C['conv'],'^','structure tensor')):
    v=pooled(m,'precision'); z.plot(v.index,v.values,mk+'-',color=col,ms=3.5,label=lb)
v=pooled('PBGIA','precision_random'); z.plot(v.index,v.values,':',color=C['prev'],label='random positions')
v=pooled('PBGIA','precision_sign_swapped'); z.plot(v.index,v.values,'--',color=C['prev'],label='signs exchanged')
z.set_xlabel('matching radius / stripe period'); z.set_ylabel('fraction of detected defects matched'); z.set_ylim(0,1); z.legend(fontsize=7,loc='center right'); label(z,'f')
save(fig,'Fig9_magnetic',OUT)
