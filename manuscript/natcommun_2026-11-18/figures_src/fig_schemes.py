"""Supplementary figure: update schedules with identical fixed points (sync, red-black, damped)."""
import sys,json,numpy as np,pandas as pd
sys.path[:0]=['.','/home/claude/work']
from style import *
import schemes as S
D='/home/claude/work/data'; OUT='../figures'
COLM={'sync':'#0b3d78','redblack':'#eb6834','damped':'#9aa3b8'}; LBL={'sync':'synchronous','redblack':'red-black','damped':'damped, $\\gamma=0.5$'}
fig,ax=plt.subplots(2,3,figsize=(FULL,4.5),layout='constrained')
# a checkerboard: correlation of s with the source vs N
n=16; cb=(np.indices((n,n)).sum(0)%2==0); fs=np.where(cb,1.0,-1.0)
for mode in ('sync','redblack','damped'):
    v,s=S.init(fs.astype(np.float64),dtype=np.float64); c=[np.mean(s*fs)]
    for k in range(12): v,s=S.run(fs,1,h=1.5,mode=mode,dtype=np.float64,v=v,s=s); c.append(np.mean(s*fs))
    ax[0,0].plot(range(13),c,'o-',ms=2.6,color=COLM[mode],label=LBL[mode])
ax[0,0].set(xlabel='updates $N$',ylabel='$\\langle s f\\rangle$, checkerboard source',ylim=(-1.15,1.15)); label(ax[0,0],'a')
# b residual decay on ellipses
d=pd.read_csv(f'{D}/t62_decay.csv'); lam=4/5.5
for mode,g in d.groupby('mode'):
    q=g.groupby('N').res.mean(); ax[0,1].plot(q.index,q.values,'o-',ms=2.6,color=COLM[mode],label=LBL[mode])
NN=np.linspace(5,60,50); ax[0,1].plot(NN,0.016*lam**(NN-5),'--',color=C['theory'],lw=0.8); ax[0,1].plot(NN,0.0022*lam**(2*(NN-5)),':',color=C['theory'],lw=0.9)
ax[0,1].text(51,8e-11,'$\\lambda^N$',fontsize=7); ax[0,1].text(12,3e-12,'$\\lambda^{2N}$',fontsize=7)
ax[0,1].set(yscale='log',xlabel='updates $N$',ylabel='wall residual $|n-H/|H||$',ylim=(1e-15,1)); label(ax[0,1],'b')
# c weak uniform source: relaxation factor vs f
w=pd.read_csv(f'{D}/t62_weak.csv'); ff=np.linspace(0.02,1,60); lf=4/(4+1.5*ff)
for mode,g in w.groupby('mode'): ax[0,2].plot(g.f,g.rate,'o',ms=3.5,color=COLM[mode],label=LBL[mode])
ax[0,2].plot(ff,lf,'--',color=C['theory'],lw=0.8,label='$\\lambda_f=zJ/(zJ+h|f|)$'); ax[0,2].plot(ff,lf**2,':',color=C['theory'],lw=0.9,label='$\\lambda_f^2$')
ax[0,2].set(xlabel='source strength $|f|$',ylabel='relaxation factor per update',ylim=(0.45,1.0)); ax[0,2].legend(handles=ax[0,2].get_lines()[-2:],loc='lower left',fontsize=7); label(ax[0,2],'c')
# d benchmark MARE vs N (1% flips), sync vs red-black
b=pd.read_csv(f'{D}/t62_bench.csv'); bn=pd.read_csv(f'{D}/t62c_bench_rbN.csv'); bn['mode']='redblack'; t55=pd.read_csv(f'{D}/t55_nsteps.csv')
def mare(df,col='est'):
    nc=df[df.family!='near_touch'].copy(); nc['e']=100*(nc[col]/nc.truth-1).abs(); return nc.groupby(['N','family']).e.mean().groupby('N').mean()
for dim,mk in ((2,'o'),(3,'s')):
    sy=mare(t55[(t55.dim==dim)&(t55.noise==0.01)],'frozen'); ax[1,0].plot(sy.index.where(sy.index>0,0.5),sy.values,mk+'-',ms=2.6,color=COLM['sync'],label=f'synchronous, {dim}D')
    rb=pd.concat([bn[(bn.dim==dim)&(bn.noise==0.01)],b[(b.dim==dim)&(b.noise==0.01)&(b['mode']=='redblack')]]); r=mare(rb); ax[1,0].plot(r.index,r.values,mk+'--',ms=2.6,color=COLM['redblack'],mfc='white',label=f'red-black, {dim}D')
ax[1,0].set(xscale='log',yscale='log',xlabel='updates $N$',ylabel='MARE at 1% flips (%)',xlim=(4,80),ylim=(0.4,20)); ax[1,0].minorticks_off(); ax[1,0].legend(fontsize=7,loc='upper right'); label(ax[1,0],'d')
# e cells: sites still changing after N=30 and N=200
c=pd.read_csv(f'{D}/t62_cells.csv'); modes=['sync','redblack','damped']; x=np.arange(3); wbar=0.38
for j,(src,nm) in enumerate((('bin','binary'),('cont','continuous'))):
    v30=[(c[c['mode']==m][src+'_bad30']>0).sum() for m in modes]; v200=[(c[c['mode']==m][src+'_bad200']>0).sum() for m in modes]
    ax[1,1].bar(x+(j-0.5)*wbar,v30,wbar*0.95,color=['#0b3d78','#eb6834','#9aa3b8'],alpha=0.45 if j==0 else 0.9,edgecolor='white')
    ax[1,1].plot(x+(j-0.5)*wbar,v200,'k_',ms=8,mew=1.4)
ax[1,1].set_xticks(x,['sync','red-black','damped']); ax[1,1].set(ylabel='cell images not settled (of 50)',ylim=(0,55)); label(ax[1,1],'e')
# f cells: count error vs N (continuous source)
for m in modes:
    cm=c[c['mode']==m]; e=[100*np.mean(np.abs(cm[f'cont_n{N}']/cm.ngt-1)) for N in (30,31,200)]
    ax[1,2].plot([30,31,200],e,'o-',ms=3,color=COLM[m],label=LBL[m])
ax[1,2].set(xscale='log',xlabel='updates $N$',ylabel='count error, continuous source (%)',ylim=(16.5,18.8)); ax[1,2].minorticks_off(); ax[1,2].set_xticks([30,200],['30','200']); label(ax[1,2],'f')
fig.legend(handles=ax[0,0].get_lines(),loc='outside upper center',ncol=3,fontsize=7,frameon=False)
save(fig,'FigA8_schemes',OUT); print('ok')
