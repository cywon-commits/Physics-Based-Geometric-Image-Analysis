"""Supplementary figure: levelling tilted photographs (Kodak PCD0992 #08 and #16) from pooled wall orientations."""
import sys,json,numpy as np,pandas as pd,scipy.ndimage as ndi
sys.path[:0]=['.','/home/claude/work','/home/claude/work/manuscript_v2/code/revision2','/home/claude/work/manuscript_v2/code']
from style import *
from PIL import Image
from matplotlib.collections import LineCollection
import t64_level as L, t64b_level as LB
from real_image_examples import generate_field
D='/home/claude/work/data'; OUT='../figures'; K=L.K
d=pd.read_csv(f'{D}/t64b_level.csv')
def rgb(i): return np.asarray(Image.open(f'{K}{i:02d}.png').convert('RGB'),float)/255
def rot_rgb(a,deg): return np.clip(np.stack([ndi.rotate(a[...,c],deg,reshape=False,order=1,mode='reflect') for c in range(3)],-1),0,1)
def crop(a,fr=0.72):
    H,W=a.shape[:2]; h,w=int(H*fr),int(W*fr); r0,c0=(H-h)//2,(W-w)//2; return a[r0:r0+h,c0:c0+w],(r0,c0)
def stack_tensor(g,sigma=10,cuts=(.15,.325,.5,.675,.85)):
    sm=ndi.gaussian_filter(g,0.8); A=np.array(json.load(open(f'{D}/t59_bias.json'))['a']); Q=0
    for q in np.unique(np.quantile(sm,cuts)):
        m=sm>q
        if m.mean()<.005 or m.mean()>.995: continue
        vr,vc,s=[z.astype(float) for z in generate_field(m,30,h=1.5)]; amp=vr*vr+vc*vc; phi=np.arctan2(-vr,vc)
        phi=phi-sum(A[j]*np.sin(4*(j+1)*phi) for j in range(len(A)))
        Q=Q+amp*np.exp(2j*phi)
    return ndi.gaussian_filter(Q.real,sigma)+1j*ndi.gaussian_filter(Q.imag,sigma)
fig,ax=plt.subplots(2,4,figsize=(FULL,3.55),layout='constrained',gridspec_kw=dict(width_ratios=[1,1,1,1.05]))
cases=[(8,'buildings',12.5,'4-fold moment'),(16,'horizon',-10.0,'director (2-fold)')]
for row,(idx,kind,tilt,how) in enumerate(cases):
    a=rgb(idx); t=rot_rgb(a,tilt); g=0.2126*t[...,0]+0.7152*t[...,1]+0.0722*t[...,2]
    g0=d[(d.kind==kind)&(d.imposed==0)].pbgia_corr.iloc[0]; est=d[(d.kind==kind)&(d.imposed==tilt)].pbgia_corr.iloc[0]
    tc,_=crop(t); ax[row,0].imshow(tc); ax[row,0].set_title(f'tilted by ${tilt:+.1f}^\\circ$',fontsize=7)
    # director sticks (tangent), colored by angle
    Q=stack_tensor(g); qc,(r0,c0)=crop(Q); amp=np.abs(qc); step=22; yy,xx=np.mgrid[step//2:qc.shape[0]:step,step//2:qc.shape[1]:step]; qq=qc[yy,xx]; aa=np.abs(qq)/np.percentile(amp,97)
    keep=aa>0.15; th=np.angle(qq[keep])/2+np.pi/2; Lh=8*np.clip(aa[keep],0.4,1); X=xx[keep]; Y=yy[keep]
    segs=np.stack([np.stack([X-Lh*np.cos(th),Y+Lh*np.sin(th)],-1),np.stack([X+Lh*np.cos(th),Y-Lh*np.sin(th)],-1)],1)
    ax[row,1].imshow(0.35+0.65*crop(g)[0],cmap='gray',vmin=0,vmax=1.2); ax[row,1].add_collection(LineCollection(segs,colors='#eb6834',linewidths=1.0,capstyle='round'))
    ax[row,1].set_title(f'PBGIA walls, {how}',fontsize=7); ax[row,1].set_xlim(-0.5,qc.shape[1]-0.5); ax[row,1].set_ylim(qc.shape[0]-0.5,-0.5)
    lev=rot_rgb(t,-est); lc,_=crop(lev); ax[row,2].imshow(lc); ax[row,2].set_title(f'leveled by ${-est:+.2f}^\\circ$',fontsize=7)
    for k in (0,2):
        H,W=lc.shape[:2]
        for yline in (0.33*H,0.5*H,0.67*H): ax[row,k].axhline(yline,color='white',lw=0.4,alpha=0.7,ls='--')
    for k in range(3): noaxis(ax[row,k])
    g_=d[d.kind==kind]
    for m,col,mk,lb in (('pbgia_raw','#9ec5f0','v','PBGIA, raw'),('pbgia_corr','#0b3d78','o','PBGIA, bias-corrected'),('gradient','#eb6834','s','Gaussian gradient')):
        base=g_[g_.imposed==0][m].iloc[0]; err=(g_[m]-base)-g_.imposed
        ax[row,3].plot(g_.imposed,err,mk+'-',color=col,ms=2.8,lw=1,label=lb)
    ax[row,3].axhline(0,color=C['theory'],lw=0.6); ax[row,3].set(xlabel='imposed tilt (deg)' if row==1 else '',ylabel='tracking error (deg)',ylim=(-6.5,8.5))
    if row==1: ax[row,3].legend(fontsize=7,loc='upper left',borderaxespad=0.2,labelspacing=0.2,handlelength=1.6)
for a_,l in zip(ax.ravel(),'abcdefgh'):
    (imlabel if a_ not in (ax[0,3],ax[1,3]) else label)(a_,l)
save(fig,'FigA2_level',OUT); print('ok')
