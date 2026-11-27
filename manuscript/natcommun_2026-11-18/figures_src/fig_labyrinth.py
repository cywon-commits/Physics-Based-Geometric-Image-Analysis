"""Labyrinth domains (TU Wien Kerr data): director defects against skeleton ends and branch points."""
import sys,json,glob,numpy as np,pandas as pd,scipy.ndimage as ndi
sys.path[:0]=['.','/home/claude/work','/home/claude/work/manuscript_v2/code']
from style import *
W='/home/claude/work/data/'; OUT='../figures'
fig=plt.figure(figsize=(FULL,2.4),layout='constrained'); gs=fig.add_gridspec(1,3)
# ---- labyrinth (row 2)
sys.path.insert(0,'/home/claude/work/manuscript_v2/code/revision2')
from dirscale import qfield,defect_list
Lb=np.load(W+'t53_labyrinth.npz'); raw=Lb['raw']; tr=Lb['truth']; vr,vc=Lb['vr'],Lb['vc']
q,_=qfield(np.stack([vr*vr,vc*vc,vr*vc]),1.5); dd=np.array(defect_list(q,margin=16))
x=fig.add_subplot(gs[0,0]); x.imshow(raw,cmap='gray'); x.set_title('Kerr, labyrinth domains',fontsize=7); noaxis(x); imlabel(x,'a')
r0_,c0_,w_=100,100,64; x.add_patch(plt.Rectangle((c0_,r0_),w_,w_,fill=False,ec='#ffe54b',lw=0.8))
y=fig.add_subplot(gs[0,1]); y.imshow(raw[r0_:r0_+w_,c0_:c0_+w_],cmap='gray',extent=(c0_-.5,c0_+w_-.5,r0_+w_-.5,r0_-.5))
for rr,cc,kk in tr:
    if r0_<=rr<r0_+w_ and c0_<=cc<c0_+w_: y.plot(cc,rr,'o',ms=6,mfc='none',mec='#ffe54b' if kk>0 else '#48dce9',mew=0.9)
for rr,cc,kk in dd:
    if r0_<=rr<r0_+w_ and c0_<=cc<c0_+w_: y.plot(cc,rr,'^' if kk>0 else 'v',ms=3.2,mfc=C['pbgia'] if kk>0 else 'white',mec=C['pbgia'],mew=0.7)
y.set_xlim(c0_-.5,c0_+w_-.5); y.set_ylim(r0_+w_-.5,r0_-.5); y.set_title('stripe ends / branch points vs PBGIA $\\pm\\frac{1}{2}$',fontsize=7); noaxis(y); imlabel(y,'b')
z=fig.add_subplot(gs[0,2]); T=pd.read_csv(W+'t54_lab_controls.csv')
for m,sg,col,mk,lb in (('PBGIA',1.5,C['pbgia'],'o','PBGIA director'),('ST',1.5,C['conv'],'^','structure tensor')):
    q_=T[(T.method==m)&(T.sigma==sg)]; z.plot(q_.radius,q_.precision,mk+'-',color=col,ms=3.5,label=lb)
q_=T[(T.method=='PBGIA')&(T.sigma==1.5)]; z.plot(q_.radius,q_.precision_random,':',color=C['prev'],label='random positions'); z.plot(q_.radius,q_.precision_sign_swapped,'--',color=C['prev'],label='signs exchanged')
z.set_xlabel('matching radius (pixels)'); z.set_ylabel('fraction of detected defects matched'); z.set_ylim(0,0.8); z.legend(fontsize=7,loc='lower right'); label(z,'c')
save(fig,'FigA9_labyrinth',OUT)
