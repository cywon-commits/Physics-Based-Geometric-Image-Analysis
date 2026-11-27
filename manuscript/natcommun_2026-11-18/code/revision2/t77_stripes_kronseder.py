"""Director defects on clean stripe-domain images: Fig. 3a of Kronseder et al., Nat. Commun. 6, 6832 (2015), CC BY 4.0
(Fe/Ni/Cu(001), threshold PEEM; three panels with domain widths 2060, 800 and 400 nm, taken from the figure embedded in
the published PDF, 254^2 pixels each after removing the coloured frame).
Protocol of t53/t54 (labyrinth), with lengths scaled by the stripe period LAM: window sigma = 0.14 LAM and matching
radius 0.19 LAM (1.5 and 2 pixels at LAM = 10.7 in t54). Reference: ends (+1/2) and branch points (-1/2) of the pruned
skeletons of both phases of an Otsu binarization (no authors' binarization is available here).
Controls: random positions, exchanged signs."""
import sys,json,numpy as np,scipy.ndimage as ndi,pandas as pd
from PIL import Image
sys.path[:0]=['/home/claude/work','/home/claude/work/manuscript_v2/code','/home/claude/work/manuscript_v2/code/revision2']
from gray import gen_gray
from dirscale import qfield,defect_list
from skimage.morphology import skeletonize
from skimage.filters import threshold_otsu
G=json.load(open('/home/claude/work/data/t38_gray_selected.json'))
K8=np.ones((3,3)); K8[1,1]=0
def nbcount(sk): return ndi.convolve(sk.astype(int),K8,mode='constant')*sk
def prune(sk,lmin):
    sk=sk.copy(); n0,n1=sk.shape
    for _ in range(3):
        nb=nbcount(sk); ends=list(zip(*np.nonzero((nb==1)&sk))); changed=False
        for e in ends:
            path=[e]; cur=e; prev=None
            while True:
                r,c_=cur; nbrs=[(r+dr,c_+dc) for dr in (-1,0,1) for dc in (-1,0,1) if (dr or dc) and 0<=r+dr<n0 and 0<=c_+dc<n1 and sk[r+dr,c_+dc] and (r+dr,c_+dc)!=prev and (r+dr,c_+dc) not in path]
                if len(nbrs)!=1: break
                prev=cur; cur=nbrs[0]
                if sum(sk[cur[0]+dr,cur[1]+dc] for dr in (-1,0,1) for dc in (-1,0,1) if (dr or dc) and 0<=cur[0]+dr<n0 and 0<=cur[1]+dc<n1)>=3: break
                path.append(cur)
                if len(path)>lmin: break
            if len(path)<=lmin and len(nbrs)!=0:
                for p_ in path: sk[p_]=False
                changed=True
        if not changed: break
    return skeletonize(sk)
def features(phase,lam):
    sk=prune(skeletonize(phase),int(lam/2)); nb=nbcount(sk)
    ends=np.array(list(zip(*np.nonzero((nb==1)&sk)))).reshape(-1,2).astype(float)
    jl,nj=ndi.label((nb>=3)&sk,structure=np.ones((3,3))); junc=np.array(ndi.center_of_mass(np.ones_like(nb),jl,range(1,nj+1))).reshape(-1,2)
    return ends,junc
def match(truth,defs,rad):
    used=set(); tp=0
    for r0,c0,k0 in truth:
        best=None
        for i,(r,c_,k_) in enumerate(defs):
            if i in used or k_!=k0: continue
            d=np.hypot(r-r0,c_-c0)
            if d<=rad and (best is None or d<best[0]): best=(d,i)
        if best: used.add(best[1]); tp+=1
    return tp
im=np.asarray(Image.open('/home/claude/work/data/kronseder/fig3a.png').convert('RGB'),float).mean(-1)
panels=[(0,270,'2060 nm'),(338,608,'800 nm'),(678,948,'400 nm')]
rng=np.random.default_rng(0); rows=[]; store={}
for a,b,name in panels:
    p=im[8:-8,a+8:b-8]; n=min(p.shape); p=p[:n,:n]
    F=np.abs(np.fft.fft2((p-p.mean())*np.outer(np.hanning(n),np.hanning(n))))**2; ky,kx=np.meshgrid(np.fft.fftfreq(n),np.fft.fftfreq(n),indexing='ij'); kr=np.hypot(ky,kx)
    rb=np.arange(0.015,0.4,0.004); LAM=float(1/(rb[int(np.argmax([F[(kr>=x)&(kr<x+0.004)].sum() for x in rb]))]+0.002))
    sm=ndi.gaussian_filter(p,0.8); lo,hi=np.quantile(sm,(.02,.98)); g=np.clip((sm-lo)/(hi-lo),0,1); c=np.median(g)
    vr,vc,s=gen_gray(np.clip(2*(g-c)/max(c,1-c),-1,1),h=G['h'],full=True)
    B=ndi.gaussian_filter(p,1.0)>threshold_otsu(ndi.gaussian_filter(p,1.0))
    M=int(round(LAM)); truth=[]
    for ph in (B,~B):
        e,j=features(ph,LAM); truth+=[(r,c_,+.5) for r,c_ in e]+[(r,c_,-.5) for r,c_ in j]
    truth=[t for t in truth if M<=t[0]<n-M and M<=t[1]<n-M]
    gr,gc=np.gradient(ndi.gaussian_filter(p,1.0))
    RAWS={'PBGIA':np.stack([vr*vr,vc*vc,vr*vc]),'ST':np.stack([gr*gr,gc*gc,gr*gc])}
    for m,R in RAWS.items():
        for fs in (0.14,0.25):
            d=defect_list(qfield(R,fs*LAM)[0],margin=M); swap=[(r,c_,-k) for r,c_,k in d]
            for fr in (0.19,0.28,0.5):
                rad=fr*LAM
                if not d: continue
                tp=match(truth,d,rad); tps=match(truth,swap,rad)
                rnd=[match(truth,[(x,y,k) for (x,y),(_,_,k) in zip(rng.uniform(M,n-M,(len(d),2)),d)],rad) for _ in range(50)]
                rows.append(dict(panel=name,period_px=round(LAM,1),method=m,sigma_over_period=fs,radius_over_period=fr,n_det=len(d),
                    n_plus=sum(1 for z in d if z[2]>0),n_truth=len(truth),truth_plus=sum(1 for t in truth if t[2]>0),tp=tp,
                    precision=tp/len(d),recall=tp/max(len(truth),1),precision_sign_swapped=tps/len(d),precision_random=float(np.mean(rnd))/len(d)))
            if m=='PBGIA' and fs==0.14:
                T3=[ndi.gaussian_filter(z,fs*LAM) for z in (vc*vc,vr*vr,vr*vc)]   # xx, yy, xy with x = column, y = row
                store[name]=dict(p=p,s=s,B=B,truth=np.array(truth),defs=np.array(d),lam=LAM,normal_angle=0.5*np.arctan2(2*T3[2],T3[0]-T3[1]))
R=pd.DataFrame(rows); R.to_csv('/home/claude/work/manuscript_v2/data/revision2/t77_stripes_kronseder.csv',index=False)
np.savez('/home/claude/work/manuscript_v2/data/revision2/t77_stripes_kronseder.npz',**{f'{k}|{kk}':vv for k,v in store.items() for kk,vv in v.items()})
pd.set_option('display.width',250)
print(R[(R.sigma_over_period==0.14)].round(2).to_string(index=False))
P=R[(R.sigma_over_period==0.14)&(R.radius_over_period==0.19)].groupby('method')[['n_det','n_truth','tp']].sum(); print(P.assign(precision=P.tp/P.n_det,recall=P.tp/P.n_truth).round(3))
for col in ('precision_random','precision_sign_swapped'):
    x=R[(R.sigma_over_period==0.14)&(R.radius_over_period==0.19)]; print(col,(x.groupby('method').apply(lambda g:(g[col]*g.n_det).sum()/g.n_det.sum())).round(3).to_dict())
