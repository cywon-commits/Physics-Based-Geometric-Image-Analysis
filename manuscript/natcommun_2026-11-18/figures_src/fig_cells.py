"""Fig. 8: cell nuclei (BBBC038/DSB2018 StarDist subset, CC0): counts against expert annotation."""
import sys,glob,json,zlib,numpy as np,pandas as pd,scipy.ndimage as ndi
sys.path[:0]=['.','/home/claude/work','/home/claude/work/manuscript_v2/code/revision2','/home/claude/work/manuscript_v2/code']
from style import *
import matplotlib as mpl
import t60_cells as T
from gray import gen_gray
from skimage.filters import threshold_otsu
from skimage.segmentation import find_boundaries
D='/home/claude/work/data'; OUT='../figures'
R=pd.read_csv(f'{D}/t60_cells.csv'); cfg=json.load(open(f'{D}/t60_cells_cfg.json'))
RB=pd.read_csv(f'{D}/t62c_cells_rb.csv')   # PBGIA with the red-black schedule (converged); comparators from t60
R=R.merge(RB,on=['img','noise','ngt','merged'])
for a,b in (('pbb','rbb'),('pbc','rbc')):
    for c in ('_n','_fp','_miss'): R[a+c]=R[b+c]
import schemes as SCH
M=[('otsu','Otsu','#b9b8b0','v'),('tuned',f'Otsu, tuned ($\\sigma={cfg["sig"]}$, $\\geq{cfg["amin"]}$ px)','#eb6834','^'),('pbb','PBGIA, binary source','#8fb8e8','s'),('pbc','PBGIA, continuous source','#0b3d78','o')]
f=glob.glob(T.ROOT+'/test/images/a5e695fc*.tif')[0]; I,L,ngt,merged=T.base(f); lo,hi,t=T.levels(I)
r0,r1,c0,c1=0,I.shape[0],0,I.shape[1]; Iv=np.clip((I-lo)/(hi-lo),-0.1,1.3)
m0=I>threshold_otsu(I); P=8; g=np.clip((np.pad(I,P,constant_values=lo)-lo)/(hi-lo),0,1); s=SCH.run(2*g-1,30,h=1.5,mode='redblack',dtype=np.float64)[1][P:-P,P:-P]
fig=plt.figure(figsize=(FULL,5.0),layout='constrained'); SF=fig.subfigures(2,1,height_ratios=[1.0,1.35],hspace=0.0); TOP=SF[0].subplots(1,3); BOT=SF[1].subplots(1,3)
def show(ax,img,title,overlay=None,cmap='gray',**kw):
    ax.imshow(img[r0:r1,c0:c1],cmap=cmap,**kw); noaxis(ax); ax.set_title(title,fontsize=7.2)
a=TOP[0]; show(a,Iv,f'image and annotation ({ngt} nuclei)',vmin=-0.1,vmax=1.3)
bd=find_boundaries(L,mode='inner')[r0:r1,c0:c1]; a.contour(bd,[0.5],colors=['#ffd166'],linewidths=0.5); imlabel(a,'a')
b=TOP[1]; lab,n=ndi.label(m0); show(b,m0.astype(float),f'Otsu: {n} objects',vmin=0,vmax=1); imlabel(b,'b')
c=TOP[2]; nP=ndi.label(s>0)[1]; show(c,Iv,f'PBGIA, $s=0$: {nP} objects',vmin=-0.1,vmax=1.3); c.contour(s[r0:r1,c0:c1],[0],colors=['#2a78d6'],linewidths=0.7); imlabel(c,'c')
R0=R[R.noise==0]
def relerr(ax,x,ref,yl,lab):
    for k,lb,col,mk,fc in (('tuned',M[1][1],'#eb6834','^','#eb6834'),('pbc',M[3][1],'#0b3d78','o','white')):
        ax.plot(x,100*(R0[k+'_n']/ref-1),mk,ms=4.5,mfc=fc,mec=col,mew=0.9,ls='none',label=lb)
    ax.axhline(0,color=C['theory'],lw=0.8); ax.set(xscale='log',xlabel=lab,ylabel=yl,xlim=(6,400),ylim=(-85,45)); ax.minorticks_off()
d=BOT[0]; relerr(d,R0.ngt,R0.ngt,'count error per image (%)','annotated nuclei'); label(d,'d')
e=BOT[1]
for k,lb,col,mk in M:
    q=R.groupby('noise').apply(lambda x: 100*np.mean(np.abs(x[k+'_n']/x.ngt-1)),include_groups=False); e.plot(q.index,q.values,mk+'-',color=col,ms=3.5,label=lb)
e.set(yscale='log',xlabel='added noise (s.d. / contrast)',ylabel='mean count error (%)',xticks=[0,0.1,0.2],ylim=(8,3e5)); e.minorticks_off(); label(e,'e')
e.legend(loc='upper left',fontsize=7,handlelength=1.4,borderaxespad=0.3,labelspacing=0.25)
h=BOT[2]; relerr(h,R0.merged,R0.merged,'count error per image (%)','annotated nuclei\n(gaps $<2$ px merged)'); label(h,'f')
save(fig,'Fig10_cells',OUT); print('ok', n, nP)
