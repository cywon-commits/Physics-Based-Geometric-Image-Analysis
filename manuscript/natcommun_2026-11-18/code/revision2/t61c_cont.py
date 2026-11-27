import sys,glob,numpy as np,pandas as pd,scipy.ndimage as ndi
sys.path[:0]=['/home/claude/work','/home/claude/work/manuscript_v2/code/revision2','/home/claude/work/manuscript_v2/code']
import gray as G, t60_cells as T
rows=[]
for f in sorted(glob.glob(T.ROOT+'/test/images/*.tif')):
    I,L,ngt,merged=T.base(f); lo,hi,t=T.levels(I); P=8; g=np.clip((np.pad(I,P,constant_values=lo)-lo)/(hi-lo),0,1)
    s={N:G.gen_gray(2*g-1,h=1.5,nsteps=N) for N in (30,31,200)}
    rows.append(dict(img=f.split('/')[-1][:8],ngt=ngt,bad=int((np.abs(s[31]-s[30])>1e-3).sum()),maxd=float(np.abs(s[31]-s[30]).max()),
                     **{f'cont{N}':ndi.label(s[N]>0)[1] for N in s}))
df=pd.DataFrame(rows); df.to_csv('data/t61c_cells_cont.csv',index=False)
print('images with sites changing >1e-3:',(df.bad>0).sum(),'max sites',df.bad.max(),'max|ds|',df.maxd.max().round(4))
print('count differs N30 vs 31:',(df.cont30!=df.cont31).sum(),' mean err N30 %.4f N31 %.4f N200 %.4f'%tuple(np.mean(np.abs(df[f'cont{N}']/df.ngt-1)) for N in (30,31,200)))
