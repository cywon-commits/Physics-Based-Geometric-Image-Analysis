"""Levelling with the lattice-bias correction phi_c = phi - sum_j a_j sin(4 j phi) (a_j from planar walls, t59)."""
import sys,json,numpy as np,pandas as pd,scipy.ndimage as ndi
sys.path[:0]=['/home/claude/work','/home/claude/work/manuscript_v2/code/revision2','/home/claude/work/manuscript_v2/code']
from real_image_examples import generate_field
import t64_level as L
A=np.array(json.load(open('/home/claude/work/data/t59_bias.json'))['a'])
def moments(g,roi,correct,cuts=(.15,.325,.5,.675,.85),smooth=0.8):
    sm=ndi.gaussian_filter(g,smooth); Z2=0j; Z4=0j
    for q in np.unique(np.quantile(sm[roi],cuts)):
        m=sm>q
        if m.mean()<.005 or m.mean()>.995: continue
        vr,vc,s=[z.astype(float) for z in generate_field(m,30,h=1.5)]
        amp=vr*vr+vc*vc; phi=np.arctan2(-vr,vc)
        if correct: phi=phi-sum(A[j]*np.sin(4*(j+1)*phi) for j in range(len(A)))
        Z2+=np.sum(roi*amp*np.exp(2j*phi)); Z4+=np.sum(roi*amp*amp*np.exp(4j*phi))
    return Z2,Z4
def horizon_truth(g):
    """Independent tilt of the sea horizon in #16: per column, the row of the strongest vertical gradient in a band; robust line fit."""
    a=ndi.gaussian_filter(g,1.0); gy=np.abs(np.gradient(a,axis=0)); H,W=g.shape
    return gy
if __name__=='__main__':
    rows=[]
    for idx,kind in ((8,'buildings'),(16,'horizon')):
        g=L.load(idx); roi=L.disk(g.shape)
        for th in np.arange(-20,20.1,2.5):
            r=L.rotate(g,th) if th!=0 else g
            zc=moments(r,roi,True); zu=moments(r,roi,False); gm=L.grad_moments(r,roi=roi)
            rows.append(dict(image=idx,kind=kind,imposed=th,pbgia_corr=L.tilt(*zc,kind),pbgia_raw=L.tilt(*zu,kind),gradient=L.tilt(*gm,kind)))
            print(idx,kind,th,{k:round(v,2) for k,v in rows[-1].items() if k in('pbgia_corr','pbgia_raw','gradient')},flush=True)
    pd.DataFrame(rows).to_csv('data/t64b_level.csv',index=False)
