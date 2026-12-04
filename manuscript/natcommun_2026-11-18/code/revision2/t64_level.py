"""Levelling tilted photographs (Kodak PCD0992 #08 buildings, #16 sea horizon) from pooled wall orientations.
Horizon: 2-fold moment Z2 = sum w e^{2i phi}; buildings: 4-fold moment Z4 = sum w e^{4i phi} (vertical and horizontal edges cancel in Z2)."""
import sys,json,numpy as np,pandas as pd,scipy.ndimage as ndi
from PIL import Image
sys.path[:0]=['/home/claude/work','/home/claude/work/manuscript_v2/code/revision2','/home/claude/work/manuscript_v2/code']
from real_image_examples import generate_field
K='/home/claude/ext_kodak/repo/PhotoCD_PCD0992/'
def load(i):
    a=np.asarray(Image.open(f'{K}{i:02d}.png').convert('RGB'),float)/255; return 0.2126*a[...,0]+0.7152*a[...,1]+0.0722*a[...,2]
def rotate(g,deg): return ndi.rotate(g,deg,reshape=False,order=1,mode='reflect')
def disk(shape,frac=0.46):
    y,x=np.indices(shape); c=(np.array(shape)-1)/2; return np.hypot(y-c[0],x-c[1])<frac*min(shape)
def pbgia_moments(g,cuts=(.15,.325,.5,.675,.85),smooth=0.8,roi=None):
    sm=ndi.gaussian_filter(g,smooth); Z2=0j; Z4=0j
    for q in np.unique(np.quantile(sm[roi] if roi is not None else sm,cuts)):
        m=sm>q
        if m.mean()<.005 or m.mean()>.995: continue
        vr,vc,s=[z.astype(float) for z in generate_field(m,30,h=1.5)]
        e2=(vc*vc-vr*vr)+2j*(-vr)*vc          # |v|^2 e^{2i phi}, phi = angle of v measured from +x (column) toward up (-row)
        w=roi if roi is not None else 1
        Z2+=np.sum(w*e2); Z4+=np.sum(w*e2*e2)
    return Z2,Z4
def grad_moments(g,pre=1.2,roi=None):
    a=ndi.gaussian_filter(g,pre); gr,gc=np.gradient(a); e2=(gc*gc-gr*gr)+2j*(-gr)*gc; w=roi if roi is not None else 1
    return np.sum(w*e2),np.sum(w*e2*e2)
def tilt(Z2,Z4,kind):
    # normal of a level horizon points along +-y: phi=90 deg -> 2phi=180. tilt = deviation of the dominant normal from vertical (mod 180)
    # building: edges along x and y -> 4phi = 0 mod 360. tilt = deviation mod 90
    if kind=='horizon': return float(np.degrees(np.angle(-Z2))/2)
    return float(np.degrees(np.angle(Z4))/4)
if __name__=='__main__':
    rows=[]; base={}
    for idx,kind in ((8,'buildings'),(16,'horizon')):
        g=load(idx); roi=disk(g.shape)
        for th in np.arange(-20,20.1,2.5):
            r=rotate(g,th) if th!=0 else g
            z=pbgia_moments(r,roi=roi); gm=grad_moments(r,roi=roi)
            rows.append(dict(image=idx,kind=kind,imposed=th,pbgia=tilt(*z,kind),gradient=tilt(*gm,kind),
                             coh2_pb=abs(z[0])/1, coh4_pb=abs(z[1])))
            print(idx,kind,th,round(rows[-1]['pbgia'],2),round(rows[-1]['gradient'],2),flush=True)
    df=pd.DataFrame(rows); df.to_csv('data/t64_level.csv',index=False)
