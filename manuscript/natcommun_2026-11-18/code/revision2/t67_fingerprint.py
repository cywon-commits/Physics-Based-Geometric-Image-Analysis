"""Synthetic fingerprint with prescribed singular points (loop class: one core, one delta).
Orientation field: zero-pole model, theta(z) = theta0 + (1/2)[arg(z-c) - arg(z-d)] (ridge tangent angle).
Ridges: oriented Gabor filtering iterated from white noise (SFinGe-type growth); minutiae appear where the
ridge field has to add or terminate ridges.  Output: image, mask, prescribed core/delta, ridge period."""
import numpy as np, scipy.ndimage as ndi, json, sys
OUT='/home/claude/work/manuscript_v2/data/revision2/fingerprint/'
def orientation(H,W,core,delta,theta0=0.0):
    y,x=np.mgrid[:H,:W].astype(float); X=x; Y=-y       # y up
    zc=(X-core[1])+1j*(Y+core[0]); zd=(X-delta[1])+1j*(Y+delta[0])
    return theta0+0.5*(np.angle(zc)-np.angle(zd))       # ridge tangent angle from +x toward up
def gabor_bank(n,lam,H,W,sg):
    ky=np.fft.fftfreq(H)[:,None]; kx=np.fft.fftfreq(W)[None,:]; bank=[]
    for k in range(n):
        th=np.pi*k/n; nx,ny=-np.sin(th),np.cos(th)      # ridge normal (x right, y up)
        kn=kx*nx-ky*ny; kt=kx*(-ny)-ky*nx                # frequency along normal / tangent (rows point down)
        G=np.exp(-2*np.pi**2*sg**2*((kn-1/lam)**2+kt**2))+np.exp(-2*np.pi**2*sg**2*((kn+1/lam)**2+kt**2))
        bank.append(G)
    return np.array(bank)
def make(H=420,W=360,lam=9.0,core=(165,180),delta=(300,110),theta0=0.0,iters=18,seed=1,noise=0.18):
    rng=np.random.default_rng(seed); th=orientation(H,W,core,delta,theta0)%np.pi
    n=24; bank=gabor_bank(n,lam,H,W,0.55*lam); idx=np.rint(th/np.pi*n).astype(int)%n
    img=rng.uniform(-1,1,(H,W))
    for _ in range(iters):
        F=np.fft.fft2(img); out=np.zeros((H,W))
        for k in range(n):
            sel=idx==k
            if sel.any(): out[sel]=np.real(np.fft.ifft2(F*bank[k]))[sel]
        img=np.tanh(3*out/(out.std()+1e-12))
    y,x=np.mgrid[:H,:W]; mask=((y-H/2)/(0.47*H))**2+((x-W/2)/(0.45*W))**2<1
    g=0.5+0.5*img; g=ndi.gaussian_filter(g,0.8); g=g*(0.75+0.25*np.cos(x/W*2.3)*np.sin(y/H*1.7))
    g=g+noise*rng.normal(size=g.shape); g=np.where(mask,g,0.5); g=np.clip(g,0,1)
    return dict(img=g,ridge=img,mask=mask,theta=th,lam=lam,core=core,delta=delta)
if __name__=='__main__':
    d=make(); np.savez_compressed(OUT+'t67_fingerprint.npz',**{k:v for k,v in d.items() if isinstance(v,np.ndarray)})
    json.dump(dict(lam=d['lam'],core=d['core'],delta=d['delta']),open(OUT+'t67_fingerprint.json','w'))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.figure(figsize=(5,6)); plt.imshow(d['img'],cmap='gray'); plt.plot(d['core'][1],d['core'][0],'ro'); plt.plot(d['delta'][1],d['delta'][0],'bs'); plt.axis('off'); plt.savefig('/tmp/fp.png',dpi=80,bbox_inches='tight')
