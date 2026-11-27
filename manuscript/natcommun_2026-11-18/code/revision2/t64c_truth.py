"""Independent absolute tilt of the originals: long near-vertical edges (#08, probabilistic Hough on Canny edges)."""
import sys,numpy as np,pandas as pd
sys.path[:0]=['/home/claude/work']
import t64_level as L
from skimage.feature import canny
from skimage.transform import probabilistic_hough_line
g=L.load(8); e=canny(g,sigma=1.5)
segs=probabilistic_hough_line(e,threshold=10,line_length=60,line_gap=2,rng=0)
ang=[];lens=[]
for (x0,y0),(x1,y1) in segs:
    dx,dy=x1-x0,y1-y0; Lseg=np.hypot(dx,dy); a=np.degrees(np.arctan2(dx,dy))   # deviation from vertical (image rows downwards)
    a=(a+90)%180-90
    if abs(a)<15: ang.append(a); lens.append(Lseg)
ang=np.array(ang); lens=np.array(lens)
w=np.average(ang,weights=lens); med=np.median(ang)
# convert: a vertical edge leaning so that its top moves to the right -> image content rotated clockwise -> tilt negative in our convention
print('near-vertical segments',len(ang),'median deviation',round(med,2),'length-weighted',round(w,2),'IQR',np.percentile(ang,[25,75]).round(2))
