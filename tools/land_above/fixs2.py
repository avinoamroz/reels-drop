import numpy as np,cv2,glob
from scipy import ndimage as ndi
from norm import load,ks,H
prev=cv2.imread([f for f in sorted(glob.glob('nm/2021*_w.png'))][0],0)>0
def north(w):
    lab,_=ndi.label(w);l=lab[633,1216];return (lab==l)&(np.arange(H)[:,None]<2266) if l else w*0
for k in ks:
    if '_S2' not in k: continue
    o,g,n=load(k); land=~cv2.dilate(prev.astype(np.uint8),np.ones((9,9))).astype(bool)
    # inside the 2021 water: water if NIR below midpoint between the local water level (smooth) and shore level
    wl=cv2.blur(np.where(prev,n,0),(61,61))/np.maximum(cv2.blur(prev.astype(np.float32),(61,61)),1e-3)
    nd=(g-n)/(g+n+1)
    ndw=cv2.blur(np.where(prev,nd,0),(61,61))/np.maximum(cv2.blur(prev.astype(np.float32),(61,61)),1e-3)
    b=cv2.dilate(prev.astype(np.uint8),np.ones((41,41)))>0; ring=b&land
    ln=cv2.blur(np.where(ring,n,0),(121,121))/np.maximum(cv2.blur(ring.astype(np.float32),(121,121)),1e-3)
    w=(n<(wl+np.where(ln>0,ln,3000))/2)&cv2.dilate(prev.astype(np.uint8),np.ones((3,3))).astype(bool)
    w=cv2.medianBlur((w*255).astype(np.uint8),5)>0;w=ndi.binary_fill_holes(w)
    a=north(w);print(k,round(a.sum()*.0009,1)); cv2.imwrite(f'nm/{k}_w.png',(w*255).astype(np.uint8))
