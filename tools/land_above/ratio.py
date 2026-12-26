"""old DMSP years at VIIRS sharpness: VIIRS 2012 times the smoothed DMSP change since 2012 (1992 gain fixed on the saturated Tel Aviv core)"""
import numpy as np,cv2
D={y:np.nan_to_num(np.load(f'nl/y_{n}.npy')).astype(np.float32) for y,n in((1992,'1992'),(2002,'2002'),(2012,'2012d'))}
c=lambda a:a[int((38-32.2)*120):int((38-31.95)*120),int(5.7*120):int(5.95*120)].mean()
V=np.load('/home/user/land_data/night_2012.npy')
b=lambda a:cv2.GaussianBlur(a*c(D[2012])/c(a),(0,0),1.6)
for y in(1992,2002):
    r=np.clip((b(D[y])-1.5).clip(0)/np.maximum(b(D[2012]),4),0,1.1)**1.6
    v=V*cv2.resize(r,(3360,2640),interpolation=cv2.INTER_LINEAR);np.save(f'/home/user/land_data/night_{y}.npy',v.astype(np.float32))
    s=lambda a:a[int(5*240):int(6.8*240),int(5.6*240):int(6.3*240)].sum();print(y,round(float(s(v)/s(V)),2))
W=np.load('/home/user/land_data/night_2022.npy');print(2022,round(float(s(W)/s(V)),2))
