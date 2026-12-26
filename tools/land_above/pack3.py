import rasterio,numpy as np,cv2,os,concurrent.futures as cf
from rasterio.windows import from_bounds
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR')
P='https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/36/R/YV/2026/6/S2B_36RYV_20260618_0_L2A/'
def rd(b):
    with rasterio.open('/vsicurl/'+P+b+'.tif') as s:return s.read(1,window=from_bounds(716000,3440000,752000,3500000,s.transform)).astype(np.float32)
with cf.ThreadPoolExecutor(3) as ex:r,g,b=ex.map(rd,('B04','B03','B02'))
s=np.stack([b,g,r],-1);O='/home/user/land_data/ds/'
f=lambda im,i:cv2.warpAffine(im,np.float32([[3,0,-100],[0,3,-3100]]),(3600,6000),flags=i)
B=f(cv2.imread(O+'20260618.jpg').astype(np.float32),cv2.INTER_CUBIC);w=f(cv2.imread(O+'20260618_w.png',0),cv2.INTER_LINEAR)
m=(w==0);ii=np.flatnonzero(m.ravel())[::501];sb=cv2.blur(s,(9,9)).reshape(-1,3)[ii];bb=cv2.blur(B,(9,9)).reshape(-1,3)[ii]
A=np.c_[sb/1000,np.ones(len(ii))];c=np.linalg.lstsq(A,bb,rcond=None)[0]
L=np.stack([s[...,0]/1000,s[...,1]/1000,s[...,2]/1000,np.ones_like(b)],-1)@c
M=cv2.GaussianBlur(w,(0,0),2).astype(np.float32)[...,None]/255
wd=s.mean(-1,keepdims=True);wd=np.clip((wd-cv2.blur(wd,(81,81))[...,None])*.035,-30,30)
out=np.clip(L,0,255)*(1-M)+np.clip(B+wd,0,255)*M
cv2.imwrite(O+'s2_2026_g.jpg',np.clip(out,0,255).astype(np.uint8),[1,92])
from pyproj import Transformer
T=Transformer.from_crs(4326,32636,always_xy=True);o=[]
for lo_,la in((35.365,31.195),(35.40,31.43)):
    x,y=T.transform(lo_,la);c=int((x-716000)/10);r=int((3500000-y)/10);o.append(cv2.resize(out[max(0,r-700):r+700,max(0,c-400):c+400],(600,1050)))
cv2.imwrite('look.jpg',np.hstack(o).astype(np.uint8))
