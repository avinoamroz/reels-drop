# local ground for Jericho: 15 m grid, UTM 36N. Sentinel-2 bands (10 m) + terrarium height
import json,os,io,math,urllib.request as U,rasterio,numpy as np,cv2
from rasterio.vrt import WarpedVRT
from rasterio.transform import from_origin
from multiprocessing.pool import ThreadPool
from pyproj import Transformer
X0,Y1,W,H,R=700000,3562000,3600,4400,15;B='https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/36/'
S=['S/YA/2025/4/S2C_36SYA_20250419_0_L2A/','R/YV/2025/4/S2C_36RYV_20250429_0_L2A/']
tr=from_origin(X0,Y1,R,R)
def rd(a):
  with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',AWS_NO_SIGN_REQUEST='YES',CURL_CA_BUNDLE=os.path.expanduser('~/.ccr/ca-bundle.crt')),rasterio.open('/vsicurl/'+B+a) as d,WarpedVRT(d,crs='EPSG:32636',transform=tr,width=W,height=H,resampling=rasterio.enums.Resampling.average,nodata=0) as v: return v.read(1).astype(np.float32)
with ThreadPool(6) as p: q=p.map(rd,[s+b+'.tif' for s in S for b in ('B02','B03','B04')])
a,b=np.stack(q[:3],-1),np.stack(q[3:],-1);k=(a.min(-1)>0);O=np.where(k[...,None],a,b);np.save('/tmp/land/jer_ref.npy',O);print(np.percentile(O.reshape(-1,3)[::97],[1,10,50,90,99],0),(O.min(-1)==0).mean())
T=Transformer.from_crs(32636,4326,always_xy=True);z=12;n=2**z
gx,gy=np.meshgrid(X0+(np.arange(0,W,20)+.5)*R,Y1-(np.arange(0,H,20)+.5)*R);lo,la=T.transform(gx,gy);tx=(lo+180)/360*n;ty=(1-np.arcsinh(np.tan(np.radians(la)))/math.pi)/2*n
x0,x1,y0,y1=int(tx.min()),int(tx.max()),int(ty.min()),int(ty.max())
def tl(q):
  im=cv2.imdecode(np.frombuffer(U.urlopen(f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{q[0]}/{q[1]}.png',timeout=30).read(),np.uint8),1).astype(np.float32);return im[...,2]*256+im[...,1]+im[...,0]/256-32768
Q=[(x,y) for y in range(y0,y1+1) for x in range(x0,x1+1)]
with ThreadPool(8) as p: A=p.map(tl,Q)
n2=x1-x0+1;M=np.vstack([np.hstack(A[i:i+n2]) for i in range(0,len(A),n2)])
mx=cv2.resize(((tx-x0)*256-.5).astype(np.float32),(W,H));my=cv2.resize(((ty-y0)*256-.5).astype(np.float32),(W,H))
D=cv2.GaussianBlur(cv2.remap(M,mx,my,cv2.INTER_CUBIC),(0,0),1.5);np.save('/tmp/land/jer_h.npy',D);print(D.min(),D.max())
