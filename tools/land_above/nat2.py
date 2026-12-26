"""one clear winter day over the whole country: Landsat 8 path 174, rows 37 to 39, natural colour. usage: nat2.py metres date ..."""
import rasterio,numpy as np,json,sys,os,cv2,concurrent.futures as cf
from rasterio.warp import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.TIF',GDAL_HTTP_MAX_RETRY='3')
R=int(sys.argv[1]);X0,Y1,X1,Y0=600000,3705000,810000,3240000;W,H=(X1-X0)//R,(Y1-Y0)//R;T=from_origin(X0,Y1,R,R);J=json.load(open('nat.json'))
def rd(a):
    n,b=a;p=n.split('_')
    with rasterio.open(f'/vsicurl/https://storage.googleapis.com/gcp-public-data-landsat/{p[0]}/01/{p[2][:3]}/{p[2][3:]}/{n}/{n}_{b}.TIF') as s,WarpedVRT(s,crs='EPSG:32636',transform=T,width=W,height=H,resampling=Resampling.average) as v:return v.read(1)
o=[]
for d in sys.argv[2:]:
    with cf.ThreadPoolExecutor(9) as ex:q=list(ex.map(rd,[(J[d][r],b) for r in('037','038','039') for b in('B2','B3','B4')]))
    B=np.stack([np.max([q[i*3+k] for i in range(3)],0) for k in range(3)],-1).astype(np.float32);v=(B>0).all(-1)
    lo=np.array([5900.,5200,4900])  # fixed black point, so every size gets the same colours
    im=np.clip((B-lo)/15000,0,1)**.62;im[~v]=0;np.save(f'nat_{d}_{R}.npy',(im*255).astype(np.uint8));o.append((im*255).astype(np.uint8));print(d,v.mean(),lo)
if R>=200:cv2.imwrite('look.jpg',np.hstack(o))
