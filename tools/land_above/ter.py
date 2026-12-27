"""terrain set for the flights: Landsat colour + SRTM height on one 60 m grid (UTM 36N). Outside the picture: Blue Marble colours matched to it."""
import rasterio,numpy as np,json,os,cv2,gzip,glob,concurrent.futures as cf
from rasterio.warp import Resampling,reproject
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.TIF',GDAL_HTTP_MAX_RETRY='3')
R=60;X0,Y1,W,H=560000,3730000,5000,10000;T=from_origin(X0,Y1,R,R);J=json.load(open('nat.json'))['20160219'];J['040']='LC08_L1TP_174040_20160219_20170329_01_T1'
def rd(a):
    n,b=a;p=n.split('_')
    with rasterio.open(f'/vsicurl/https://storage.googleapis.com/gcp-public-data-landsat/{p[0]}/01/{p[2][:3]}/{p[2][3:]}/{n}/{n}_{b}.TIF') as s,WarpedVRT(s,crs='EPSG:32636',transform=T,width=W,height=H,resampling=Resampling.average) as v:return v.read(1)
with cf.ThreadPoolExecutor(8) as ex:q=list(ex.map(rd,[(J[r],b) for r in('037','038','039','040') for b in('B2','B3','B4')]))
B=np.stack([np.max([q[i*3+k] for i in range(4)],0) for k in range(3)],-1).astype(np.float32);v=(B>0).all(-1);v=cv2.erode(v.astype(np.uint8),np.ones((9,9)))>0
im=np.clip((B-np.array([5900.,5200,4900]))/15000,0,1)**.62*255;del B,q
D=np.zeros((H,W),np.float32)
def dem(f):
    n=os.path.basename(f)[:7];la,lo=int(n[1:3]),int(n[4:7]);a=np.frombuffer(gzip.open(f).read(),'>i2').reshape(3601,3601).astype(np.float32);a[a<-1000]=0
    o=np.full((H,W),-9999,np.float32);reproject(a,o,src_transform=from_origin(lo-.5/3600,la+1+.5/3600,1/3600,1/3600),src_crs='EPSG:4326',dst_transform=T,dst_crs='EPSG:32636',resampling=Resampling.average,src_nodata=None,dst_nodata=-9999);return o
D=np.full((H,W),-9999,np.float32)
with cf.ThreadPoolExecutor(4) as ex:
    for o in ex.map(dem,sorted(glob.glob('dem/*.gz'))): D=np.maximum(D,o)
D[D<-5000]=0
b=cv2.imread('bm/mpl_toolkits/basemap_data/bmng.jpg').astype(np.float32);k=b.shape[1]/360
from pyproj import Transformer
TR=Transformer.from_crs(32636,4326,always_xy=True);gx,gy=np.meshgrid(X0+(np.arange(0,W,20)+.5)*R,Y1-(np.arange(0,H,20)+.5)*R);lo,la=TR.transform(gx,gy)
mx=cv2.resize(((lo+180)*k-.5).astype(np.float32),(W,H));my=cv2.resize(((90-la)*k-.5).astype(np.float32),(W,H));f=cv2.remap(b,mx,my,cv2.INTER_CUBIC)
s=v&(D!=0);i=np.flatnonzero(s.ravel())[::499];F=f.reshape(-1,3)[i];I=im.reshape(-1,3)[i];f=np.clip((f-F.mean(0))/F.std(0)*I.std(0)*.8+I.mean(0),0,255)
sea=(D<=0)&(mx<(35.0+180)*k)&(my<(90-30.9)*k);f[sea]=np.median(im[v&sea][::50],0)
w=cv2.GaussianBlur(cv2.erode(v.astype(np.uint8),np.ones((61,61))).astype(np.float32),(0,0),14)[...,None];w=np.where(v[...,None],w,0)
im=im*w+f*(1-w);np.save('ter_c.npy',np.clip(im,0,255).astype(np.uint8));np.save('ter_h.npy',D);print(D.min(),D.max(),v.mean())

# sea level, deeper colours
lo=mx/k-180;la=90-my/k;z=(D<0)&(((lo<35.16)&(la>30.9))|(la<29.56));D[z]=0;D=np.maximum(D,-440);np.save('ter_h.npy',D)
for s in range(0,H,2000):
    a=im[s:s+2000];g=(a@np.array([.114,.587,.299],np.float32))[...,None];sn=np.clip((g-205)/35,0,1);b=g+(a-g)*(1.45*(1-sn)+sn);b=255*np.clip(b/255,0,1)**1.08;b=128+(b-128)*1.10
    bl=np.clip((a[...,0]-a[...,2]-12)/18,0,1)[...,None]*(D[s:s+2000,:,None]<=5);b=b*(1-bl*.55)+np.array([112,58,14],np.float32)*bl*.55;im[s:s+2000]=np.clip(b,0,255)
np.save('ter_g.npy',im.astype(np.uint8))
