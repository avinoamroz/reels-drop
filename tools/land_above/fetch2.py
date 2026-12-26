import rasterio,numpy as np,re,sys,os,concurrent.futures as cf
from rasterio.warp import reproject,Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.TIF,.tif',GDAL_HTTP_MAX_RETRY='3',GDAL_HTTP_TIMEOUT='40')
X0,Y1,W,H,R=700000,3531000,2500,3500,30
T=from_origin(X0,Y1,R,R)
def one(a):
    url,out=a
    if os.path.exists(out): return out
    try:
        with rasterio.open('/vsicurl/'+url) as s, WarpedVRT(s,crs='EPSG:32636',transform=T,width=W,height=H,resampling=Resampling.bilinear) as v: d=v.read(1)
        np.save(out,d.astype(np.uint16)); return out
    except Exception as e: return 'ERR %s %s'%(url,e)

jobs=[]
for n in ['LM01_L1TP_187038_19720915_20180429_01_T2','LM01_L1TP_187038_19730119_20180427_01_T1','LM01_L1TP_187038_19730630_20180428_01_T2']:
    p=n.split('_')
    for x in ['B4','B5','B6','B7']: jobs.append((f'https://storage.googleapis.com/gcp-public-data-landsat/{p[0]}/01/187/038/{n}/{n}_{x}.TIF',f'ds/{p[3]}_{p[0]}_187_{x}.npy'))
S={'2022':'2022/6/S2B_36RYV_20220619_0_L2A','2023':'2023/5/S2B_36RYV_20230525_0_L2A','2024':'2024/6/S2A_36RYV_20240613_0_L2A','2025':'2025/6/S2C_36RYV_20250618_0_L2A','2026':'2026/6/S2B_36RYV_20260618_0_L2A'}
import requests
B='https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/36/'
for y,p in S.items():
    d=p.split('_')[2]
    for b in ('B02','B03','B04','B08'): jobs.append((B+'R/YV/'+p+f'/{b}.tif',f'ds/{d}_S2_YV_{b}.npy'))
    t=p.replace('RYV','SYA')
    ok=None
    for c in (t,t.replace('_0_','_1_')):
        if requests.head(B+'S/YA/'+c+'/B04.tif').ok: ok=c;break
    print(y,ok)
    if ok:
        for b in ('B02','B03','B04','B08'): jobs.append((B+'S/YA/'+ok+f'/{b}.tif',f'ds/{d}_S2_YA_{b}.npy'))
with cf.ThreadPoolExecutor(16) as ex:
    for r in ex.map(one,jobs):
        if r.startswith('ERR'):print(r[:200])
