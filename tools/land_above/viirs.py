import rasterio,os,numpy as np,requests,re,concurrent.futures as cf
from rasterio.windows import from_bounds
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif',GDAL_HTTP_MAX_RETRY='3')
B=(29,27,43,38)
def one(ym):
    y=int(ym[:4]);v='rp2' if y<2020 else 'ops'
    for v in ('rp2','ops','rp1'):
        x=requests.get('https://globalnightlight.s3.amazonaws.com/',params={'list-type':2,'prefix':f'composites/npp_{ym}_{v}/'},timeout=30).text
        ks=re.findall(r'<Key>([^<]*)',x)
        if ks:break
    k=[q for q in ks if 'slexcl' in q and 'avg_rade9' in q and q.endswith('.tif')] or [q for q in ks if 'avg_rade9' in q and q.endswith('.tif')]
    if not k:return ym+' none '+str(ks[:4])
    try:
        with rasterio.open('/vsicurl/https://globalnightlight.s3.amazonaws.com/'+k[0]) as s:
            d=s.read(1,window=from_bounds(*B,s.transform));np.save(f'nl/v_{ym}.npy',d.astype(np.float32));return f'{ym} {d.shape} {s.block_shapes[0]} {k[0][-60:]}'
    except Exception as e:return ym+' ERR '+str(e)[:100]
yms=[f'{y}{m:02d}' for y in (2022,) for m in (5,6,7,8,12)]
with cf.ThreadPoolExecutor(12) as ex:
    for r in ex.map(one,yms):print(r)
