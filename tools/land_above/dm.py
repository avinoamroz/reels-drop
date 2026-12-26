import rasterio,os,re,numpy as np,concurrent.futures as cf,json,sys
from rasterio.windows import from_bounds
from lsn_f import ls
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif',GDAL_HTTP_MAX_RETRY='2')
U='/vsicurl/https://globalnightlight.s3.amazonaws.com/'
B=(29,27,43,38)
def rd(k):
    try:
        with rasterio.open(U+k) as s:
            b=s.bounds
            if not(b.left<33 and b.right>38 and b.bottom<29 and b.top>34): return None
            w=from_bounds(*B,s.transform);d=s.read(1,window=w,boundless=True,fill_value=255)
            return k,d
    except Exception as e: return None
sat=sys.argv[1];pat=sys.argv[2]
ks=[x.split()[0] for x in ls(sat+'/',None) if '.vis.co.tif' in x]
hrs=[k for k in ks if re.search(pat,k)]
print(len(ks),len(hrs),flush=True)
with cf.ThreadPoolExecutor(40) as ex: r=[x for x in ex.map(rd,hrs) if x]
print(len(r),[x[0][-32:-15] for x in r][:20],{x[1].shape for x in r})
S=max({x[1].shape for x in r},key=lambda s:sum(x[1].shape==s for x in r))
np.savez_compressed(f'nl/d_{sat}.npz',d=np.stack([x[1] for x in r if x[1].shape==S]),k=[x[0] for x in r if x[1].shape==S])
