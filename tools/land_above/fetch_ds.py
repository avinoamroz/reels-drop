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
pick={}
for l in open('scenes.txt'):
    n,c=l.split(); p=n.split('_'); y=int(p[3][:4]); m=int(p[3][4:6])
    if float(c)>4.5 or p[-1]=='RT' or 'L1TP' not in n: continue
    pick.setdefault(y,[]).append((n,float(c),m))
sel=[]
for y,v in pick.items():
    if y<1984:
        sel+=[x[0] for x in sorted(v,key=lambda x:x[1])[:2]]
    else:
        # prefer slc-on sensors, May to June, clean
        k=lambda x:( (x[0][:4]=='LE07' and y>=2003)*3 + abs(x[2]-5.5)*.5 + x[1]*.4)
        sel.append(sorted(v,key=k)[0][0])
sel.sort(key=lambda n:n.split('_')[3]); open('sel.txt','w').write('\n'.join(sel)); print(len(sel),sel)
for n in sel:
    p=n.split('_'); b={'LM':['B4','B5','B6','B7'],'LT':['B1','B2','B3','B4','B5'],'LE':['B1','B2','B3','B4','B5'],'LC':['B2','B3','B4','B5','B6']}[n[:2]]
    if n[:4]=='LM03' : b=['B4','B5','B6','B7']
    for x in b: jobs.append((f'https://storage.googleapis.com/gcp-public-data-landsat/{p[0]}/01/{p[2][:3]}/{p[2][3:]}/{n}/{n}_{x}.TIF',f'ds/{p[3]}_{p[0]}_{p[2][:3]}_{x}.npy'))
with cf.ThreadPoolExecutor(24) as ex:
    for r in ex.map(one,jobs):
        if r.startswith('ERR'):print(r[:200])
