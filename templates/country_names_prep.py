"""shapes.pkl: lon/lat polygons. Israel = the whole land (isr + Judea and Samaria + Gaza + Golan) with the Green Line kept apart."""
import json,pickle,numpy as np,cv2
from shapely.geometry import Polygon,MultiPolygon
from shapely.ops import unary_union
from pyproj import Transformer
d=json.load(open('/tmp/cn/a/package/countries-50m.json'));s,t=d['transform']['scale'],d['transform']['translate']
A=[np.cumsum(np.array(a),0)*s+t for a in d['arcs']]
def ring(r): return np.vstack([(A[i] if i>=0 else A[~i][::-1])[(1 if k else 0):] for k,i in enumerate(r)])
out={}
for g in d['objects']['countries']['geometries']:
    n=g['properties']['name']
    if n in ('United States of America','Canada','Brazil','Argentina','Cameroon','Sierra Leone','Lebanon'):
        P=[g['arcs']] if g['type']=='Polygon' else g['arcs'];out[n]=[ring(p[0]) for p in P]
out['Leone']=out.pop('Sierra Leone')
out['USA']=[r for r in out.pop('United States of America') if r[:,0].max()<0 and len(r)>3]
W='/mnt/project-files/reels/maps-that-move-27dec/source/web/';g=json.load(open(W+'geo.json'));g2=json.load(open(W+'geo2.json'))
u=unary_union([Polygon(p).buffer(.012) for p in g['isr']+g['wb']+g['gaza']+g2['golan']]).buffer(-.01)
out['Israel']=[np.array(p.exterior.coords) for p in (u.geoms if isinstance(u,MultiPolygon) else [u])]
out['green']=[np.array(x) for x in g['green']]
pickle.dump(out,open('/tmp/cn/shapes.pkl','wb'));print({k:(len(v),sum(map(len,v))) for k,v in out.items()})
# sharp Landsat strip into lon/lat, 300 px per degree
m=json.load(open('/tmp/li/israel_20160219_60m.json'));im=cv2.imread('/tmp/li/israel_20160219_60m.jpg');h,w=im.shape[:2]
b=Transformer.from_crs(32636,4326,always_xy=True);print(im.shape,b.transform(m['x0'],m['y1']),b.transform(m['x0']+w*60,m['y1']-h*60))
g0,t0,nx,ny=33.5,33.6,int(3.2*300),int(4.4*300);lo,la=np.meshgrid(g0+np.arange(nx)/300,t0-np.arange(ny)/300)
x,y=Transformer.from_crs(4326,32636,always_xy=True).transform(lo,la)
im=cv2.GaussianBlur(im,(0,0),2);o=cv2.remap(im,((x-m['x0'])/60).astype(np.float32),((m['y1']-y)/60).astype(np.float32),cv2.INTER_LINEAR,borderValue=0)
cv2.imwrite('/tmp/cn/isr_ll.png',o);cv2.imwrite('/tmp/cn/isr_s.jpg',cv2.resize(o,None,fx=.5,fy=.5))
