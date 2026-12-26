import requests,re,concurrent.futures as cf
from collections import defaultdict
B='https://storage.googleapis.com/storage/v1/b/gcp-public-data-landsat/o'
def pref(p):
    out=[];t=None
    while 1:
        r=requests.get(B,params=dict(prefix=p,delimiter='/',maxResults=1000,fields='prefixes,nextPageToken',**({'pageToken':t} if t else {})),timeout=40).json()
        out+=r.get('prefixes',[]);t=r.get('nextPageToken')
        if not t:return out
D=defaultdict(dict)
def meta(p):
    n=p.rstrip('/').split('/')[-1]
    try: t=requests.get(f'https://storage.googleapis.com/gcp-public-data-landsat/{p}{n}_MTL.txt',timeout=30).text;return n,float(re.search(r'CLOUD_COVER = ([\d.-]+)',t).group(1))
    except Exception: return n,99
P=[p for r in('037','038','039') for p in pref(f'LC08/01/174/{r}/') if '_T1' in p]
print(len(P))
with cf.ThreadPoolExecutor(40) as ex:
    for n,c in ex.map(meta,P): q=n.split('_');D[q[3]][q[2][3:]]=(c,n)
ok=[(sum(v[0] for v in d.values()),k,[(r,d[r][0]) for r in sorted(d)]) for k,d in D.items() if len(d)==3 and max(v[0] for v in d.values())<6]
for x in sorted(ok,key=lambda x:x[1]): print(x)
import json;json.dump({k:{r:v[1] for r,v in d.items()} for k,d in D.items()},open('nat.json','w'))
