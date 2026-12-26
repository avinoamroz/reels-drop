import requests,re,concurrent.futures as cf
B='https://storage.googleapis.com/storage/v1/b/gcp-public-data-landsat/o'
def pref(p):
    out=[];t=None
    while 1:
        r=requests.get(B,params=dict(prefix=p,delimiter='/',maxResults=1000,fields='prefixes,nextPageToken',**({'pageToken':t} if t else {})),timeout=40).json()
        out+=r.get('prefixes',[]);t=r.get('nextPageToken')
        if not t:return out
allp=[]
for s,pr in [('LM01','187/038'),('LM02','187/038'),('LM03','187/038'),('LM01','188/038'),('LM02','188/038'),('LT04','174/038'),('LT05','174/038'),('LE07','174/038'),('LC08','174/038')]:
    l=pref(f'{s}/01/{pr}/');print(s,pr,len(l));allp+=l
def meta(p):
    n=p.rstrip('/').split('/')[-1]
    try:
        t=requests.get(f'https://storage.googleapis.com/gcp-public-data-landsat/{p}{n}_MTL.txt',timeout=30).text
        c=re.search(r'CLOUD_COVER = ([\d.-]+)',t);return n,float(c.group(1)) if c else 999
    except Exception as e:return n,998
allp=[p for p in allp if p[5:7] and (p.startswith('LM') or p.rstrip('/').split('_')[3][4:6] in('04','05','06','07','08','09','10'))]
with cf.ThreadPoolExecutor(24) as ex: r=list(ex.map(meta,allp))
r.sort(key=lambda x:x[0].split('_')[3])
open('scenes.txt','w').write('\n'.join(f'{a} {b}' for a,b in r))
