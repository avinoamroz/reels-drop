import requests,re
def ls(p,d='/'):
    out=[];t=None
    while 1:
        q={'list-type':2,'prefix':p,'max-keys':1000}
        if d:q['delimiter']=d
        if t:q['continuation-token']=t
        x=requests.get('https://globalnightlight.s3.amazonaws.com/',params=q,timeout=40).text
        out+=re.findall(r'<Prefix>([^<]*)</Prefix>',x)[1:]+[k+' '+s for k,s in re.findall(r'<Key>([^<]*)</Key>.*?<Size>(\d+)',x)]
        m=re.search(r'<NextContinuationToken>([^<]*)',x)
        if not m:return out
        t=m.group(1)
