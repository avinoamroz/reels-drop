import json,subprocess,numpy as np,soundfile as sf
SR=48000
def load(p):return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',p,'-ac','1','-ar','48000','-f','f32le','-'],capture_output=True,check=True).stdout,np.float32).astype(float)
def tighten(x,words,maxgap):
    f=480;e=np.array([np.sqrt((x[i:i+f]**2).mean()) for i in range(0,len(x)-f,f)]);q=e<.005*max(1,e.max()/.25)
    cuts=[];i=0
    while i<len(q):
        if q[i]:
            k=i
            while k<len(q) and q[k]:k+=1
            a,b=i*.01,k*.01;g=b-a;m=0.02 if i==0 else (.08 if k>=len(q)-1 else maxgap)
            if g>m:cuts.append((a+m*.6,b-m*.4) if i else (0,b-m))
            i=k
        else:i+=1
    out=[];p=0
    for a,b in cuts:
        s=x[int(p*SR):int(a*SR)].copy();n=min(240,len(s)//2)
        if n:s[-n:]*=np.linspace(1,0,n);s[:n]*=np.linspace(0,1,n)
        out.append(s);p=b
    out.append(x[int(p*SR):])
    def mp(t):
        r=t
        for a,b in cuts:
            if t>=b:r-=b-a
            elif t>a:r-=t-a
        return max(0,r)
    return np.concatenate(out),[[w['text'],round(mp(w['start_time']),3),round(mp(w['end_time']),3)] for w in words]
D={}
for n in('still','moving'):
    j=json.load(open(n+'.json'));x,w=tighten(load(n+'.src.wav'),j['original_words'],.2)
    sf.write(n+'.vo.wav',x,SR);D[n]=dict(w=w,dur=len(x)/SR);print(n,len(x)/SR);print(' '.join(f"{a}@{b}" for a,b,c in w))
json.dump(D,open('web/data.json','w'))
