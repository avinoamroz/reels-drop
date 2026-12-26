import json,subprocess,numpy as np
SR=48000
def rd(f): return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','1','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout,np.float32).copy()
def sil(a):
    fr=480;r=np.sqrt((a[:len(a)//fr*fr].reshape(-1,fr)**2).mean(1));q=r<max(.004,r.max()*.02);g=[];i=0
    while i<len(q):
        if q[i]:
            k=i
            while k<len(q) and q[k]:k+=1
            if k-i>=12:g.append((i/100,k/100))
            i=k
        else:i+=1
    return g
def run(n,cap=.24):
    a=rd(n+'.wav');W=[(w['w'],w['s']) for w in json.load(open(n+'.json'))['words']]
    G=sil(a);L=len(a)/SR;TR=G[-1][1]>L-.1;out=[];M=[];t=0
    pos=max(0,G[0][1]-.04) if G[0][0]<.05 else 0
    for x,y in G:
        if x<.05 or (TR and (x,y)==G[-1]):continue
        if y-x>cap:
            c0=x+cap*.6;c1=y-cap*.4;out.append(a[int(pos*SR):int(c0*SR)]);M.append((pos,c0,t));t+=c0-pos;pos=c1
    end=G[-1][0]+.12 if TR else L
    out.append(a[int(pos*SR):int(end*SR)]);M.append((pos,end,t));t+=end-pos
    for o in out:o[:192]*=np.linspace(0,1,192);o[-192:]*=np.linspace(1,0,192)
    v=np.concatenate(out)
    def mp(s):
        for p,e,b in M:
            if s<p:return b
            if s<=e:return b+s-p
        return t
    WW=[dict(w=w,s=round(mp(s),3)) for w,s in W]
    v.astype(np.float32).tofile(n+'_v.f32');json.dump(dict(words=WW,dur=t),open(n+'_t.json','w'))
    print(n,round(L,1),'->',round(t,2));print(' '.join(f"{i}:{w['w']}@{w['s']:.1f}" for i,w in enumerate(WW)))
for n in ['tun','har','tab','mas','sky']:run(n)
