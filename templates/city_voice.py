"""voice takes -> one wav per reel with a little more air where the picture needs it, and data/city_voice.json"""
import json,sys,os,numpy as np,soundfile as sf
R='/home/user/reels-drop/templates/data/city_voice.json';SR=48000
# extra seconds of quiet before a line (0 = first)
ADD=dict(acre=('a1',{8:.15,12:.2,13:.1,14:1.4},1.0),tzfat=('t2',{1:.1,4:.2,5:.25,6:.9,7:.5,8:.7,9:.3,10:.2,12:.3,13:1.5},1.0),bethlehem=('b2',{3:.1,5:.1,7:.15,9:.1,12:.15,13:1.2},.7))
o={}
for n,(f,ad,tail) in ADD.items():
  j=json.load(open(f'/tmp/jer/{f}.json'));v,_=sf.read(f'/tmp/jer/{f}.wav');L=j['lines'];lead=-min(0,L[0][0]-.12)+(-max(0,L[0][0]-.06));sh=lead;out=np.zeros(int((j['dur']+6)*SR));ls=[];ws=[];k=0
  for i,(a,b,s) in enumerate(L):
    sh+=ad.get(i,0);p=max(0,int((a-.05)*SR));q=int((L[i+1][0]-.05)*SR) if i+1<len(L) else len(v);x=v[p:q].copy();m=int(.006*SR);x[:m]*=np.linspace(0,1,m);x[-m:]*=np.linspace(1,0,m);z=max(0,int(round(sh*SR))+p);out[z:z+len(x)]+=x;ls.append((round(a+sh,3),round(b+sh,3),s))
    for _ in s.split(): w=j['words'][k];ws.append(dict(w=w['w'],s=round(w['s']+sh,3),e=round(w['e']+sh,3)));k+=1
  T=round((ls[-1][1]+tail)*30)/30;sf.write(f'/tmp/jer/{n}_vo.wav',out[:int(T*SR)],SR);o[n]=dict(T=T,lines=ls,words=ws);print(n,T,[(i,l[0]) for i,l in enumerate(ls)])
json.dump(o,open(R,'w'))
