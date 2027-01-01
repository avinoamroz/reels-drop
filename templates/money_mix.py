import sys;sys.path.insert(0,'/home/user/reels-drop/templates/core')
import numpy as np,common as C,music as MU,wave
T=49.5;SR=48000;n=int(T*SR);X=int(1.2*SR)
y=C.bed('journey',T+1.2)[:,:n+X]
b=y[:,:n].copy();u=np.linspace(0,1,X);b[:,-X:]=b[:,-X:]*(1-u**2)            # soft end, the loop starts again with the intro
L=C._sfx_lib();w=L['whoosh'](1.1,180,900);w2=L['whoosh'](1.8,140,1500)
a=np.sqrt((b**2).mean())
def add(x,t,g):
  i=int(t*SR);j=min(n,i+len(x));b[:,i:j]+=x[:j-i]*g*a/ (np.sqrt((x**2).mean())+1e-9)
for t,x,g in ((2.5,w,.3),(6.0,w2,.45),(9.5,w,.35),(12.4,w2,.5),(15.6,MU.soft_hit(),1.),(18.4,w2,.4),(21.5,MU.soft_hit(),.9),(24.9,w,.4),(28.5,w2,.5),(31.8,w,.4),*[(i,L['pop'](),.22) for i in (33.0,34.4,35.8,36.9,37.1,37.35,37.9)],(33.9,L['ding'](),.3),(39.2,w2,.5),(42.6,w,.35),(46.2,w2,.4)): add(x,t,g)
b/=np.abs(b).max()*1.1
with wave.open('/tmp/li/money_mix.wav','wb') as f: f.setnchannels(2);f.setsampwidth(2);f.setframerate(SR);f.writeframes((b.T*32767).astype('<i2').tobytes())
