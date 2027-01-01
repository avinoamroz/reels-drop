import sys;sys.path.insert(0,'/home/user/reels-drop/templates/core')
import numpy as np,common as C,music as MU,wave
T=75.0;SR=48000;n=int(T*SR);X=int(1.2*SR)
y=C.bed('journey',T+1.2)[:,:n+X]
b=y[:,:n].copy();u=np.linspace(0,1,X);b[:,-X:]=b[:,-X:]*(1-u**2)            # soft end, the loop starts again with the intro
L=C._sfx_lib();w=L['whoosh'](1.1,180,900);w2=L['whoosh'](1.8,140,1500)
a=np.sqrt((b**2).mean())
def add(x,t,g):
  i=int(t*SR);j=min(n,i+len(x));b[:,i:j]+=x[:j-i]*g*a/ (np.sqrt((x**2).mean())+1e-9)
for t,x,g in ((2.5,w,.3),(6.0,w2,.45),(8.5,MU.soft_hit(),.7),(10.3,w2,.5),(18.5,w2,.4),(22.3,w,.4),(26.3,w,.35),(30.8,w2,.5),(33.9,MU.soft_hit(),.8),(38.4,w2,.5),(39.8,MU.soft_hit(),1.),(43.8,w,.4),(45.9,L['ding'](),.35),(45.8,MU.soft_hit(),.8),(48.1,L['pop'](),.25),(49.9,w,.3),(52.4,L['pop'](),.25),(54.3,L['ding'](),.35),(54.2,MU.soft_hit(),.9),(56.7,L['pop'](),.25),(59,w2,.45),(61.9,w2,.5),(62,L['pop'](),.25),(65,L['pop'](),.25),(68,L['pop'](),.25),(71,w,.35),(73,w2,.4)): add(x,t,g)
b/=np.abs(b).max()*1.1
with wave.open('/tmp/li/born_mix.wav','wb') as f: f.setnchannels(2);f.setsampwidth(2);f.setframerate(SR);f.writeframes((b.T*32767).astype('<i2').tobytes())
