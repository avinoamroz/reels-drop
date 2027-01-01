"""Music and effects for conquered.py: a low hit for every conqueror, a bell when the blue light wins."""
import sys;sys.path.insert(0,'/home/user/reels-drop/templates/core')
import numpy as np,common as C,music as MU,wave
T=62.;SR=48000;n=int(T*SR);X=int(1.2*SR)
y=C.bed('journey',T+1.2)[:,:n+X]
b=y[:,:n].copy();u=np.linspace(0,1,X);b[:,-X:]=b[:,-X:]*(1-u**2)
L=C._sfx_lib();w=L['whoosh'](1.1,180,900);w2=L['whoosh'](1.8,140,1500)
a=np.sqrt((b**2).mean())
def add(x,t,g):
  i=int(t*SR);j=min(n,i+len(x));b[:,i:j]+=x[:j-i]*g*a/ (np.sqrt((x**2).mean())+1e-9)
for t in (6.8,9.4,12.6,14.4,21.2,23.6,25.6,27.6,30.2,33.4,35.0,37.2,40.4): add(w,t-.1,.4);add(MU.soft_hit(),t+.85,1.0)
for t,x,g in ((2.35,MU.soft_hit(),1.1),(4.1,w2,.4),(5.2,L['ding'](),.35),(16.6,w2,.5),(17.0,L['ding'](),.45),(42.6,w2,.5),(46.6,w2,.4),(47.3,L['ding'](),.35),(49.7,w,.3),(53.1,w2,.6),(54.3,MU.soft_hit(),1.1),(54.4,L['ding'](),.45),(57.0,w,.3),(60.4,w2,.4)): add(x,t,g)
b/=np.abs(b).max()*1.1
with wave.open('/tmp/li/conquered_mix.wav','wb') as f: f.setnchannels(2);f.setsampwidth(2);f.setframerate(SR);f.writeframes((b.T*32767).astype('<i2').tobytes())
