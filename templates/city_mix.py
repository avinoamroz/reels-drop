"""music, effects and voice for a city reel: city_mix.py NAME  (effects list below, in the reel's own seconds)"""
import sys,json,wave;sys.path.insert(0,'/home/user/reels-drop/templates/core')
import numpy as np,common as C,music as MU,soundfile as sf
n_=sys.argv[1];V=json.load(open('/home/user/reels-drop/templates/data/city_voice.json'))[n_];T=V['T'];L=[l[0]-.08 for l in V['lines']];SR=48000;n=int(T*SR);X=int(1.2*SR)
y=C.bed('journey',T+1.2)[:,:n+X];b=y[:,:n].copy();u=np.linspace(0,1,X);b[:,-X:]*=(1-u**2)
S=C._sfx_lib();w=S['whoosh'](1.1,180,900);w2=S['whoosh'](1.8,140,1500);ding=S['ding']();hit=MU.soft_hit();a=np.sqrt((b**2).mean())
def rum(d,f0,dec):
  r=np.random.default_rng(1).normal(0,1,int(d*SR));q=np.fft.rfft(r);f=np.fft.rfftfreq(len(r),1/SR);r=np.fft.irfft(q*np.exp(-(f/f0)**2)*(f>24),len(r));return r*np.minimum(1,np.arange(len(r))/2000)*np.exp(-np.arange(len(r))/SR*dec)
def add(x,t,g):
  i=max(0,int(t*SR));j=min(n,i+len(x));b[:,i:j]+=x[:j-i]*g*a/(np.sqrt((x**2).mean())+1e-9)
wd=lambda s:[x['s'] for x in V['words'] if x['w'].lower().strip('.,?')==s][0]
boom=rum(1.1,110,5.);low=rum(3.6,70,.8)
FX=dict(acre=lambda:[(L[1],w,.35),(L[3],w2,.45),(L[4],w,.35),(L[5],hit,.7)]+[(wd('pointed')+.15+.17*i,boom,.55) for i in range(0,13,2)]+[(L[7],w2,.35),(L[8]+.5,w2,.7),(L[8]+.6,low,.6),(L[9],hit,.6),(L[10]+2.4,w2,.5),(L[11],ding,.3),(L[12],w,.35),(L[13],w2,.45),(L[13]+1.5,ding,.3),(L[14],w2,.6)],
 tzfat=lambda:[(L[1],w,.35),(L[2],w2,.45),(L[4],w,.35),(L[5],ding,.35),(L[7],hit,.5)]+[(L[6]+1.0+.16*i,ding,.16) for i in range(8)]+[(L[8]+.35,low,1.2),(L[8]+.4,boom,1.),(L[8]+2.4,low,.7),(L[9],w2,.5),(wd('sydney'),ding,.3),(wd('jerusalem'),ding,.3),(wd('new'),ding,.3),(L[12],w2,.45),(L[12]+1.5,ding,.3),(L[13],w2,.6)],
 bethlehem=lambda:[(L[1],w,.35),(L[2],hit,.4),(L[3],w2,.45),(L[4],ding,.3),(L[5],w,.35),(L[6],w,.3),(L[7],ding,.4),(L[8],w,.35),(L[9],w2,.5),(L[9]+.4,low,.6),(L[10],hit,.7),(L[11],w,.35),(L[12],w2,.45),(L[12]+1.5,ding,.3),(L[13],w2,.6)])
for t,x,g in FX[n_](): add(x,t,g)
v,_=sf.read(f'/tmp/jer/{n_}_vo.wav');v=np.pad(v.astype(float),(0,n))[:n];env=np.convolve(np.abs(v[::480]),np.ones(30)/30,'same');env=np.clip(np.interp(np.arange(n),np.arange(len(env))*480,env)/.06,0,1)
b*=.2*10**(-14/20)/np.sqrt((b**2).mean());b=b*(1-.38*env)+v;b/=np.abs(b).max()*1.1
with wave.open(f'/tmp/li/{n_}_mix.wav','wb') as f: f.setnchannels(2);f.setsampwidth(2);f.setframerate(SR);f.writeframes((b.T*32767).astype('<i2').tobytes())
