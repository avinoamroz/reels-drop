"""mix.py REEL : Noam's voice on top, music bed and light effects under it, muxed with REEL_v.mp4"""
import sys,json,wave,subprocess,numpy as np
sys.path.insert(0,'/home/user/reels-drop/templates/core')
import music as MU
from scipy.ndimage import uniform_filter1d
SR=48000;assert MU.SR==SR
U=lambda x,k:np.maximum(uniform_filter1d(np.asarray(x,float),k,mode='constant'),0)
R=sys.argv[1];TM=json.load(open(f'/tmp/sh/web/{R}.json'));T=TM['T'];st=TM['st'];TK=dict(wave='b',record='a',salt='a')[R]
n=int(T*SR);v=np.load(f'/tmp/sh/{R}_{TK}.npz')['v'].astype(float);v=np.pad(v,(0,max(0,n-len(v))))[:n]
M=np.atleast_2d(dict(wave=MU.soft_piano,record=MU.music,salt=lambda d:MU.kit_music(d,'warm'))[R](T));M=M if M.shape[0]==2 else np.vstack([M[0]]*2);M=np.pad(M,((0,0),(0,max(0,n-M.shape[1]))))[:,:n];M/=np.sqrt((M**2).mean())
F=np.zeros((2,n));rng=np.random.default_rng(4)
def add(x,t,lv,pan=0.):
  x=np.asarray(x,float);x=x/np.sqrt((x**2).mean())*lv;i=int(max(0,t)*SR);x=x[:max(0,n-i)]
  F[0,i:i+len(x)]+=x*(1-max(0,pan));F[1,i:i+len(x)]+=x*(1+min(0,pan))
def whoosh(d): 
  x=MU.sweep(rng.standard_normal(int(d*SR)),np.interp(np.linspace(0,1,int(d*SR)),[0,.5,1],[300,1400,350]));return x*np.sin(np.linspace(0,np.pi,len(x)))**2
def bell(m,d=1.8):
  t=MU.tt(d);f=MU.hz(m);return sum(a*np.sin(2*np.pi*f*k*t)*np.exp(-t*c) for k,a,c in((1,1,2.4),(2.01,.4,4),(3.02,.18,7)))*np.minimum(1,t/.004)
W=[(w['w'].lower().strip('.,?'),w['s']) for w in TM['w']]
S=lambda w,k=0:[s for x,s in W if x.startswith(w)][k]
if R=='wave':
  for w,m in(('candles',76),('melbourne',79),('mumbai',81),('israel',84),('paris',76),('london',79),('buenos',81),('york',84)): add(bell(m),S(w)+.1,1.1)
  for i in(1,2,3,4,5,6,7,10,13): add(whoosh(1.5),st[i]-.7,.55)
  for k in range(14): add(bell([72,76,79,84][k%4],1.),st[10]+.3+k*.16,.45,(-1)**k*.6)
elif R=='record':
  for i in(1,3,4,6,7,11): add(whoosh(1.6),st[i]-.5,.7)
  for a,b in((S('sat'),S('people')),(S('berlin'),S('two',5) if 0 else S('berlin')+2.4),(S('york',1)+.3,S('sixty')),(S('three',1),S('april'))):
    for t in np.arange(a,b,.085): add(bell(88+rng.integers(0,3)*3,.25),t,.28,rng.uniform(-.7,.7))
    add(MU.soft_hit(),b,.9)
  add(bell(91,2.2),S('you',1)-.1 if 0 else st[9]+1.2,1.2)
else:
  sea=MU.waves(T+.5);sea=np.atleast_2d(sea)[0];add(sea,0,.35)
  for i in(1,3,5,10,12): add(whoosh(1.7),st[i]-.3 if i!=3 else st[i]-.7,.7)
  for i in(6,7,8,9): add(MU.bubble_pop(),st[i]-.05,.9)
  for t in np.arange(st[3]+.9,st[3]+2.5,.15): add(bell(88,.2),t,.3)
  add(MU.soft_hit(),S('hundred',1),.7)
r=.2;on=U(np.clip(np.sqrt(U(v**2,9600))/r,0,1),14400);fx=np.sqrt(U((F**2).mean(0),4800));F/=np.maximum(1,fx/2.5)
b=M*r*.28*(1-.45*on)+F*r*.28*(1-.45*on);fd=np.minimum(1,np.minimum(np.arange(n)/2400,(n-np.arange(n))/2400));b*=fd
m=np.tanh((v+b)*1.1);m/=abs(m).max()*1.12
w=abs(v)>.02;print(R,'voice over the rest dB',round(10*np.log10((v[w]**2).mean()/(b[:,w]**2).mean()),1))
with wave.open(f'/tmp/sh/{R}.wav','wb') as f: f.setnchannels(2);f.setsampwidth(2);f.setframerate(SR);f.writeframes((m.T*32767).astype('<i2').tobytes())
if '-' not in sys.argv:
  subprocess.run(['ffmpeg','-v','error','-y','-i',f'/tmp/sh/{R}_v.mp4','-i',f'/tmp/sh/{R}.wav','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','256k',f'/tmp/sh/{R}_raw.mp4'],check=True);subprocess.run(['python3','/mnt/project-files/reels/voice-level-29dec/calm.py',f'/tmp/sh/{R}_raw.mp4',f'/tmp/sh/{R}_final.mp4'],check=True)
