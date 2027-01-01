"""voice + music + made sounds; each reel gives its own effects list"""
import sys,wave,numpy as np;sys.path.insert(0,'/home/user/reels-drop/templates/core')
import common as C
from scipy.signal import butter,sosfilt
from scipy.ndimage import uniform_filter1d
SR=48000
class M:
  def __init__(s,T,bed='journey',seed=3): s.T=T;s.n=int(T*SR);s.g=np.random.default_rng(seed);b=C.bed(bed,T+1.2)[:,:s.n];s.b=b/np.sqrt((b**2).mean());s.F=np.zeros((2,s.n))
  def bp(s,x,a,z): return sosfilt(butter(2,[a,z],'band',fs=SR,output='sos'),x)
  def add(s,x,t,lv,pan=0.):
    i=int(t*SR)
    if i<0: x=x[-i:];i=0
    if i>=s.n: return
    x=x[:s.n-i];s.F[0,i:i+len(x)]+=x*lv*(1-.5*max(0,pan));s.F[1,i:i+len(x)]+=x*lv*(1+.5*min(0,pan))
  def noise(s,d,a,z): x=s.bp(s.g.normal(0,1,int(d*SR)),a,z);return x/np.sqrt((x**2).mean())*.3
  def env(s,x,i=.02,o=.1): n=len(x);return x*np.minimum(1,np.arange(n)/(i*SR))*np.minimum(1,np.arange(n)[::-1]/(o*SR))
  def bell(s,f,d=1.4): k=np.arange(int(d*SR))/SR;return (np.sin(2*np.pi*f*k)+.35*np.sin(2*np.pi*f*2.01*k)*np.exp(-k*3))*np.exp(-k*2.8)*np.minimum(1,k/.005)
  def clink(s,f=2400,d=.5): k=np.arange(int(d*SR))/SR;return (np.sin(2*np.pi*f*k)+.6*np.sin(2*np.pi*f*1.58*k)+.35*np.sin(2*np.pi*f*2.31*k))*np.exp(-k*16)
  def pour(s,d,up=1.): # a stream into a cup: bubbles whose pitch rises as it fills
    n=int(d*SR);x=s.noise(d,500,4200)[:n]*.5
    for _ in range(int(d*85)):
      i=s.g.integers(0,n);f=(420+700*up*i/n)*s.g.uniform(.8,1.5);m=int(.045*SR);k=np.arange(m)/SR;b=np.sin(2*np.pi*(f*k+f*2.2*k*k))*np.exp(-k*75)*s.g.uniform(.2,.6);m=min(m,n-i);x[i:i+m]+=b[:m]
    return s.env(x,.05,.12)
  def out(s,vf,fn):
    v=np.load(vf).astype(float);v=np.pad(v,(0,max(0,s.n-len(v))))[:s.n];r=.2;u=lambda x,k:np.maximum(uniform_filter1d(x,k,mode='constant'),0);on=u(np.clip(np.sqrt(u(v**2,9600))/r,0,1),14400)
    F=s.F;fx=np.sqrt(u((F**2).mean(0),4800));F=F/np.maximum(1,fx/2.2);bg=s.b*r*.30*(1-.45*on)+F*r*.55*(1-.45*on);X=int(.5*SR);bg[:,-X:]*=np.linspace(1,.35,X)
    m=np.tanh((v+bg)*1.1);m/=abs(m).max()*1.12;q=abs(v)>.02;print('voice over the rest dB',round(10*np.log10((v[q]**2).mean()/(bg[:,q]**2).mean()),1))
    with wave.open(fn,'wb') as f: f.setnchannels(2);f.setsampwidth(2);f.setframerate(SR);f.writeframes((m.T*32767).astype('<i2').tobytes())
