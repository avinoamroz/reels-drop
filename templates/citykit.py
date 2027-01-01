"""Shared parts of the city reels (Acre, Tzfat, Bethlehem), on top of jericho.py (1 Jan 2027): real 3D ground for any grid,
stone textures, flat night scenes, and the runner. Pictures are timed straight on the recorded voice (data/city_voice.json)."""
import sys,os,math,json,subprocess
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
_a=sys.argv;sys.argv=[_a[0]]
import numpy as np,cv2
from multiprocessing import Pool
from scipy.interpolate import PchipInterpolator as P1
import jericho as J,lights as LI,stork as ST,rift as RI
from lights import D,W,H,C,e,seg,view,px,Stream,tag,put,title,NAVY,GO,WH
from jericho import pl,sm,tex,N1,N2,N3,SAND,proj,glow,line,camera,pj,boxes,GR
from stork import halo,put2,LD
from terrain import Terrain
sys.argv=_a
VO=json.load(open(os.path.dirname(os.path.abspath(__file__))+'/data/city_voice.json'))
YY=LI._y;PXY=np.mgrid[0:H,0:W].astype(np.float32)
SHADE=(1-.45*np.clip((620-YY)/220,0,1)-.5*np.clip((YY-1240)/340,0,1)).astype(np.float32)
def load(n,x0,y1,c,rad=150,nl=1500,exag=4.,water=None,gain=5200):
  R=np.load(LD+'/%s_ref.npy'%n);h=np.load(LD+'/%s_h.npy'%n)
  x=np.clip((R-np.array([250,330,200],np.float32))/gain,0,1)**.78*255;g=x.mean(-1,keepdims=True);col=np.clip(g+(x-g)*1.25,0,255).astype(np.uint8)
  if water is not None: w=cv2.GaussianBlur(water(R,h).astype(np.float32),(0,0),1.2)[...,None];col=(col*(1-w*.75)+np.array([100,56,18],np.float32)*w*.75).astype(np.uint8)
  TE=Terrain(col,h,x0,y1,15,exag=exag);J.TE,J.DB,J.D2B=TE,TE.D,TE.D2
  X,Y=TE.xy(*c);i,j=int((X-x0)/15),int((y1-Y)/15);r=rad+40;s=R[j-r:j+r,i-r:i+r].mean(-1);v=cv2.GaussianBlur((s-cv2.GaussianBlur(s,(0,0),2.5))**2,(0,0),2.2);d=np.hypot(*np.mgrid[-r:r,-r:r]);v=v*(d<rad)*np.exp(-(d/(rad*.75))**2)*(s>500)
  q=np.random.default_rng(4);k=q.choice(v.size,nl,replace=False,p=(v**1.1/(v**1.1).sum()).ravel());cy=np.stack(np.unravel_index(k,v.shape),1)
  J.CL=np.stack([x0+(cy[:,1]+i-r+q.uniform(0,1,nl))*15,y1-(cy[:,0]+j-r+q.uniform(0,1,nl))*15],1);J.CZ=TE.D[cy[:,0]+j-r,cy[:,1]+i-r];J.CW=q.uniform(.35,1.3,nl);return TE
def hz(TE,x,y): return TE.D[np.clip(((TE.y1-np.asarray(y))/15).astype(int),0,TE.D.shape[0]-1),np.clip(((np.asarray(x)-TE.x0)/15).astype(int),0,TE.D.shape[1]-1)]
def rays(K):
  y,x=PXY;a,b=(x-540)/K[2],(y-900)/K[2];R=K[1].astype(np.float32);return np.stack([R[i,0]*a+R[i,1]*b+R[i,2] for i in range(3)],-1)
def plane(K,d,ax=2,at=0.):
  """where each ray meets the plane x[ax]=at: (world points, distance along ray, hit)"""
  q=d[...,ax];k=(at-K[0][ax])/np.where(np.abs(q)<1e-5,1e-5,q);return K[0].astype(np.float32)+d*k[...,None],k,(k>0)&(k<4000)
_h1=np.random.default_rng(21).uniform(0,1,(256,256)).astype(np.float32)
def stone(u,v,h=.45,l=.9,mort=.035,px_=None):
  """a wall of cut stones: brightness 0..1.2 at (u along, v up) metres"""
  r=np.floor(v/h);o=_h1[(r.astype(int)*7)%256,3]*l;k=np.floor((u+o)/l);fu,fv=(u+o)/l-k,v/h-r;c=_h1[(r.astype(int))%256,(k.astype(int))%256]
  m=np.minimum(np.minimum(fu,1-fu)*l,np.minimum(fv,1-fv)*h);w=mort if px_ is None else np.maximum(mort,px_*.8);g=np.clip((m-w*.3)/w,0,1)
  return (.66+.42*c+.10*tex(N3,u*90,v*90)+.05*tex(N1,u*40,v*40))*(.38+.62*g)
def he_big(s,z,col): return ST.hetag(s) if col is None else _he(s,z,col)
_HB={}
def _he(s,z,col,fill=(0,0,0,0)):
  k=(s,z,col,fill)
  if k not in _HB: _HB[k]=tag(s,z,fill,col,True)
  return _HB[k]
def cards(vo,T,lines):
  """lines: (first line, last line, English, Hebrew): on from the first word until the next card"""
  L=VO[vo]['lines'];s=[max(0,L[a][0]-.08) for a,_,_,_ in lines];s[0]=0;return [(s[i],s[i+1] if i+1<len(s) else T-.3,l[2],l[3]) for i,l in enumerate(lines)]
def wd(vo,w,n=0): return [x['s'] for x in VO[vo]['words'] if x['w'].lower().strip('.,?')==w][n]
def run(name,T,SEG,TI,SC,prep=None,fol=None,xf=.3):
  def base(t):
    for a,b,f in SEG:
      if a<=t<b: return f(t).astype(np.float32)
    return SEG[-1][2](t).astype(np.float32)
  def frame(t):
    t=t%T;fr=base(t)
    for a,_,_ in SEG[1:]:
      if a<=t<a+xf: k=(t-a)/xf;fr=base(a-1/30)*(1-e(k))+fr*e(k)
    fr=fr*(1-.30*np.clip((560-YY)/110,0,1));fr=np.clip(fr,0,255).astype(np.uint8)
    for a0,b0,s,he in TI:
      if a0<=t<b0: al=min(1 if a0==0 else seg(t,a0,a0+.15),1-seg(t,b0-.12,b0));fr=title(fr,s,350,124,al);put(fr,ST.hetag(he),540,1370,al)
    if t>=T-.3: al=seg(t,T-.3,T-.1);fr=title(fr,TI[0][2],350,124,al);put(fr,ST.hetag(TI[0][3]),540,1370,al)
    for a0,b0,s in SC:
      if a0<=t<b0: put(fr,tag(s,36,(8,14,32,150),WH),540,1480,1 if a0==0 else seg(t,a0,a0+.2))
    if fol and fol[0]<t<fol[1]: put(fr,tag('Follow @noamroz__',54,GO,(8,14,32,255)),540,1485,pl(t,*fol))
    return fr
  global _F
  N=int(T*30)
  def full(i):
    fr=frame(i/30);X=10
    if i>=N-X: a=(i-(N-X)+1)/(X+1);fr=cv2.addWeighted(fr,1-a,frame(0),a,0)
    return fr
  _F=dict(f=frame,g=full)
  if prep: prep()
  m=sys.argv[1]
  if m=='still':
    TS=[float(x) for x in sys.argv[2].split(',')]
    with Pool(4) as p: A=[cv2.resize(x,(432,768),interpolation=cv2.INTER_AREA) for x in p.map(_f,TS,1)]
    n=5;A+=[A[0]*0]*((-len(A))%n);cv2.imwrite(D+name+'_still.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]))
  elif m=='cover': cv2.imwrite(D+name+'_cover.jpg',frame(0),[1,93])
  else:
    wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-c:v','libx264','-crf','20','-maxrate','9M','-bufsize','18M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',sys.argv[2]],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for fr in p.imap(_g,range(N),4): wr.stdin.write(fr.tobytes())
    wr.stdin.close();wr.wait();print(name,N)
def _f(t): return _F['f'](t)
def _g(i): return _F['g'](i)
