"""Jericho, the city under the sea level: a glowing sea floods the Jordan Valley, the tower, the walls (1 Jan 2027).
First of the city reels ("write the name of a city"). Look and engine: lights.py, stork.py, core/terrain.py.
Ground: LAND_DATA/jer_ref.npy + jer_h.npy (jericho_ground.py), rift_b.jpg and wide.jpg in /tmp/li.
jericho.py still t1,t2|cover|full FROM TO OUT"""
import sys,os,math,json,subprocess
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import numpy as np,cv2
from multiprocessing import Pool
from scipy.interpolate import PchipInterpolator as P1
import lights as LI,stork as ST
from lights import D,W,H,FY,C,e,seg,view,px,tag,put,title,NAVY,GO,WH
from stork import halo,put2,LD
from terrain import Terrain
mode=sys.argv[1] if len(sys.argv)>1 else '';T=46.0;R0=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TELL=(35.4440,31.8711);JC=(35.4606,31.8560);JE=(35.2345,31.7780)
pl=lambda t,a,b,i=.25,o=.25:min(seg(t,a,a+i),1-seg(t,b-o,b))
# ---------------------------------------------------------------- the real ground, 15 m
def grade(O):
  x=np.clip((O-np.array([250,330,200],np.float32))/5200,0,1)**.78*255;g=x.mean(-1,keepdims=True);return np.clip(g+(x-g)*1.25,0,255).astype(np.uint8)
REF=np.load(LD+'/jer_ref.npy');HT=np.load(LD+'/jer_h.npy');COL=grade(REF)
# the lake itself stays dark blue
_w=cv2.GaussianBlur((HT<-425).astype(np.float32),(0,0),2)[...,None];COL=(COL*(1-_w*.6)+np.array([95,52,18],np.float32)*_w*.6).astype(np.uint8)
TE=Terrain(COL,HT,700000,3562000,15,exag=4.0);DB=TE.D;D2B=TE.D2
WT=[np.full((8,8,3),255,np.uint8)]*4
def sm(n,s,seed):
  g=np.random.default_rng(seed).normal(0,1,(n,n)).astype(np.float32);f=np.fft.rfft2(g);k=np.hypot(np.fft.fftfreq(n)[:,None],np.fft.rfftfreq(n)[None]);r=np.fft.irfft2(f*np.exp(-(k*s)**2*2)*k,(n,n));return (r/r.std()).astype(np.float32)
N1,N2,N3=sm(1024,16,1),sm(1024,16,2),sm(1024,5,3)
def tex(N,x,y): return cv2.remap(N,(x%1024).astype(np.float32),(y%1024).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
def ground3(cam,lvl=None,t=0.,br=.72,fog=60.,hz=560):
  """3D ground; lvl = metres of a glowing sea on top of it"""
  from terrain import _render
  if lvl is not None: TE.D=np.maximum(DB,np.float32(lvl))
  im,P=TE.render(cam,fog);im=im.copy();gr=im.mean(-1,keepdims=True);im=(gr+(im-gr)*1.0)*br
  if lvl is not None:
    E,R=P;o=np.empty_like(im);T0=np.empty(((H+5)//6,(W+5)//6),np.float32);z3=np.zeros(3,np.float32)
    for st in (6,1): _render(TE.D,TE.D2,*WT,TE.res,E[0]-TE.x0,TE.y1-E[1],E[2],R,TE.f,W/2,TE.cy,W,H,TE.exag,TE.hmax,40000.,z3,z3,o,T0,st)
    q=np.clip(o[...,0]/255,1e-6,1-1e-7);dist=40000*(-np.log(q))**(2/3.);hit=o[...,0]>.01
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32);a,b=(xx-W/2)/TE.f,(yy-TE.cy)/TE.f;n=np.sqrt(a*a+b*b+1);V=[(R[i,0]*a+R[i,1]*b+R[i,2])/n for i in range(3)]
    zp=lvl*TE.exag;tp=np.where(V[2]<-1e-4,(zp-E[2])/np.minimum(V[2],-1e-4),1e9);water=hit&(np.abs(tp-dist)<.02*dist+60)
    X=(E[0]+V[0]*tp).astype(np.float32);Y=(E[1]+V[1]*tp).astype(np.float32);u=((X-TE.x0)/TE.res).astype(np.float32);v=((TE.y1-Y)/TE.res).astype(np.float32)
    dp=lvl-cv2.remap(DB,np.clip(u,0,DB.shape[1]-1),np.clip(v,0,DB.shape[0]-1),cv2.INTER_LINEAR);wm=np.clip(dp/3,0,1)*water;wm=cv2.GaussianBlur(wm.astype(np.float32),(0,0),1.1)[...,None]
    d=np.clip(dp,0,500);far=np.clip(1-dist/26000,.0,1);s1,s2=7.,19.
    c=(1-np.abs(tex(N1,X/s1+t*9,Y/s1+t*5)*.5+tex(N2,X/s1*1.3-t*7,Y/s1*1.3+t*8)*.5)).clip(0,1)**5*far+.6*(1-np.abs(tex(N2,X/s2+t*6,Y/s2)*.5+tex(N1,X/s2*1.2,Y/s2*1.2-t*6)*.5)).clip(0,1)**6
    k=np.clip(d/170,0,1)[...,None];sh=np.exp(-d/16)[...,None];wc=np.array([225,175,60],np.float32)*(1-k)+np.array([170,84,12],np.float32)*k
    wat=im*np.exp(-d/95)[...,None]*.55+wc*(1-.72*np.exp(-d/60)[...,None])*.92+c[...,None]*np.array([150,120,62],np.float32)*.85+sh*np.array([120,105,55],np.float32)
    im=im*(1-wm)+wat*wm;TE.D=DB
  return im*(1-.5*np.clip(1-LI._y/hz,0,1)-.55*np.clip((LI._y-1230)/420,0,1)),P
# ---- the lights of the city: bright, busy pixels of the real picture
_x,_y0=TE.xy(*JC);_i,_j=int((_x-TE.x0)/15),int((TE.y1-_y0)/15);_s=REF[_j-190:_j+190,_i-190:_i+190].mean(-1);_v=cv2.GaussianBlur((_s-cv2.GaussianBlur(_s,(0,0),2.5))**2,(0,0),2.2);_rr=np.hypot(*np.mgrid[-190:190,-190:190]);_v=_v*(_rr<165)*np.exp(-(_rr/120)**2)
_g=np.random.default_rng(4);_k=_g.choice(_v.size,1500,replace=False,p=(_v**1.1/(_v**1.1).sum()).ravel());CYX=np.stack(np.unravel_index(_k,_v.shape),1)
CL=np.stack([TE.x0+(CYX[:,1]+_i-190+_g.uniform(0,1,1500))*15,TE.y1-(CYX[:,0]+_j-190+_g.uniform(0,1,1500))*15],1);CZ=DB[(CYX[:,0]+_j-190),(CYX[:,1]+_i-190)];CW=_g.uniform(.35,1.3,1500)
def proj(P,X,Y,Z):
  E,R=P;q=(np.stack([X,Y,Z*TE.exag],-1)-E)@R;z=np.maximum(q[...,2],50);return W/2+TE.f*q[...,0]/z,TE.cy+TE.f*q[...,1]/z,q[...,2]
def glow(fr,x,y,v,tint=(40,150,255),hot=(200,240,255),r=1,big=2.2):
  L=np.zeros((H//2,W//2),np.float32);X=(x/2).astype(int);Y=(y/2).astype(int);k=(X>1)&(X<W//2-3)&(Y>1)&(Y<H//2-3)&(v>0)
  for dx in range(r+1):
    for dy in range(r+1): np.maximum.at(L,(Y[k]+dy,X[k]+dx),v[k]*(1 if dx+dy==0 else .8))
  g=cv2.GaussianBlur(L,(0,0),2.4)*1.6+cv2.resize(cv2.GaussianBlur(cv2.resize(L,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),(0,0),3.4),(W//2,H//2))*big
  m=np.clip((LI._y[...,0]-430)/120,.1,1);return np.clip(fr+(cv2.resize(L,(W,H))*m)[...,None]*np.array(hot,np.float32)+(cv2.resize(g,(W,H))*m)[...,None]*np.array(tint,np.float32)*.8,0,255)
def city(fr,P,t,a=1.,r=1):
  x,y,z=proj(P,CL[:,0],CL[:,1],CZ+4);return glow(fr,x,y,np.where(z>0,CW*a*(.8+.2*np.sin(t*3+CW*40)),0),r=r)
def line(fr,pts,col=(61,216,255),w=8,al=1.,gl=1.):
  if al<=0: return fr
  L=np.zeros((H//2,W//2),np.float32);p=(np.array(pts)/2*16).round().astype(np.int32);cv2.polylines(L,[p],False,1.,max(1,w//2),cv2.LINE_AA,4);g=cv2.GaussianBlur(L,(0,0),7)*1.6*gl
  m=cv2.resize(L,(W,H))[...,None]*al;return np.clip(fr*(1-m)+m*np.array(col,np.float32)*1.0+cv2.resize(g,(W,H))[...,None]*al*np.array(col,np.float32)*.6,0,255)
# ---------------------------------------------------------------- stones: boxes in metres, one pinhole camera
SUN=np.array([-.55,-.45,.70]);SUN/=np.linalg.norm(SUN);SUN2=np.array([-.62,-.70,.42]);SUN2/=np.linalg.norm(SUN2)
def camera(pos,at,f=1500.):
  p,a=np.array(pos,float),np.array(at,float);w=a-p;w/=np.linalg.norm(w);r=np.cross(w,[0,0,1.]);r/=np.linalg.norm(r);return p,np.stack([r,np.cross(w,r),w],1),f
def pj(K,P): q=(P-K[0])@K[1];z=np.maximum(q[...,2],.1);return 540+K[2]*q[...,0]/z,900+K[2]*q[...,1]/z,q[...,2]
FC=np.array([[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]);FN=np.array([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1.]]);CO=np.array([[i,j,k] for i in (-1,1) for j in (-1,1) for k in (-1,1)],float)
def boxes(fr,K,c,s,yaw,col,pit=None,sun=SUN,amb=.34,jit=None,lamp=None):
  """c centres (base middle), s half sizes, yaw, pit = topple outwards about the base"""
  n=len(c);ca,sa=np.cos(yaw),np.sin(yaw);v=CO[None]*s[:,None]+np.array([0,0,1.])*s[:,2:3,None].transpose(0,2,1)
  if jit is not None: v=v*(1+jit)
  nn=np.repeat(FN[None],n,0).copy()
  if pit is not None:
    cp,sp=np.cos(pit)[:,None],np.sin(pit)[:,None]
    def rot(a): x,z=a[...,0].copy(),a[...,2].copy();a[...,0]=x*cp+z*sp;a[...,2]=-x*sp+z*cp;return a
    v=rot(v);nn=rot(nn)
  def yw(a): x,y=a[...,0].copy(),a[...,1].copy();a[...,0]=x*ca[:,None]-y*sa[:,None];a[...,1]=x*sa[:,None]+y*ca[:,None];return a
  v=yw(v)+c[:,None];nn=yw(nn);Q=v[:,FC];m=Q.mean(2);vis=((K[0]-m)*nn).sum(-1)>0;X,Y,Z=pj(K,Q);vis&=Z.min(-1)>.5;i,j=np.nonzero(vis);o=np.argsort(-np.linalg.norm(m[i,j]-K[0],axis=1))
  li=amb+(1-amb)*np.clip((nn*sun).sum(-1),0,1)
  if lamp is not None: li=li+lamp(m,nn)
  P=np.stack([X,Y],-1)
  for a in o:
    p=P[i[a],j[a]]
    if p[:,0].max()<0 or p[:,0].min()>W or p[:,1].max()<300 or p[:,1].min()>H: continue
    l=li[i[a],j[a]];k=col[i[a]]*l;cv2.fillConvexPoly(fr,(p*16).round().astype(np.int32),tuple(float(u) for u in k),cv2.LINE_AA,4)
# the tower: 8.5 m, 9 m wide at the base and 7 m at the top
def tower():
  g=np.random.default_rng(8);c,s,y,col,o=[],[],[],[],[];z=0;rows=29
  for r in range(rows):
    h=8.5/rows;rad=4.5-(z/8.5);n=int(2*math.pi*rad/g.uniform(.42,.58));ph=g.uniform(0,1)
    for i in range(n):
      a=2*math.pi*(i+ph+g.uniform(-.12,.12))/n;q=rad-.25+g.uniform(-.045,.055);c.append((q*math.cos(a),q*math.sin(a),z+g.uniform(-.02,.02)));s.append((.25,math.pi*rad/n*g.uniform(.84,1.0),h/2*g.uniform(.84,1.02)));y.append(a);b=g.uniform(.72,1.05);col.append(np.array([150,200,240])*b);o.append(r+g.uniform(0,1))
    z+=h
  for i in range(260):                                          # the top, and the dark way down
    q=3.35*math.sqrt(g.uniform(0,1));a=g.uniform(0,6.28);x,yy=q*math.cos(a),q*math.sin(a)
    if abs(x-.3)<.62 and abs(yy+1.2)<.8: continue
    c.append((x,yy,8.16));s.append((.30,.27,.17+g.uniform(-.03,.03)));y.append(a);b=g.uniform(.75,1.05);col.append(np.array([150,200,240])*b);o.append(rows+.5+g.uniform(0,1.5))
  c,s,y,col,o=map(np.array,(c,s,y,col,o));return c,s,y,col.astype(np.float32),o/o.max(),g.uniform(-.24,.24,(len(c),8,3))*np.array([.5,1,1])
TW=tower();GR=cv2.GaussianBlur(np.random.default_rng(2).normal(0,1,(H,W)).astype(np.float32),(0,0),1.4);GR=(GR/GR.std())[...,None]
def scene_tower(t,u,fr):
  """u 0..1 how much is built"""
  c,s,y,col,o,j=TW;k=o<u*1.02+.001;dz=np.clip((o[k]-(u*1.02-.05))/.05,0,1)**2*1.5*(u<1);a=-1.95+.10*(t-16);K=camera((19.5*math.cos(a),19.5*math.sin(a),9.2),(0,0,3.5),1420.)
  sh=np.zeros((H,W),np.float32);th=np.linspace(0,6.28,50);X,Y,_=pj(K,np.stack([4.9*np.cos(th),4.9*np.sin(th),th*0],1));X2,Y2,_=pj(K,np.stack([4.2*np.cos(th)+5.5,4.2*np.sin(th)+4.5,th*0],1));cv2.fillPoly(sh,[np.stack([X,Y],1).astype(np.int32)],1.);cv2.fillConvexPoly(sh,cv2.convexHull(np.r_[np.stack([X,Y],1),np.stack([X2,Y2],1)].astype(np.float32)).astype(np.int32),1.);fr=fr*(1-.6*min(1,u*3)*cv2.GaussianBlur(sh,(0,0),16)[...,None]);b=fr.copy()
  X,Y,_=pj(K,np.stack([4.25*np.cos(th),4.25*np.sin(th),th*0+.0],1))
  cc=c[k].copy();cc[:,2]+=dz;
  if k.any():
    # the dark inside, so gaps read as mortar
    zz=np.linspace(0,8.3*min(1,u*1.05),12);pts=[]
    for z in zz: x_,y_,_=pj(K,np.stack([(4.28-z/8.5)*np.cos(th),(4.28-z/8.5)*np.sin(th),th*0+z],1));pts.append(np.stack([x_,y_],1))
    cv2.fillConvexPoly(b,cv2.convexHull(np.concatenate(pts).astype(np.float32)).astype(np.int32),(34,48,62),cv2.LINE_AA);m0=b.copy();boxes(b,K,cc,s[k],y[k],col[k],jit=j[k],amb=.36,sun=SUN2)
    m=(np.abs(b-m0).sum(-1,keepdims=True)>1);b=b*(1+GR*.045*m)
  return np.clip(b,0,255),K
# the walled town, at night, by torch light
def town():
  g=np.random.default_rng(12);A,B=72.,47.;n=96;th=np.linspace(0,2*math.pi,n,endpoint=False);c,s,y,o=[],[],[],[]
  for i,a in enumerate(th):
    x,yy=A*math.cos(a),B*math.sin(a);nx,ny=math.cos(a)/A,math.sin(a)/B;yaw=math.atan2(ny,nx);L=math.hypot(A*math.sin(a),B*math.cos(a))*math.pi/n
    for r in range(4): c.append((x,yy,r*3.0));s.append((2.2,L*1.02,1.5));y.append(yaw);o.append((a+r*.08+g.uniform(0,.35)))
    for m in (-.5,.5): c.append((x-math.sin(yaw)*L*m,yy+math.cos(yaw)*L*m,12.0));s.append((1.8,L*.26,1.1));y.append(yaw);o.append(a+.4)
  hc,hs,hy=[],[],[]
  while len(hc)<150:
    q=math.sqrt(g.uniform(0,1))*.86;a=g.uniform(0,6.28);p=(q*A*math.cos(a),q*B*math.sin(a))
    if all(abs(p[0]-u[0])>8.2 or abs(p[1]-u[1])>7.4 for u in hc): hc.append((*p,0.));hs.append((g.uniform(3,4.6),g.uniform(2.6,4),g.uniform(1.7,3.4)));hy.append(g.uniform(-.3,.3))
    elif g.uniform()<.0006: break
  return [np.array(v,float) for v in (c,s,y,o,hc,hs,hy)]
TN=town();_g3=np.random.default_rng(3);TC=np.array([150,186,214],np.float32)*_g3.uniform(.78,1.08,(len(TN[0]),1)).astype(np.float32);HC=np.array([120,156,188],np.float32)*_g3.uniform(.7,1.05,(len(TN[4]),1)).astype(np.float32);WN=_g3.uniform(0,1,(len(TN[4]),3))
SAND=(tex(N3,*np.meshgrid(np.arange(1024,dtype=np.float32),np.arange(1024,dtype=np.float32)))+.8*N1)
WP=dict(n=900,U=_g3.uniform(0,1,900),O=_g3.normal(0,1,900),Z=_g3.uniform(.5,1.4,900))
def scene_town(t,fall):
  c,s,y,o,hc,hs,hy=TN;a=-1.72+.030*(t-23);R_=246-3.2*(t-23);K=camera((R_*.80*math.cos(a),R_*.80*math.sin(a),R_*.62),(0,0,0),1330.)
  # ground plane
  yy,xx=np.mgrid[0:H,0:W].astype(np.float32);d=((xx-540)/K[2])[...,None]*K[1][:,0].astype(np.float32)+((yy-900)/K[2])[...,None]*K[1][:,1].astype(np.float32)+K[1][:,2].astype(np.float32);k=-K[0][2]/np.minimum(d[...,2],-.02);X,Y=K[0][0]+d[...,0]*k,K[0][1]+d[...,1]*k
  q=np.hypot(X/72,Y/47);n=tex(SAND,X*2.1,Y*2.1)*.5+tex(SAND,X*.37,Y*.37);g=(1+.10*n);base=np.array([66,50,40],np.float32)*1.0
  ring=np.exp(-((q-1.26)/.17)**2);lit=base[None,None]+ring[...,None]*np.array([40,92,150],np.float32)*(1-.75*e(fall))+np.clip(1.05-q,0,.3)[...,None]/.3*np.array([26,46,70],np.float32);fr=(lit*g[...,None]*np.clip(1.25-np.hypot(X,Y)/420,.25,1)[...,None]).astype(np.float32)
  lp=lambda m,nn:(1-.7*fall)*np.clip(nn[...,0]*m[...,0]/72+nn[...,1]*m[...,1]/47,0,1)*1.0*np.exp(-m[...,2]/16)
  moon=np.array([.3,.5,.8]);moon/=np.linalg.norm(moon)
  # the order goes round the ring
  f=np.clip((fall*1.5-(o%6.6)/6.6*.9)/.45,0,1)**2;cc=c.copy();pit=f*(1.45+.25*np.sin(o*9));cc[:,0]+=np.cos(y)*f*(c[:,2]*.95+1);cc[:,1]+=np.sin(y)*f*(c[:,2]*.95+1);cc[:,2]=c[:,2]*(1-f)**1.0
  A=np.r_[cc,hc];S=np.r_[s,hs];boxes(fr,K,A,S,np.r_[y,hy],np.r_[TC,HC],np.r_[pit,hy*0],moon,.26,lamp=lp)
  # windows
  x,yv,_=pj(K,np.c_[hc[:,0]+(WN[:,0]-.5)*3,hc[:,1]+(WN[:,1]-.5)*3-3,hs[:,2]*1.0]);fr=glow(fr,x,yv,(.7+.5*WN[:,2])*(1-.55*fall),(30,120,255),(150,215,255),2,2.0)
  return fr,K
def marchers(fr,K,t,al):
  w=WP;ang=(w['U']*6.283+t*1.25);q=1.25+w['O']*.055
  for b,a in ((0,1.),(.035,.5),(.07,.28)):
    A=ang-b;x,y,z=pj(K,np.c_[72*q*np.cos(A),47*q*np.sin(A),2.2+0*A]);hid=(np.sin(A)*62*math.sin(-1.0)+np.cos(A)*105*math.cos(-1.0))<-1e9
    fr=glow(fr,x,y,w['Z']*a*al,(30,135,255),(190,236,255),1 if a==1 else 0,2.4 if a==1 else .5)
  return fr
PH=cv2.imread(R0+'/photos/dt_jericho.jpg').astype(np.float32)
def photo(t,a,b):
  u=(t-a)/(b-a);h,w=PH.shape[:2];z=H/h*(1.02+.10*u);cx=.46*w;M=np.array([[z,0,540-cx*z],[0,z,930-h*.50*z]]);M[1,2]=min(0,max(H-h*z,M[1,2]))
  f=cv2.warpAffine(PH,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT);return f*.92*(1-.62*np.clip((600-LI._y)/220,0,1)-.6*np.clip((LI._y-1200)/300,0,1))
# ---------------------------------------------------------------- the map of all the cities
G=json.load(open(R0+'/templates/data/israel_fits_geo.json'))
CT=[('Tzfat',35.496,32.965,1,-1),('Acre',35.076,32.928,-1,-1),('Haifa',34.989,32.794,-1,1),('Tel Aviv',34.781,32.085,-1,-1),('Jaffa',34.752,32.045,-1,1),('Jerusalem',35.2345,31.778,-1,-.2),('Bethlehem',35.2024,31.7054,-1,1.15),('Jericho',35.4606,31.856,1,-.6),('Eilat',34.952,29.558,-1,-1)]
import rift as RI
# ---------------------------------------------------------------- words
TI=[(0,3.3,'A city *258* *m*|below *sea* *level*','עיר 258 מטר מתחת לפני הים.'),(3.3,6.7,'*Jericho.* The lowest|city on Earth','יריחו. העיר הנמוכה בעולם.'),(6.7,10.0,'Jerusalem is next door,|*1,000* *m* higher','ירושלים ממש ליד. 1,000 מטר מעליה.'),(10.0,13.2,'Why here? One *spring*|in the desert','למה דווקא כאן? מעיין אחד במדבר.'),
 (13.2,16.2,'*10,000* years ago,|they built this','לפני 10,000 שנה בנו כאן את זה.'),(16.2,19.4,'A stone tower,|*8.5* *m* high','מגדל אבן בגובה 8.5 מטר.'),(19.4,23.0,'The *pyramids* are closer|to *you* than to it','הפירמידות קרובות יותר אלינו מאשר אליו.'),
 (23.0,26.0,'Then, the Bible\'s|most famous *walls*','ואז, החומות הכי מפורסמות בתנ"ך.'),(26.0,29.0,'On day *seven* they|circled it *7* times','ביום השביעי הקיפו אותה 7 פעמים.'),(29.0,32.0,'And the walls *fell*','והחומות נפלו.'),(32.0,34.6,'Archaeologists still|*argue* about it','הארכאולוגים עדיין מתווכחים על זה.'),
 (34.6,37.4,'Today, *20,000* people|live down there','היום חיים שם למטה כ-20,000 איש.'),(37.4,43.0,'Which city next?|Write its *name*','איזו עיר הבאה? כתבו את השם שלה.'),(43.0,45.7,'Now, bring the|*sea* back in','ועכשיו, שהים יחזור.')]
SC=[(0,3.3,'The water is a drawing'),(3.3,6.7,'Jericho: 258 m below sea level'),(6.7,10.0,'Heights: SRTM, NASA'),(10,13.2,'UNESCO, 2023'),(13.2,16.2,'The Tower of Jericho, real photo, 2010'),(16.2,19.4,'Tel Aviv University, 2011'),(19.4,23.0,'Tower: c. 8000 BC. Great Pyramid: c. 2560 BC'),(23,32,'Joshua 6. The town is a drawing.'),(32,34.6,'Kenyon, 1957; Wood, 1990'),(34.6,37.4,'PCBS census, 2017')]
CK=P1([-3,0,3.3,6.7,8.4,10.0,11.4,13.4],np.array([(35.452,31.853,9.4,14,246),(35.452,31.854,8.6,14,252),(35.450,31.855,8.0,15,260),(35.440,31.850,9.6,18,254),(35.41,31.838,22.5,26,247),(35.405,31.836,23.5,27,246),(35.449,31.868,6.6,62,300),(35.4475,31.8705,4.4,72,318)]))
def sea(t): return None if 6.4<t<43.0 else 0. if t<3.2 else -435*e((t-3.2)/3.1) if t<6.5 else -435*(1-e((t-43.0)/2.9)) if t<T else 0.
_sx,_sy=TE.xy(*TELL);_sx+=75;_g5=np.random.default_rng(7);SPR=dict(a=np.radians(_g5.uniform(-75,80,1500))*-1+0.25,U=_g5.uniform(0,1,1500),Z=_g5.uniform(.5,1.3,1500),L=_g5.uniform(900,2600,1500),O=_g5.uniform(0,6.28,1500))
def s_land(t):
  tc=t if t<14 else t-T;cam=tuple(float(v) for v in CK(tc));lv=sea(t)
  if t>43: cam=tuple(float(v) for v in CK(max(tc,-3)))
  fr,P=ground3(cam,lv,t,.74 if lv is not None else .70);d=9.9<t<13.6
  a=1 if not d else 1-.75*seg(t,10.2,11);fr=city(fr,P,t,a*((.62 if lv is not None else .85)),1)
  x0,y0=TE.xy(*JC);z0=-258.
  if lv is not None or t<7:                                     # the measure: from the city up to the sea level
    al=(1-seg(t,6.2,6.6)) if t<40 else seg(t,44.8,45.4);zs=np.linspace(z0,0,9);X,Y,_=proj(P,zs*0+x0,zs*0+y0,zs);fr=line(fr,np.stack([X,Y],1),w=8,al=al)
    for i in (0,-1): fr=line(fr,[(X[i]-34,Y[i]),(X[i]+34,Y[i])],w=8,al=al)
    put2(fr,tag('sea level',44,NAVY,WH),X[-1]+150,Y[-1]-34,al);put2(fr,tag('Jericho',48,NAVY,GO),X[0],Y[0]+74,al)
  if 6.9<t<10.1:                                                # up to Jerusalem
    al=pl(t,6.9,10.05);u=e(seg(t,7.3,8.9));x1,y1=TE.xy(*JE);s=np.linspace(0,1,90);gx,gy=x0+(x1-x0)*s,y0+(y1-y0)*s;gz=np.maximum(DB[((TE.y1-gy)/15).astype(int),((gx-TE.x0)/15).astype(int)],-258+1003*s)+45
    X,Y,_=proj(P,gx,gy,gz);n=max(2,int(90*u));fr=line(fr,np.stack([X,Y],1)[:n],w=9,al=al);halo(fr,X[n-1],Y[n-1],46,(140,225,255),.9*al)
    put2(fr,tag('Jericho  -258 m',44,NAVY,GO),X[0]+255,Y[0]+16,al);put2(fr,tag('Jerusalem  +750 m',44,NAVY,WH),min(max(X[-1],260),800),max(Y[-1]-64,545),al*seg(t,8.6,8.9))
  if d:                                                         # the spring spreads over the fields
    al=seg(t,10.9,11.5);w=SPR;q=(w['U']+t*.20)%1;r=w['L']*q;A=w['a']+.16*np.sin(q*7+w['O']);X,Y=_sx+r*np.cos(A)*.85,_sy+r*np.sin(A);Z=DB[((TE.y1-Y)/15).astype(int),((X-TE.x0)/15).astype(int)]+6
    x,y,_=proj(P,X,Y,Z);fr=glow(fr,x,y,w['Z']*al*np.minimum(1,(1-q)*3)*np.minimum(1,q*12)*np.minimum(1,(t-10.7)*1.1>=q),(255,150,30),(255,240,190),1,2.2)
    x,y,_=proj(P,np.array([_sx]),np.array([_sy]),np.array([-212.]));halo(fr,x[0],y[0],70+8*math.sin(t*5),(255,225,140),.95*al);put2(fr,tag("Elisha's spring",44,NAVY,WH),x[0]-30,y[0]-96,al)
  return fr
def s_today(t):
  u=seg(t,34.5,37.5);fr,P=ground3((35.4595,31.858,7.2-1.5*u,64-8*u,330+14*u),None,t,.46);fr=city(fr,P,t,1.25*seg(t,34.5,35.3),2);put2(fr,tag('Palestinian Authority since 1994',42,NAVY,WH),540,1262,pl(t,34.9,37.3));return fr
LB=dict(Acre=(215,575),Haifa=(215,660),Jaffa=(215,830),Eilat=(215,1215),Tzfat=(850,575),Jericho=(850,775),Jerusalem=(850,860),Bethlehem=(850,945));LB['Tel Aviv']=(215,745)
def s_map(t):
  u=e(seg(t,37.3,38.7));c=(35.3-.10*u,31.9-.62*u,110*(640/110)**u);fr,M=RI.ground(c);al=seg(t,38.2,38.7)
  q=np.array(G['wb'][0],float);X,Y=px(M,q[:,0],q[:,1]);m=np.zeros((H,W),np.float32);cv2.fillPoly(m,[np.stack([X,Y],1).round().astype(np.int32)],1.,cv2.LINE_AA);fr=fr*(1-.16*al*m[...,None])
  for i in range(len(q)):
    j=(i+1)%len(q)
    if min(q[i,0],q[j,0])>35.42 and not (q[i,1]>32.36 and q[j,1]>32.36): continue
    fr=line(fr,[(X[i],Y[i]),(X[j],Y[j])],(110,220,90),4,al*.9,.3)
  hot=int(max(0,t-38.7)/.45)%len(CT)
  for i,(nm,lo,la,_,_) in enumerate(CT):
    x,y=px(M,lo,la);lx,ly=LB[nm];h=i==hot and t>38.7;tg=tag(nm,46,GO if h else NAVY,(8,14,32,255) if h else WH);ex=lx+(tg.shape[1]/2 if lx<540 else -tg.shape[1]/2);b=al*seg(t,38.2+.05*i,38.4+.05*i)
    cv2.line(fr,(int(ex),ly),(int(x),int(y)),tuple(float(v)*b for v in ((61,216,255) if h else (190,200,210))),4 if h else 2,cv2.LINE_AA) if b>.5 else None
    halo(fr,x,y,20+22*h,(60,180,255),b);cv2.circle(fr,(int(x),int(y)),7,(225,245,255),-1,cv2.LINE_AA) if b>.5 else None;put2(fr,tg,lx,ly,b)
  return fr
def s_build(t):
  bg,_=BG
  u=seg(t,16.3,18.7);fr,K=scene_tower(t,u,bg.copy())
  al=pl(t,18.5,19.5);a=-1.95+.10*(t-16)-1.62;X,Y,_=pj(K,np.array([[5.6*math.cos(a),5.6*math.sin(a),z] for z in (0,8.5)]))
  if al>0:
    fr=line(fr,np.stack([X,Y],1),w=8,al=al)
    for i in (0,1): fr=line(fr,[(X[i]-26,Y[i]),(X[i]+26,Y[i])],w=8,al=al)
    put2(fr,tag('8.5 m',60,NAVY,GO),min(X[1]+40,930),(Y[0]+Y[1])/2,al)
  if t>19.3:                                                    # the time line: tower, pyramids, you
    fr=fr*(1-.45*seg(t,19.4,19.8));al=seg(t,19.5,19.9)*(1-seg(t,22.8,23));x0,x1=110,970;yr=lambda v:x0+(v+8000)/(2027+8000)*(x1-x0);y=1120;w=e(seg(t,19.6,21.2));fr=line(fr,[(x0,y),(x0+(x1-x0)*w,y)],w=10,al=al)
    for v,s_,t1,dy in ((-8000,'tower',19.6,-70),(-2560,'pyramids',20.5,-70),(2027,'you',21.2,-70)):
      b=al*seg(t,t1,t1+.2);halo(fr,yr(v),y,44,(140,225,255),b);put2(fr,tag(s_,46,NAVY,GO if s_=='you' else WH),min(max(yr(v),170),930),y+dy,b)
    for a0,b0,s_,t1 in ((-8000,-2560,'about 5,400 years',20.9),(-2560,2027,'about 4,600 years',21.6)): put2(fr,tag(s_,40,NAVY,GO),(yr(a0)+yr(b0))/2,y+66,al*seg(t,t1,t1+.2))
  return fr
def s_walls(t):
  f=seg(t,29.0,31.0);fr,K=scene_town(t,f);fr=marchers(fr,K,t,seg(t,24.6,25.6)*(1-.85*seg(t,29,29.8)))
  if f>0:                                                       # dust
    th=np.linspace(0,6.283,64,endpoint=False);g=np.random.default_rng(5);L=np.zeros((H//4,W//4),np.float32)
    for a in th:
      s=np.clip((f*1.5-a/6.6*.9)/.5,0,1);X,Y,Z=pj(K,np.array([[72*1.08*math.cos(a),47*1.08*math.sin(a),4+9*s]]));r=(10+34*s)*K[2]/Z[0]/4*(.7+.6*g.uniform());v=s**.6*(1-.80*seg(t,30.0,32.6))*.42;q=np.zeros_like(L);cv2.circle(q,(int(X[0]/4),int(Y[0]/4)),max(2,int(r*.5)),float(v),-1);L=L+q*(1-L)
    L=cv2.GaussianBlur(L,(0,0),9);L=np.clip(cv2.resize(L,(W,H))*(1+.22*tex(N1,*(v*.10+t*9 for v in np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))))),0,.9)[...,None];fr=fr*(1-L)+np.array([120,158,190],np.float32)*L
  if 26.2<t<29.0: n=min(7,1+int((t-26.3)/.36));put2(fr,tag('%d'%n,130,(0,0,0,0),GO),540,1225,pl(t,26.2,29,.1,.2))
  return fr*(1-.35*np.clip((600-LI._y)/200,0,1)-.5*np.clip((LI._y-1250)/350,0,1))
SEG=[(0,13.2,s_land),(13.2,16.2,lambda t:photo(t,13.2,16.6)),(16.2,23.0,s_build),(23.0,34.6,s_walls),(34.6,37.4,s_today),(37.4,43.0,s_map),(43.0,T+.01,s_land)]
BG=None
def prep():
  global BG
  im,P=ground3((35.440,31.873,3.6,6,300),None,0,.80,fog=14.,hz=300);im=cv2.GaussianBlur(im,(0,0),7);yy=LI._y;u=np.clip((yy-1010)/90,0,1);k=1500./np.maximum(yy[...,0]-985,6)*np.ones((1,W));xx=(np.arange(W)[None]-540)*k/60;n=(tex(SAND,xx*2+300,k*26)*np.clip((yy[...,0]-1000)/250,0,1))[...,None]
  sand=np.array([72,98,122],np.float32)*(1+.07*n)*np.clip(1.15-(yy-1000)/1100,.3,1.1);BG=((im*np.array([.9,.92,1.0],np.float32))*(1-u)+sand*u,P)
def base(t):
  for a,b,f in SEG:
    if a<=t<b: return f(t).astype(np.float32)
# the picture is written on its own clock (T); WARP bends it to the recorded voice
NEW=42.2;WARP=P1([0,3.9,6.5,9.45,13.5,16.5,19.4,23.1,26.1,29.05,30.95,33.1,35.85,39.6,NEW],[0,3.3,6.7,10.0,13.2,16.2,19.4,23.0,26.0,29.0,32.0,34.6,37.4,43.0,T])
def frame(t):
  t=t%T if t>=0 else t+T
  fr=base(t)
  for a,_,_ in SEG[1:]:
    if a<=t<a+.3: k=(t-a)/.3;fr=base(a-1/30)*(1-e(k))+fr*e(k)
  fr=fr*(1-.30*np.clip((560-LI._y)/110,0,1));fr=np.clip(fr,0,255).astype(np.uint8)
  for a0,b0,s,he in TI:
    if a0<=t<b0: al=min(1 if a0==0 else seg(t,a0,a0+.15),1-seg(t,b0-.12,b0));fr=title(fr,s,350,124,al);put(fr,ST.hetag(he),540,1370,al)
  if t>=45.7: al=seg(t,45.7,45.9);fr=title(fr,TI[0][2],350,124,al);put(fr,ST.hetag(TI[0][3]),540,1370,al)
  for a0,b0,s in SC:
    if a0<=t<b0: put(fr,tag(s,36,(8,14,32,150),WH),540,1480,1 if a0==0 else seg(t,a0,a0+.2))
  if 39.6<t<43: put(fr,tag('Follow @noamroz__',54,GO,(8,14,32,255)),540,1485,pl(t,39.6,42.9))
  return fr
def full(i):
  N=int(NEW*30);fr=frame(float(WARP(i/30)));X=10
  if i>=N-X: a=(i-(N-X)+1)/(X+1);fr=cv2.addWeighted(fr,1-a,frame(0),a,0)
  return fr
if __name__=='__main__':
  prep()
  if mode=='still':
    TS=[float(x) for x in sys.argv[2].split(',')]
    with Pool(4) as p: A=[cv2.resize(x,(432,768),interpolation=cv2.INTER_AREA) for x in p.map(frame,TS,1)]
    n=5;A+=[A[0]*0]*((-len(A))%n);cv2.imwrite(D+'jer_still.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]))
  elif mode=='cover': cv2.imwrite(D+'jericho_cover.jpg',frame(0),[1,93])
  else:
    a0,a1,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
    wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-c:v','libx264','-crf','20','-maxrate','9M','-bufsize','18M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',o],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for fr in p.imap(full,range(a0,a1),4): wr.stdin.write(fr.tobytes())
    wr.stdin.close();wr.wait()
