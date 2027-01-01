"""Where Jesus walked on water, according to the New Testament: the Sea of Galilee (1 Jan 2027). First of the New Testament places.
Real ground: gal_ref.npy + gal_h.npy in LAND_DATA (gospel_ground.py). Low night scenes: real hills, a wave surface traced per pixel, a modelled boat.
gospel_water.py still t1,t2 | cover | full FROM TO OUT"""
import sys,os,math,subprocess
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import numpy as np,cv2
from numba import njit
from multiprocessing import Pool
from scipy.interpolate import PchipInterpolator as P1
import lights as LI,stork as ST,rift as RI
from lights import D,W,H,FY,C,e,seg,view,px,tag,put,title,NAVY,GO,WH
from stork import halo,put2,LD
import terrain as TR
from terrain import Terrain
mode=sys.argv[1];T=59.2;R0=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));LAKE=-213.
pl=lambda t,a,b,i=.25,o=.25:min(seg(t,a,a+i),1-seg(t,b-o,b))
GX,GY=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
# ------------------------------------------------ ground
REF=np.load(LD+'/gal_ref.npy');HT=np.load(LD+'/gal_h.npy')
_x=np.clip((REF-np.array([250,330,200],np.float32))/3300,0,1)**.74*255;_g=_x.mean(-1,keepdims=True);COL=np.clip(_g+(_x-_g)*1.2,0,255)
_m=(np.abs(HT-LAKE)<.35).astype(np.uint8);_n,_l,_s,_c=cv2.connectedComponentsWithStats(_m,connectivity=4);LM=(_l==(1+np.argmax(_s[1:,4]))).astype(np.uint8)
_w=((REF[...,2]<430)&(REF[...,1]<640)&(REF[...,0]<480)&(cv2.dilate(LM,np.ones((61,61),np.uint8))>0)&(HT<LAKE+14)).astype(np.uint8);_w=cv2.morphologyEx(_w,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))|LM
_n,_l,_s,_c=cv2.connectedComponentsWithStats(_w,connectivity=4);LM=(_l==(1+np.argmax(_s[1:,4]))).astype(np.uint8);LM=(cv2.GaussianBlur(cv2.morphologyEx(LM,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)).astype(np.float32),(0,0),2.5)>.42).astype(np.uint8)
DIN=cv2.distanceTransform(LM,cv2.DIST_L2,5)*15.;LMF=cv2.GaussianBlur(LM.astype(np.float32),(0,0),1.1)
_d=np.clip(DIN/1500,0,1)[...,None];COL=(COL*(1-LMF[...,None])+(np.array([150,112,34],np.float32)*(1-_d)+np.array([112,62,14],np.float32)*_d)*LMF[...,None]).astype(np.uint8)
TE=Terrain(COL,HT,712000,3658000,15,exag=2.6);WT=[np.full((8,8,3),255,np.uint8)]*4
def sm(n,s,seed):
  g=np.random.default_rng(seed).normal(0,1,(n,n)).astype(np.float32);f=np.fft.rfft2(g);k=np.hypot(np.fft.fftfreq(n)[:,None],np.fft.rfftfreq(n)[None]);r=np.fft.irfft2(f*np.exp(-(k*s)**2*2)*k,(n,n));return (r/r.std()).astype(np.float32)
N1,N2=sm(1024,16,1),sm(1024,16,2)
def tex(N,x,y): return cv2.remap(N,(x%1024).astype(np.float32),(y%1024).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
def rend(E,R,f,cy,ex,C=None,sky=-1.):
  o=np.empty((H,W,3),np.float32);T0=np.empty(((H+5)//6,(W+5)//6),np.float32);z3=np.full(3,sky,np.float32)
  for st in (6,1): TR._render(TE.D,TE.D2,*(C or TE.C),TE.res,E[0]-TE.x0,TE.y1-E[1],E[2],R,f,W/2,cy,W,H,ex,float(HT.max())*ex+20,40000. if C else 0.,z3,z3,o,T0,st)
  return o
def ground3(cam,t,night=0.,br=.8,dry=0.,hz=560):
  """3D ground with a living lake; night 0..1; dry = metres the shore has moved in (drawing)"""
  im,P=TE.render(cam,70.);im=im.copy();E,R=P
  a,b=(GX-W/2)/TE.f,(GY-TE.cy)/TE.f;n=np.sqrt(a*a+b*b+1);V=[(R[i,0]*a+R[i,1]*b+R[i,2])/n for i in range(3)];tp=np.where(V[2]<-1e-3,(LAKE*TE.exag-E[2])/np.minimum(V[2],-1e-3),1e9)
  X,Y=(E[0]+V[0]*tp).astype(np.float32),(E[1]+V[1]*tp).astype(np.float32);u,v=((X-TE.x0)/15).astype(np.float32),((TE.y1-Y)/15).astype(np.float32);ok=(u>1)&(u<HT.shape[1]-2)&(v>1)&(v<HT.shape[0]-2)
  m=cv2.remap(LMF,u,v,cv2.INTER_LINEAR)*ok;s=max(3.,cam[2]*.55);far=np.clip(1-tp/(cam[2]*3200),.12,1)
  c=(1-np.abs(tex(N1,X/s+t*9,Y/s+t*5)*.5+tex(N2,X/s*1.3-t*7,Y/s*1.3+t*8)*.5)).clip(0,1)**5*far
  # hills seen edge on may hide the lake: trust the picture's own colour there
  blue=np.clip((im[...,0]-im[...,2]-6)/20,0,1);m=m*blue
  if dry>0:
    d=cv2.remap(DIN,u,v,cv2.INTER_LINEAR);k=np.clip((dry-d)/26+.5,0,1)*m;g=(1+.10*tex(N2,X/6,Y/6)+.06*tex(N1,X/2.2,Y/2.2));mud=np.array([92,128,158],np.float32)*(.72+.35*np.clip(1-d/max(dry,1),0,1))[...,None]*g[...,None];im=im*(1-k[...,None])+mud*k[...,None];m=m*(1-k)
    ed=np.exp(-((d-dry)/16)**2)*(m>0.02);im+=ed[...,None]*np.array([120,110,80],np.float32)*.8
  im+=(c*m)[...,None]*np.array([150,120,62],np.float32)*(.55-.15*night)
  if night>0:
    g=im.mean(-1,keepdims=True);N=(g*.72+im*.28)*np.array([.62,.42,.29],np.float32)+m[...,None]*np.array([26,12,2],np.float32);im=im*(1-night)+N*night
  zp=np.where(V[2]<-1e-3,(150*TE.exag-E[2])/np.minimum(V[2],-1e-3),1e9);yy=E[1]+V[1]*zp;xx=E[0]+V[0]*zp;k=np.clip(1-np.minimum(np.minimum(TE.y1-yy,yy-(TE.y1-15*HT.shape[0])),np.minimum(xx-TE.x0,TE.x0+15*HT.shape[1]-xx))/5000,0,1)[...,None]**1.5;im=im*(1-k)+np.array([58,40,28],np.float32)*(1-.5*night)*k
  return im*br*(1-.5*np.clip(1-LI._y/hz,0,1)-.5*np.clip((LI._y-1230)/420,0,1)),P
def onto(P,lo,la,up=8.):
  x,y=TE.T.transform(np.asarray(lo,float),np.asarray(la,float));x,y=np.asarray(x,float),np.asarray(y,float);z=HT[np.clip(((TE.y1-y)/15).astype(int),0,HT.shape[0]-1),np.clip(((x-TE.x0)/15).astype(int),0,HT.shape[1]-1)]+up;E,R=P;q=(np.stack([x,y,z*TE.exag],-1)-E)@R;w=np.maximum(q[...,2],50);return W/2+TE.f*q[...,0]/w,TE.cy+TE.f*q[...,1]/w,q[...,2]
def glow(fr,x,y,v,tint=(40,150,255),hot=(200,240,255),r=1,big=2.2,top=430):
  L=np.zeros((H//2,W//2),np.float32);X=(np.asarray(x)/2).astype(int);Y=(np.asarray(y)/2).astype(int);v=np.asarray(v,float);k=(X>1)&(X<W//2-3)&(Y>1)&(Y<H//2-3)&(v>0)
  for dx in range(r+1):
    for dy in range(r+1): np.maximum.at(L,(Y[k]+dy,X[k]+dx),v[k]*(1 if dx+dy==0 else .8))
  g=cv2.GaussianBlur(L,(0,0),2.4)*1.6+cv2.resize(cv2.GaussianBlur(cv2.resize(L,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),(0,0),3.4),(W//2,H//2))*big
  m=np.clip((LI._y[...,0]-top)/120,.1,1);return np.clip(fr+(cv2.resize(L,(W,H))*m)[...,None]*np.array(hot,np.float32)+(cv2.resize(g,(W,H))*m)[...,None]*np.array(tint,np.float32)*.8,0,255)
def line(fr,pts,col=(61,216,255),w=8,al=1.,gl=1.):
  if al<=0 or len(pts)<2: return fr
  L=np.zeros((H//2,W//2),np.float32);p=(np.array(pts)/2*16).round().astype(np.int32);cv2.polylines(L,[p],False,1.,max(1,w//2),cv2.LINE_AA,4);g=cv2.GaussianBlur(L,(0,0),7)*1.6*gl
  m=cv2.resize(L,(W,H))[...,None]*al;return np.clip(fr*(1-m)+m*np.array(col,np.float32)+cv2.resize(g,(W,H))[...,None]*al*np.array(col,np.float32)*.6,0,255)
# ------------------------------------------------ low over the water: metres, x right, y away, z up
HZ=735.;F=1500.;PT=math.atan((900-HZ)/F)
def lowcam(x,y,z,yaw=0.):
  w=np.array([math.sin(yaw)*math.cos(PT),math.cos(yaw)*math.cos(PT),-math.sin(PT)]);r=np.array([math.cos(yaw),-math.sin(yaw),0.]);return np.array([x,y,z],float),np.stack([r,np.cross(w,r),w],1)
def pj(K,P): q=(np.asarray(P,float)-K[0])@K[1];z=np.maximum(q[...,2],.1);return 540+F*q[...,0]/z,900+F*q[...,1]/z,q[...,2]
@njit(fastmath=True)
def _sea(bg,R,ex,ey,ez,f,cy,KX,KY,AM,PH,nb,LP,LC,LW,deep,out,HX,HY):
  H,W=bg.shape[:2];nl=LP.shape[0];nw=len(KX)
  for y in range(H):
    for x in range(W):
      a=(x-W/2)/f;b=(y-cy)/f;dx=R[0,0]*a+R[0,1]*b+R[0,2];dy=R[1,0]*a+R[1,1]*b+R[1,2];dz=R[2,0]*a+R[2,1]*b+R[2,2];n=math.sqrt(dx*dx+dy*dy+dz*dz);dx/=n;dy/=n;dz/=n
      if dz>-.0006:
        HX[y,x]=1e6;HY[y,x]=1e6
        for c in range(3): out[y,x,c]=bg[y,x,c]
        continue
      t=-ez/dz;t=min(t,9000.)
      if t<120:
        for k in range(5):
          X=ex+dx*t;Y=ey+dy*t;z=0.
          for i in range(nb): z+=AM[i]*math.sin(KX[i]*X+KY[i]*Y+PH[i])
          t=.35*t+.65*max(.5,(z-ez)/dz)
      X=ex+dx*t;Y=ey+dy*t;HX[y,x]=X;HY[y,x]=Y;fp=t/f*(1+.35/max(-dz,.02));sx=0.;sy=0.;lost=0.;z=0.
      for i in range(nw):
        k2=KX[i]*KX[i]+KY[i]*KY[i];w=math.exp(-k2*fp*fp*.5);p=KX[i]*X+KY[i]*Y+PH[i];c=math.cos(p)*AM[i];sx+=c*KX[i]*w;sy+=c*KY[i]*w;lost+=AM[i]*AM[i]*k2*.5*(1-w*w)
        if i<nb: z+=AM[i]*math.sin(p)*w
      m=1/math.sqrt(1+sx*sx+sy*sy);nx=-sx*m;ny=-sy*m;nz=m;dn=dx*nx+dy*ny+dz*nz
      if dn>-.02: dn=-.02
      rx=dx-2*dn*nx;ry=dy-2*dn*ny;rz=dz-2*dn*nz
      if rz<.015: rz=.015
      qz=R[0,2]*rx+R[1,2]*ry+R[2,2]*rz;qx=R[0,0]*rx+R[1,0]*ry+R[2,0]*rz;qy=R[0,1]*rx+R[1,1]*ry+R[2,1]*rz;qz=max(qz,.15);u=min(max(W/2+f*qx/qz,0.),W-1.);v=min(max(cy+f*qy/qz,0.),H-1.)
      fr=.03+.97*(1+dn)**5;fr*=1-.35*min(1.,lost*40);o=out[y,x]
      q=bg[int(v),int(u)]
      for c in range(3): o[c]=deep[c]*(1-fr)*(1+1.1*max(0.,z))+q[c]*fr
      for l in range(nl):
        lx=LP[l,0]-X;ly=LP[l,1]-Y;lz=LP[l,2];d2=lx*lx+ly*ly+lz*lz;d=math.sqrt(d2);co=(lx*rx+ly*ry+lz*rz)/d
        if LP[l,2]<0: co=-1.
        ex_=1/(.0035+2.2*lost);s=math.exp((co-1)*ex_)*LW[l,0]*(.25+.75*fr)/(1+.006*d2)**.5*(1/(1+lost*60)) if co>0 else 0.
        df=LW[l,1]/(d2+1.5)
        for c in range(3): o[c]+=LC[l,c]*(s+df)
WV={}
def waves(rough,t,wd=(-1.,-.25)):
  """rough 0 calm .. 1 storm"""
  if 'g' not in WV:
    g=np.random.default_rng(6);lam=np.r_[11.,8.1,6.3,4.9,3.8,2.9,2.2,1.6,1.2,.9,.66,.5,.37,.28,.21,.16];WV['g']=(lam,g.normal(0,.55,16),g.uniform(0,6.28,16))
  lam,an,ph=WV['g'];k=2*np.pi/lam;a0=math.atan2(wd[1],wd[0]);A=a0+an*(1.25-.45*rough);am=lam*(.0042*(1-rough)*np.where(lam>3.5,.45,1)+rough*np.where(lam>3.5,.0150,.0078));return k*np.cos(A),k*np.sin(A),am,ph-np.sqrt(9.81*k)*t
def surf(rough,t,x,y):
  a,b,c,p=waves(rough,t);q=a[:5]*x+b[:5]*y+p[:5];return float((c[:5]*np.sin(q)).sum()),float((c[:5]*a[:5]*np.cos(q)).sum()),float((c[:5]*b[:5]*np.cos(q)).sum())
def sky(kind,K):
  """kind 0 deep night, 1 before dawn, 2 sunrise"""
  a,b=(GX-540)/F,(GY-900)/F;R=K[1];dz=(R[2,0]*a+R[2,1]*b+R[2,2])/np.sqrt(a*a+b*b+1);dx=a;z=np.clip(dz/.55,0,1)[...,None]
  lo,mi,hi={0:((150,104,62),(92,54,26),(40,20,9)),1:((120,140,205),(120,84,70),(38,20,12)),2:((110,190,255),(190,170,190),(140,92,50))}[kind];lo,mi,hi=[np.array(v,np.float32) for v in (lo,mi,hi)]
  s=np.where(z<.22,lo+(mi-lo)*(z/.22),mi+(hi-mi)*((z-.22)/.78)**.7)
  if kind: s=s+np.exp(-((dx+.05)/.30)**2-(dz/.10)**2)[...,None]*np.array([60,120,200] if kind==1 else [120,190,255],np.float32)*(.45 if kind==1 else .9)
  if kind<2:
    g=np.random.default_rng(11);L=np.zeros((H,W),np.float32);n=520;xs,ys=g.integers(2,W-2,n),g.integers(2,int(HZ)-40,n);v=g.uniform(.1,1,n)**3
    for x,y,q in zip(xs,ys,v): cv2.circle(L,(int(x),int(y)),1 if q<.5 else 2,float(q),-1,cv2.LINE_AA)
    s=s+(L*np.clip(dz/.08,0,1)*(1 if kind==0 else .35))[...,None]*np.array([255,240,225],np.float32)
  return s
def backdrop(kind,lon,lat,head,ex=2.9):
  """the real hills from a real point on the lake, looking along head (degrees): for every column of the picture the ground is walked from near to far"""
  x,y=TE.xy(lon,lat);K=lowcam(0,0,3.);ez=LAKE+8.;SS=2;n=W*SS;az=math.radians(head)+np.arctan((np.arange(n)/SS-540)/F)
  d=np.geomspace(1200,60000,2600);px_=(x+np.outer(d,np.sin(az))-712000)/15;py=(3658000-y-np.outer(d,np.cos(az)))/15
  rm=lambda A,i=cv2.INTER_LINEAR:cv2.remap(A,px_.astype(np.float32),py.astype(np.float32),i,borderMode=cv2.BORDER_REPLICATE)
  hs=cv2.GaussianBlur(cv2.morphologyEx(HT.astype(np.float32),cv2.MORPH_OPEN,np.ones((25,25),np.uint8)),(0,0),2.6) if kind==2 else cv2.GaussianBlur(HT.astype(np.float32),(0,0),2.2);far=(px_<4)|(px_>HT.shape[1]-5)|(py<4)|(py>HT.shape[0]-5)
  h=rm(hs);h=np.where(far,-500,h);gy,gx=np.gradient(hs,15.);sh=np.clip(.62+2.1*(rm(gx.astype(np.float32))*-.75+rm(gy.astype(np.float32))*-.55),.25,1.35)
  c=rm(cv2.GaussianBlur(COL,(0,0),1.5)).astype(np.float32);hz0=int(HZ);yy=(HZ-F*(h-ez)*ex/d[:,None]/math.cos(PT))*SS;wet=rm(LMF)>.5
  top=np.full(n,(hz0+3)*SS,int);o=np.zeros((H*SS,n,3),np.float32);hit=np.zeros((H*SS,n),np.float32);ds=np.full((H*SS,n),6e4,np.float32);col=np.arange(n)
  for i in range(len(d)):
    yi=yy[i].astype(int);m=(yi<top)&~wet[i]&~far[i]
    if not m.any(): continue
    k=int((top-yi)[m].max());R=c[i]*sh[i][:,None]
    for a in range(1,k+1):
      q=m&(top-a>=yi);r=(top-a)[q];cc=col[q];o[r,cc]=R[q];hit[r,cc]=1;ds[r,cc]=d[i]
    top=np.where(m,yi,top)
  dn=lambda A:cv2.resize(A,(W,H),interpolation=cv2.INTER_AREA);hit=dn(hit);o=dn(cv2.GaussianBlur(o,(0,0),sigmaX=1.6,sigmaY=.8));ds=dn(ds);o/=np.maximum(hit,.05)[...,None]
  s=sky(kind,K);g=o.mean(-1,keepdims=True);tint={0:(.62,.42,.28),1:(.46,.36,.33),2:(.50,.58,.72)}[kind];o=(g*.6+o*.4)*np.array(tint,np.float32);hz={0:(112,76,46),1:(112,92,104),2:(150,176,214)}[kind]
  k=np.clip(1-np.exp(-ds/({0:24000,1:17000,2:13000}[kind])),0,.9)[...,None];o=np.clip(o,0,255)*(1-k)+np.array(hz,np.float32)*k;hit=hit[...,None]
  b=s*(1-hit)+o*hit;r=int(HZ);b[r+2:]=b[r-2:r-1];return b.astype(np.float32)
# the boat: 8.2 x 2.3 m, like the one that was found
def hull():
  g=np.random.default_rng(3);u=np.linspace(-1,1,29);P=[];Cc=[];S=7
  def pt(a,s): b=1.15*(1-abs(a)**2.7)**.75;sh=.72+.62*abs(a)**3.2;ke=-.42+.75*abs(a)**5;q=s**.55;return 4.1*a*(1+.03*s*abs(a)),b*math.sin(q*math.pi/2)**.9 if s>0 else 0.,ke+(sh-ke)*s**1.25
  for sd in (-1,1):
    for j in range(S):
      c0=g.uniform(.82,1.08)
      for i in range(28):
        q=[pt(u[i],j/S),pt(u[i+1],j/S),pt(u[i+1],(j+1)/S),pt(u[i],(j+1)/S)];P.append([(x,y*sd,z) for x,y,z in q]);Cc.append(np.array([62,98,142])*c0*g.uniform(.93,1.05)*(1.25 if j==S-1 else 1))
  for x in (-2.6,-1.2,.3,1.7,2.9):                                   # benches
    w=1.02*(1-abs(x/4.1)**2.7)**.75;P.append([(x-.14,-w,.42),(x+.14,-w,.42),(x+.14,w,.42),(x-.14,w,.42)]);Cc.append(np.array([80,122,168]))
  return np.array(P,float),np.array(Cc,np.float32)
HU=hull()
def boat(fr,K,x,y,yaw,z=0.,pitch=0.,roll=0.,lamp=1.,moon=(.34,.24,.16),amb=(.30,.22,.16),crew=6,t=0.,row=True,sink=-.05,mast=True):
  ca,sa=math.cos(yaw),math.sin(yaw)
  def tf(P):
    P=np.asarray(P,float);a,b,c=P[...,0],P[...,1],P[...,2];a,c=a*math.cos(pitch)-c*math.sin(pitch),a*math.sin(pitch)+c*math.cos(pitch);b,c=b*math.cos(roll)-c*math.sin(roll),b*math.sin(roll)+c*math.cos(roll);return np.stack([x+a*ca-b*sa,y+a*sa+b*ca,np.maximum(z+c,sink)],-1)
  L=tf((-3.3,0,1.75));J=[]
  def face(Q,col):
    m=Q.mean(0);n=np.cross(Q[1]-Q[0],Q[2]-Q[0]);l=np.linalg.norm(n)
    if l<1e-6: return
    n/=l;v=K[0]-m;n=n if n@v>0 else -n;d=L-m;r=np.linalg.norm(d);li=np.array(amb)+np.array(moon)*max(0,n@np.array([-.45,-.55,.70]))*1.6+np.array([.45,.85,1.25])*lamp*max(.12,n@d/r)*2.2/(1+r*r*.35)
    J.append((np.linalg.norm(v),'p',Q,np.clip(col*li,0,255)))
  for Q,c in zip(tf(HU[0]),HU[1]): face(Q,c)
  g=np.random.default_rng(9)
  for i in range(crew):                                              # people: a body and a head
    px_=(-3.4,-2.3,-.9,.6,2.0,3.0)[i];sy=(0,-.42,.42,-.42,.42,0)[i];sw=math.sin(t*2.1+.2*i)*.16*(row and 0<i<5);b=tf([(px_,sy,.45),(px_+sw,sy,1.22),(px_+sw*1.3,sy,1.52)]);rd=np.linalg.norm(L-b[1]);q=np.array(amb)+np.array([.5,.85,1.2])*lamp*1.3/(1+rd*rd*.25);c=np.array([(96,120,150),(90,96,120),(120,118,120),(74,100,140),(110,128,140),(92,104,128)][i],float)
    J.append((np.linalg.norm(K[0]-b[1])-.3,'m',b,np.clip(c*q,0,255)))
    if row and 0<i<5:
      sd=-1 if sy<0 else 1;o=tf([(px_+sw*2,sy,.95),(px_-.5-sw*5,sd*3.1,-.05+.30*max(0,math.cos(t*2.1)))]);J.append((np.linalg.norm(K[0]-o.mean(0)),'o',o,np.clip(np.array([90,130,170])*(np.array(amb)+.25*lamp),0,255)))
  if mast:
    o=tf([(.5,0,0),(.5,0,4.6)]);J.append((np.linalg.norm(K[0]-o.mean(0)),'t',o,np.clip(np.array([80,118,160])*(np.array(amb)*1.3+.12*lamp),0,255)));o=tf([(.5,-1.9,4.5),(.5,1.9,4.72)]);J.append((np.linalg.norm(K[0]-o.mean(0)),'s',o,np.clip(np.array([150,170,190])*(np.array(amb)*1.3+.10*lamp),0,255)))
  for _,k,Q,c in sorted(J,key=lambda j:-j[0]):
    X,Y,Z=pj(K,Q)
    if Z.min()<.5: continue
    p=(np.stack([X,Y],1)*16).round().astype(np.int32);s=F/Z.mean();col=tuple(float(v) for v in c);w=lambda m:max(1,int(round(m*s)))
    if k=='p': cv2.fillConvexPoly(fr,p,col,cv2.LINE_AA,4);cv2.polylines(fr,[p],True,tuple(.72*v for v in col),1,cv2.LINE_AA,4)
    elif k=='m': cv2.line(fr,p[0],p[1],col,w(.44),cv2.LINE_AA,4);cv2.circle(fr,p[2],int(.135*s*16),tuple(min(255,1.1*v) for v in col),-1,cv2.LINE_AA,4)
    else: cv2.line(fr,p[0],p[1],col,w(dict(o=.07,t=.14,s=.26)[k]),cv2.LINE_AA,4)
  return L
def steps_tex(front,v,a0=0.,n0=-60,tint=1.,wob=1.,fade=5.):
  """strip along the walk, 2.5 cm a pixel: footprints of light and the rings they leave. front = metres walked"""
  S=40;h=int(7*S);L=np.zeros((h,int(64*S)),np.float32);G=np.zeros_like(L)
  for i in range(max(n0,0),int(64/.78)):
    s=i*.78
    if s>front or s<a0: continue
    ag=(front-s)/v;y=h/2+(.17 if i%2 else -.17)*S;b=.28+.72*math.exp(-ag/fade)
    cv2.ellipse(L,(int((s+.05)*S*16),int(y*16)),(int(.17*S*16),int(.088*S*16)),0,0,360,float(b),-1,cv2.LINE_AA,4);cv2.circle(L,(int((s-.17)*S*16),int(y*16)),int(.07*S*16),float(b),-1,cv2.LINE_AA,4)
    for q in (0,.55,1.1):
      r=.28+.62*(ag-q)
      if ag>q and r<3.2: cv2.circle(G,(int(s*S*16),int(y*16)),int(r*S*16),float(.55*math.exp(-(ag-q)*1.15)*wob),max(1,int(.05*S)),cv2.LINE_AA,4)
  return cv2.GaussianBlur(L,(0,0),1.2)+.55*cv2.GaussianBlur(L,(0,0),7),cv2.GaussianBlur(G,(0,0),1.6)
def decal(o,HX,HY,A,B,tx,col,ring=(255,225,190)):
  A,B=np.array(A,float),np.array(B,float);d=B-A;d/=np.linalg.norm(d);X,Y=HX-A[0],HY-A[1];s=((X*d[0]+Y*d[1])*40).astype(np.float32);l=((-X*d[1]+Y*d[0])*40+140).astype(np.float32);f=lambda t:cv2.remap(t,s,l,cv2.INTER_LINEAR,borderValue=0)[...,None];return o+f(tx[0])*np.array(col,np.float32)+f(tx[1])*np.array(ring,np.float32)*.55
def being(fr,K,p,al,col,hot,h=1.75):
  """a person drawn only as light"""
  if al<=0: return fr
  X,Y,Z=pj(K,np.array([(p[0],p[1],p[2]+.15),(p[0],p[1],p[2]+h*.72),(p[0],p[1],p[2]+h*.92)]));s=F/Z[0];L=np.zeros((H//2,W//2),np.float32);q=lambda i:(int(X[i]*8),int(Y[i]*8))
  x0,y0=X[0]/2,Y[0]/2;u=s/2;pts=[(-.20,-.05),(-.17,.55),(-.15,.95),(-.235,1.18),(-.20,1.36),(-.07,1.44),(.07,1.44),(.20,1.36),(.235,1.18),(.15,.95),(.17,.55),(.20,-.05)]
  cv2.fillPoly(L,[np.array([((x0+a*u)*16,(y0-b*u)*16) for a,b in pts]).round().astype(np.int32)],1.,cv2.LINE_AA,4);cv2.ellipse(L,(int(x0*16),int((y0-1.53*u)*16)),(max(6,int(.105*u*16)),max(8,int(.135*u*16))),0,0,360,1.,-1,cv2.LINE_AA,4);L*=np.clip(.55+.45*(y0-GY[:H//2,:W//2])/(1.1*u),.35,1)
  L=cv2.GaussianBlur(L,(0,0),max(.7,.03*u));g=cv2.GaussianBlur(L,(0,0),max(2,.16*s))*1.5+cv2.resize(cv2.GaussianBlur(cv2.resize(L,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),(0,0),max(1,.14*s)),(W//2,H//2))*1.6
  return np.clip(fr+cv2.resize(L,(W,H))[...,None]*al*np.array(hot,np.float32)*1.1+cv2.resize(g,(W,H))[...,None]*al*np.array(col,np.float32)*.75,0,255)
def sea(bg,K,rough,t,LT,deep=(30,15,4)):
  kx,ky,am,ph=waves(rough,t);o=np.empty_like(bg);HX,HY=np.empty((H,W),np.float32),np.empty((H,W),np.float32);LT=LT or [((0,0,-9),(0,0,0),0,0)]
  _sea(bg,K[1],*K[0],F,900.,kx,ky,am,ph,5,np.array([l[0] for l in LT],float),np.array([l[1] for l in LT],float),np.array([(l[2],l[3]) for l in LT],float),np.array(deep,float),o,HX,HY);return o,HX,HY
LAMP=(60,150,255);COOL=(255,232,200)
def spray(fr,t,a):
  """wind over the water"""
  if a<=0: return fr
  n=tex(N1,GX*.16+t*620,GY*2.3+np.sin(GX*.004+t)*9)*.6+tex(N2,GX*.10+t*900,GY*1.5+40)*.5;k=np.clip(n-1.05,0,1.4)*np.clip((GY-560)/160,0,1)*np.clip((1330-GY)/260,0,1);return fr+(k*a)[...,None]*np.array([190,168,140],np.float32)*.5
BGS={}
def s_hook(t):
  u=t if t<30 else t-T;K=lowcam(0,.30*u,3.3);bx,by=3.0,40.;z,sx,sy=surf(.10,t,bx,by);L=(bx-2.6,by-1.3,1.7)
  A,B=(-1.777,2.0),(.6,38.);fr_=13.81+1.5*u;d=np.array(B)-A;d/=np.linalg.norm(d);p=np.array(A)+d*fr_
  o,X,Y=sea(BGS['night'],K,.10,t+40,[(L,LAMP,2.6,1.2),((p[0],p[1],.9),COOL,1.7,1.1)]);o=decal(o,X,Y,A,B,steps_tex(fr_,1.55,fade=7.),(255,236,205))
  L=boat(o,K,bx,by,.42,z*.5,sx*.5,sy*.5,1.,t=t);x,y,_=pj(K,L);halo(o,x,y,17,(150,215,255),1.);o=glow(o,[x],[y],[1.3],LAMP,(200,235,255),2,3.);return being(o,K,(p[0],p[1],0),1.,COOL,(255,250,240))
TRK=dict(a=(35.644,32.853),b=(35.5925,32.8475),c=(35.575,32.8805))
_g=np.random.default_rng(4);NW=5200
WU,WO,WZ=_g.uniform(0,1,NW),_g.normal(0,1,NW),_g.uniform(.4,1.3,NW)
def wind(fr,P,t,al,tint,hot,n=NW,sp=.20):
  """air running down the western hills on to the lake, towards the east"""
  la0=32.795+WO[:n]*.050;u=(WU[:n]*3.1+t*sp*(.8+.4*WZ[:n]))%1
  for b,ab in ((0,1.),(.012,.7),(.024,.45),(.036,.25)):
    q=np.clip(u-b,0,1);lo=35.40+.245*q;f=np.clip((lo-35.50)/.1,0,1);la=la0*(1-.0)+.010*np.sin(q*7+WO[:n]*2)+.010*f;x,y,z=onto(P,lo,la,120*(1-f)+35);v=WZ[:n]*al*ab*np.clip(q*6,0,1)*np.clip((1-q)*6,0,1)*(z>50);fr=glow(fr,x,y,v*.8,tint,hot,1 if b==0 else 0,1.5)
  return fr
CK=P1([5.4,7.0,8.4,10.5,16.2],np.array([(35.587,32.815,44,80,0),(35.589,32.822,35,62,4),(35.600,32.835,26,44,10),(35.606,32.842,19.5,37,18),(35.600,32.847,16.0,34,26)]))
def s_wide(t):
  if 1:
    u=e(seg(t,4.2,6.12));c=(35.2+.385*u,31.6+1.215*u,560*(45/560)**u);fr,M=RI.ground(c);al=seg(t,4.3,4.6);x,y=px(M,35.585,32.81);halo(fr,x,y,30+50*u,(255,200,120),al*(1-.8*u))
    put2(fr,tag('Israel',46,NAVY,WH),*(lambda a,b:(a+10,b))(*px(M,34.95,32.1)),al*(1-seg(t,5.0,5.3)));put2(fr,tag('Mediterranean Sea',42,NAVY,WH),*(lambda a,b:(max(a,235),b))(*px(M,33.6,32.35)),al*(1-seg(t,4.9,5.2)));put2(fr,tag('Sea of Galilee',46,NAVY,GO),min(x+20,800),y+100+80*u,al*(1-seg(t,5.5,5.75)));return fr
def s_map(t):
  k=e(seg(t,5.88,6.12));return s_wide(t) if k<=0 else s_lake(t) if k>=1 else s_wide(t)*(1-k)+s_lake(t)*k
def s_lake(t):
  cam=tuple(float(v) for v in CK(t));n=e(seg(t,7.9,8.9));fr,P=ground3(cam,t,n,.86-.0*n);al=pl(t,6.2,8.3)
  if al>0:
    x,y,_=onto(P,35.59,32.80);put2(fr,tag('212 m below sea level',50,NAVY,GO),x,y,al);x,y,_=onto(P,35.70,32.86);put2(fr,tag('Golan Heights',40,NAVY,WH),min(x,860),max(y,590),al);x,y,_=onto(P,35.50,32.79);put2(fr,tag('Tiberias',40,NAVY,WH),max(x-40,150),y,al)
  if t>8.4:
    w=seg(t,10.9,11.8);fr=wind(fr,P,t,.85*w,(255,150,70),(255,225,190),3600,.24) if w>0 else fr
    k=e(seg(t,8.8,12.9))*.97;a,b=np.array(TRK['a']),np.array(TRK['b']);s=np.linspace(0,1,60);pp=a+(b-a)*s[:,None]+np.stack([s*0,.0035*np.sin(s*3.1)],1);x,y,_=onto(P,pp[:,0],pp[:,1],12);m=max(2,int(60*k));fr=line(fr,np.stack([x,y],1)[:m],(61,216,255),7,seg(t,8.7,9.0),.8);j=1.5*math.sin(t*9)*w;X,Y=x[m-1]+j,y[m-1]+j*.6;halo(fr,X,Y,30,(90,190,255),1.);halo(fr,X,Y,11,(225,245,255),1.);put2(fr,tag('the boat',42,NAVY,WH),X,Y-74,pl(t,9.3,12.7))
    al=pl(t,12.95,16.2);put2(fr,tag('3 to 4 miles',54,NAVY,GO),(x[0]+x[-1])/2,(y[0]+y[-1])/2+96,al)
  return fr
def s_come(t):
  """16.1: a light comes over the water; 20.05: Peter; 23.9: he sinks"""
  ro=.78 if t<23.9 else .78+.22*seg(t,23.9,24.8);p2=t>=20.05;q=t-20.05;K=lowcam(0,0 if not p2 else 1.2+.10*q,2.9 if not p2 else 2.6);bx,by=(-2.5,24.) if not p2 else (-4.3,19.5);z,sx,sy=surf(ro,t,bx,by);yaw=.62 if not p2 else .78;pi,rl=sx*math.cos(yaw)*.9,sy*.8;L=(bx-3.3*math.cos(yaw),by-3.3*math.sin(yaw),1.75+z)
  if not p2: fr_=3+max(0,t-16.1)*5.2;A,B=(7.2,68.),(2.0,24.)
  else: fr_=34.+min(q,1.2)*1.0;A,B=(8.6,54.),(2.9,18.)
  d=np.array(B,float)-A;d/=np.linalg.norm(d);p=np.array(A)+d*fr_;pz=surf(ro,t,*p)[0]*.55;LT=[(L,LAMP,2.2,1.2),((p[0],p[1],1.1),COOL,2.6,2.2)];pe=None
  if p2:
    PA,PB=np.array((-2.6,17.0)),np.array((2.2,18.4));pd=(PB-PA)/np.linalg.norm(PB-PA);w=min(3.15,max(0,q-.9)*1.12);pp=PA+pd*w;dn=e(seg(t,24.5,26.4))*1.22;out=seg(t,20.6,21.1);pe=(pp[0],pp[1],surf(ro,t,*pp)[0]*.5-dn);LT.append(((pp[0],pp[1],max(.25,1.-dn)),(70,170,255),1.5*out,1.5*out))
  o,X,Y=sea(BGS['dawn'],K,ro,t+40,LT);o=decal(o,X,Y,A,B,steps_tex(fr_,5.2 if not p2 else 1.6,fade=1.2 if not p2 else 4.),(255,236,205))
  if p2 and q>.9:
    tx=steps_tex(w,1.12,fade=4.);o=decal(o,X,Y,PA,PB,tx,(110,200,255),(160,205,255))
    if dn>0:
      r=np.hypot(X-pp[0],Y-pp[1]);s=0
      for i in range(4): a=t-24.5-.42*i;s=s+(np.exp(-((r-.4-1.35*a)/.13)**2)*math.exp(-a*.8) if a>0 else 0)
      o=o+(s*1.0+np.exp(-(r/.85)**2)*.75*seg(t,24.5,25.6))[...,None]*np.array([120,190,255],np.float32)
  def man(o):
    if pe is None: return o
    b=o.copy();b=being(b,K,pe,out,(60,160,255),(190,235,255))
    if pe[2]<0:                                                       # the part under the surface stays hidden
      _,yw,_=pj(K,np.array([pe[0],pe[1],0.]));m=np.clip((yw+6-GY)/10,0,1)[...,None];return b*m+(o+(b-o)*.22)*(1-m)
    return b
  L=boat(o,K,bx,by,yaw,z*.8,pi,rl,1.,t=t*1.15,crew=6 if not p2 or q<.75 else 5,row=not p2);x,y,_=pj(K,L);halo(o,x,y,20,(150,215,255),1.);o=glow(o,[x],[y],[1.3],LAMP,(200,235,255),2,3.)
  o=being(o,K,(p[0],p[1],pz),1.,COOL,(255,250,240));o=man(o);return spray(o,t,.55+.45*seg(t,23.9,24.8))
DK=P1([26.4,31.4],np.array([(35.560,32.812,21,26,-62),(35.566,32.812,17,24,-50)]))
def s_wind(t):
  fr,P=ground3(tuple(float(v) for v in DK(t)),t,.25,.72);fr=wind(fr,P,t,1.15,(255,160,80),(255,240,215),NW,.27);x,y,_=onto(P,35.495,32.825,500);put2(fr,tag('Mount Arbel',42,NAVY,WH),min(max(x,170),880),max(y-50,600),pl(t,27.2,31.2));return fr
GIN=(35.5262,32.8455);EK=P1([31.3,34.0,37.3,39.7],np.array([(35.560,32.845,17,40,-64),(35.533,32.846,6.4,42,-70),(35.5285,32.8455,4.2,46,-76),(35.5275,32.8455,3.2,50,-80)]))
def s_dry(t):
  dr=330*e(seg(t,35.3,37.3));fr,P=ground3(tuple(float(v) for v in EK(t)),t,0.,.78,dr);x,y,_=onto(P,35.5285,32.8452,3);al=seg(t,37.5,37.9);halo(fr,x,y,58+8*math.sin(t*6),(90,190,255),al);halo(fr,x,y,18,(225,245,255),al)
  a,b,_=onto(P,35.5215,32.8475,20);put2(fr,tag('Kibbutz Ginosar',42,NAVY,WH),min(max(a,230),850),max(b-30,590),pl(t,33.2,37.0))
  put2(fr,tag('something in the mud',46,NAVY,GO),x,y-112,al);return fr
PHS={}
def photo(t,a,b,k,cx=.5,z0=1.02,z1=.10,cy=.5):
  u=(t-a)/(b-a);I=PHS[k];h,w=I.shape[:2];z=max(H/h,W/w)*(z0+z1*u);M=np.array([[z,0,540-(cx+.03*u)*w*z],[0,z,930-h*cy*z]]);M[0,2]=min(0,max(W-w*z,M[0,2]));M[1,2]=min(0,max(H-h*z,M[1,2]));f=cv2.warpAffine(I,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT);return f*.95*(1-.66*np.clip((600-LI._y)/220,0,1)-.6*np.clip((LI._y-1200)/300,0,1))
def s_boat(t):
  if 'boat' in PHS: return photo(t,39.6,44.3,'boat') if t<44.1 else photo(t,43.9,47.9,'boat2' if 'boat2' in PHS else 'boat',z0=1.16,z1=-.10)
  return s_dry(39.6)*.4
FK=P1([47.6,49.2,51.6],np.array([(35.535,32.848,9,38,-20),(35.552,32.868,10,36,-8),(35.570,32.880,6.2,38,-4)]))
def s_up(t):
  fr,P=ground3(tuple(float(v) for v in FK(t)),t,0.,.80);Q=np.array([(35.5275,32.8455),(35.5330,32.8530),(35.5420,32.8610),(35.5520,32.8680),(35.5640,32.8745),(35.5745,32.8792)]);s=np.linspace(0,5,80);x,y,_=onto(P,P1(range(6),Q[:,0])(s),P1(range(6),Q[:,1])(s),14);n=max(2,int(80*e(seg(t,47.8,49.6))));fr=line(fr,np.stack([x,y],1)[:n],w=9)
  halo(fr,x[0],y[0],26,(120,215,255),1.);halo(fr,x[n-1],y[n-1],34,(140,225,255),1.);put2(fr,tag('Ginosar',44,NAVY,WH),max(150,min(930,x[0])),min(y[0]+70,1270),pl(t,47.7,50.2));put2(fr,tag('Capernaum',54,NAVY,GO),max(200,min(880,x[-1])),max(y[-1]-96,600),seg(t,49.0,49.3));return fr
def s_cap(t): return photo(t,49.8,51.8,'cap',cx=.46,z0=1.03,z1=.07)
def s_sun(t):
  u=t-51.4;K=lowcam(0,.5*u,3.3);bx,by=-1.2,33.;z,sx,sy=surf(.12,t,bx,by);S=(-3.2,900.,90.);o,X,Y=sea(BGS['sun'],K,.12,t+40,[(S,(120,200,255),60.,0)],(70,50,18))
  boat(o,K,bx,by,.35,z*.5,sx*.4,sy*.4,0.,(.55,.75,1.),(.42,.44,.52),0,t,False);x,y,_=pj(K,S);o=o+np.exp(-((GX-x)**2+(GY-y)**2)/(2*150.**2))[...,None]*np.array([90,170,255],np.float32)*.75+np.exp(-((GX-x)**2+(GY-y)**2)/(2*40.**2))[...,None]*np.array([190,240,255],np.float32)*1.1;return np.clip(o,0,255)
SEG=[(0,4.3,s_hook),(4.3,16.1,s_map),(16.1,20.05,s_come),(20.05,26.7,s_come),(26.7,31.35,s_wind),(31.35,39.7,s_dry),(39.7,44.1,s_boat),(44.1,47.8,s_boat),(47.8,49.85,s_up),(49.85,51.45,s_cap),(51.45,55.85,s_sun),(55.85,T+.01,s_hook)]
TI=[(0,4.3,'Jesus walked on *water.*|Right *here*','לפי הברית החדשה, ישו הלך על המים. כאן.'),(4.35,6.15,'The Sea of *Galilee*','זו הכינרת.'),(6.15,8.35,'The *lowest* freshwater|lake on Earth','אגם המים המתוקים הנמוך בעולם.'),(8.4,11.0,'At night, his friends|row *across*','לילה. החברים שלו חותרים לצד השני.'),(11.0,12.9,'The wind turns|*against* them','והרוח מתחילה לנשוב נגדם.'),(12.9,16.1,'*3* *to* *4* miles out,|they\'re *stuck*','כ-5 קילומטר מהחוף, הם נתקעים.'),
 (16.1,20.05,'Just before dawn,|someone comes *on* *foot*','רגע לפני הזריחה מישהו מגיע. ברגל.'),(20.05,23.9,'Peter climbs out.|He walks *too*','פטרוס יוצא אליו. ולרגע, גם הוא הולך.'),(23.9,26.7,'Then he starts|to *sink*','ואז הוא מרגיש את הרוח, ומתחיל לשקוע.'),(26.7,31.35,'That wind is *real.*|Almost no *warning*','הרוח הזאת אמיתית. היא יורדת מההרים פתאום.'),
 (31.35,34.0,'One part you can see|with *your* own *eyes*','ויש חלק אחד שאפשר לראות בעיניים.'),(34.0,37.2,'*1986.* A drought|pulls the lake back','1986. הבצורת מרחיקה את המים.'),(37.2,39.7,'Two brothers see|*wood* in the mud','ושני אחים רואים עץ בתוך הבוץ.'),(39.7,44.1,'A fishing boat,|*2,000* years old','סירת דיג בת 2,000 שנה, בערך מתקופת ישו.'),(44.1,47.8,'See it at Kibbutz|*Ginosar*','לא יודעים מי הפליג בה. היא כאן, בגינוסר.'),
 (47.8,51.45,'Up the shore:|*Capernaum*','ובהמשך החוף: כפר נחום, לשם הם חתרו.'),(51.45,53.5,"I'm Jewish. This|isn't *my* *book*",'אני יהודי. זה לא הספר שלי.'),(53.5,55.85,"But it's my country.|You're *invited*",'אבל זאת המדינה שלי, ואתם מוזמנים.'),(55.85,58.9,'Which place from|your *Bible* is next?','על איזה מקום מהספר שלכם הסרטון הבא?')]
SC=[(0,4.3,'Matthew 14, Mark 6, John 6. Drawing on the real hills'),(4.35,8.35,'Map: Sentinel-2, 2025. Hills drawn steeper'),(8.4,16.1,'John 6:19. The route is a drawing'),(16.1,20.05,'Matthew 14:25'),(20.05,26.7,'Matthew 14:29 to 30'),(26.7,31.35,'seetheholyland.net. The wind is a drawing'),(31.35,34.,'Lake level: a drawing'),(34.,39.7,'Found by Moshe and Yuval Lufan, 1986'),(39.7,44.1,'Carbon dating: 40 BC, give or take 80 years'),(44.1,47.8,'Yigal Allon Center, Ginosar. Photo: B. Werner'),(47.8,49.85,'John 6:17'),(49.85,51.45,'Capernaum today. The synagogue was built later')]
def prep():
  BGS['night']=backdrop(0,35.60,32.835,-72);BGS['dawn']=backdrop(1,35.585,32.84,88);BGS['sun']=backdrop(2,35.545,32.84,86)
  for k,f in (('boat','nt_boat'),('boat2','nt_boat2'),('cap','nt_capernaum')):
    if os.path.exists(f'{R0}/photos/{f}.jpg'): PHS[k]=cv2.imread(f'{R0}/photos/{f}.jpg').astype(np.float32)
def base(t):
  for a,b,f in SEG:
    if a<=t<b: return np.clip(f(t),0,255).astype(np.float32)
def frame(t):
  t=t%T if t>=0 else t+T;fr=base(t)
  for a,_,_ in SEG[1:]:
    if a<=t<a+.27: k=(t-a)/.27;fr=base(a-1/30)*(1-e(k))+fr*e(k)
  fr=fr*(1-.34*np.clip((560-LI._y)/130,0,1)-.15*np.clip((LI._y-1250)/200,0,1));fr=np.clip(fr,0,255).astype(np.uint8)
  for a0,b0,s,he in TI:
    if a0<=t<b0: al=min(1 if a0==0 else seg(t,a0,a0+.15),1-seg(t,b0-.12,b0));fr=title(fr,s,350,124,al);put(fr,ST.hetag(he),540,1370,al)
  if t<4.3: put(fr,tag('According to the New Testament',46,NAVY,WH),540,522,1-seg(t,4.15,4.3))
  for a0,b0,s in SC:
    if a0<=t<b0: put(fr,tag(s,36,(8,14,32,150),WH),540,1480,1 if a0==0 else seg(t,a0,a0+.2))
  if 55.9<t<58.9: put(fr,tag('Follow @noamroz__',54,GO,(8,14,32,255)),540,1485,pl(t,56.2,58.9))
  return fr
def full(i):
  N=int(T*30);fr=frame(i/30);X=9
  if i>=N-X: a=(i-(N-X)+1)/(X+1);fr=cv2.addWeighted(fr,1-a,frame(0),a,0)
  return fr
if __name__=='__main__':
  prep()
  if mode=='still':
    TS=[float(x) for x in sys.argv[2].split(',')]
    with Pool(4) as p: A=[cv2.resize(x,(432,768),interpolation=cv2.INTER_AREA) for x in p.map(frame,TS,1)]
    n=5;A+=[A[0]*0]*((-len(A))%n);cv2.imwrite(D+'gw_still.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]))
  elif mode=='one': cv2.imwrite(D+'gw_one.jpg',frame(float(sys.argv[2])),[1,93])
  elif mode=='cover': cv2.imwrite(D+'jesus_water_cover.jpg',frame(1.2),[1,93])
  else:
    a0,a1,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
    wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-c:v','libx264','-crf','20','-maxrate','9M','-bufsize','18M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',o],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for fr in p.imap(full,range(a0,a1),4): wr.stdin.write(fr.tobytes())
    wr.stdin.close();wr.wait()
