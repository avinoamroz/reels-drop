"""Acre: the small city that stopped Napoleon, and the Crusader town under it (1 Jan 2027). Engine: citykit.py, jericho.py.
Ground: city_ground.py acre S/XB/2025/4/S2C_36SXB_20250419_0_L2A/ 684000 3662000 1700 2400 15
acre.py still t1,t2 | cover | full OUT"""
from citykit import *
T=VO['acre']['T'];L=[l[0]-.08 for l in VO['acre']['lines']];rng=np.random.default_rng
AC=(35.0735,32.9235);TE=load('acre',684000,3662000,(35.083,32.928),170,1700,exag=2.5,water=lambda R,h:(R[...,2]<420)&(R.mean(-1)<520)&(h<12),gain=4200)
q_=lambda p:np.array([((x-335)*3.,(290-y)*3.) for x,y in p])                     # picture of the real old city, 3 m a pixel
TOWN=q_([(262,185),(310,186),(362,178),(420,168),(465,165),(458,215),(440,260),(425,295),(396,300),(372,318),(345,345),(358,385),(360,400),(300,402),(250,394),(215,390),(222,340),(232,275),(240,230)])
LAND=q_([(262,185),(285,100),(320,0),(400,-260),(560,-700),(1900,-700),(1900,1300),(1300,1000),(800,560),(600,390),(540,350),(470,308),(425,295),(440,260),(465,165)])
# ---------------------------------------------------------------- the ground picture, 2 m a pixel
S0=2000;PX=2.;g2=lambda p:np.stack([(p[:,0]+S0)/PX,(S0-p[:,1])/PX],1).round().astype(np.int32)
LM=np.zeros((2000,2000),np.uint8);cv2.fillPoly(LM,[g2(TOWN)],255);cv2.fillPoly(LM,[g2(LAND)],255);TM=np.zeros_like(LM);cv2.fillPoly(TM,[g2(TOWN)],255)
DL=cv2.GaussianBlur(cv2.distanceTransform(LM,cv2.DIST_L2,5)*PX,(0,0),2);DW=cv2.GaussianBlur(cv2.distanceTransform(255-LM,cv2.DIST_L2,5)*PX,(0,0),2);TMf=cv2.GaussianBlur(TM.astype(np.float32)/255,(0,0),1.)
def at(M,X,Y): return cv2.remap(M,((X+S0)/PX).astype(np.float32),((S0-Y)/PX).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
# ---------------------------------------------------------------- walls, towers, houses
def build():
  g=rng(3);c,s,y,k=[],[],[],[]
  n=len(TOWN)
  for i in range(n):
    a,b=TOWN[i],TOWN[(i+1)%n];land=i<7;d=b-a;l=np.hypot(*d);yaw=math.atan2(-d[0],d[1]);m=max(1,int(l/16));h=7.5 if land else 4.5
    for j in range(m):
      p=a+d*(j+.5)/m;c.append((*p,0));s.append((3.2 if land else 2.2,l/m/2*1.02,h));y.append(yaw);k.append(0)
      for v in (-.5,.5)[: 2 if land else 0]: c.append((*(p+d/l*v*l/m*.5),2*h));s.append((3.,l/m*.16,1.3));y.append(yaw);k.append(0)
    if land or i%3==0: c.append((*a,0));s.append((9,9,10 if land else 7));y.append(yaw);k.append(0)
  w=len(c);P=[];tries=0;mn,mx=TOWN.min(0),TOWN.max(0)
  for big,(x,yy,a,b,h) in ((1,(-60,190,34,26,11)),(1,(-95,120,24,24,9)),(1,(-10,-210,38,30,8))): P.append((x,yy,max(a,b)*1.15));c.append((x,yy,0));s.append((a,b,h));y.append(.1);k.append(2)
  while len(P)<330 and tries<40000:
    tries+=1;x,yy=g.uniform(mn[0],mx[0]),g.uniform(mn[1],mx[1]);r=g.uniform(8.5,13.5)
    if cv2.pointPolygonTest(TOWN.astype(np.float32),(x,yy),True)<r+5: continue
    if any((x-u)**2+(yy-v)**2<(r*.92+t*.92)**2 for u,v,t in P): continue
    P.append((x,yy,r));c.append((x,yy,0));s.append((r*g.uniform(.72,.9),r*g.uniform(.72,.9),g.uniform(3,7.5)));y.append(g.uniform(-.5,.5));k.append(1)
  c,s,y,k=map(np.array,(c,s,y,k));col=np.array([150,188,214],np.float32)*g.uniform(.55,.95,(len(c),1)).astype(np.float32)*np.where(k==0,1.1,.72)[:,None].astype(np.float32);return c.astype(float),s.astype(float),y.astype(float),k,col
BC,BS,BY,BK,BCOL=build();_g=rng(9);HI=np.nonzero(BK>0)[0];WIN=_g.uniform(0,1,(len(HI),4))
# the army: every light walks from the camp to a place at the foot of the land wall
NA=3400;_wl=[(TOWN[i],TOWN[i+1]) for i in range(1,7)];_w=_g.integers(0,6,NA);_u=_g.uniform(0,1,NA);AE=np.array([_wl[i][0]+(_wl[i][1]-_wl[i][0])*u for i,u in zip(_w,_u)])
_n=np.array([[(b-a)[1]*-1,(b-a)[0]]/np.hypot(*(b-a))*1. for a,b in _wl]);_n=np.array([v if at(TMf,np.array([[(a+b)[0]/2+v[0]*40]]),np.array([[(a+b)[1]/2+v[1]*40]]))[0,0]<.5 else -v for v,(a,b) in zip(_n,_wl)])[_w];AE=AE+_n*(13+_g.gamma(1.2,7,NA))[:,None]
_th=_g.uniform(-.10,1.25,NA);_r=_g.uniform(620,1500,NA);AS=np.stack([60+_r*np.cos(_th),90+_r*np.sin(_th)],1);AU,AV,AZ,AO=_g.uniform(0,1,NA),_g.uniform(.8,1.25,NA),_g.uniform(.5,1.35,NA),_g.normal(0,1,NA)
def cam(a,r,z,at_=(20,0,0),f=1330.): return camera((at_[0]+r*math.cos(a),at_[1]+r*math.sin(a),z),at_,f)
def army(fr,K,t,al=1.,back=0.):
  if al<=0: return fr
  q=(AU+t*.085*AV)%1;q=q*(1-back)**1.0 if back else q
  for b,a in ((0,1.),(.012,.55),(.024,.3)):
    p=np.clip(q-b,0,1)**.85;X=AS[:,0]*(1-p)+AE[:,0]*p+AO*26*np.sin(p*math.pi)*(1-p);Y=AS[:,1]*(1-p)+AE[:,1]*p+AO*20*np.sin(p*5)*(1-p);ok=(at(LM.astype(np.float32),X[None],Y[None])[0]>128)&(at(TMf,X[None],Y[None])[0]<.4)
    x,y,z=pj(K,np.stack([X,Y,X*0+2.5],1));v=AZ*a*al*np.minimum(1,(1-q)*22)*np.minimum(1,q*8)*ok*(z>1)*(1+1.1*np.exp(-((1-q)/.05)**2));fr=glow(fr,x,y,v,(25,110,255),(170,225,255),1 if a==1 else 0,2.0 if a==1 else .5)
  return fr
def ship(fr,K,x,y,yaw,z,hot,t,al=1.):
  """a sailing ship: hull, three masts with sails, lanterns"""
  c,s=math.cos(yaw),math.sin(yaw);w=lambda a,b,h:(x+a*z*c-b*z*s,y+a*z*s+b*z*c,h*z);B=[(w(0,0,0),(15,4,2.6)),(w(-12,0,4),(4,3.6,1.6)),(w(14,0,2),(4,2.6,1.3))];cc=np.array([b[0] for b in B]);ss=np.array([b[1] for b in B])*z;boxes(fr,K,cc,ss,np.full(3,yaw),np.full((3,3),(62,84,112),np.float32),None,np.array([.3,-.6,.7]),.45)
  for a,h in ((-9,22),(1,27),(10,21)):
    for k,(z0,z1,b) in enumerate(((7,.52*h,6.6),(.55*h,.80*h,5.0),(.83*h,h,3.2))):
      q=np.array([w(a+.6*math.sin(t+a),-b,z0),w(a+.6*math.sin(t+a),b,z0),w(a,b*.8,z1),w(a,-b*.8,z1)]);X,Y,Z=pj(K,q)
      if Z.min()>1: cv2.fillConvexPoly(fr,(np.stack([X,Y],1)*16).round().astype(np.int32),tuple(float(v) for v in np.array([168,178,186])*(.55+.12*k)),cv2.LINE_AA,4)
  p=np.array([w(-15,0,8),w(0,4.5,4),w(0,-4.5,4),w(16,0,6),w(8,-4,4),w(-8,-4,4)]);X,Y,Z=pj(K,p);return glow(fr,X,Y,np.full(6,1.25*al),*(((255,150,40),(255,235,190)) if hot<.5 else ((25,110,255),(170,225,255))),2,2.6)
def under(X,Y,t,lift):
  """what is below the streets: vaulted halls, seen from above"""
  u,v=X/30.,Y/30.;fu,fv=np.abs(u-np.round(u)),np.abs(v-np.round(v));pil=np.exp(-((np.hypot(fu,fv))/.17)**4);rib=np.exp(-(np.minimum(np.abs(np.abs(u-np.floor(u)-.5)-np.abs(v-np.floor(v)-.5)),9)/.05)**2);l=.55+.45*np.cos(u*2*math.pi*.5+1)*np.cos(v*math.pi+.4)
  b=(.24+.9*l*(1-pil*.55)+.35*rib)*(.9+.10*tex(SAND,X*6,Y*6));return b[...,None]*np.array([44,112,196],np.float32)
def s_town(t,K,al=1.,back=0.,lift=0.,guns=None,ships=True,br=1.,tun=0.):
  d=rays(K);Pt,k,hit=plane(K,d);X,Y=Pt[...,0],Pt[...,1];dl,dw,tm=at(DL,X,Y),at(DW,X,Y),at(TMf,X,Y);fa=np.clip(1.22-np.hypot(X,Y)/1900,.15,1)*hit
  n=tex(SAND,X*.9,Y*.9)*.5+tex(SAND,X*.13,Y*.13)*.8;land=np.array([58,62,62],np.float32)*(1+.13*n)[...,None];east=np.exp(-np.maximum(0,-dl+0)/1)*np.clip(1-np.hypot(X-330,Y-240)/760,0,1);land=land+(east*al*(1-back)*(1-tm))[...,None]*np.array([10,44,96],np.float32)
  wv=(1-np.abs(tex(N1,X*.55+t*7,Y*.55+t*4)*.5+tex(N2,X*.7-t*6,Y*.7+t*6)*.5)).clip(0,1)**5;deep=np.clip(dw/260,0,1)[...,None]
  sea=np.array([120,76,26],np.float32)*(1-deep)+np.array([76,38,12],np.float32)*deep+wv[...,None]*np.array([96,74,40],np.float32)*.6+np.exp(-((dw-5-3*np.sin(t*1.6+X/40))/6)**2)[...,None]*np.array([120,118,96],np.float32)*.7
  wt=np.clip((dw-.5)/3,0,1)[...,None];fr=land*(1-wt)+sea*wt;st=np.array([78,100,120],np.float32)*(.8+.1*n)[...,None];fr=fr*(1-tm[...,None])+st*tm[...,None]
  if lift>0: fr=fr*(1-tm[...,None]*min(1,lift*1.6))+under(X,Y,t,lift)*tm[...,None]*min(1,lift*1.6)
  fr=(fr*fa[...,None]*br).astype(np.float32)
  c=BC.copy();o=np.clip(lift*1.9-(np.hypot(c[:,0],c[:,1])/330)*.9,0,1);rise=(o**2*(3-2*o))*330;h=BK>0;c[h,2]+=rise[h];ok=~h|(rise<300);moon=np.array([.45,-.55,.7]);moon/=np.linalg.norm(moon);col=BCOL.copy()
  lp=lambda m,nn:al*(1-back)*np.clip(nn[...,0]*.8+nn[...,1]*.5,0,1)*.9*np.clip(1-np.hypot(m[...,0]-330,m[...,1]-240)/560,0,1)*(m[...,2]<30)
  fd=(1-np.clip(rise/300,0,1))[:,None];boxes(fr,K,c[ok],BS[ok]*np.where(h[ok],1,1)[:,None]*np.clip(fd[ok]*3,.02,1),BY[ok],(col*(.35+.65*fd))[ok]*br,None,moon,.26,lamp=lp)
  x,y,z=pj(K,np.c_[c[HI,0]+(WIN[:,0]-.5)*9,c[HI,1]+(WIN[:,1]-.5)*9-4,c[HI,2]+BS[HI,2]*1.5]);fr=glow(fr,x,y,(.8+.7*WIN[:,2])*(z>1)*np.clip(1-rise[HI]/260,0,1)*br,(40,140,255),(170,225,255),1,1.8)
  fr=army(fr,K,t,al,back)
  if ships:
    for i,(sx,sy,w_,z) in enumerate(((-90,-330,.5,2.0),(430,-330,2.6,2.0))): fr=ship(fr,K,sx+4*math.sin(t*.7+i),sy,w_,z,0,t)
  if guns: fr=guns(fr,K,t)
  if tun>0:
    p=q_([(226,377),(250,380),(285,372),(320,368)]);s=np.linspace(0,1,60);f=P1([0,.35,.7,1],p)(s*tun);a,b,_=pj(K,np.c_[f,f[:,:1]*0+.5]);fr=line(fr,np.stack([a,b],1),(255,225,120),14,1,1.6);halo(fr,a[-1],b[-1],50,(255,230,150),.9)
  return np.clip(fr,0,255)
# cannon balls from the walls into the camp
CB=[(wd('acre','pointed')+.15+.17*i,TOWN[1+(i*2)%5]*(.5)+TOWN[2+(i*2)%5]*.5,np.array([rng(i).uniform(430,760),rng(i+50).uniform(60,520)])) for i in range(13)]
def guns(fr,K,t):
  for t0,a,b in CB:
    u=(t-t0)/.75
    if 0<=u<.22: x,y,_=pj(K,np.array([[a[0],a[1],20.]]));halo(fr,x[0],y[0],150*(1-u*3),(150,220,255),1.)
    if 0<=u<1:
      s=np.linspace(max(0,u-.14),u,14);p=a[None]+(b-a)[None]*s[:,None];x,y,_=pj(K,np.c_[p,20*(1-s)+s*(1-s)*420]);fr=line(fr,np.stack([x,y],1),(150,225,255),8,1,1.3)
    if 1<=u<1.7: x,y,_=pj(K,np.array([[b[0],b[1],4.]]));halo(fr,x[0],y[0],110*(1-(u-1)/.7)+14,(70,170,255),.8-.8*(u-1)/.7)
  return fr
def s_hook(t):
  tt=t if t<20 else t-T;K=cam(-.30+.026*tt,900-14*tt,430-4*tt,(190,40,0));return s_town(tt,K)*SHADE
def s_sea(t):
  u=t-L[4];K=cam(-1.12+.05*u,1150-10*u,520-6*u,(190,-60,0));g=seg(t,L[5]-.1,L[5]+.5);t2=wd('acre','pointed')
  fr=s_town(t,K,.5,0,guns=guns if t>t2 else None);k=e(seg(t,L[4],L[5]+.3))
  for i in range(3): fr=ship(fr,K,60+120*i-60*(1-k),-400-50*i-230*(1-k),1.9,1.5,1-g,t)
  if t<t2: 
    x,y,_=pj(K,np.array([[180.,-450,62]]));put2(fr,tag('his guns' if g<.5 else 'now British',46,NAVY,GO if g<.5 else WH),x[0],y[0]-40,pl(t,L[4]+.3,t2))
  return fr*SHADE
def s_quit(t):
  u=t-L[7];K=cam(-.34-.05*u,1010,455,(200,50,0));b=e(seg(t,L[7]+.1,L[8]-.1));fr=s_town(t,K,1-.75*b,b);put2(fr,tag('62 days',64,NAVY,GO),780,1230,pl(t,L[7]+.4,L[8]));return fr*SHADE
def s_lift(t):
  u=seg(t,L[8],L[9]+.2);K=cam(-.45+.20*e(u),980-420*e(u),470+80*e(u),(150-170*e(u),40-50*e(u),0));return s_town(t,K,.25*(1-u),.9,lift=e(seg(t,L[8]+.45,L[9]+.1)),ships=True)*SHADE
# ---------------------------------------------------------------- the hall: pillars and arches
def hall():
  g=rng(6);c,s,y,col=[],[],[],[];B=7.;pp=[(x*B,yy*B) for x in (-1.5,-.5,.5,1.5) for yy in range(0,11)]
  for x,yy in pp:
    for r in range(8):
      for a in range(4): an=a*math.pi/2+math.pi/4;c.append((x+.52*math.cos(an),yy+.52*math.sin(an),r*.42));s.append((.5*g.uniform(.97,1.02),.5*g.uniform(.97,1.02),.20));y.append(0.);col.append(g.uniform(.78,1.05))
    c.append((x,yy,3.36));s.append((1.3,1.3,.16));y.append(0.);col.append(1.05)
  N=25
  for x,yy in pp:
    for dx,dy in ((1,0),(0,1)):
      if (x+dx*B)>1.6*B or yy+dy*B>10*B: continue
      for i in range(N):
        a=math.pi*(i+.5)/N;R=B/2;o=R-R*math.cos(a);h=3.5+2.9*math.sin(a)**.9;w=math.pi*R/N*.8;c.append((x+dx*o,yy+dy*o,h-.34));s.append((w*.5+.10 if dx else .40,w*.5+.10 if dy else .40,.26+.16*abs(math.cos(a))));y.append(0.);col.append(g.uniform(.75,1.02))
  return np.array(c,float),np.array(s,float),np.array(y),np.array(col,np.float32)[:,None]*np.array([92,150,204],np.float32)
HL=hall()
def s_hall(t):
  u=(t-L[9])/(L[10]-L[9]);K=camera((.3+.5*u,-5.5+15*u,1.9),(0-.3*u,20+15*u,2.7),1050.);d=rays(K);F,kf,hf=plane(K,d,2,0.);R,kr,hr=plane(K,d,2,6.9);dist=np.where(hf,kf,np.where(hr,kr,400));P_=np.where(hf[...,None],F,R);X,Y=P_[...,0],P_[...,1]
  b=stone(X,Y,1.1,1.5,.05);lamp=.25+.95*np.exp(-((X-np.round((X-3.5)/7)*7-3.5)**2+(Y-np.round((Y-3.5)/7)*7-3.5)**2)/7.5);fog=np.exp(-dist/46);fr=(b*lamp*np.where(hf,1,.62)*fog)[...,None]*np.array([70,138,205],np.float32);fr=fr.astype(np.float32)
  c,s,y,col=HL;k=c[:,1]>K[0][1]+np.where(c[:,2]>3.3,3.2,1.6);fg=np.exp(-np.hypot(c[:,0]-K[0][0],c[:,1]-K[0][1])/46)[:,None]
  lp=lambda m,nn:.62*sum(np.clip(-(nn[...,0]*(m[...,0]-lx)+nn[...,1]*(m[...,1]-ly)+nn[...,2]*(m[...,2]-.5)),0,9)/(.9+.30*((m[...,0]-lx)**2+(m[...,1]-ly)**2+(m[...,2]-.5)**2)) for lx,ly in [(a,bb*7+3.5) for a in (-7,0,7) for bb in range(0,10,2)])
  boxes(fr,K,c[k],s[k],y[k],(col*fg)[k],None,np.array([0,-.4,.9]),.20,lamp=lp);lx=[(a,bb*7+3.5,.35) for a in (-7,7) for bb in range(0,10)];x,yy,z=pj(K,np.array(lx,float));ok=(z>2);fr=glow(fr,x,yy,ok*1.1*np.exp(-z/60),(30,120,255),(190,235,255),2,2.4)
  return np.clip(fr*(1+GR*.03),0,255)*SHADE
def s_plan(t):
  u=seg(t,L[10],L[10]+2.6);K=cam(-.25+.1*u,500-110*u,500-60*u,(-20-60*u,-10-170*u,0));tn=e(seg(t,L[10]+.3,L[10]+2.1));fr=s_town(t,K,0,.9,lift=1.,ships=False,br=.8,tun=tn);put2(fr,tag('150 m',60,NAVY,GO),640,760,pl(t,L[10]+1.1,L[10]+2.6));return fr*SHADE
TN0=L[10]+2.5
def s_tunnel(t):
  u=t-TN0;y0=u*6.5;y,x=PXY;wob=.05*math.sin(u*3.1);a,b=(x-540-20*math.sin(u*.8))/880,(y-905)/880;dx,dz=a,-b;r=1.62;rr=np.sqrt(dx*dx+dz*dz)+1e-5;cx,cz=.10*math.sin(u*1.1),.05+wob
  B=dx*cx+dz*cz;k=(-B+np.sqrt(np.maximum(B*B-rr*rr*(cx*cx+cz*cz-r*r),0)))/(rr*rr);zf=-1.0;kf=np.where(dz<-1e-4,(zf-cz)/np.minimum(dz,-1e-4),1e9);fl=kf<k;k=np.minimum(k,kf);Y=y0+k;X=cx+dx*k;Z=cz+dz*k;an=np.arctan2(X,Z)*r
  px_=k/880;w=stone(Y,an+40,.42,.82,.03,px_);f=stone(X+20,Y,.55,1.3,.03,px_);wet=np.exp(-((np.abs(X)-1.02)/.13)**2)*fl
  ph=(Y-2.5)/6.;dl=(ph-np.round(ph))*6;lamp=.18+1.25*np.exp(-(dl**2+((np.abs(X)-1.1)**2+(Z+.75)**2)*1.1)/1.5)+.35*np.exp(-dl**2/5);fog=np.exp(-k/21);v=np.where(fl,f*.72,w)*lamp*fog
  fr=v[...,None]*np.array([72,142,212],np.float32)+(wet*fog*(.5+.5*np.sin(Y*9+t*6))*lamp)[...,None]*np.array([90,120,130],np.float32)
  n=np.arange(math.ceil((y0-2.5)/6+.12),math.ceil((y0-2.5)/6)+8);kk=n*6+2.5-y0
  for s_ in (-1,1): fr=glow(fr,540+20*math.sin(u*.8)+880*(s_*1.15-cx)/kk,905-880*(-.78-cz)/kk,1.3*np.exp(-kk/25),(30,125,255),(190,235,255),2,2.4)
  halo(fr,540+20*math.sin(u*.8),905,90,(255,215,150),.9)
  return np.clip(fr*(1+GR*.02),0,255)*SHADE
def s_acre(t):
  u=seg(t,L[1],L[3]);cm=(35.0735+.003*(1-u),32.9235+.004*(1-u),9.5-5.1*e(u),44+8*u,20-16*u);fr,P=J.ground3(cm,None,t,1.0);return J.city(fr,P,t,.7)
def s_today(t):
  u=seg(t,L[12],L[13]);cm=(35.0765,32.9245,4.0+1.6*u,47-3*u,330+24*u);fr,P=J.ground3(cm,None,t,.62);fr=J.city(fr,P,t,1.3*seg(t,L[12],L[12]+.9),2);put2(fr,tag('52,885 people, 2024',46,NAVY,WH),540,1255,pl(t,L[12]+.5,L[13]));return fr
RT=[(31.25,30.06),(31.85,30.6),(32.6,31.0),(33.8,31.12),(34.3,31.35),(34.62,31.75),(34.78,32.08),(34.90,32.5),(34.98,32.80),(35.076,32.928)];MS=Stream(RT,2600,5,.07,.03,1,.13);ML=Stream(RT,2600,6,.02,.01,1,.13)
def s_march(t):
  u=e(seg(t,L[3]+1.0,L[4]));c=(33.25+1.45*u,31.45+.85*u,600-330*u);fr,M=RI.ground(c);age=(t-L[3]);f=seg(t,L[3]+.1,L[4]-.5)
  X,Y=px(M,MS.x,MS.y);n=max(2,int(400*f));fr=line(fr,np.stack([X,Y],1)[:n],(40,150,255),5,.8,1.);fr=LI.light(fr,M,[(MS,t,1.,age*2.2)],[(35.076,32.928,16,.9)],(25,110,255)).astype(np.float32);halo(fr,X[n-1],Y[n-1],60,(120,210,255),1.)
  for s_,lo,la,dx,dy,t0 in (('Cairo',31.25,30.06,90,-62,L[3]+.2),('Gaza',34.46,31.5,110,40,L[3]+2.0),('Jaffa',34.75,32.05,-110,0,L[3]+2.9),('Acre',35.076,32.928,-20,-66,L[3]+.5)):
    x,y=px(M,lo,la)
    if -50<x<W+50: put2(fr,tag(s_,46,NAVY,GO if s_=='Acre' else WH),min(max(x+dx,110),W-110),y+dy,pl(t,t0,L[4]))
  put2(fr,tag('13,000 soldiers',52,NAVY,GO),300,760,pl(t,wd('acre','thirteen')-.1,L[4]));return fr
def s_map(t): u=(t-L[13])/(L[14]-L[13]);return J.s_map(37.3+(t-L[13])*1.25)
TI=cards('acre',T,[(0,0,'*1* small city|stopped *Napoleon*','עיר קטנה אחת עצרה את נפוליאון.'),(1,1,'This is *Acre*','זאת עכו.'),(2,2,'*5,000* years,|one tiny coast','5,000 שנה על פיסת חוף קטנה.'),(3,3,'*1799:* he marched|here from *Egypt*','1799. הוא צעד לכאן ממצרים.'),(4,4,'His heavy *guns*|came by *sea*','התותחים הכבדים שלו הגיעו בים.'),(5,5,'The British navy|*grabbed* them','הצי הבריטי תפס אותם.'),(6,6,'And pointed them|*right* *back* at him','וכיוון אותם בחזרה אליו.'),(7,7,'Two months later,|he *gave* *up*','אחרי חודשיים הוא ויתר.'),(8,8,'The real surprise?|Under your *feet*','ההפתעה האמיתית? מתחת לרגליים.'),(9,9,'A whole *Crusader*|town, still there','עיר צלבנית שלמה, עדיין שם.'),(10,10,'A Templar *tunnel*|down to the port','מנהרה של הטמפלרים עד הנמל.'),(11,11,'Nobody knew|until *1994*','גילו אותה רק ב-1994.'),(12,12,'*Jews* and *Arabs* live|here side by side','יהודים וערבים חיים כאן זה לצד זה.'),(13,13,'Which city next?|Write its *name*','איזו עיר הבאה? כתבו את השם שלה.'),(14,14,'Now, here he|comes *again*','ועכשיו, הנה הוא שוב מגיע.')])
TI[11]=(*TI[11][:2],'It was only found|in *1994*',TI[11][3])
SC=[(0,L[1],'Siege of Acre, 1799. The scene is a drawing.'),(L[1],L[3],'Settled since about 3000 BC'),(L[3],L[4],'PBS, Napoleon'),(L[4],L[7],'Captain Sidney Smith, Royal Navy, 1799'),(L[7],L[8],'20 March to 21 May 1799'),(L[8],L[10],'UNESCO World Heritage, 2001'),(L[10],L[12],'Old Acre Development Company'),(L[12],L[13],'Israel CBS, 2024')]
SEG=[(0,L[1],s_hook),(L[1],L[3],s_acre),(L[3],L[4],s_march),(L[4],L[7],s_sea),(L[7],L[8],s_quit),(L[8],L[9],s_lift),(L[9],L[10],s_hall),(L[10],TN0,s_plan),(TN0,L[12],s_tunnel),(L[12],L[13],s_today),(L[13],L[14],s_map),(L[14],T+.01,s_hook)]
if __name__=='__main__': run('acre',T,SEG,TI,SC,fol=(L[13]+1.6,L[14]-.05))
