"""10 million butterflies over Israel, March 2019 (2 Jan 2027). Engine: lights.py. Real wings: photo by Tim Bekaert, public domain.
/tmp/li: wide.jpg med_b.jpg lev_b.jpg bf_open.jpg bf_cut.npy bf_haifa.jpg   butterflies.py still t,t | cover | full A B OUT.mp4
Flight roads and the number of lights are a drawing."""
import sys,os,math,json,subprocess
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import numpy as np,cv2
from multiprocessing import Pool
from scipy.interpolate import PchipInterpolator as P1
import lights as LI
from lights import D,W,H,FY,C,e,seg,view,px,Stream,tag,put,title,NAVY,GO,WH
mode=sys.argv[1] if len(sys.argv)>1 else '';T=43.5;OR=(30,125,255)
# ---- ground
def pyr(f,p,lo,la,ed):
  B=cv2.imread(D+f);h,w=B.shape[:2];y,x=np.mgrid[0:h,0:w].astype(np.float32);F=np.clip(np.minimum.reduce([x,w-1-x,y,h-1-y])/ed,0,1)
  if f[0]=='l': F*=np.clip(((la-np.arange(h)/p)-31.80)/.28,0,1)[:,None].astype(np.float32)
  return [(cv2.resize(B,None,fx=1/d,fy=1/d,interpolation=3),cv2.resize(F,None,fx=1/d,fy=1/d,interpolation=3),p/d) for d in (1,2,4)],lo,la
LAY=[pyr('med_b.jpg',600,30.95,34.35,110),pyr('lev_b.jpg',900,34.2,34.7,160)]
def land(c):
  M=view(c);d=40;a=cv2.warpAffine(LI.IM,np.array([[M[0]/d,0,540+(-30-M[2])*M[0]],[0,M[1]/d,FY-(72-M[3])*M[1]]]),(W,H),flags=3 if M[1]/d<.7 else 2,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)*.88
  if M[1]>70:
    for P,lo,la in LAY:
      B,F,p=next((q for q in reversed(P) if q[2]>=M[1]*.9),P[0]);m=np.array([[M[0]/p,0,540+(lo-M[2])*M[0]],[0,M[1]/p,FY-(la-M[3])*M[1]]])
      b=cv2.warpAffine(B,m,(W,H),flags=3 if M[1]<p*.9 else 2).astype(np.float32);al=cv2.warpAffine(F,m,(W,H))[...,None]*min(1,(M[1]-70)/40);a=a*(1-al)+b*al
  g=a.mean(-1,keepdims=True);return (g+(a-g)*.86)*.62*LI.SH,M
GEO=json.load(open(LI.R+'/templates/data/israel_fits_geo.json'));WB=np.array(GEO['wb'][0],float);IS=[np.array(r,float) for k in ('isr49','golan','wb','gaza') for r in GEO[k]]
def israel(fr,M,al):
  if al<=0: return fr
  m=np.zeros((H//2,W//2),np.float32)
  for r in IS: X,Y=px(M,r[:,0],r[:,1]);cv2.fillPoly(m,[np.stack([X/2,Y/2],1).round().astype(np.int32)],1.)
  m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3)));o=np.clip(cv2.GaussianBlur(m,(0,0),6)-m*.6,0,1)
  return np.clip(fr+(cv2.resize(m,(W,H))*.16+cv2.resize(o,(W,H))*.9)[...,None]*np.array([255,170,60],np.float32)*al*np.clip((LI._y-430)/170,.1,1),0,255)
def green(fr,M,al):
  if al<=0: return fr
  X,Y=px(M,WB[:,0],WB[:,1]);n=len(WB);ov=fr.copy()
  for i in range(n):
    j=(i+1)%n
    if min(WB[i,0],WB[j,0])>35.42 and not (WB[i,1]>32.36 and WB[j,1]>32.36): continue
    cv2.line(ov,(int(X[i]),int(Y[i])),(int(X[j]),int(Y[j])),(113,204,46),3,cv2.LINE_AA)
  return fr*(1-al*.75)+ov*al*.75
# ---- the real butterfly, seen from above, nose up; the wings fold about the body
def wings(N=460):
  im=cv2.imread(D+'bf_open.jpg').astype(np.float32)/255;a=np.load(D+'bf_cut.npy');cx=963;y0,y1,hw=425,1250,850
  L=np.dstack([im,a])[y0:y1,cx-hw:cx].copy();L[...,:3]=np.clip(L[...,:3]*1.12,0,1)*L[...,3:];full=np.hstack([L,L[:,::-1]]);k=N/1700;full=cv2.resize(full,None,fx=k,fy=k,interpolation=3)
  S=[];h,w=full.shape[:2];c=w/2;bw=w*.035                     # body half width stays
  x=np.arange(w,dtype=np.float32)
  for f in np.linspace(0,1,13):                                # 0 open, 1 nearly closed
    q=math.cos(f*1.02);r=abs(x-c);R=np.where(r<bw,r,bw+(r-bw)/q);mx=(c+np.sign(x-c)*R).astype(np.float32);o=cv2.remap(full,np.tile(mx,(h,1)),np.tile(np.arange(h,dtype=np.float32)[:,None],(1,w)),1,borderValue=(0,0,0,0))
    o[...,:3]*=1-.28*f;p=np.zeros((w,w,4),np.float32);t=(w-h)//2;p[t:t+h]=o;S.append(p)
  return S
SP=wings();SS=[cv2.resize(s,(64,64),interpolation=3) for s in SP];SM=[cv2.resize(s,(160,160),interpolation=3) for s in SP]
def flap(t,f=17.,ph=0.): return int(round(12*(.5-.5*math.cos(t*f+ph))**1.25))
def draw(fr,x,y,z,ang,k,al=1.):
  """z = half wing span in px, ang = heading clockwise from up"""
  lib=SS if z<22 else SM if z<62 else SP;im=lib[k];N=im.shape[0];s=2*z/N;R=int(z*1.15)+3;ca,sa=math.cos(ang),math.sin(ang);A=np.array([[s*ca,-s*sa,0],[s*sa,s*ca,0]]);A[:,2]=R-(A[:,0]+A[:,1])*(N-1)/2
  x0,y0=int(x)-R,int(y)-R;a0,b0,a1,b1=max(0,x0),max(0,y0),min(W,x0+2*R),min(H,y0+2*R)
  if al<=0 or a1<=a0 or b1<=b0: return
  q=cv2.warpAffine(im,A,(2*R,2*R),flags=3 if s<.6 else 1)[b0-y0:b1-y0,a0-x0:a1-x0]*al;v=fr[b0:b1,a0:a1];v[:]=np.clip(v*(1-q[...,3:])+q[...,:3]*255,0,255)
def halo(fr,x,y,r,col,a):
  R=int(r*2.4);x0,y0=int(x)-R,int(y)-R;a0,b0,a1,b1=max(0,x0),max(0,y0),min(W,x0+2*R),min(H,y0+2*R)
  if a<=0 or a1<=a0 or b1<=b0: return
  yy,xx=np.mgrid[b0:b1,a0:a1].astype(np.float32);g=np.exp(-((xx-x)**2+(yy-y)**2)/(2*(r*.75)**2))[...,None]*a;v=fr[b0:b1,a0:a1];v[:]=np.clip(v+g*np.array(col,np.float32),0,255)
# ---- roads
def S_(p,n,s,a,b,pw,v): return Stream(p,n,s,a,b,pw,v)
IN=[S_([(48.5,28.6),(44.5,28.6),(40.5,29.6),(37.2,31.0),(35.3,31.9)],2600,3,2.5,.42,1.2,.13),S_([(42.5,24.3),(40.3,26.8),(38,29.3),(36.1,30.9),(35.1,31.6)],1900,4,2.1,.38,1.2,.14),S_([(46.5,31.6),(42,31.7),(38.5,32.1),(35.5,32.6)],1100,5,1.3,.35,1.2,.14)]
OUT=[S_([(35.2,32.2),(34.3,33.6),(33.2,35),(31,37),(27.5,39.6),(21,43.5),(12,46.5),(4,48)],2600,6,.45,3.0,.9,.13),S_([(35.1,32.1),(33.8,33.7),(31.5,35),(26.5,36.3),(20,38.2),(13,41.2),(4,42),(-3.5,40.5)],2000,7,.45,2.0,.9,.12)]
NEAR=[S_([(37.6,30.6),(36.4,31.3),(35.3,32.2),(34.4,33.1),(33.4,34.4)],3000,8,.95,.75,1,.20),S_([(37.9,31.9),(36.5,32.2),(35.2,32.7),(34.2,33.5),(33.2,34.6)],2200,9,.8,.7,1,.20)]
def swarm(fr,M,S,t,n,z,al,i0=0):
  """real butterflies among the lights"""
  for i in range(i0,i0+n):
    q=(S.U[i]+t*S.S[i])%1.;f=lambda v:(np.interp(v,S.u,S.x)+np.interp(v,S.u,S.nx)*S.O[i],np.interp(v,S.u,S.y)+np.interp(v,S.u,S.ny)*S.O[i])
    x,y=px(M,*f(q));x2,y2=px(M,*f(min(1,q+.01)));g=al*min(1,q*10,(1-q)*10)
    if g<=0 or not(-40<x<W+40 and 480<y<1330): continue
    s=z*(.7+.5*(S.Z[i]-.6));x+=5*math.sin(t*6+i);y+=7*math.sin(t*7.3+i*2);halo(fr,x,y,s*1.1,OR,.45*g);draw(fr,x,y,s,math.atan2(x2-x,-(y2-y))+.25*math.sin(t*5+i),flap(t,18+4*(S.Z[i]-1),i),g)
# ---- camera and words
K=[(-.6,38.6,31.1,2150),(0,38.6,31.1,2100),(2.7,38.2,31.5,1850),(5.1,38.4,31.3,1850),(6.7,43.6,28.4,1750),(10.6,43.6,28.4,1500),(11.5,43.6,28.4,1150),(13.9,43.6,28.4,1150),(15.3,43,28.8,1700),(17,42,29.3,1750),(19.4,37.6,31.2,1050),(20.6,35.35,32.0,560),(26.6,35.25,32.05,470),(29.6,34.6,33.2,900),(30.6,33.6,34.3,1100),(32.9,20,40,4300),(36.3,19,40,4500),(37.3,11,33,6100),(40.1,11,33,6100),(41.7,38.6,31.1,2400),(43.5,38.6,31.1,2100)]
cam=lambda t:LI.cam(K,t)
TI=[(0,2.7,'*10* *million*|invaded Israel','10 מיליון פלשו לישראל.'),(2.7,5.3,'Not soldiers.|*Butterflies.*','לא חיילים. פרפרים.'),(5.3,8,'It began with *rain*|in the desert','זה התחיל בגשם במדבר.'),(8,10.7,'So the desert|turned *green*','והמדבר הפך לירוק.'),(10.7,14.1,'One female:|up to *500* eggs','נקבה אחת: עד 500 ביצים.'),
 (14.1,16.7,'Then it all|*dried* *up*','ואז הכול התייבש.'),(16.7,19.6,'So they took off.|*Hungry.*','אז הם המריאו. רעבים.'),(19.6,23,'A front *200* *km* wide|reached Israel','חזית של 200 קילומטר הגיעה לישראל.'),(23,26.5,'One expert\'s count:|up to *1* *billion* a day','ספירה של מומחה: עד מיליארד ביום.'),
 (26.5,29.5,'They stopped|for *lunch*','הם עצרו לארוחת צהריים.'),(29.5,33,'Next stop: *Cyprus.*|Then *Europe*','התחנה הבאה: קפריסין. ואז אירופה.'),(33,36.4,'These ones will|*never* come back','אלה כבר לא יחזרו.'),(36.4,40.1,'The full circle takes|*6+* *generations*','הסיבוב המלא: לפחות 6 דורות.'),(40.1,43.1,'Their children?|Waiting for *rain*','והילדים שלהם? מחכים לגשם.')]
PL=[('Israel',33.3,31.05,0,4.9),('Saudi Arabia',44.2,25.7,0,2.6),('Saudi Arabia',43,26.0,5.9,10.5),('Kuwait',47.6,30.4,5.9,10.5),('Saudi Arabia',43,26.0,14.5,18.3),('Kuwait',47.6,30.4,14.5,17.8),('Cyprus',33.1,35.05,0,2.6),
 ('Israel',34.95,30.95,20.4,26.3),('Jordan',36.45,31.3,23.3,26.3),('Mediterranean Sea',33.75,32.75,20.4,26.3),('Cyprus',33.1,35.6,29.8,32),('Israel',36.5,30.6,30.2,36.2),('Italy',12.6,43.4,32.6,36.2),('Spain',-3.6,39.2,32.6,36.2),('Europe',10,41.6,37.1,40),('Africa',9.5,27,37.1,40),('Israel',33.3,31.05,41.3,43.5)]
SC=[(0,5.3,'March 2019. Israel Nature and Parks Authority'),(5.3,8,'Times of Israel, 2019'),(8,16.7,'D. Benyamini; Reuters, 2019'),(16.7,19.6,'D. Benyamini; Reuters, 2019'),(19.6,23,'D. Benyamini; Israel21c, 2019'),(23,26.5,'D. Benyamini; Reuters, 2019'),(26.5,29.5,'Haifa, April 2019. Photo: 11asaf, CC BY-SA 4.0'),(29.5,36.4,'Parks Authority; Times of Israel, 2019'),(36.4,40.1,'Biology Letters, 2016')]
HE={}
def hetag(s):
  z=60
  while tag(s,z,NAVY,GO,True).shape[1]>950: z-=2
  return tag(s,z,NAVY,GO,True)
def put2(im,tg,cx,cy,al):
  h,a=tg.shape[:2];x,y=int(cx-a/2),int(cy-h/2);x0,y0,x1,y1=max(0,x),max(0,y),min(W,x+a),min(H,y+h)
  if al<=0 or x1<=x0 or y1<=y0: return
  q=tg[y0-y:y1-y,x0-x:x1-x].astype(np.float32);A=q[...,3:]/255*al;s=np.s_[y0:y1,x0:x1];im[s]=im[s]*(1-A)+q[...,2::-1]*A
g_=np.random.default_rng(8);PA=np.stack([g_.normal(43.4,3.0,150),g_.normal(28.6,1.5,150),g_.uniform(.25,1,150),g_.uniform(0,1,150)],1)
RA=np.stack([g_.uniform(0,W,420),g_.uniform(0,1,420),g_.uniform(.7,1.4,420)],1);AN=math.pi*(3-5**.5)
RING=np.array([(16,13),(5,22),(-4,33),(-3,42),(4,49),(13,55),(21,49),(23,40),(20,31),(18,21),(16,13)],float);_r=np.linspace(0,1,len(RING));RX,RY=P1(_r,RING[:,0]),P1(_r,RING[:,1])
def photo(t,t0,t1):
  im=PH;h,w=im.shape[:2];u=(t-t0)/(t1-t0);s=1.24*(1+.06*u);A=np.array([[s,0,540-s*w*.465],[0,s,1922-s*h]]);o=cv2.warpAffine(im,A,(W,H),flags=2,borderMode=cv2.BORDER_REPLICATE).astype(np.float32);return o*(.93-.5*np.clip(1-LI._y/560,0,1)-.55*np.clip((LI._y-1250)/420,0,1))
PH=cv2.imread(D+'bf_haifa.jpg')
def frame(t):
  c=cam(t);fr,M=land(c);it=[]
  gr=seg(t,6.3,9.6)*(1-seg(t,14.3,16.5))
  if gr>0:                                                      # the desert turns green, patch by patch
    m=np.zeros((H//4,W//4),np.float32)
    for lo,la,r,o in PA:
      q=seg(gr*1.6-o*.6,0,1)
      if q>0: x,y=px(M,lo,la);cv2.circle(m,(int(x/4),int(y/4)),max(1,int(r*.9*M[1]/4*q)),float(min(1,q)),-1,cv2.LINE_AA)
    m=np.clip(cv2.GaussianBlur(m,(0,0),M[1]/4*.22+.5),0,1);m=cv2.resize(m,(W,H))[...,None]*.66*min(1,gr*3);lum=fr.mean(-1,keepdims=True);fr=fr*(1-m)+(lum*np.array([.50,1.30,.62],np.float32)+np.array([4,26,6],np.float32)*LI.SH)*m
  zi=seg(700-c[2],0,120);fr=israel(fr,M,.7-.25*zi if c[2]<5500 else 0);fr=green(fr,M,zi*.9)
  a=(1-seg(t,5.0,5.9))+seg(t,40.5,42)
  if a>0: it+=[(s,t+30,min(1,a)*(.36 if s in IN else .6),99) for s in IN+OUT]
  if 16.3<t<20.8: al=seg(t,16.3,16.8)*(1-seg(t,20.2,20.8));it+=[(s,t+14,al*.5,(t-16.4)*1.7) for s in IN]
  dn=seg(t,19.3,20.2)*(1-seg(t,30.0,30.8))
  if dn>0: it+=[(NEAR[0],t+30,dn*.6,99),(NEAR[1],t+30,dn*(.25+.4*seg(t,23,24)),99)]+([(s,t*1.25+50,dn*.6*seg(t,23,24.2),99) for s in NEAR] if t>23 else [])
  if 29<t<37: al=seg(t,29.3,30)*(1-seg(t,36.3,36.9));it+=[(s,t+30,al*(1-.45*seg(t,33,34)),(t-29.3)*1.7) for s in OUT]
  core=[(35.1,31.8,26,.5)] if a>.5 and c[2]>1500 else None
  fr=LI.light(fr/.82,M,it,core,(40,140,255)).astype(np.float32) if it else fr
  if 5.1<t<8.3:                                                 # rain
    al=seg(t,5.5,6.1)*(1-seg(t,7.7,8.2));L=np.zeros((H//2,W//2),np.float32)
    for x,v,s in RA: y=(v+t*1.5*s)%1*900+430;cv2.line(L,(int(x/2),int(y/2)),(int(x/2)-4,int(y/2)+int(26*s)),.75*s,1,cv2.LINE_AA)
    L=cv2.GaussianBlur(L,(0,0),.7);fr=np.clip(fr*(1-.22*al)+cv2.resize(L,(W,H))[...,None]*np.array([255,225,190],np.float32)*al*np.clip((LI._y-460)/120,0,1)*np.clip((1300-LI._y)/80,0,1),0,255)
  if a>0: [swarm(fr,M,s,t+30,n,z,min(1,a)) for s,n,z in ((IN[0],26,21),(IN[1],20,21),(IN[2],9,19),(OUT[0],14,18),(OUT[1],8,17))]
  if 16.3<t<20.6: al=seg(t,16.8,17.4)*(1-seg(t,20,20.6));[swarm(fr,M,s,t+14,n,26,al) for s,n in zip(IN,(26,20,10))]
  if dn>0: [swarm(fr,M,s,t+30,n,z,dn) for s,n,z in ((NEAR[0],34+int(30*seg(t,23,24)),25),(NEAR[1],10+int(40*seg(t,23,24)),23))]
  if 29.4<t<36.9: al=seg(t,29.6,30.2)*(1-seg(t,36.3,36.9))*(1-.5*seg(t,33,34));[swarm(fr,M,s,t+30,16,19,al) for s in OUT]
  # the big one
  if t<5.4 or t>41.2:
    al=(1-seg(t,4.9,5.4)) if t<10 else seg(t,41.2,42.2);b=e(seg(t,2.5,3.1))*(1-seg(t,5.0,5.4)) if t<10 else 0;x=650-110*b+12*math.sin(t*2.1);y=905-5*b+12*math.sin(t*2.9);z=150+235*b
    if t>=T-.6 or t<.6: pass
    halo(fr,x,y,z*1.0,OR,.55*al);draw(fr,x,y,z,(1-b)*(-.95)+.06*math.sin(t*3),flap(t,13-5*b),al)
  if 10.5<t<14.5:                                               # one female, 500 eggs: 500 points, counted
    al=seg(t,10.6,11)*(1-seg(t,14.0,14.5));n=int(500*e(seg(t,11.2,13.2)));x0,y0=540,900;fr*=1-.35*al;L=np.zeros((H,W),np.float32)
    for i in range(n): r=150+math.sqrt((i+1)/500*(430**2-150**2)+0)*.0+math.sqrt(150**2+(i+1)/500*(420**2-150**2))-150;q=i*AN+t*.10;p=1+.25*math.sin(t*6+i);cv2.circle(L,(int(x0+r*math.cos(q)),int(y0+r*.94*math.sin(q))),int(6*p),1.,-1,cv2.LINE_AA)
    g=cv2.GaussianBlur(L,(0,0),9)*1.9;fr=np.clip(fr+al*(L[...,None]*np.array([170,235,255],np.float32)+g[...,None]*np.array([40,170,255],np.float32)),0,255);halo(fr,x0,y0,120,OR,.6*al);draw(fr,x0,y0,150,.05*math.sin(t*3),int(flap(t,7)*.55),al)
  if 19.9<t<23.2:                                               # 200 km, Be'eri to the Golan
    al=seg(t,20.4,20.8)*(1-seg(t,22.8,23.1));u=e(seg(t,20.5,21.5));p0=px(M,35.98,31.42);p1=px(M,35.98,33.22);y=p0[1]+(p1[1]-p0[1])*u;ov=fr.copy()
    cv2.line(ov,(int(p0[0]),int(p0[1])),(int(p0[0]),int(y)),(61,216,255),9,cv2.LINE_AA)
    for yy in (p0[1],y): cv2.line(ov,(int(p0[0]-26),int(yy)),(int(p0[0]+26),int(yy)),(61,216,255),9,cv2.LINE_AA)
    fr=fr*(1-al)+ov*al;put2(fr,tag('200 km',64,NAVY,GO),p0[0]+165,(p0[1]+p1[1])/2,al*seg(t,21,21.3))
  if 36.5<t<40.4:                                               # the relay: six lives round one circle
    al=seg(t,36.7,37.3)*(1-seg(t,39.8,40.4));u=e(seg(t,37.2,39.4));q=np.linspace(0,u,200);X,Y=px(M,RX(q),RY(q));L=np.zeros((H,W),np.float32);cv2.polylines(L,[np.stack([X,Y],1).round().astype(np.int32)],False,1.,9,cv2.LINE_AA);g=cv2.GaussianBlur(L,(0,0),14)*2
    fr=np.clip(fr*(1-.25*al)+al*(L[...,None]*np.array([170,225,255],np.float32)+g[...,None]*np.array(OR,np.float32)),0,255)
    for i in range(6):
      v=(i+.5)/6;s=seg(u,v-.03,v+.02)
      if s>0: x,y=px(M,float(RX(v)),float(RY(v)));x2,y2=px(M,float(RX(v+.01)),float(RY(v+.01)));halo(fr,x,y,80,OR,.7*al*s);draw(fr,x,y,70*(1.25-.25*s),math.atan2(x2-x,-(y2-y)),flap(t,12,i),al*s);put2(fr,tag(str(i+1),44,NAVY,GO),x,y+84,al*s)
  if 26.2<t<29.8: q=e(seg(t,26.3,26.7))*(1-e(seg(t,29.35,29.75)));fr=fr*(1-q)+photo(t,26.3,29.8)*q
  for n,lo,la,a0,b0 in PL:
    if a0<=t<b0:
      X,Y=px(M,lo,la)
      if 500<Y<1290 and -60<X<W+60: put2(fr,tag(n,44,NAVY,GO if n=='Israel' else WH),min(max(X,175),W-175),Y,min(1 if a0==0 else seg(t,a0,a0+.25),1-seg(t,b0-.25,b0) if b0<T else 1,seg(Y,500,560)))
  fr=fr*(1-.30*np.clip((560-LI._y)/110,0,1));fr=np.clip(fr,0,255).astype(np.uint8)
  for a0,b0,s,he in TI:
    if (a0<=t or a0==0) and t<b0: al=min(1 if a0==0 else seg(t,a0,a0+.15),1-seg(t,b0-.12,b0));fr=title(fr,s,350,124,al);put(fr,hetag(he),540,1370,al)
  if t>=43.1: al=seg(t,43.1,43.3);fr=title(fr,TI[0][2],350,124,al);put(fr,hetag(TI[0][3]),540,1370,al)
  for a0,b0,s in SC:
    if a0<=t<b0 or (a0==0 and t<0): put(fr,tag(s,36,(8,14,32,150),WH),540,1480,1 if a0==0 else seg(t,a0,a0+.2))
  return fr
def full(i):
  t=i/30;N=int(T*30);fr=frame(t);X=12
  if i>=N-X: a=(i-(N-X)+1)/(X+1);fr=cv2.addWeighted(fr,1-a,frame(t-T),a,0)
  return fr
if __name__=='__main__':
  if mode=='still':
    TS=[float(x) for x in sys.argv[2].split(',')]
    with Pool(4) as p: A=[cv2.resize(x,(360,640),interpolation=3) for x in p.map(frame,TS,1)]
    n=6;A+=[A[0]*0]*((-len(A))%n);cv2.imwrite(D+'bf_still.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]))
  elif mode=='cover': cv2.imwrite(D+'ten_million_cover.jpg',frame(0),[1,93])
  else:
    a0,a1,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
    wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-c:v','libx264','-crf','20','-maxrate','9M','-bufsize','18M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',o],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for fr in p.imap(full,range(a0,a1),4): wr.stdin.write(fr.tobytes())
    wr.stdin.close();wr.wait()
