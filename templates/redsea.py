"""The Red Sea is leaking into the Mediterranean: glowing fish through the Suez Canal (1 Jan 2027).
Look and engine: lights.py and stork.py. Map: wide.jpg plus a sharp Sentinel-2 map of the canal and the coast
(med_b.jpg, med_sea.png, made by mos.py and blend.py).   redsea.py still|cover|full"""
import sys,os,math,subprocess
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import numpy as np,cv2,cairo
from multiprocessing import Pool
from scipy.interpolate import PchipInterpolator as P1
import lights as LI,stork as ST
from lights import D,W,H,FY,C,e,seg,view,px,Stream,tag,put,title,NAVY,GO,WH
from stork import halo,trail,put2
mode=sys.argv[1];T=47.5;OUT=D+'red_sea_leak.mp4';G0,GT,PX=30.95,34.35,600
MB=cv2.imread(D+'med_b.jpg');MS=cv2.imread(D+'med_sea.png',0)
_h,_w=MS.shape;_y,_x=np.mgrid[0:_h,0:_w].astype(np.float32);FE=np.clip(np.minimum.reduce([_x,_w-1-_x,_y,_h-1-_y])/110,0,1)
WS=((LI.IM[...,0]>LI.IM[...,2]*1.25)*255).astype(np.uint8)
PY=[(MB,MS,FE,1)];
for d in (2,4): PY.append(tuple(cv2.resize(a,None,fx=1/d,fy=1/d,interpolation=cv2.INTER_AREA) for a in (MB,MS,FE))+(d,))
# ---- the road: Red Sea, canal, coast, Spain
Q=np.array([(34.7,27.1),(33.95,27.95),(33.15,28.75),(32.72,29.4),(32.55,29.90),(32.57,30.08),(32.50,30.23),(32.40,30.33),(32.34,30.44),(32.30,30.57),(32.33,30.76),(32.32,31.0),(32.32,31.27),(32.62,31.6),(33.4,31.55),(34.0,31.72),(34.38,32.05),(34.60,32.45),(34.72,32.9),(34.95,33.5),(35.1,34.3),(35.25,35.2),(34.4,36.1),(32.5,35.8),(30,35.8),(27.8,35.7),(25,36.0),(22.3,35.9),(19,36.3),(15.5,36.2),(12.2,37.2),(9,38.2),(5,38.2),(1.8,37.7),(-.3,37.3)],float)
_k=np.arange(len(Q));_fx,_fy=P1(_k,Q[:,0]),P1(_k,Q[:,1])
def at(i): i=np.clip(i,0,len(Q)-1);return float(_fx(i)),float(_fy(i))
TQ=P1([-.6,0,2.8,5.8,9,10.6,12.6,15,17.8,20.6,24,27.6,34.5,37.7,38.6],[1.95,2.05,2.5,3.0,4.3,5.35,5.5,5.75,12.6,15.9,17.0,17.2,18.0,33.7,33.9])
TQ2=P1([38.6,41.5,45,47.5],[1.5,1.6,1.9,2.05])
def hero(t): return at(float(TQ(max(t,-.6)))) if t<38.6 else at(float(TQ2(t)))
K=[(-.6,33.5,30.2,0,650),(0,33.5,30.2,0,640),(1.8,33.35,30.1,0,600),(3.4,32.9,28.9,.35,330),(5.6,32.8,29.2,.35,320),(7.2,32.5,30.45,0,300),(8.8,32.45,30.3,.3,210),(10.4,32.43,30.24,0,105),(14.8,32.43,30.26,0,95),(16.4,32.4,30.9,.5,190),(18.6,33.5,31.9,.5,420),(20.6,34.2,32.2,.3,400),(23.8,34.2,32.25,0,370),(27.4,34.3,32.25,0,330),(28.6,34.68,32.42,0,120),(30.8,34.68,32.42,0,112),(31.8,34.45,32.6,0,200),(34.3,34.4,32.6,0,210),(36.4,24,35.2,.35,2900),(38.5,17,36,0,4700),(40.2,32.5,30.5,0,330),(41.4,32.5,30.5,0,300),(43.2,33.3,29.35,0,560),(44.3,33.35,29.5,0,580),(45,33.45,30.2,0,610),(47.5,33.5,30.2,0,640)]
def cam(t):
  for a,b in zip(K,K[1:]):
    if t<=b[0]: break
  u=e((t-a[0])/(b[0]-a[0]));x,y=hero(t);r=[(k[1]*(1-k[3])+x*k[3],k[2]*(1-k[3])+y*k[3]) for k in (a,b)]
  w=math.exp(math.log(a[4])+(math.log(b[4])-math.log(a[4]))*u);u=(w-a[4])/(b[4]-a[4]) if max(a[4],b[4])/min(a[4],b[4])>4 else u   # a long zoom keeps its target in view
  return r[0][0]+(r[1][0]-r[0][0])*u,r[0][1]+(r[1][1]-r[0][1])*u,w
def land(c):
  """wide map with the sharp one laid in, and a mask of where there is water"""
  M=view(c);d=40;A=np.array([[M[0]/d,0,540+(-30-M[2])*M[0]],[0,M[1]/d,FY-(72-M[3])*M[1]]]);fl=cv2.INTER_AREA if M[1]/d<.7 else cv2.INTER_CUBIC
  a=cv2.warpAffine(LI.IM,A,(W,H),flags=fl,borderMode=cv2.BORDER_REPLICATE).astype(np.float32);s=cv2.warpAffine(WS,A,(W,H),flags=cv2.INTER_LINEAR).astype(np.float32)/255
  lv=0 if M[1]>PX*.7 else 1 if M[1]>PX*.35 else 2;mb,ms,fe,dd=PY[lv];p=PX/dd;A=np.array([[M[0]/p,0,540+(G0-M[2])*M[0]],[0,M[1]/p,FY-(GT-M[3])*M[1]]]);f2=cv2.INTER_AREA if M[1]<p*.9 else cv2.INTER_CUBIC
  b=cv2.warpAffine(mb,A,(W,H),flags=f2).astype(np.float32);al=cv2.warpAffine(fe,A,(W,H),flags=cv2.INTER_LINEAR)[...,None];bs=cv2.warpAffine(ms,A,(W,H),flags=cv2.INTER_LINEAR).astype(np.float32)/255
  a=a*(1-al)+b*al;s=s*(1-al[...,0])+bs*al[...,0];g=a.mean(-1,keepdims=True);lm=.62+.06*s[...,None]
  return (g+(a-g)*.88)*lm*LI.SH,M,s
CAN=[at(v) for v in np.linspace(3.9,12.05,160)]
def canal(M): return np.array([px(M,*p) for p in CAN])
def streams(fr,M,sea,items,tint=(40,140,255)):
  """the fish as lights, only where there is water"""
  blk=np.zeros((H,W,3),np.float32);g=LI.light(blk,M,items,None,tint).astype(np.float32)
  m=sea.copy();p=canal(M).round().astype(np.int32);cv2.polylines(m,[p.reshape(-1,1,2)],False,1.,max(5,int(M[1]*.022)),cv2.LINE_AA);m=cv2.GaussianBlur(m,(0,0),3)[...,None];return np.clip(fr+g*(.06+.94*m),0,255)
def fan(pts,n,sd,a,b,pw,v): return Stream(pts,n,sd,a,b,pw,v)
RS=[fan([(35.6,26),(34.3,27.6),(33.3,28.6),(32.75,29.35),(32.56,29.9)],1300,3,.34,.02,.9,.2)]
CH=[fan(CAN[::6]+[CAN[-1]],900,5,.008,.008,1,.16)]
NO=[fan([(32.32,31.22),(32.5,31.55),(33.3,31.5),(34.0,31.72),(34.42,32.1),(34.65,32.5),(34.78,32.95),(35.0,33.5),(35.2,34.3)],2600,6,.015,.13,1.4,.09),
    fan([(32.32,31.22),(32.5,31.7),(33.2,31.9),(33.9,32.3),(34.3,32.9),(34.6,33.7),(34.9,34.6)],1100,7,.015,.33,1.2,.08),
    fan([(32.32,31.22),(32.2,31.7),(31.8,32.3),(31.4,33.2)],420,8,.015,.45,1.2,.09)]
WE=[fan([(35.1,34),(35.2,35.3),(33.8,36),(31,35.7),(27.8,35.5),(24.5,35.9),(21,36.3),(17.5,36.4),(14,36.2),(11.8,37.3),(8,38),(3,38),(-.5,37.2)],3200,9,.25,.6,1,.11),
    fan([(28,35.4),(26.5,37),(25,38.5),(24,39.7)],350,10,.3,.5,1,.11),fan([(20,36.5),(18.8,39.5),(17.5,41.8),(14.5,43.8)],420,11,.3,.45,1,.11)]
# ---- fish
def surf(N): s=cairo.ImageSurface(cairo.FORMAT_ARGB32,N,N);c=cairo.Context(s);c.translate(N/2,N/2);c.scale(N/2.3,N/2.3);c.set_line_cap(1);c.set_line_join(1);return s,c
def arr(s): s.flush();N=s.get_width();return np.ndarray((N,N,4),np.uint8,s.get_data()).astype(np.float32).copy()/255
def body(c,w):
  c.new_path();c.move_to(.70,.05);c.curve_to(.52,-.32,.05,-.36,-.38,-.08+w*.3);c.line_to(-.38,.10+w*.3);c.curve_to(.05,.36,.50,.34,.70,.05);c.close_path()
def lion(w,N=440):
  """a lionfish from the side, nose to the right: stripes, long back spines, a fan of fins"""
  s,c=surf(N);R=(.72,.20,.10);Wt=(1,.95,.88)
  for i in range(11):                                           # back spines
    x=.36-i*.065;h=.55-.02*abs(i-4);x1=x-.20-.02*i;y1=-.20-h+.05*math.sin(i+w*6)
    c.move_to(x,-.17);c.line_to(x1,y1);c.set_source_rgba(.95,.45,.25,.35);c.set_line_width(.075);c.stroke();c.move_to(x,-.17);c.line_to(x1,y1);c.set_source_rgb(*(Wt if i%2 else R));c.set_line_width(.024);c.stroke()
  for sg,n in ((1,9),):                                         # the big side fin
    for i in range(n):
      a=math.radians(62+i*13+w*14);L=.66-.03*abs(i-4);x1=.16+L*math.cos(a);y1=.06+L*math.sin(a)
      c.move_to(.16,.06);c.line_to(x1,y1);c.set_source_rgba(1,.55,.30,.33);c.set_line_width(.11);c.stroke();c.move_to(.16,.06);c.line_to(x1,y1);c.set_source_rgb(*(Wt if i%2 else R));c.set_line_width(.026);c.stroke()
  c.new_path();c.move_to(-.34,w*.3);c.curve_to(-.5,-.05+w*.5,-.66,-.22+w*.9,-.86,-.24+w);c.curve_to(-.78,-.05+w,-.78,.1+w,-.86,.26+w);c.curve_to(-.66,.2+w*.9,-.5,.08+w*.5,-.34,.05+w*.3);c.close_path();c.set_source_rgb(1,.62,.36);c.fill_preserve();c.set_source_rgb(*R);c.set_line_width(.03);c.stroke()
  body(c,w);c.set_source_rgb(*Wt);c.fill();body(c,w);c.save();c.clip()
  for i in range(8): x=.50-i*.125;c.move_to(x+.05,-.35);c.curve_to(x-.03,-.1,x-.03,.1,x+.04,.36);c.set_source_rgb(*R);c.set_line_width(.058);c.stroke()
  c.restore();c.arc(.43,-.05,.052,0,7);c.set_source_rgb(1,1,1);c.fill();c.arc(.44,-.05,.032,0,7);c.set_source_rgb(.05,.05,.08);c.fill();return arr(s)
def small(w,col,N=150):
  s,c=surf(N);c.new_path();c.move_to(-.3,w*.3);c.line_to(-.86,-.34+w);c.line_to(-.7,w);c.line_to(-.86,.34+w);c.close_path();c.set_source_rgb(*[v*.85 for v in col]);c.fill();c.new_path();c.move_to(.1,-.2);c.line_to(-.2,-.48);c.line_to(-.3,-.1);c.close_path();c.fill()
  c.new_path();c.move_to(.72,.0);c.curve_to(.4,-.36,-.1,-.34,-.42,w*.3);c.curve_to(-.1,.36,.4,.36,.72,0);c.close_path();c.set_source_rgb(*col);c.fill();c.arc(.45,-.07,.07,0,7);c.set_source_rgb(.06,.08,.14);c.fill();return arr(s)
def puff(w,N=440):
  s,c=surf(N);c.new_path();c.move_to(-.5,w*.2);c.line_to(-.92,-.22+w);c.line_to(-.84,w);c.line_to(-.92,.22+w);c.close_path();c.set_source_rgb(.62,.68,.62);c.fill()
  def b(): c.new_path();c.move_to(.78,-.02);c.curve_to(.62,-.30,.1,-.36,-.55,-.07+w*.2);c.line_to(-.55,.08+w*.2);c.curve_to(.05,.52,.60,.44,.78,-.02);c.close_path()
  b();c.set_source_rgb(.95,.97,.95);c.fill();b();c.save();c.clip();c.rectangle(-1,-1,2,.93);c.set_source_rgb(.44,.52,.42);c.fill();c.rectangle(-1,-.08,2,.10);c.set_source_rgb(.80,.88,.93);c.fill()
  g=np.random.default_rng(2)
  for _ in range(70): c.arc(g.uniform(-.6,.7),g.uniform(-.34,-.11),g.uniform(.012,.028),0,7);c.set_source_rgb(.14,.18,.14);c.fill()
  c.restore()
  c.new_path();c.move_to(.1,.0);c.line_to(-.14,-.06+w);c.line_to(-.16,.16-w);c.close_path();c.set_source_rgb(.6,.66,.55);c.fill();c.arc(.5,-.1,.075,0,7);c.set_source_rgb(1,.95,.6);c.fill();c.arc(.51,-.1,.045,0,7);c.set_source_rgb(0,0,0);c.fill();c.rectangle(.72,-.03,.09,.07);c.set_source_rgb(1,1,1);c.fill();return arr(s)
def jelly(w,N=200):
  s,c=surf(N);r=.52+.10*w
  for i in range(7):
    x=-.36+i*.12;c.move_to(x*r*1.6,-.1);c.curve_to(x*1.3,.25,x+.12*math.sin(i*2+w*3),.5,x*.9+.10*math.sin(i+w*4),.85-.1*abs(i-3));c.set_source_rgba(.85,.93,1,.6);c.set_line_width(.055);c.stroke()
  c.new_path();c.arc(0,-.12,r,math.pi,0);c.curve_to(r*.8,.06,-r*.8,.06,-r,-.12);c.close_path();c.set_source_rgba(.72,.86,1,.80);c.fill();c.arc(-.12,-.38,.13,0,7);c.set_source_rgba(1,1,1,.55);c.fill();return arr(s)
WV=np.linspace(-.16,.16,9);LION=[lion(w) for w in WV];PUF=[puff(w*.6) for w in WV];ORA=[small(w,(1,.58,.16)) for w in WV];BLU=[small(w,(.50,.72,.90)) for w in WV];BIG=[small(w,(1,.58,.16),440) for w in WV];JEL=[jelly(w) for w in np.linspace(-1,1,9)]
def wag(t,f=7,ph=0): return int(round(4+4*math.sin(t*f+ph)))
def spr(fr,im,x,y,size,ang=0.,flip=False,al=1.):
  """premultiplied sprite; ang in radians from pointing right; flip = facing left with the belly still down"""
  N=im.shape[0];k=size/(N/2.3);R=int(size*1.2)+3;ca,sa=math.cos(ang),math.sin(ang);sx=-1 if flip else 1
  A=np.array([[k*ca*sx,-k*sa,0],[k*sa*sx,k*ca,0]]);A[:,2]=[R-(A[0,0]+A[0,1])*N/2,R-(A[1,0]+A[1,1])*N/2]
  q=cv2.warpAffine(im,A,(2*R,2*R),flags=cv2.INTER_AREA if k<.6 else cv2.INTER_LINEAR);x0,y0=int(x)-R,int(y)-R;a0,b0,a1,b1=max(0,x0),max(0,y0),min(W,x0+2*R),min(H,y0+2*R)
  if a1<=a0 or b1<=b0: return
  q=q[b0-y0:b1-y0,a0-x0:a1-x0]*al;s=np.s_[b0:b1,a0:a1];fr[s]=np.clip(fr[s]*(1-q[...,3:])+q[...,:3]*255,0,255)
def school(fr,M,sea,S,t,n,size,al,lib=ORA,sp=1.,age=99):
  """real little fish among the lights"""
  if al<=0: return
  for i in range(n):
    q=(S.U[i]+t*S.S[i]*sp)%1.;f=lambda v:(np.interp(v,S.u,S.x)+np.interp(v,S.u,S.nx)*S.O[i],np.interp(v,S.u,S.y)+np.interp(v,S.u,S.ny)*S.O[i]);a=f(q);b=f(min(1,q+.01));x,y=px(M,*a);x2,y2=px(M,*b)
    if not(-40<x<W+40 and 470<y<1330) or min(q*12,(1-q)*12)<=0: continue
    if q>age*S.S[i]*1.5: continue
    if sea[int(np.clip(y,0,H-1)),int(np.clip(x,0,W-1))]<.5: continue
    dx,dy=x2-x,y2-y;fl=dx<0;an=math.atan2(dy,abs(dx)+1e-6);an=-an if fl else an;g=al*min(1,q*12,(1-q)*12)
    halo(fr,x,y,size*.8,(40,140,255),.35*g);spr(fr,lib[wag(t,9,i)],x,y,size*(.75+.5*(S.Z[i]-.6)),an,fl,g)
# ---- words
TI=[(0,2.8,'*445* species.|One *leak.*','445 מינים. דליפה אחת.'),(2.8,5.7,'The *Red Sea.*|Home of the lionfish','ים סוף. הבית של הזהרון.'),(5.7,8.8,'In *1869* people dug|a canal to the next sea','ב-1869 חפרו תעלה אל הים השכן.'),(8.8,12.2,'But a *salty* *lake*|blocked the way','אבל אגם מלוח חסם את הדרך.'),
 (12.2,14.9,'Slowly, the salt|washed *away*','לאט לאט, המלח נשטף.'),(14.9,17.7,'And they just|*swam* *through*','והם פשוט שחו דרכה.'),(17.7,20.6,'First stop:|*Israel*','תחנה ראשונה: ישראל.'),(20.6,24,'*445* foreign species|off this one coast','445 מינים זרים, מול חוף אחד.'),
 (24,27.6,'*Half* of Israel\'s catch|came from *there*','חצי מהדגים שנתפסים כאן הגיעו משם.'),(27.6,31,'Jellyfish that clog|*power* *stations*','מדוזות שסותמות תחנות כוח.'),(31,34.5,'And a pufferfish that|killed *27* people','ונפוחית שהרגה 27 אנשים.'),(34.5,38.5,'They\'ve reached|*Spain*','הם כבר הגיעו לספרד.'),
 (38.5,41.4,'And in *2015*|the canal got *bigger*','וב-2015 התעלה רק גדלה.'),(41.4,44.8,'Comment *REEF* to see|where they came from','כתבו REEF וראו מאיפה הם באו.'),(44.8,47.1,'Guess who\'s|on the way *now*','נחשו מי בדרך עכשיו.')]
PL=[('Red Sea',33.45,28.72,2.9,5.7),('Egypt',31.75,29.75,3.4,8.6),('Mediterranean Sea',32.9,31.62,5.9,8.4),('Suez Canal',32.95,30.75,6.3,8.6),('Bitter Lakes',32.66,30.38,9.6,14.6),('Egypt',33.3,30.6,15.2,20.4),('Israel',35.0,31.45,17.5,27.4),('Hadera',34.97,32.47,28.3,30.9),('Mediterranean Sea',33.3,33.1,18.8,24),
 ('Israel',36.3,31.0,35.3,38.5),('Greece',22,39.4,35.6,38.5),('Italy',13.3,42.6,35.8,38.5),('Spain',-4.2,43.2,36.4,38.5),('Israel',35.0,31.4,0,2.3),('Israel',35.0,31.4,43.6,47.5),('Suez Canal',33.1,30.6,39.2,41.4)]
SC=[(0,2.8,'Galil, 2023'),(5.7,8.8,'Galil, 2023'),(8.8,14.9,'Galil, 2023; AP, 2020'),(17.7,20.6,'Environment Ministry; AP, 2020'),(20.6,24,'Galil, 2023'),(24,27.6,'Bella Galil; AP, 2020'),(27.6,31,'Galil, 2023'),(31,34.5,'Biology journal, 2024'),(34.5,38.5,'AP, 2020'),(38.5,41.4,'Galil, 2023')]
g_=np.random.default_rng(4);JF=[g_.uniform(0,1,46),g_.normal(0,1,46),g_.uniform(0,1,46),g_.uniform(0,6.28,46)]
def frame(t):
  c=cam(t);fr,M,sea=land(c);w0=(1-seg(t,2.3,3.0))+seg(t,40.4,42.5) if t<12 or t>38 else 0
  quiet=1-.55*seg(t,24,24.5)*(1-seg(t,34.3,35))                # the lights step back for the close-ups
  cp=canal(M);cg=seg(t,5.9,8.2);old=seg(t,3,3.4)*(1-seg(t,8.2,9.5))
  if 2.8<t<9.5 and cg<1:                                        # before 1869: sand over the canal
    n=int(len(cp)*(1-cg));m=np.zeros((H,W),np.float32);cv2.polylines(m,[cp[len(cp)-n:].round().astype(np.int32).reshape(-1,1,2)] if n>1 else [],False,1.,max(6,int(M[1]*.035)),cv2.LINE_AA);m=cv2.GaussianBlur(m,(0,0),max(1.5,M[1]*.006))[...,None];fr=fr*(1-m)+np.array([92,128,150],np.float32)*LI.SH*m
    lk=0
  if 5.9<t<10: n=max(2,int(len(cp)*cg));fr=trail(fr,[tuple(p) for p in cp[:n]],(255,190,60),1-seg(t,9,10),10)
  it=[(RS[0],t+30,(1-.35*seg(t,9,10)*(1-seg(t,15,16)))*(1-seg(t,35,36)*(1-seg(t,39,39.6))),99)]
  if w0>0: it+=[(CH[0],t+30,min(1,w0),99)]+[(s,t+30,min(1,w0),99) for s in NO]
  if 8.6<t<38.6:
    it.append((CH[0],t+30,seg(t,14.9,15.6),99))
    if t>16: it+=[(s,t+30,quiet*(1-seg(t,38.2,38.6)),t-16) for s in NO]
    if t>34.8: it+=[(s,t+30,seg(t,34.8+d,35.3+d)*(1-seg(t,38.3,38.6)),max(0,t-34.8-d)*1.5) for s,d in zip(WE,(0,1.3,2.0))]
  if t>38.4: it.append((CH[0],t*1.6+30,seg(t,38.6,39.2),99));it+=[(s,t+30,seg(t,38.8,39.6),99) for s in NO] if t<=40.4 or w0<1 else []
  fr=streams(fr,M,sea,it)
  # the salty lake: fish crowd in front of it, the white salt fades away
  if 8.8<t<16:
    salt=seg(t,9,10)*(1-seg(t,12.2,14.6));s=cv2.GaussianBlur((sea*((np.hypot((np.arange(W)-px(M,32.43,30.29)[0])/M[0],0)[None]<.2)&(np.abs((np.arange(H)-px(M,32.43,30.28)[1])/M[1])[:,None]<.2))).astype(np.float32),(0,0),4)[...,None]
    sp=.82+.18*math.sin(t*3);fr=fr*(1-.85*salt*s)+np.array([250,246,235],np.float32)*.85*salt*s*sp
    for i in range(34):                                         # waiting fish at the lake's southern door, then released
      q0=4.5+1.45*((i*.618)%1);rel=seg(t,13.2+.05*i,15.2+.05*i);q=q0+.10*math.sin(t*2+i)+rel*3.3;a=at(q);b=at(q+.05);x,y=px(M,*a);off=(((i*.37)%1)-.5)*.016*M[1];x+=off
      x2,y2=px(M,*b);dx,dy=x2-x+off,y2-y;fl=dx<0;an=math.atan2(dy,abs(dx)+1e-6);an=-an if fl else an
      if 470<y<1330: al=seg(t,9.2,9.8)*(1-seg(t,15.2,15.9));halo(fr,x,y,20,(40,140,255),.4*al);spr(fr,ORA[wag(t,9,i)],x,y,20,an,fl,al)
  if t<3.2 or t>41: a=(1-seg(t,2.6,3.2)) if t<4 else seg(t,42.2,43.4);school(fr,M,sea,NO[0],t,46,21,a);school(fr,M,sea,RS[0],t,20,21,a)
  if 2.8<t<9: school(fr,M,sea,RS[0],t,40,24,seg(t,3,3.5)*(1-seg(t,8.2,8.9)))
  if 17<t<24.4: school(fr,M,sea,NO[0],t,70,23,seg(t,17.5,18.5)*(1-seg(t,24,24.4)),age=t-16.3)
  if 24<=t<28:                                                  # half the catch: a school in two colours
    al=seg(t,24,24.5)*(1-seg(t,27.3,27.7))
    for i in range(60):
      r,cc=divmod(i,6);x=92+cc*100+22*math.sin(t*1.3+i)+(r%2)*40;y=560+r*72+12*math.sin(t*1.7+i*2);o=(i*7)%2==0;k=seg(t,24.7+.015*i,24.95+.015*i) if o else 0
      if k<1: spr(fr,BLU[wag(t,8,i)],x,y,38,.05*math.sin(t+i),False,al*(1-k))
      if k>0: halo(fr,x,y,36,(40,140,255),.5*al*k);spr(fr,ORA[wag(t,8,i)],x,y,38*(1+.25*math.sin(math.pi*k)),.05*math.sin(t+i),False,al*k)
  if 27.5<t<31.3:                                               # jellyfish on the intake
    al=seg(t,27.8,28.4)*(1-seg(t,30.8,31.2));hx,hy=px(M,34.875,32.47)
    for i in range(46):
      v=(JF[0][i]+(t-27)*.10*(.7+.6*JF[2][i]))%1;x=hx-60-(1-v)**.8*620+18*math.sin(t+JF[3][i]);y=hy+JF[1][i]*(40+190*(1-v))+10*math.sin(t*1.6+i)
      if 500<y<1310: z=34+26*JF[2][i];a=al*min(1,v*6,(1-v)*9);halo(fr,x,y,z*.9,(255,190,110),.38*a);spr(fr,JEL[wag(t,4,JF[3][i])],x,y,z,.5+.2*math.sin(t+i),False,a*.95)
    halo(fr,hx+10,hy,60,(60,80,255),al*(.45+.3*math.sin(t*9)))
  x,y=px(M,*hero(t));x2,y2=px(M,*hero(t+.15));x1,y1=px(M,*hero(t-.15) if abs(t-38.6)>.15 else hero(t));dx,dy=x2-x1,y2-y1
  ha=(1-seg(t,23.6,24.1)) if t<30 else seg(t,34.4,34.8)*(1-seg(t,38.3,38.55)) if t<38.6 else seg(t,40.6,41.4)
  if ha>0:
    z=128+50*seg(t,2.8,3.6)*(1-seg(t,5.5,6.5))+4*seg(t,9,10)+10*seg(t,34.5,36);z=min(z,185)
    if 9.5<t<14.6: y+=14*math.sin(t*2.2)+30;x+=16*math.sin(t*1.7)
    u=dx/(math.hypot(dx,dy)+1e-6);fl=u<-.15;an=math.atan2(dy,abs(dx)+.25*math.hypot(dx,dy)+1e-3);an=-an if fl else an;an=max(-.5,min(.5,an))+.05*math.sin(t*4)
    ps=[px(M,*(at(float(TQ(max(-.6,t-k)))) if t<38.6 else at(float(TQ2(max(38.6,t-k)))))) for k in np.linspace(1.6 if t<34 else 3.8,0,40)];fr=trail(fr,ps,(50,160,255),.75*ha,9)
    halo(fr,x,y,z*.9,(90,170,255),.85*ha);spr(fr,(BIG if 34<t<38.6 else LION)[wag(t,6)],x,y,z*(.8 if 34<t<38.6 else 1),an,fl,ha)   # to Spain: any newcomer, not the lionfish
  if 31<t<34.6:
    al=seg(t,31,31.4)*(1-seg(t,34.2,34.5));x=390+60*math.sin((t-31)*.8);y=880+18*math.sin(t*2);halo(fr,x,y,300,(70,230,150),(.55+.15*math.sin(t*5))*al);spr(fr,PUF[wag(t,6)],x,y,290,.06*math.sin(t*1.6),False,al)
  for n,lo,la,a0,b0 in PL:
    if a0<=t<b0:
      X,Y=px(M,lo,la)
      if 500<Y<1290 and -60<X<W+60: put2(fr,tag(n,44,NAVY,GO if n=='Israel' else WH),min(max(X,200),W-200) if n!='Israel' else min(max(X,110),W-110),Y,min(1 if a0==0 else seg(t,a0,a0+.25),1-seg(t,b0-.25,b0) if b0<47 else 1,seg(Y,500,560)))
  fr=fr*(1-.30*np.clip((560-LI._y)/110,0,1));fr=np.clip(fr,0,255).astype(np.uint8)
  for a0,b0,s,he in TI:
    if (a0<=t or a0==0) and t<b0: al=min(1 if a0==0 else seg(t,a0,a0+.15),1-seg(t,b0-.12,b0));fr=title(fr,s,350,124,al);put(fr,ST.hetag(he),540,1370,al)
  if t>=47.1: al=seg(t,47.1,47.3);fr=title(fr,TI[0][2],350,124,al);put(fr,ST.hetag(TI[0][3]),540,1370,al)
  for a0,b0,s in SC:
    if a0<=t<b0 or (a0==0 and t<0): put(fr,tag(s,36,(8,14,32,150),WH),540,1480,1 if a0==0 else seg(t,a0,a0+.2))
  if 41.7<t<44.8: put(fr,tag('Follow @noamroz__',54,GO,(8,14,32,255)),540,1262,min(seg(t,41.7,41.9),1-seg(t,44.6,44.8)))
  return fr
def full(i):
  t=i/30;N=int(T*30);fr=frame(t);X=12
  if i>=N-X: a=(i-(N-X)+1)/(X+1);fr=cv2.addWeighted(fr,1-a,frame(t-T),a,0)
  return fr
if __name__=='__main__':
  if mode=='still':
    TS=[float(x) for x in sys.argv[2].split(',')]
    with Pool(4) as p: A=[cv2.resize(x,(360,640),interpolation=cv2.INTER_AREA) for x in p.map(frame,TS,1)]
    n=6;A+=[A[0]*0]*((-len(A))%n);cv2.imwrite(D+'redsea_still.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]))
  elif mode=='cover': cv2.imwrite(D+'red_sea_leak_cover.jpg',frame(0),[1,93])
  else:
    a0,a1,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]        # a range of frames, so parts can be rendered again alone
    wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-c:v','libx264','-crf','20','-maxrate','9M','-bufsize','18M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',o],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for fr in p.imap(full,range(a0,a1),4): wr.stdin.write(fr.tobytes())
    wr.stdin.close();wr.wait()
