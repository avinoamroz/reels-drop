"""One stork, Europe to Africa: one glowing bird leaves the flock and the camera flies with it (1 Jan 2027).
Built on lights.py (wide satellite map, streams of light) and core/terrain.py (3D flight over Israel).
/tmp/li/wide.jpg, LAND_DATA with ter_g.npy and ter_h.npy.   stork.py still|cover|full"""
import sys,os,math,subprocess
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import numpy as np,cv2,cairo
from multiprocessing import Pool
from scipy.interpolate import PchipInterpolator as P1
from lights import *
import lights as LI
LI.NAVY  # shared look
mode=sys.argv[1] if len(sys.argv)>1 else '';T=52.5;OUT=D+'one_stork.mp4';LD=os.environ.get('LAND_DATA','/tmp/land')
# ---- her road: Loburg, Balkans, Turkey, Israel, Egypt, Sudan, South Africa (NABU 2004)
Q=np.array([(12.07,52.12),(16,50),(21,47),(25.5,44),(29,41.1),(33,38.3),(36.2,36.8),(36.1,34.2),(35.45,32),(34.7,29.7),(33.3,27.6),(32.6,23),(32.6,15),(31.5,8),(32.5,1),(33,-8),(31,-18),(26.2,-27.7)],float)
_k=np.arange(len(Q));_fx,_fy=P1(_k,Q[:,0]),P1(_k,Q[:,1])
def crom(i):
  i=np.clip(i,0,len(Q)-1);return float(_fx(i)),float(_fy(i))
# time -> index on the road (out, and back in spring)
TQ=[(-.6,.72),(0,1.0),(2.8,1.35),(5.8,1.7),(11,3.0),(13.2,3.85),(17,5.9),(19.4,7.6),(26,9.6),(29,12.0),(31.4,13.2),(35.3,17.0),(35.9,17.0),(40.6,0.75),(41.6,.45),(47,.45),(50.2,.46),(52.5,1.0)]
_q=P1([a for a,_ in TQ],[b for _,b in TQ])
def hp(t): return crom(float(_q(np.clip(t,-.6,T))))
# camera: centre = fixed point or the bird (weight w), width in km
K=[(-.6,25,41.5,0,3500),(0,25,41.5,0,3450),(2.6,20,45,.35,2500),(4,0,0,1,1750),(8,0,0,1,1700),(11,0,0,1,2100),(13,28,38,.45,2700),(16.6,33,37,.6,2200),(18.6,0,0,1,1500),(19.4,0,0,1,1200),(25.6,0,0,1,1500),(28.5,0,0,1,3000),(31,0,0,1,2600),(35,29,-17,.3,4200),(37.5,0,0,1,5600),(39.6,10,46,.6,3600),(41.3,11.5,49.6,1,1750),(44.3,12,50.2,1,1400),(50.0,12.2,50.2,1,1400),(52.5,25,41.5,0,3450)]
def cams(t):
  tt=[k[0] for k in K]
  for a,b in zip(K,K[1:]):
    if t<=b[0]: break
  u=e((t-a[0])/(b[0]-a[0]));x,y=hp(t);r=[]
  home=t>=36
  for k in (a,b):
    w=k[3]
    if home and k[0]>39: w=0                                   # the nest scene: fixed camera
    r.append((k[1]*(1-w)+x*w,k[2]*(1-w)+(y-1.0)*w))
  return r[0][0]+(r[1][0]-r[0][0])*u,r[0][1]+(r[1][1]-r[0][1])*u,math.exp(math.log(a[4])+(math.log(b[4])-math.log(a[4]))*u)
# ---- the flock
def fl(p,n,s,a,b,pw,v): return Stream(p,n,s,a,b,pw,v)
FL=[fl([(14,54),(20,48.5),(26,44),(29,41.1),(33,38.3),(36.2,36.8),(36.0,34.2),(35.4,32)],1500,3,2.4,.16,1.5,.10),
    fl([(23,57),(24,50),(26.3,45),(28.3,41.6),(29.2,41.0),(33,38.4),(36.2,36.8),(36.0,34.2),(35.4,32)],1300,4,3.0,.16,2.6,.10),
    fl([(34,56),(29,50.5),(26.8,45.5),(28.4,41.7),(29.3,41.0),(33.3,38.4),(36.2,36.8),(36.0,34.2),(35.4,32)],900,5,2.8,.16,3.2,.10),
    fl([(36.0,34.0),(35.3,31.7),(34.7,29.7),(33.3,27.6),(32.6,23),(32,17),(31,12)],2400,6,.16,2.4,.7,.12)]
# ---- the stork, from above, nose up. flap -1..1
def stork(flap,N=420,back=False):
  s=cairo.ImageSurface(cairo.FORMAT_ARGB32,N,N);c=cairo.Context(s);c.translate(N/2,N/2);c.scale(N/2.15,N/2.15)
  sp=1-.20*abs(flap);yy=.10*flap
  def poly(p,col):
    c.new_path();c.move_to(*p[0])
    for i in range(1,len(p)-2,3): c.curve_to(*p[i],*p[i+1],*p[i+2])
    c.close_path();c.set_source_rgb(*col);c.fill()
  c.set_line_cap(cairo.LINE_CAP_ROUND)
  c.set_source_rgb(.93,.25,.12);c.set_line_width(.035)
  for d in (-.03,.03): c.move_to(d,.30);c.line_to(d*.9,.68);c.stroke()
  for m in (-1,1):
    X=lambda x:m*x*sp
    c.set_source_rgb(.10,.11,.15)                               # black flight feathers
    for i in range(7):                                          # open fingers at the wing tip
      a=math.radians(-20+i*15);x0,y0=.70,-.06+yy*.7;c.set_line_width(.062);c.move_to(X(x0),y0);c.line_to(X(x0+.30*math.cos(a)),y0+.30*math.sin(a)+yy*.5);c.stroke()
    poly([(X(.05),.02),(X(.25),.02),(X(.5),-.02),(X(.80),-.08+yy),(X(.76),.14+yy),(X(.45),.24),(X(.05),.22),(X(.05),.2),(X(.05),.1)],(.10,.11,.15))
    poly([(X(.0),-.17),(X(.22),-.19),(X(.45),-.27+yy*.4),(X(.84),-.13+yy),(X(.62),-.02+yy*.8),(X(.35),.09),(X(.0),.12),(X(0),.05),(X(0),0)],(1,1,1))
  poly([(0,-.34),(.11,-.28),(.12,.05),(.07,.26),(.12,.36),(-.12,.36),(-.07,.26),(-.12,.05),(-.11,-.28),(0,-.34),(0,-.34),(0,-.34)],(1,1,1))
  c.set_source_rgb(1,1,1);c.set_line_width(.085);c.move_to(0,-.28);c.line_to(0,-.52);c.stroke();c.arc(0,-.54,.06,0,7);c.fill()
  c.set_source_rgb(.95,.28,.10);c.set_line_width(.045);c.move_to(0,-.60);c.line_to(0,-.80);c.stroke()
  s.flush();return np.ndarray((N,N,4),np.uint8,s.get_data()).astype(np.float32).copy()/255
SP=[stork(f) for f in np.linspace(-1,1,13)]
def flapv(t,ph=0): return .12+.0*t if (math.sin(t*.9+ph)>.15) else .95*math.sin(t*11+ph)
def draw(fr,x,y,size,ang,flap,al=1.,sq=1.,tint=None):
  """premultiplied sprite, size = half wing span in px, ang = heading clockwise from up, sq = squash for the view from behind"""
  im=SP[int(np.clip((flap+1)*6+.5,0,12))];N=im.shape[0];k=size/(N/2.15);R=int(size*1.2)+3;ca,sa=math.cos(ang),math.sin(ang)
  A=np.array([[k*ca,-k*sa,0],[k*sa*sq,k*ca*sq,0]]);A[:,2]=[R-A[0,0]*N/2-A[0,1]*N/2,R-A[1,0]*N/2-A[1,1]*N/2]
  q=cv2.warpAffine(im,A,(2*R,2*R),flags=cv2.INTER_AREA if k<.6 else cv2.INTER_LINEAR);x0,y0=int(x)-R,int(y)-R
  a0,b0,a1,b1=max(0,x0),max(0,y0),min(W,x0+2*R),min(H,y0+2*R)
  if a1<=a0 or b1<=b0: return
  q=q[b0-y0:b1-y0,a0-x0:a1-x0]*al;c=q[...,:3]*(1 if tint is None else np.array(tint,np.float32));s=np.s_[b0:b1,a0:a1];fr[s]=np.clip(fr[s]*(1-q[...,3:])+c*255,0,255)
def halo(fr,x,y,r,col,a):
  R=int(r*2.6);x0,y0=int(x)-R,int(y)-R;a0,b0,a1,b1=max(0,x0),max(0,y0),min(W,x0+2*R),min(H,y0+2*R)
  if a1<=a0 or b1<=b0: return
  yy,xx=np.mgrid[b0:b1,a0:a1].astype(np.float32);g=np.exp(-((xx-x)**2+(yy-y)**2)/(2*(r*.75)**2))[...,None]*a;s=np.s_[b0:b1,a0:a1];fr[s]=np.clip(fr[s]*(1-.25*g)+g*np.array(col,np.float32),0,255)
def trail(fr,pts,col,a,w=7):
  """a glowing line, fading towards its tail"""
  if len(pts)<2 or a<=0: return fr
  L=np.zeros((H//2,W//2),np.float32);n=len(pts);p=(np.array(pts)/2).round().astype(int)
  for i in range(n-1): cv2.line(L,tuple(map(int,p[i])),tuple(map(int,p[i+1])),float(.15+.85*(i+1)/n),max(1,w//2),cv2.LINE_AA)
  g=cv2.GaussianBlur(L,(0,0),9)*1.7+cv2.GaussianBlur(L,(0,0),2.5);L=cv2.resize(L,(W,H));g=cv2.resize(g,(W,H))
  m=a*np.clip((LI._y-430)/170,.12,1)
  return np.clip(fr+m*(L[...,None]*np.array([190,235,255],np.float32)*.8+g[...,None]*np.array(col,np.float32)*.8),0,255)
GOLD=(40,175,255);BLUE=(255,150,40);PINK=(150,70,255)
# ---- 3D over Israel
T3,T4=19.4,26.0;TE=None
CK=[(19.1,35.52,33.05,70,42,182),(20.4,35.54,32.78,52,34,182),(22.3,35.52,32.1,50,31,182),(24.2,35.47,31.45,52,32,186),(25.2,35.2,30.75,64,40,192),(26.3,34.95,30.0,120,58,192)]
CP=P1([k[0] for k in CK],np.array([k[1:] for k in CK]))
def terr():
  global TE
  if TE is None:
    from terrain import Terrain
    TE=Terrain(np.load(LD+'/ter_g.npy',mmap_mode='r'),np.load(LD+'/ter_h.npy'),560000,3730000,60)
  return TE
_g=np.random.default_rng(9);FN=190;F=[_g.uniform(0,1,FN),_g.normal(0,1,FN),_g.uniform(0,1,FN),_g.uniform(0,6.28,FN)]
def over(t):
  g=terr();im,M=g.render(tuple(float(v) for v in CP(t)));gr=im.mean(-1,keepdims=True);im=(gr+(im-gr)*.9)*.74*(1-.45*np.clip(1-LI._y/560,0,1)-.55*np.clip((LI._y-1200)/420,0,1))
  for i in np.argsort(F[0]):                                    # the flock: far ones small, near ones big
    v=(F[0][i]+(t-T3)*.05*(.8+.4*F[2][i]))%1;d=1.35-1.0*v;y=1290-720*v+(F[2][i]-.5)*120;x=540+F[1][i]*(330*d)+14*math.sin(t*1.1+F[3][i])
    if abs(x-540)<170 and abs(y-900)<110: continue
    al=min(1,8*v,8*(1-v));s=(13+15*d)*(.8+.4*F[2][i]);halo(im,x,y,s*.9,GOLD,.28*al);draw(im,x,y,s,.12*math.sin(t*.8+F[3][i]),flapv(t,F[3][i]),al*.95,.62)
  for n,lo,la,a,b in (('Sea of Galilee',35.59,32.82,19.7,21.5),('Dead Sea',35.47,31.45,22.0,24.3),('Negev desert',34.95,30.7,24.3,25.8)):
    x,y,z=g.px(M,lo,la)
    if z>0 and a<t<b and 560<y<1250: put2(im,tag(n,44,NAVY,WH),(x+350 if n=='Sea of Galilee' else x+230 if n=='Dead Sea' else 300),y,min(seg(t,a,a+.25),1-seg(t,b-.25,b),seg(y,560,620)))
  x,y=540+30*math.sin(t*1.3),905+16*math.sin(t*1.9);im=trail(im,[(540+30*math.sin((t-k*.06)*1.3)+k*.0,y+8+k*17) for k in range(26,-1,-1)],GOLD,.55,9);halo(im,x,y,95,(120,205,255),.75);draw(im,x,y,125,.05*math.sin(t*1.2),flapv(t),1,.66);return im
def put2(im,tg,cx,cy,al):
  if al<=0: return
  h,a=tg.shape[:2];x,y=int(cx-a/2),int(cy-h/2);x0,y0,x1,y1=max(0,x),max(0,y),min(W,x+a),min(H,y+h)
  if x1<=x0 or y1<=y0: return
  q=tg[y0-y:y1-y,x0-x:x1-x].astype(np.float32);A=q[...,3:]/255*al;s=np.s_[y0:y1,x0:x1];im[s]=im[s]*(1-A)+q[...,2::-1]*A
# ---- words
TI=[(0,2.8,'*One* stork.|*10,000* km.','חסידה אחת. 10,000 קילומטר.'),(2.8,5.8,'A true story.|Her name: *Princess*','סיפור אמיתי. קוראים לה נסיכה.'),(5.8,8.3,'*August* *2003.*|She leaves Germany','אוגוסט 2003. היא יוצאת מגרמניה'),(8.3,11,'with a *transmitter*|on her back','עם משדר על הגב.'),
 (11,13.9,'Then, the *sea.*|She won\'t cross it.','ואז הים. היא לא תחצה אותו.'),(13.9,16.9,'No warm air to ride.|So she goes *around.*','בלי אוויר חם מתחת, היא עוקפת.'),(16.9,19.3,'One narrow road:|*Israel*','דרך צרה אחת: ישראל.'),
 (19.5,22.7,'Up to *100,000* storks|in one day','עד 100,000 חסידות ביום אחד.'),(22.7,25.9,'She crosses *Israel*|in *2* *days*','היא חוצה את הארץ ביומיים.'),(26.1,29,'*Sudan.*|Most storks stop here','סודן. רוב החסידות עוצרות כאן.'),(29,31.4,'She *doesn\'t.*','היא לא.'),
 (31.4,35.5,'*South* *Africa.*|The end of the road','דרום אפריקה. סוף הדרך.'),(35.5,38.6,'Spring.|All the way *back*','אביב. וכל הדרך חזרה.'),(38.6,41.6,'Her mate *Jonas*|is home first','בן הזוג שלה, יונאס, כבר בבית.'),(41.6,44.5,'And in her nest:|*another* *female*','ובקן שלה: נקבה אחרת.'),
 (44.5,47,'They *fought.*|It made the news.','הן רבו. זה הגיע לחדשות.'),(47,50.4,'Comment *BIRDS*|for all *500* *million*','כתבו BIRDS, ותקבלו את כל ה-500 מיליון.'),(50.4,52.1,'And in autumn|she left *again*','ובסתיו היא יצאה שוב.')]
PL=[('Germany',10.5,51.0,6.0,9.5),('Mediterranean Sea',24,35.2,11.2,16.6),('Turkey',39.5,39.8,14,17.3),('Israel',34.9,31.5,16.9,19.3),('Egypt',29.5,26.5,26.0,28.2),('Sudan',30,15.5,26.6,30.0),('Kenya',38,0.5,30.2,33),('South Africa',25,-34.2,32.6,36.3),('Spain',-3.5,40,38.8,43.5),('Germany',17,54.0,41.0,46.8)]
SC=[(5.8,11,'NABU, 2004; Taipei Times, 2005'),(13.9,16.9,'Moment magazine, 2011'),(19.5,22.7,'Spektrum der Wissenschaft'),(22.7,29,'JTA, 2005'),(31.4,35.5,'NABU, 2004'),(38.6,44.5,'NABU, 2004; JTA, 2005'),(44.5,47,'BfN, 2007')]
def hetag(s):
  z=60
  while tag(s,z,NAVY,GO,True).shape[1]>950: z-=2
  return tag(s,z,NAVY,GO,True)
def frame(t):
  if T3<=t<T4: fr=over(t)
  else:
    c=cams(t);g,M=ground(c);ys=FY-(-34.9-M[3])*M[1];m=np.clip((ys-LI._y)/130,0,1);g=g*m+np.array([34,17,7],np.float32)*(1-m)
    out=1-seg(t,35.3,36.3)+seg(t,49.8,51.3);a=min(1,out)*(1-.45*seg(t,3,4.2)+.45*seg(t,10.5,12)) if t<12 else min(1,out)
    south=seg(t,0,1)*0+a
    it=[(s,t+30,a,99) for s in FL[:3]]+[(FL[3],t+30,a*(1-.55*seg(t,29,31)),99)]
    f8=light(g,M,it);fr=f8.astype(np.float32)
    # her trail: a short tail, and the whole road on the way back
    q=float(_q(np.clip(t,-.6,T)));back=35.9<t<50.4
    if back:
      qs=np.linspace(len(Q)-1,q,160);al=1-seg(t,46.8,48.5)
    else:
      q0=max(float(_q(-.6))-.5 if t<20 or t>50 else 7,0);qs=np.linspace(max(q0,q-2.6) if t<30 else max(7,q-8),q,90);al=1
    fr=trail(fr,[px(M,*crom(v)) for v in qs],GOLD,al,8)
    nest=px(M,12.07,52.12)
    x,y=px(M,*hp(t));x2,y2=px(M,*hp(t+.12 if t<T-.2 else t));x1,y1=px(M,*hp(t-.12));hd=math.atan2(x2-x1,-(y2-y1)) if abs(x2-x1)+abs(y2-y1)>.8 else 0
    z=92+34*seg(t,2.6,4)*(1-seg(t,10.4,12))+26*seg(t,29,30)*(1-seg(t,33.5,35))+14*seg(t,40,42)*(1-seg(t,50,51.5))
    near=seg(t,40.9,41.7)*(1-seg(t,50.2,50.9));ja=seg(t,38.5,38.9)*(1-seg(t,49.6,50.3));na=seg(t,41.5,41.8)*(1-seg(t,49.6,50.3));pv=na*(.7+.3*math.sin(t*6))
    nx,ny=nest[0]-215,nest[1]+95
    if near>0:                                                  # she circles, and at "They fought" goes for the other one
      f=math.sin(math.pi*((t-44.5)/1.25%1))**2 if 44.5<t<47 else 0;x+=10*math.sin(t*2)+(nx+120-x)*f*.85;y+=14*math.sin(t*1.6)+70*near+(ny+30-y)*f*.85;hd=hd*(1-near)-1.25*near
      nx+=-30*f;ny+=-16*f
      if f>.6: halo(fr,(x+nx)/2,(y+ny)/2,150,(150,220,255),(f-.6)*1.6)
    halo(fr,x,y,z*.95,(120,205,255),.95)
    if ja>0:                                                    # Jonas came back from Spain, the short road
      SPN=P1([0,1,2,3],np.array([(-5.5,38.2),(0,42.6),(5.5,46.5),(12.07,52.12)]));u=3*e((t-38.5)/1.9);J=[px(M,*SPN(v)) for v in np.linspace(0,u,60)] if u>.02 else []
      fr=trail(fr,J,BLUE,ja*(1-seg(t,46.8,48.5)),8);jx,jy=px(M,*SPN(u));v=e((t-40)/.7);jy-=40*v
      halo(fr,jx,jy,75,BLUE,.5*ja)
      if na>0: halo(fr,nx,ny,90,PINK,pv);draw(fr,nx,ny,92,1.2,flapv(t,4),na)
      draw(fr,jx,jy,92,.85*(1-v)+.15*v,flapv(t,2),ja)
      if na>0: put2(fr,tag('another female',44,NAVY,WH),max(nx,215),ny+135,na*(1-seg(t,44.3,44.5)))
      put2(fr,tag('Jonas',44,NAVY,WH),jx+(0 if t>40.2 else 40),jy-125,ja*seg(t,40.3,40.6)*(1-seg(t,46.7,47)))
    draw(fr,x,y,z,hd,flapv(t))
    for n,lo,la,a0,b0 in PL:
      if a0<=t<b0:
        X,Y=px(M,lo,la)
        if 500<Y<1280 and -40<X<W+40: put2(fr,tag(n,44,NAVY,GO if n=='Israel' else WH),min(max(X,190),W-190)+(150 if n=='Israel' else 0),Y,min(seg(t,a0,a0+.25),1-seg(t,b0-.25,b0),seg(Y,500,560)))
  dk=max(seg(t,16.6,17)*(1-seg(t,19.3,19.4)),seg(t,26,26.3)*(1-seg(t,31.3,31.8)));fr=fr*(1-.5*dk*np.clip((560-LI._y)/120,0,1))
  fr=np.clip(fr,0,255).astype(np.uint8)
  for a0,b0,s,he in TI:
    if (a0<=t or a0==0) and t<b0:
      al=min(1 if a0==0 else seg(t,a0,a0+.15),1-seg(t,b0-.12,b0));fr=title(fr,s,350,124,al);put(fr,hetag(he),540,1370,al)
  if t>=52.1: al=seg(t,52.1,52.3);fr=title(fr,TI[0][2],350,124,al);put(fr,hetag(TI[0][3]),540,1370,al)
  for a0,b0,s in SC:
    if a0<=t<b0: put(fr,tag(s,36,(8,14,32,150),WH),540,1480,min(1,seg(t,a0,a0+.2)))
  if 47.3<t<50.4: put(fr,tag('Follow @noamroz__',54,GO,(8,14,32,255)),540,1262,min(seg(t,47.3,47.5),1-seg(t,50.2,50.4)))
  return fr
def full(i):
  t=i/30;N=int(T*30);fr=frame(t);X=12
  if i>=N-X: a=(i-(N-X)+1)/(X+1);fr=cv2.addWeighted(fr,1-a,frame(t-T),a,0)          # melts into frame 0, still moving
  for c in (19.4,26.0):                                        # dissolve in and out of the 3D flight
    if c<=t<c+.4: a=(t-c)/.4;fr=cv2.addWeighted(frame(c-1/30),1-a,fr,a,0)
  return fr
if __name__=='__main__':
  terr().render((35.2,31.3,340,90,0))
  if mode=='still':
    ST=[float(x) for x in sys.argv[2].split(',')]
    with Pool(4) as p: A=[cv2.resize(x,(360,640),interpolation=cv2.INTER_AREA) for x in p.map(frame,ST,1)]
    n=6;A+=[A[0]*0]*((-len(A))%n);cv2.imwrite(D+'stork_still.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]))
  elif mode=='cover': cv2.imwrite(D+'one_stork_cover.jpg',frame(0),[1,93])
  else:
    wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-i',D+'stork_mix.wav','-map','0:v','-map','1:a','-c:a','aac','-b:a','192k','-c:v','libx264','-crf','20','-maxrate','9M','-bufsize','18M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',OUT],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for fr in p.imap(full,range(int(T*30)),4): wr.stdin.write(fr.tobytes())
    wr.stdin.close();wr.wait();print(OUT)
