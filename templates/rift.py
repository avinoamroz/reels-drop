"""The crack under Israel: from Ethiopia, up the Red Sea, through the Dead Sea, to Turkey (1 Jan 2027).
Look and engine: lights.py, stork.py, core/terrain.py. Maps: wide.jpg, rift_b.jpg, afar_b.jpg, ateret.png (blend2.py, m.py, cas.py).
rift.py still t1,t2|cover|full FROM TO OUT"""
import sys,os,math,subprocess
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import numpy as np,cv2,cairo
from multiprocessing import Pool
from scipy.interpolate import PchipInterpolator as P1
import lights as LI,stork as ST
from lights import D,W,H,FY,C,e,seg,view,px,Stream,tag,put,title,NAVY,GO,WH
from stork import halo,put2,LD
mode=sys.argv[1] if len(sys.argv)>1 else '';T=47.5;AF,IS,CA=(39.,0),(0,0),(35.628,33.005)
def patch(im,L0,T0,PX,fd,g=1.):
  a=im.astype(np.float32)*g;h,w=a.shape[:2];y,x=np.mgrid[0:h,0:w].astype(np.float32);f=np.clip(np.minimum.reduce([x,w-1-x,y,h-1-y])/fd,0,1);o=[]
  for d in (1,2,4): o.append((cv2.resize(a,None,fx=1/d,fy=1/d,interpolation=cv2.INTER_AREA).clip(0,255).astype(np.uint8),cv2.resize(f,None,fx=1/d,fy=1/d,interpolation=cv2.INTER_AREA),PX/d))
  return o,L0,T0,L0+w/PX,T0-h/PX
PT=[patch(cv2.imread(D+'rift_b.jpg'),30.95,34.95,600,110),patch(cv2.imread(D+'afar_b.jpg'),38.9,14.3,500,110),patch(cv2.imread(D+'ateret.png'),35.5,33.14,5000,120,1.1)]
def ground(c,sh=(0,0)):
  """satellite ground; sh moves the picture by lon, lat (for the plate that slid)"""
  M=view(c);M2=(M[0],M[1],M[2]-sh[0],M[3]-sh[1]);d=40;a=cv2.warpAffine(LI.IM,np.array([[M[0]/d,0,540+(-30-M2[2])*M[0]],[0,M[1]/d,FY-(72-M2[3])*M[1]]]),(W,H),flags=cv2.INTER_AREA if M[1]/d<.7 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
  for k,(o,l0,t0,l1,t1) in enumerate(PT):
    x0,y0=px(M2,l0,t0);x1,y1=px(M2,l1,t1)
    if x1<0 or x0>W or y1<0 or y0>H or (k==2 and M[1]<900): continue
    im,f,p=min(o,key=lambda q:abs(math.log(q[2]/M[1]*.8)));A=np.array([[M[0]/p,0,x0],[0,M[1]/p,y0]]);fl=cv2.INTER_AREA if M[1]<p*.9 else cv2.INTER_CUBIC
    al=cv2.warpAffine(f,A,(W,H),flags=cv2.INTER_LINEAR)[...,None]*(seg(M[1],900,2200) if k==2 else 1);a=a*(1-al)+cv2.warpAffine(im,A,(W,H),flags=fl).astype(np.float32)*al
  g=a.mean(-1,keepdims=True);return (g+(a-g)*.88)*.60*LI.SH,M
# ---- the crack: Afar, Red Sea, Gulf of Eilat, Arava, Dead Sea, Jordan Valley, Hula, Lebanon, Ghab, Turkey
V=np.array([(40.75,11.2),(40.62,12.2),(40.47,12.75),(40.35,13.7),(40.0,14.7),(40.5,15.9),(39.9,17.6),(38.9,19.8),(37.5,22.6),(36.3,24.9),(35.1,26.8),(34.52,27.85),(34.62,28.5),(34.82,29.15),(34.98,29.56),(35.10,30.0),(35.22,30.45),(35.38,30.95),(35.46,31.3),(35.47,31.65),(35.53,32.05),(35.57,32.45),(35.60,32.8),(35.628,33.005),(35.62,33.2),(35.78,33.55),(36.02,33.98),(36.25,34.45),(36.36,35.0),(36.36,35.7),(36.5,36.4),(36.9,37.3)],float)
_l=np.r_[0,np.cumsum(np.hypot(np.diff(V[:,0])*C,np.diff(V[:,1])))]                       # length along it, degrees
_vx,_vy=P1(_l,V[:,0]),P1(_l,V[:,1]);SS=np.linspace(0,_l[-1],9000);_g=np.random.default_rng(5)
def _n(st,a): k=np.arange(0,_l[-1]+2*st,st);return np.interp(SS,k,_g.normal(0,a,len(k)))
JX=_vx(SS)+_n(.32,.030)+_n(.09,.014)+_n(.028,.006);JY=_vy(SS)+_n(.05,.006);TH=np.clip(1+_n(.12,.28)+_n(.03,.22),.35,1.9)
sl=lambda i:float(_l[i]);S_AF,S_RS,S_EI,S_DS,S_CA,S_TR=sl(2),sl(5),sl(14),sl(18),sl(23),sl(31)
def crack(fr,M,s1,s0=0.,al=1.,w=1.,tap=False):
  """a hot line in the ground, from s0 to s1; the front is the hottest"""
  if al<=0: return fr
  X,Y=px(M,JX,JY);k=np.where((SS>=s0)&(SS<=s1)&(X>-80)&(X<W+80)&(Y>300)&(Y<H+60))[0]
  if len(k)<2: return fr
  st=max(1,len(k)//700);k=k[::st];b=w*np.clip(5+M[1]*.016,6,20);dk=np.zeros((H,W),np.float32);L=np.zeros((H//2,W//2),np.float32)
  P=np.stack([X[k],Y[k]],1)
  for i in range(len(k)-1):
    if k[i+1]-k[i]>st: continue
    z=b*TH[k[i]];z*=min(1,(s1-SS[k[i]])*M[1]/90+.25) if not tap else math.sin(math.pi*(SS[k[i]]-s0)/(s1-s0))**.7*.95+.05;p,q=tuple(int(v) for v in P[i]),tuple(int(v) for v in P[i+1])
    cv2.line(dk,p,q,1.,max(2,int(z*2.0)),cv2.LINE_AA);cv2.line(L,(p[0]//2,p[1]//2),(q[0]//2,q[1]//2),1.,max(1,int(z*.42)),cv2.LINE_AA)
  g=cv2.GaussianBlur(L,(0,0),3)*1.5+cv2.resize(cv2.GaussianBlur(cv2.resize(L,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),(0,0),6),(W//2,H//2))*3.0;L=cv2.resize(L,(W,H));g=cv2.resize(g,(W,H))
  m=(al*np.clip((LI._y[...,0]-430)/150,.10,1))[...,None];dk=cv2.GaussianBlur(dk,(0,0),2)[...,None]
  return np.clip(fr*(1-.82*dk*m)+m*(L[...,None]*np.array([120,225,255],np.float32)*1.05+g[...,None]*np.array([20,95,255],np.float32)*.85),0,255)
def path(a,b,n=60): s=np.linspace(a,b,n);return list(zip(_vx(s),_vy(s)))
SP=[Stream(path(S_RS+6,S_TR),1700,3,.05,.05,1,.10),Stream(path(0,S_RS+12),1500,4,.16,.16,1,.10),Stream(path(S_EI-3,S_TR),700,8,.14,.14,1,.07)]
K=[(-.6,35.25,31.2,760),(0,35.25,31.2,750),(2.6,35.3,31.0,700),(4.6,40.3,13.4,1500),(6.4,40.55,12.55,520),(9.4,40.5,12.5,330),(11.2,38.4,20.2,1900),(12.6,36.2,26.5,1300),(14.6,35.3,31.6,640),(18.6,35.35,31.75,480),(22.5,35.35,31.75,520),(27.0,35.55,32.7,330),(28.3,35.628,33.005,13),(33.0,35.628,33.005,11.5),(34.2,35.4,31.85,230),(38.9,35.35,31.9,260),(41.6,35.3,31.5,520),(47.5,35.25,31.2,750)]
def cam(t):
  for a,b in zip(K,K[1:]):
    if t<=b[0]: break
  u=e((t-a[0])/(b[0]-a[0]));w=math.exp(math.log(a[3])+(math.log(b[3])-math.log(a[3]))*u);r=b[3]/a[3];u=(w-a[3])/(b[3]-a[3]) if max(r,1/r)>4 else u
  return a[1]+(b[1]-a[1])*u,a[2]+(b[2]-a[2])*u,w
# ---- 3D along the Jordan Valley
TE=None
def terr():
  global TE
  if TE is None:
    from terrain import Terrain
    from pyproj import Transformer
    G=np.load(LD+'/ter_g.npy');k=(JY>29.2)&(JY<33.4);E,N=Transformer.from_crs(4326,32636,always_xy=True).transform(JX[k],JY[k]);p=np.stack([(np.array(E)-560000)/60,(3730000-np.array(N))/60],1).round().astype(np.int32);q=TH[k]
    x0,x1=max(0,p[:,0].min()-200),min(G.shape[1],p[:,0].max()+200);R=G[:,x0:x1].astype(np.float32);L=np.zeros(R.shape[:2],np.float32);dk=L.copy()
    for i in range(len(p)-1): a,b=(int(p[i][0]-x0),int(p[i][1])),(int(p[i+1][0]-x0),int(p[i+1][1]));cv2.line(L,a,b,1.,max(2,int(6*q[i])),cv2.LINE_AA);cv2.line(dk,a,b,1.,max(3,int(16*q[i])),cv2.LINE_AA)
    g=cv2.GaussianBlur(L,(0,0),9)*1.5+cv2.GaussianBlur(L,(0,0),34)*2.6;dk=cv2.GaussianBlur(dk,(0,0),2)[...,None]
    R=R*.66*(1-.8*dk)+L[...,None]*np.array([150,245,255],np.float32)*1.3+g[...,None]*np.array([25,110,255],np.float32);G[:,x0:x1]=np.clip(R,0,255);o=np.ones(G.shape[1],np.float32);o[:x0]=.66;o[x1:]=.66
    for a,b in ((0,x0),(x1,G.shape[1])): G[:,a:b]=(G[:,a:b]*.66).astype(np.uint8)
    TE=Terrain(G,np.load(LD+'/ter_h.npy'),560000,3730000,60)
  return TE
CP=P1([22.4,23.6,25.2,27.2],np.array([(35.57,32.55,80,46,186),(35.55,32.2,58,32,187),(35.50,31.75,52,28,188),(35.46,31.35,56,34,190)]))
def over(t):
  g=terr();im,M=g.render(tuple(float(v) for v in CP(t)));gr=im.mean(-1,keepdims=True);im=(gr+(im-gr)*1.0)*1.0*(1-.5*np.clip(1-LI._y/600,0,1)-.55*np.clip((LI._y-1200)/420,0,1))
  for n,lo,la,a,b in (('Jordan Valley',35.50,32.2,22.7,24.5),('Dead Sea',35.47,31.5,24.2,27.0)):
    x,y,z=g.px(M,lo,la)
    if z>0 and a<t<b and 540<y<1290: put2(im,tag(n,44,NAVY,WH),min(x+270,880),y,min(seg(t,a,a+.25),1-seg(t,b-.25,b),seg(y,540,600)))
  return im
# ---- drawn things
def arrow(up,L=330,N=420):
  s=cairo.ImageSurface(cairo.FORMAT_ARGB32,N,N);c=cairo.Context(s);c.translate(N/2,N/2);c.scale(1,1 if up else -1);c.move_to(0,-L/2);c.line_to(70,-L/2+92);c.line_to(27,-L/2+92);c.line_to(27,L/2);c.line_to(-27,L/2);c.line_to(-27,-L/2+92);c.line_to(-70,-L/2+92);c.close_path();c.set_line_join(1)
  c.set_source_rgb(1,.85,.24);c.fill_preserve();c.set_source_rgba(.03,.05,.13,.9);c.set_line_width(7);c.stroke();s.flush();return np.ndarray((N,N,4),np.uint8,s.get_data()).copy()
AR=[arrow(0),arrow(1)]
def castle(N=900):
  """plan of a small Crusader fort, seen from above"""
  s=cairo.ImageSurface(cairo.FORMAT_ARGB32,N,N);c=cairo.Context(s);c.translate(N/2,N/2);c.scale(1.25,1.25);x,y=150,235
  def rr(a,b,w,h,col): c.rectangle(a,b,w,h);c.set_source_rgb(*col);c.fill()
  c.set_source_rgba(0,0,0,.45);c.rectangle(-x+14,-y+18,2*x+14,2*y+14);c.fill()
  rr(-x,-y,2*x,2*y,(.55,.47,.36));g=np.random.default_rng(3)
  for _ in range(260): a,b=g.uniform(-x+34,x-40),g.uniform(-y+34,y-40);v=g.uniform(.44,.62);rr(a,b,g.uniform(3,12),g.uniform(3,9),(v,v*.86,v*.66))
  def wall(a,b,w,h):
    rr(a+6,b+8,w,h,(.26,.21,.15));rr(a,b,w,h,(.90,.82,.66));hz=w>h;n=int((w if hz else h)/15)
    for i in range(n):
      for j in range(2): u=(i+.5*j)*15;c.rectangle(*((a+u,b+j*h/2,14,h/2-1) if hz else (a+j*w/2,b+u,w/2-1,14)));v=g.uniform(.80,.97);c.set_source_rgb(v,v*.90,v*.72);c.fill()
  wall(-x,-y,2*x,28);wall(-x,y-28,2*x,28);wall(-x,-y,28,2*y);wall(x-28,-y,28,2*y);wall(-x+28,-40,2*x-56,20);wall(20,-y+60,90,70);wall(-110,60,80,110)
  for a,b in ((-x,-y),(x-46,-y),(-x,y-46),(x-46,y-46),(-x,-23),(x-46,-23)): wall(a-8,b-8,62,62);rr(a+8,b+8,30,30,(.60,.52,.40))
  s.flush();return np.ndarray((N,N,4),np.uint8,s.get_data()).copy()
CS=castle();_r=np.random.default_rng(6);CX=450+np.interp(np.arange(900),np.arange(0,930,30),_r.normal(0,13,31))+np.interp(np.arange(900),np.arange(0,910,9),_r.normal(0,4,102));_cx=np.arange(900)[None]
CL=CS.astype(np.float32)*(_cx<CX[:,None])[...,None];CR=CS.astype(np.float32)*(_cx>=CX[:,None])[...,None]
def spr(fr,im,x,y,z,al=1.):
  h,w=int(im.shape[0]*z),int(im.shape[1]*z)
  if al<=0 or h<4: return
  q=cv2.resize(im.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA if z<1 else cv2.INTER_LINEAR);x0,y0=int(x-w/2),int(y-h/2);a0,b0,a1,b1=max(0,x0),max(0,y0),min(W,x0+w),min(H,y0+h)
  if a1<=a0 or b1<=b0: return
  q=q[b0-y0:b1-y0,a0-x0:a1-x0]*al;s=np.s_[b0:b1,a0:a1];fr[s]=fr[s]*(1-q[...,3:]/255)+q[...,:3]
# ---- words
TI=[(0,2.9,'A *1,000* km crack|under Israel','סדק של 1,000 קילומטר. מתחת לישראל.'),(2.9,6.2,'It starts where|*Africa* is splitting','הוא מתחיל איפה שאפריקה נקרעת.'),(6.2,9.5,'*2005:* 56 km of ground|tore open in *days*','ב-2005 נפער כאן קרע של 56 קילומטר.'),(9.5,12.4,'Then it runs up|the whole *Red* *Sea*','משם הוא עולה לאורך ים סוף.'),
 (12.4,15.2,'And turns north,|into *Israel*','ופונה צפונה, לתוך ישראל.'),(15.2,18.6,'Two plates slide here|*5* *mm* a year','שני לוחות מחליקים כאן. 5 מ"מ בשנה.'),(18.6,22.5,'Add it up: this side|moved *105* *km*','ביחד? הצד הזה זז 105 קילומטר.'),(22.5,24.7,'Where it pulls apart,|the land *sank*','איפה שהוא נפתח, האדמה שקעה.'),(24.7,27.2,'To the *lowest* land|on Earth','עד למקום היבשתי הנמוך בעולם.'),
 (27.2,30.1,'A Crusader castle stood|right on the *crack*','מבצר צלבני עמד בדיוק על הסדק.'),(30.1,33.2,'*1202.* One dawn,|it split in *two*','בשחר אחד ב-1202 הוא נחצה לשניים.'),(33.2,36.2,'*1927:* the last big one.|Hundreds died','1927: הרעידה הגדולה האחרונה. מאות נהרגו.'),(36.2,38.9,'This July, that\'s|*100* years ago','ביולי הקרוב ימלאו לה 100 שנה.'),(38.9,41.6,'The average gap?|*130* to *150* years','המרווח הממוצע? 130 עד 150 שנה.'),
 (41.6,44.8,'Comment *DEADSEA* to see|the Dead Sea vanish','כתבו DEADSEA וראו איך ים המלח נעלם.'),(44.8,47.1,'And under your feet,|it\'s still *moving*','ומתחת לרגליים, הוא עדיין זז.')]
PL=[('Israel',34.75,31.35,0,2.5),('Jordan',36.6,31.1,0,2.4),('Egypt',33.0,29.9,0,2.4),('Lebanon',35.0,33.9,0,2.2),('Ethiopia',39.6,11.6,4.4,9.2),('Red Sea',39.5,20.6,10.2,12.2),('Saudi Arabia',41.6,22.9,10.3,12.0),('Egypt',33.0,24.6,10.5,12.9),('Israel',34.72,31.3,13.6,15.3),('Jordan',36.5,31.0,13.8,15.3),
 ('Israel',34.72,31.45,15.4,22.4),('Jerusalem',35.0,31.78,33.9,38.8),('Nablus',34.99,32.22,34.0,38.8),('Dead Sea',35.9,31.5,34.1,38.8),('Israel',34.75,31.35,41.9,47.5),('Jordan',36.6,31.1,42.2,47.5),('Egypt',33.0,29.9,43.8,47.5),('Lebanon',35.0,33.9,43.8,47.5)]
SC=[(0,2.9,'Sadeh et al., 2012'),(6.2,9.5,'University of Rochester, 2009'),(15.2,18.6,'Marco and Klinger, 2014'),(18.6,22.5,'Sadeh et al., 2012'),(24.7,27.2,'Guinness World Records'),(27.2,33.2,'Ellenblum et al., Geology, 1998'),(33.2,36.2,'11 July 1927'),(38.9,41.6,'Science Advances, 2020')]
OFF=(-.205,-.925)                                              # 105 km back along the fault
def frame(t):
  v3=seg(t,22.5,22.95)*(1-seg(t,26.8,27.2))                    # how much of the picture is the 3D flight
  if v3<1:
    c=cam(t)
    if 30.1<t<31.6: q=(1-seg(t,30.1,31.6))**2*.012*c[2]/12;c=(c[0]+q*.35*math.sin(t*71),c[1]+q*.35*math.sin(t*83+1),c[2])
    fr,M=ground(c);of=seg(t,18.9,19.0)*(e(seg(t,18.9,19.7))-e(seg(t,20.1,22.0))) if 18.9<t<22.1 else 0
    if of>0:                                                    # the east side goes back 105 km, then slides to today
      g2,_=ground(c,(OFF[0]*of,OFF[1]*of));X,Y=px(M,JX,JY);k=(JY>27.5);m=np.zeros((H,W),np.float32);p=np.stack([X[k],Y[k]],1);p=np.r_[p,[[W+900,p[-1,1]],[W+900,p[0,1]]]];cv2.fillPoly(m,[p.round().astype(np.int32)],1.,cv2.LINE_AA);m=m[...,None];fr=fr*(1-m)+g2*m
    pulse=1+.16*math.sin(t*5.2)
    if t<2.9 or t>33.2: fr=crack(fr,M,99,0,1,pulse)
    elif t<27.3:
      s=float(np.interp(t,[2.9,3.5,6.2,9.5,12.2,14.9,15.3],[0,.6,S_AF+.9,S_AF+1.0,S_EI-2.2,S_TR-2,99]));fr=crack(fr,M,s,0,min(1,seg(t,3.0,3.5)),pulse)
      if 6.2<t<10: fr=crack(fr,M,S_AF+.30,S_AF-.26,1-seg(t,9.4,9.9),1+2.2*e(seg(t,6.5,8.0)),True)
      if s<98: k=np.searchsorted(SS,s);k=min(k,8999);x,y=px(M,JX[k],JY[k]);halo(fr,x,y,70,(120,215,255),.8*seg(t,3,3.4))
    elif t<28.4: fr=crack(fr,M,99,0,1-seg(t,27.5,28.1),1)
    if t<3 or t>33.4: it=[(SP[0],t+30,(1-seg(t,2.6,3)) if t<4 else seg(t,33.6,34.2),99)]
    elif 9.4<t<15.4: it=[(SP[1],t+30,seg(t,9.6,10.2)*(1-seg(t,12.8,13.8)),99)]
    elif 15<t<22.5: it=[(SP[2],t+30,seg(t,15.2,16),99)]
    else: it=[]
    if it: q=np.zeros((H,W,3),np.float32);fr=np.clip(fr+LI.light(q,M,it,None,(30,110,255)).astype(np.float32)*.8,0,255)
    if 15.3<t<18.7:
      al=seg(t,15.5,15.8)*(1-seg(t,18.4,18.7));d=26*((t*1.1)%1);spr(fr,AR[0],235,900+d,.95,al);spr(fr,AR[1],790,870-d,.95,al)
      put2(fr,tag('Africa side',44,NAVY,WH),250,1180,al);put2(fr,tag('Arabia side',44,NAVY,WH),790,1180,al)
    if 18.9<t<22.5:
      al=seg(t,19.0,19.5)*(1-seg(t,22.2,22.5));B=np.zeros((H,W),np.float32);la0=30.75;k=np.argmin(abs(JY-la0)+9*(JY<28));x0,y0=px(M,JX[k],la0);sh=-OFF[1]*(1-of)*M[1] if t>19.7 else 0;x1=px(M,JX[np.argmin(abs(JY-la0+OFF[1]*(1-of if t>19.7 else 0))+9*(JY<28))],0)[0]
      for a,b,y in ((-20,x0-12,y0),(x1+12,W+20,y0-sh)): cv2.line(B,(int(a),int(y)),(int(b),int(y)),1.,13,cv2.LINE_AA)
      fr=fr*(1-.9*al*B[...,None])+.9*al*B[...,None]*np.array([255,250,240],np.float32)
      if t>19.9: cv2.line(fr,(int(x1+34),int(y0)),(int(x1+34),int(y0-sh)),(61,216,255),6,cv2.LINE_AA)
      al=1-seg(t,22.2,22.5);km=105*(1-of) if t>19.9 else 0;spr(fr,AR[1],870,760-40*seg(t,20.1,22),.8,al*seg(t,19.9,20.1));put2(fr,tag('%d km'%round(km),76,NAVY,GO),850,1180,al*seg(t,19.9,20.1))
    if 27.6<t<33.4:                                             # the castle
      z=.83*min(1.15,(13/c[2])**.9);al=seg(t,27.9,28.3)*(1-seg(t,33.0,33.3));o=34*e(seg(t,30.15,30.5));x,y=540,905;g=10*seg(t,30.1,30.4)
      spr(fr,CL,x-g,y+o,z,al);spr(fr,CR,x+g,y-o,z,al)
      yy=np.arange(0,900,6);P=np.stack([x+(CX[yy]-450)*z,y+(yy-450)*z],1);P=np.r_[[[x+14,430]],P,[[x-8,1400]]];hot=al*(.35+.65*seg(t,30.05,30.3));L=np.zeros((H//2,W//2),np.float32)
      cv2.polylines(L,[(P/2).round().astype(np.int32)],False,1.,int(3+6*seg(t,30.1,30.4)),cv2.LINE_AA);gl=cv2.GaussianBlur(L,(0,0),4)*1.4+cv2.GaussianBlur(L,(0,0),22)*2.2;m=hot*np.clip((LI._y-430)/120,0,1)
      fr=np.clip(fr+m*(cv2.resize(L,(W,H))[...,None]*np.array([150,235,255],np.float32)+cv2.resize(gl,(W,H))[...,None]*np.array([20,100,255],np.float32)),0,255)
      put2(fr,tag('On the Jordan River, northern Israel',40,NAVY,WH),540,1262,al)
      if t>30.7: put2(fr,tag('1.6 m',64,NAVY,GO),850,780,seg(t,30.8,31)*(1-seg(t,33,33.2)))
    if 33.3<t<38.9:                                             # 1927: rings from the north of the Dead Sea
      x,y=px(M,35.46,31.62);L=np.zeros((H//2,W//2),np.float32);al=1-seg(t,38.3,38.8)
      for k in range(4):
        u=((t-33.5)*.42+k/4)%1
        if (t-33.5)*.42+k/4-u>=(1 if k else 0): cv2.circle(L,(int(x/2),int(y/2)),int(8+300*u),float((1-u)**1.3),max(1,int(5*(1-u))),cv2.LINE_AA)
      g=cv2.resize(cv2.GaussianBlur(L,(0,0),5)*1.6+L,(W,H))[...,None]*np.clip((LI._y-460)/120,0,1);fr=np.clip(fr+al*g*np.array([90,150,255],np.float32),0,255);halo(fr,x,y,60,(140,210,255),.9*al)
      for lo,la in ((35.21,31.78),(35.26,32.22)): X,Y=px(M,lo,la);cv2.circle(fr,(int(X),int(Y)),11,(255,255,255),-1,cv2.LINE_AA)
    for n,lo,la,a0,b0 in PL:
      if a0<=t<b0:
        X,Y=px(M,lo,la)
        if 500<Y<1290 and -60<X<W+60: put2(fr,tag(n,44,NAVY,GO if n=='Israel' else WH),min(max(X,150),W-150),Y,min(1 if a0==0 else seg(t,a0,a0+.25),1-seg(t,b0-.25,b0) if b0<47 else 1,seg(Y,500,560)))
  if v3>0: g3=over(t);fr=g3 if v3>=1 else fr*(1-e(v3))+g3*e(v3)
  fr=fr*(1-.30*np.clip((560-LI._y)/110,0,1));fr=np.clip(fr,0,255).astype(np.uint8)
  for a0,b0,s,he in TI:
    if (a0<=t or a0==0) and t<b0: al=min(1 if a0==0 else seg(t,a0,a0+.15),1-seg(t,b0-.12,b0));fr=title(fr,s,350,124,al);put(fr,ST.hetag(he),540,1370,al)
  if t>=47.1: al=seg(t,47.1,47.3);fr=title(fr,TI[0][2],350,124,al);put(fr,ST.hetag(TI[0][3]),540,1370,al)
  for a0,b0,s in SC:
    if a0<=t<b0 or (a0==0 and t<0): put(fr,tag(s,36,(8,14,32,150),WH),540,1480,1 if a0==0 else seg(t,a0,a0+.2))
  if 41.9<t<44.8: put(fr,tag('Follow @noamroz__',54,GO,(8,14,32,255)),540,1262,min(seg(t,41.9,42.1),1-seg(t,44.6,44.8)))
  return fr
def full(i):
  t=i/30;N=int(T*30);fr=frame(t);X=12
  if i>=N-X: a=(i-(N-X)+1)/(X+1);fr=cv2.addWeighted(fr,1-a,frame(t-T),a,0)
  return fr
if __name__=='__main__':
  if mode=='still':
    TS=[float(x) for x in sys.argv[2].split(',')]
    if any(22.5<=t<27.2 for t in TS): terr()
    with Pool(4) as p: A=[cv2.resize(x,(360,640),interpolation=cv2.INTER_AREA) for x in p.map(frame,TS,1)]
    n=6;A+=[A[0]*0]*((-len(A))%n);cv2.imwrite(D+'rift_still.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]))
  elif mode=='cover': cv2.imwrite(D+'crack_under_israel_cover.jpg',frame(0),[1,93])
  else:
    a0,a1,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
    if a0/30<27.2 and a1/30>22.5: terr()
    wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-c:v','libx264','-crf','20','-maxrate','9M','-bufsize','18M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',o],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for fr in p.imap(full,range(a0,a1),4): wr.stdin.write(fr.tobytes())
    wr.stdin.close();wr.wait()
