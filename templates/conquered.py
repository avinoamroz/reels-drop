"""How many times was Israel conquered? 13 streams of light from where each conqueror came from, one blue light that never goes out (1 Jan 2027).
Look and engine: lights.py, stork.py.  /tmp/li/wide.jpg.   conquered.py still t,t,..|cover"""
import sys,os,math
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import numpy as np,cv2
from multiprocessing import Pool
import lights as LI,stork as ST
from lights import D,W,H,seg,px,ground,Stream,tag,title,NAVY,GO,WH
from stork import halo,put2
mode=sys.argv[1];T=62.;J=(35.1,31.85)
# number, name, date, place label, label lon/lat, paths, lights, spread at the source, starts, ends
C=[('Assyria','*722* BCE','Nineveh, now Iraq',[[(43.15,36.36),(39.5,37),(36.9,35.9),(36.1,33.7),J]],750,.9,6.8,9.4),
 ('Babylon','*586* BCE','Babylon, now Iraq',[[(44.42,32.54),(42,34.3),(39,35.9),(36.9,35.2),(36.1,33.4),J]],750,.7,9.4,12.6),
 ('Persia','*539* BCE','Persia, now Iran',[[(53.2,30.1),(48.5,32),(44.4,33),(40,35.6),(36.6,34.4),J]],900,1.3,12.6,14.4),
 ('Alexander the Great','*332* BCE','Macedon, now Greece',[[(22.5,40.75),(27,40.1),(28.5,37.6),(32.5,38.6),(36.1,36.8),(35.4,33.8),J]],900,1.0,14.4,16.6),
 ('Rome','*63* BCE','Rome',[[(12.5,41.9),(20,41),(27,40),(34,37.6),(36.4,35),J]],1100,1.6,21.2,23.6),
 ('Persians, again','*614* CE','Ctesiphon, now Iraq',[[(44.6,33.1),(41,35),(37.6,35.9),(36.3,33.8),J]],750,.8,23.6,25.6),
 ('Arab armies','*638* CE','Arabia',[[(39.6,24.5),(38,27.5),(36.6,30),J]],900,1.2,25.6,27.6),
 ('Seljuk Turks','*1073*','Central Asia',[[(62.2,37.6),(54,36.4),(46,36.6),(39,36.3),(36.5,34.2),J]],1100,1.9,27.6,30.2),
 ('Crusaders','*1099*','Europe',[[(2.8,47.5),(12,47.6),(21,44.6),(29,41),(33.5,38),(36.2,36.1),J],[(8,50.5),(17,47.5),(22.5,43.8),(29,41),(33.5,38),(36.2,36.1),J]],700,2.0,30.2,33.4),
 ('Saladin','*1187*','Syria and Egypt',[[(36.3,33.5),(35.9,32.9),J],[(31.25,30.05),(33,30.6),(34.6,31),J]],380,.45,33.4,35.0),
 ('Mamluks','*1260*','Cairo, Egypt',[[(31.25,30.05),(32.8,30.9),(34.3,31.3),J]],800,.5,35.0,37.2),
 ('Ottomans','*1516*','Istanbul, now Turkey',[[(28.95,41.0),(32.5,38.6),(36.3,36.9),(36.4,34),J]],1000,1.0,37.2,40.4),
 ('The British','*1917*','Britain',[[(-1.2,52.2),(-7,47),(-10.3,38.5),(-5.8,35.9),(4,37.9),(12,37.2),(22,34.2),(31.5,31.4),(33.6,31),J]],1200,1.5,40.4,42.6)]
S=[[Stream(p,n,31*i+j+5,sp,.10,1.2,.34) for j,p in enumerate(c[3])] for i,c in enumerate(C) for n,sp in [(c[4],c[5])]]
for s in S:
  for q in s: q.S=np.maximum(1,np.round(q.S*T))/T                # whole laps, so the end meets the start
# home and the exile: blue
DI=[(12.5,41.9,90),(-4,38.5,130),(8.5,50,120),(21,51.5,190),(30,49.5,170),(44.4,33,120),(44.3,15.6,70),(-6,33.5,120),(10,36,60),(30.5,30.6,70),(24,40.3,80),(28.8,40.8,60),(51.5,35,60),(2.5,48,50),(33,55,70)]
def arc(lo,la,b): dx,dy=lo-J[0],la-J[1];return [J,(J[0]+dx*.5-dy*b,J[1]+dy*.5+dx*b),(lo,la)]
OUT=[Stream(arc(lo,la,.1 if i%2 else -.1),n*2,200+i,.12,1.2,1,.30) for i,(lo,la,n) in enumerate(DI)]
INN=[Stream(arc(lo,la,.1 if i%2 else -.1)[::-1],n*5,300+i,1.8,.10,1.2,.30) for i,(lo,la,n) in enumerate(DI)]
BAB=Stream([J,(36.1,33.4),(36.9,35.2),(39,35.9),(42,34.3),(44.42,32.54)],300,400,.1,.25,1,.30)
g=np.random.default_rng(7);DX=np.concatenate([np.c_[g.normal(lo,1.3,n),g.normal(la,.9,n)] for lo,la,n in DI]);DP=g.uniform(0,6.28,len(DX))
K=[(0,23.5,39,5900),(2.4,24,39,5600),(4.0,27,37,4300),(5.4,35.1,32.6,1250),(6.7,35.1,32.6,1150),(7.5,39.4,34,1650),(9.5,39.5,34,1600),(10.3,40,33.8,1750),(12.5,40,33.8,1680),(13.2,44,33,2700),(14.3,44,33,2650),(15.1,29.2,35.6,2350),(16.5,29.5,35.5,2300),(17.5,35,32.3,1050),(21.0,35,32.2,980),(22.0,24,37.8,3250),(23.5,25,37.5,3500),(24.2,40,33.8,1750),(25.5,40,33.8,1700),(26.2,37.6,27.9,1800),(27.5,37.6,28,1750),(28.4,48.5,35.6,3500),(30.1,48.5,35.6,3400),(31.2,19,41,4300),(33.2,19.5,41,4200),(34.0,34,31.8,1150),(36.9,33.6,31.5,1050),(37.9,32.6,35.7,2050),(40.2,32.6,35.6,1950),(41.3,17,41,4900),(42.5,17,41,4900),(43.6,25,38.5,6000),(46.4,25,38.5,5850),(47.5,35.1,32.3,1150),(49.4,35.1,32.3,1050),(50.6,23.5,39.5,5300),(53.0,23.5,39.5,5150),(54.2,25,38.5,5000),(56.5,26,38,4700),(57.8,35,33,1900),(60,35,33,1800),(61.4,24,39,5700),(62,23.5,39,5900)]
def cam(t): return LI.cam(K,min(max(t,0),T))
def war(i,t):
  a0,b0=C[i][6:8]
  a=1-seg(t,3.9,5.0)                                              # all at once: the opening,
  a=max(a,.95*seg(t,42.7+.06*i,43.1+.06*i)*(1-seg(t,46.3,47.2)))   # the count,
  a=max(a,seg(t,60.9,61.7))                                       # and the way back to the start
  return max(a,seg(t,a0-.05,a0+.1)*(1-seg(t,b0-.1,b0+.45)))
WIN=[(16.9,21.5),(53.6,61.2)]
won=lambda t:max(seg(t,a,a+.5)*(1-seg(t,b,b+.4)) for a,b in WIN)
TI=[(0,2.35,'How many times was|Israel *conquered?*','כמה פעמים כבשו את ישראל?'),(2.35,4.2,'At least|*13* *times*','לפחות 13 פעמים.'),(4.2,6.7,'Watch the|*blue* *light*','אבל שימו לב לאור הכחול.')]
HE=['אשור, מצפון.','בבל. הם שרפו את בית המקדש.','פרס.','אלכסנדר מוקדון.','רומא.','הפרסים, שוב.','הצבאות הערביים.','הטורקים, ממרכז אסיה.','הצלבנים, כל הדרך מאירופה.','צלאח א-דין.','הממלוכים, ממצרים.','העות\'מאנים. 400 שנה.','הבריטים.']
TI+=[(c[6],c[7]-(.0),'*%s*|%s'%(c[0].replace(' ','* *'),c[1].replace('*','')),h) for c,h in zip(C,HE)]
TI+=[(16.6,19.2,'And then? We|*won* *it* *back*','ואז? החזרנו אותה.'),(19.2,21.2,'Free for about|*80* *years*','לבערך 80 שנה.'),(42.6,44.3,'*13* conquerors','13 כובשים.'),(44.3,46.6,'All came from|*somewhere* *else*','כולם הגיעו ממקום אחר.'),
 (46.6,49.6,'The blue light?|*Never* *went* *out*','והאור הכחול? הוא אף פעם לא כבה.'),(49.6,51.3,'Some of us|*never* *left*','חלק מאיתנו אף פעם לא עזבו.'),(51.3,53.2,'The rest kept|*dreaming* *of* *home*','והשאר המשיכו לחלום על הבית.'),(53.2,56.6,'*1948*|We won it back','ב-1948 החזרנו אותה.'),
 (56.6,58.0,'*Colonizers,* eh?','קולוניאליסטים, אה?'),(58.0,60.4,'It was our *home*|all along','זה היה הבית שלנו כל הזמן.'),(60.4,61.6,'So, tell me|*again...*','אז תגידו לי שוב...')]
TI.sort()
SC=[(6.8,16.6,'Jewish Virtual Library'),(16.6,21.2,'Hasmonean state, 141 to 63 BCE'),(21.2,27.6,'Jewish Virtual Library'),(27.6,30.2,'Atsiz takes Jerusalem, 1073'),(30.2,35.0,'Jewish Virtual Library'),(35.0,37.2,'Jewish Virtual Library'),(37.2,42.6,'Jewish Virtual Library')]
def blue(img,M,t,wd):
  """the exile: blue specks far from home, and the roads out and back"""
  ex=seg(t,22.6,24.2)*(1-seg(t,54,57));vis=ex*(.35+.65*seg(t,49.6,50.4))*(1-.85*(seg(t,24,24.6)*(1-seg(t,42.6,43.2))))
  it=[(BAB,t+40,.8*seg(t,10.7,11.1)*(1-seg(t,12.5,13.1)),max(0,t-10.7))]
  it+=[(s,t+40,.9*seg(t,22.0,22.3)*(1-seg(t,23.4,24)),max(0,t-22.0)) for s in OUT]
  it+=[(s,t+40,seg(t,53.2,53.5)*(1-seg(t,60.7,61.4)),max(0,t-53.2)) for s in INN]
  blk=np.zeros((H,W,3),np.float32);on=any(x[2]>0 for x in it)
  if on: img=img+LI.light(blk,M,it,None,(255,150,40))
  if vis>.01:
    x,y=px(M,DX[:,0],DX[:,1]);L=np.zeros((H//2,W//2),np.float32);X=(x/2).astype(int);Y=(y/2).astype(int);k=(X>1)&(X<W//2-2)&(Y>210)&(Y<665)
    v=vis*(.65+.35*np.sin(t*3+DP))
    for a,b in ((0,0),(1,0),(0,1),(1,1)): np.maximum.at(L,(Y[k]+b,X[k]+a),v[k])
    gl=cv2.GaussianBlur(L,(0,0),3)*3;img=img+cv2.resize(L,(W,H))[...,None]*np.array([255,225,190],np.float32)+cv2.resize(gl,(W,H))[...,None]*np.array([255,140,40],np.float32)
  return img
def frame(t):
  c=cam(t);g_,M=ground(c);wd=1-.35*seg(c[2],2600,5600)
  it=[(s,t+60,wd*a*.9,99 if t<6 or t>42.65 else max(0,t-C[i][6])+.05) for i in range(13) for a in [war(i,t)] if a>.005 for s in S[i]]
  fr=(LI.light(g_,M,it) if it else np.clip(g_*.82,0,255)).astype(np.float32)
  fr=np.clip(blue(fr,M,t,wd),0,255).astype(np.float32)
  x,y=px(M,*J);z=(1500/c[2])**.35;w=won(t)
  hold=max([0]+[seg(t,C[i][6]+.7,C[i][6]+1.3)*(1-seg(t,C[i][7]+.1,C[i][7]+.5)) for i in range(13)]);hold=max(hold,1-seg(t,4,5),.9*seg(t,43,43.8)*(1-seg(t,46.3,47.2)),seg(t,61,61.8))
  hit=max([0]+[math.exp(-(t-C[i][6]-.9)*3.5) for i in range(13) if t>C[i][6]+.9 and t<C[i][7]+.3])
  if hold>0: halo(fr,x,y,(105+50*hit)*z,(30,110,255),(.75+.25*hit)*hold*(1-w))
  p=.9+.1*math.sin(t*5);f=max(w,seg(t,4.2,5.2)*(1-seg(t,6.6,7.2)),seg(t,46.9,47.6)*(1-seg(t,60.5,61.2)))
  for R,d in ((46*z,.92*(1-f)),):                               # a dark ring keeps the blue light readable inside the fire
    if d>0: X0,Y0=int(x),int(y);q=int(R*2.6);b_=np.s_[max(0,Y0-q):Y0+q,max(0,X0-q):X0+q];yy,xx=np.mgrid[b_[0].start:min(H,Y0+q),b_[1].start:min(W,X0+q)];fr[b_]*=(1-d*np.exp(-(((xx-x)**2+(yy-y)**2)/(1.15*R)**2)**2))[...,None]
  halo(fr,x,y,(52+70*f)*z*(1+.5*w),(255,140,40),(.95+.3*w)*p);halo(fr,x,y,(20+9*f+10*w)*z,(255,242,225),1.15*p)
  if w>0:                                                         # home again: a ring opens from the light
    for a0,_ in WIN:
      u=(t-a0-.1)/1.6
      if 0<u<1: o=np.zeros((H//2,W//2),np.float32);cv2.circle(o,(int(x/2),int(y/2)),int(30+420*(1-(1-u)**2)),(1-u)**1.5,3,cv2.LINE_AA);fr+=cv2.resize(cv2.GaussianBlur(o,(0,0),2.5),(W,H))[...,None]*np.array([255,190,110],np.float32)*1.6
  fr=np.clip(fr,0,255)
  for i,c_ in enumerate(C):                                       # where they came from
    a0,b0=c_[6:8];P=c_[3][0][0];al=min(seg(t,a0+.1,a0+.3),1-seg(t,b0-.15,b0));
    if al>0:
      X,Y=px(M,*P);tg=tag(c_[2],46,NAVY,WH);h=tg.shape[1]/2+30;dy=-78 if Y>600 else 84
      if i==9: X,dy=540,-150 if Y>650 else 90
      put2(fr,tg,min(max(X,h),W-h),min(max(Y+dy,540),1160),al)
  a=max(1-seg(t,3.8,4.1),seg(t,61,61.4)) if t<5 or t>60 else 0
  if a>0: put2(fr,tag('Israel',46,NAVY,GO),min(x+30,W-130),y+96,a)
  if 5.2<t<6.7 or 17.3<t<21.1 or 47.3<t<49.5 or 57.6<t<60.4: put2(fr,tag('Israel',50,NAVY,GO),x,y+(150 if 5<t<7 else 190),1)
  fr=fr*(1-.35*np.clip((560-LI._y)/110,0,1));fr=np.clip(fr,0,255).astype(np.uint8)
  for i,c_ in enumerate(C):
    if c_[6]<=t<c_[7]: fr=title(fr,'*%d* of 13'%(i+1),1235,96,1)
  u=t if t<61.6 else 0
  for a0,b0,s,he in TI:
    if a0<=u<b0: al=min(1 if a0==0 else seg(u,a0,a0+.12),1-seg(u,b0-.08,b0));al=seg(t,61.6,61.8) if t>=61.6 else al;fr=title(fr,s,350,124,al);LI.put(fr,ST.hetag(he),540,1370,al)
  for a0,b0,s in SC:
    if a0<=t<b0: LI.put(fr,tag(s,36,(8,14,32,150),WH),540,1480)
  if 56.9<t<60.3: LI.put(fr,tag('Follow @noamroz__',54,GO,(8,14,32,255)),540,1265,min(seg(t,56.9,57.1),1-seg(t,60.1,60.3)))
  return fr
if __name__=='__main__':
  if mode=='still':
    TS=[float(x) for x in sys.argv[2].split(',')]
    with Pool(4) as p: A_=[cv2.resize(x,(300,533),interpolation=cv2.INTER_AREA) for x in p.map(frame,TS,1)]
    n=8;A_+=[A_[0]*0]*((-len(A_))%n);cv2.imwrite(D+'conq_still.jpg',np.vstack([np.hstack(A_[i:i+n]) for i in range(0,len(A_),n)]))
  else: cv2.imwrite(D+'conquered_cover.jpg',frame(0),[1,93])
