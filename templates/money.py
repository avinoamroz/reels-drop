"""Where the world's money lands: every light is 10 million dollars of foreign investment in 2025 (1 Jan 2027).
Look and engine: lights.py and stork.py. Numbers: UNCTAD World Investment Report 2026, annex table 1 (FDI inflows, 2025).
/tmp/li/wide.jpg.   money.py still t,t,..|cover|full"""
import sys,os,math,subprocess
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import numpy as np,cv2
from multiprocessing import Pool
import lights as LI,stork as ST
from lights import D,W,H,e,seg,view,px,ground,Stream,tag,put,title,NAVY,GO,WH
from stork import halo,put2
mode=sys.argv[1];T=49.5;OUT=D+'money_map.mp4'
# million dollars, name, lon, lat, where the lights come from (share, lon, lat, bend). Only the AMOUNT is data; routes are a drawing (Israel: about 90% from America is data)
A=dict(
 UK=(75206,'UK',-1.5,52.6,[(.55,-30,59,.12),(.45,-30,46,-.1)]),
 DE=(74272,'Germany',10.2,51,[(.45,-6,71,-.05),(.3,42,61,.1),(.25,46,45,-.1)]),
 FR=(21908,'France',2.5,46.8,[(.6,-30,41,.1),(.4,18,58,.1)]),
 ES=(19927,'Spain',-3.7,40.2,[(.7,-30,33,.1),(.3,14,50,.1)]),
 IT=(8881,'Italy',12.4,42.9,[(.5,-28,36,-.1),(.5,20,56,.05)]),
 SE=(30316,'Sweden',15.5,60,[(.6,-30,68,-.1),(.4,50,62,.1)]),
 PL=(13915,'Poland',19.5,52.2,[(.5,-20,66,-.1),(.5,48,54,.1)]),
 GR=(12860,'Greece',22.4,39.3,[(.5,-28,38,.06),(.5,34,52,.1)]),
 TR=(12478,'Turkey',33.5,39.4,[(.5,8,54,-.1),(.5,62,44,.1)]),
 EG=(15453,'Egypt',30.6,29.3,[(.4,0,30,.1),(.6,62,18,.1)]),
 JO=(2022,'Jordan',36.6,30.9,[(1,58,30,.1)]),
 LB=(2042,'Lebanon',35.85,33.95,[(1,48,42,.1)]),
 SA=(32628,'Saudi Arabia',45.2,24.4,[(.5,24,8,-.1),(.5,82,30,.1)]),
 AE=(48243,'Emirates',54.4,24.2,[(.5,90,14,.1),(.3,88,38,-.1),(.2,46,4,.1)]),
 IL=(26222,'Israel',34.95,31.9,[(.9,-30,43,None),(.06,12,55,.08),(.04,74,33,.06)]))
def path(k,sh,lo,la,b):
  x,y=A[k][2:4]
  if b is None: return [(lo,la),(-12,39),(4,37.6),(19,35.2),(29,33.3),(x,y)]
  dx,dy=x-lo,y-la;return [(lo,la),(lo+dx*.5-dy*b,la+dy*.5+dx*b),(x,y)]
S={}
for i,(k,v) in enumerate(A.items()):
  S[k]=[]
  for j,(sh,lo,la,b) in enumerate(v[4]):
    s=Stream(path(k,sh,lo,la,b),max(1,round(v[0]*sh/10)),i*9+j+3,(3.6 if v[0]>60000 else 2.6) if b is not None else 2.0,.22 if v[0]>20000 and k!='IL' else .10,1.3,.13);s.S=np.maximum(1,np.round(s.S*T))/T;S[k].append(s)
K=[(0,20,41,5900),(2.8,19,41.5,5600),(4.2,17,43,5300),(5.8,13,46,4700),(7,4.2,51.2,2500),(9.5,4.6,51,2350),(10.5,2.8,46.6,1900),(12.2,2.9,46.4,1800),(13.6,21,38.5,5000),(15,23,37.5,4700),(16.3,34.2,32.5,1500),(18.2,34.4,32.2,1350),(19.7,18,39.0,4000),(21.3,18,39.0,3900),(22.5,34.5,32.3,1400),(24.7,34.6,32.1,1250),(26,33.6,33.6,2150),(28.3,33.8,33.4,2050),(29.7,45.5,28.0,3000),(31.6,45.8,27.8,2850),(33,24,40,5900),(39,24,40,5700),(40.2,8,38.5,6000),(42.4,9,38.5,5800),(43.8,20,41,5800),(49.5,20,41,5900)]
cam=lambda t:LI.cam(K,min(max(t,0),T))
# who is bright when; the rest step back
F=[(6.3,9.7,'UK DE'),(9.7,12.5,'FR'),(15.3,18.5,'IL'),(18.5,21.5,'IL FR'),(21.5,24.9,'IL'),(24.9,28.5,'EG TR JO LB IL'),(28.5,31.9,'AE SA IL'),(39.2,42.7,'IL')]
def amt(k,t):
  a=1.
  for t0,t1,s in F:
    if k not in s.split(): a=min(a,1-.80*seg(t,t0-.3,t0+.3)*(1-seg(t,t1-.3,t1+.3)))
  return a*(1-.8*seg(t,31.7,32.5)*(1-seg(t,39,39.6)))
BAR=[('Emirates',4200),('Sweden',2900),('Israel',2600),('UK',1100),('Germany',900),('France',330),('Egypt',140)]
g_=np.random.default_rng(3);BP=[g_.uniform(0,1,900),g_.normal(0,1,900),g_.uniform(.7,1.3,900)]
BT=[33.0,34.4,35.8,36.9,37.1,37.35,37.9]   # in step with the narration
def bars(fr,t):
  al=seg(t,31.9,32.5)*(1-seg(t,38.9,39.3))
  if al<=0: return fr
  m=np.clip((LI._y-500)/60,0,1)*np.clip((1330-LI._y)/40,0,1);fr=fr*(1-.62*al*m);L=np.zeros((2,H//2,W//2),np.float32)
  for i,(n,v) in enumerate(BAR):
    y=585+i*106;u=1-(1-seg(t,BT[i],BT[i]+.7))**3;a=al*seg(t,BT[i]-.15,BT[i]+.1);ln=430*v/4200*u;x0=400;me=n=='Israel'
    if a<=0: continue
    c=int(900*v/4200);p=(BP[0][:c]+t*.28*BP[2][:c])%1
    X=((x0+p*ln)/2).astype(int);Y=((y+BP[1][:c]*9)/2).astype(int);np.maximum.at(L[int(me)],(Y,X),.9*a);cv2.line(L[int(me)],(x0//2,y//2),(int((x0+ln)/2),y//2),.55*a,10,cv2.LINE_AA)
    put2(fr,tag(n,54,(0,0,0,0),GO if me else WH),x0-2-tag(n,54,(0,0,0,0),GO if me else WH).shape[1]/2,y,a)
    tx=tag('$%s'%format(int(round(v*u/10)*10),','),58,(0,0,0,0),GO if me else WH);put2(fr,tx,x0+ln+tx.shape[1]/2-16,y,a)
  for q,tint in ((0,(40,150,255)),(1,(255,165,50))):
    gl=cv2.resize(cv2.GaussianBlur(L[q],(0,0),5)*1.5,(W,H));o=cv2.resize(L[q],(W,H));fr=fr+o[...,None]*np.array([215,240,255],np.float32)*.8+gl[...,None]*np.array(tint,np.float32)
  return np.clip(fr,0,255)
TI=[(0,2.8,'Every light is|*$10* *million*','כל אור כאן הוא 10 מיליון דולר.'),(2.8,6.2,'Foreign investment|in *2025*','השקעות זרות, בשנה אחת: 2025.'),(6.2,9.6,'UK and Germany:|about *$75B* each','בריטניה וגרמניה: בערך 75 מיליארד לכל אחת.'),(9.6,12.4,'France:|*$22* *billion*','צרפת: 22 מיליארד.'),
 (12.4,15.2,'Now, can you|find *Israel?*','עכשיו, תמצאו את ישראל?'),(15.2,18.4,'Tiny Israel:|*$26* *billion*','ישראל הקטנה: 26 מיליארד.'),(18.4,21.4,'In 2025, that\'s|more than *France*','ב-2025, זה יותר מצרפת.'),(21.4,24.8,'A *record.*|In a year of *war*','שיא. ועוד בשנה של מלחמה.'),
 (24.8,28.4,'And next door?|Egypt: *$15* *billion*','ואצל השכנים? מצרים: 15 מיליארד.'),(28.4,31.8,'But look east.|Emirates: *$48* *billion*','אבל תראו מזרחה. האמירויות: 48 מיליארד.'),(31.8,39.2,'Now split it|*per* *person*','ועכשיו, כמה זה לכל תושב?'),(39.2,42.6,'From the *US,*|mostly for *software*','רוב הכסף מארה"ב, ורובו לתוכנה.'),
 (42.6,46.2,'Which country|*surprised* you?','איזו מדינה הפתיעה אתכם?'),(46.2,49.1,'Now look at|the map *again*','ועכשיו תסתכלו שוב על המפה.')]
U='UNCTAD, World Investment Report 2026'
SC=[(0,15.2,U),(15.2,21.4,U),(21.4,24.8,'Israel Finance Ministry, 2026'),(24.8,31.8,U),(31.8,39.2,'2025. UNCTAD; World Bank, UN, ONS'),(39.2,42.6,'Share of deals. Finance Ministry, 2026'),(42.6,49.5,U)]
B=lambda k:'%s $%dB'%(A[k][1],round(A[k][0]/1000))
# label, key, from, to, dx, dy
PL=[('Israel','IL',0,5.9,0,62),(B('UK'),'UK',6.6,9.6,0,110),(B('DE'),'DE',6.6,9.6,-20,110),(B('FR'),'FR',10,12.4,0,110),(B('IL'),'IL',15.9,18.5,0,120),(B('FR'),'FR',19,21.4,40,75),(B('IL'),'IL',19,21.4,-20,75),('Israel','IL',21.9,24.9,0,120),
 (B('TR'),'TR',25.6,28.4,0,68),(B('EG'),'EG',25.4,28.4,-60,85),(B('LB'),'LB',26.2,28.4,200,-38),(B('IL'),'IL',25.4,28.4,-215,-10),(B('JO'),'JO',26.2,28.4,175,40),(B('AE'),'AE',29.2,31.8,-40,-90),(B('SA'),'SA',29.2,31.8,-110,90),(B('IL'),'IL',29.2,31.8,40,-75),('Israel','IL',39.7,42.5,-20,72),
 *[(B(k),k,43.2+.1*i,46.2,dx,dy) for i,(k,dx,dy) in enumerate((('UK',-20,-62),('DE',150,10),('FR',-70,52),('ES',40,58),('TR',80,-52),('IL',-70,-50),('EG',-190,14),('AE',-40,-55)))],('Israel','IL',46.4,49.5,0,62)]
def frame(t):
  c=cam(t);g,M=ground(c);t0=t+60
  wd=1-.42*seg(c[2],2600,5000)*seg(c[2],0,1)
  fr=LI.light(g,M,[(s,t0,wd*amt(k,t),99) for k in A if k!='IL' for s in S[k]]).astype(np.float32)
  blk=np.zeros((H,W,3),np.float32);fr=np.clip(fr+LI.light(blk,M,[(s,t0,(.55+.45*wd)*amt('IL',t),99) for s in S['IL']],None,(255,150,40)),0,255)
  z=(5600/c[2])**.55
  for k,v in A.items():                                         # the pool of light: its AREA follows the amount
    x,y=px(M,*v[2:4]);r=2.9*math.sqrt(v[0]/1000)*z;a=amt(k,t)*(.92+.08*math.sin(t*4+v[2]));f=seg(y,430,540)
    if -200<x<W+200 and -200<y<H+200: halo(fr,x,y,r*1.5,(255,165,60) if k=='IL' else (60,170,255),.95*a*f);halo(fr,x,y,r*.62,(255,250,240),1.0*a*f)
  fr=bars(fr,t)
  for n,k,a0,b0,dx,dy in PL:
    if a0<=t<b0 or (a0==0 and t<0):
      X,Y=px(M,*A[k][2:4]);tg=tag(n,44,NAVY,GO if k=='IL' else WH);h=tg.shape[1]/2+24
      if 430<Y<1330 and -60<X<W+60: put2(fr,tg,min(max(X+dx,h),W-h),Y+dy,min(1 if a0==0 else seg(t,a0,a0+.25),1 if b0>49 else 1-seg(t,b0-.25,b0),seg(Y,430,490)))
  fr=fr*(1-.35*np.clip((560-LI._y)/110,0,1));fr=np.clip(fr,0,255).astype(np.uint8)
  for a0,b0,s,he in TI:
    if (a0<=t or a0==0) and t<b0: al=min(1 if a0==0 else seg(t,a0,a0+.15),1-seg(t,b0-.12,b0));fr=title(fr,s,350,124,al);put(fr,ST.hetag(he),540,1370,al)
  if t>=49.1: al=seg(t,49.1,49.3);fr=title(fr,TI[0][2],350,124,al);put(fr,ST.hetag(TI[0][3]),540,1370,al)
  for a0,b0,s in SC:
    if a0<=t<b0 or (a0==0 and t<0): put(fr,tag(s,36,(8,14,32,150),WH),540,1480)
  if 42.9<t<46.2: put(fr,tag('Follow @noamroz__',54,GO,(8,14,32,255)),540,1272,min(seg(t,42.9,43.1),1-seg(t,46,46.2)))
  return fr
def full(i):
  t=i/30;N=int(T*30);fr=frame(t);X=12
  if i>=N-X: a=(i-(N-X)+1)/(X+1);fr=cv2.addWeighted(fr,1-a,frame(t-T),a,0)
  return fr
if __name__=='__main__':
  if mode=='still':
    TS=[float(x) for x in sys.argv[2].split(',')]
    with Pool(4) as p: A_=[cv2.resize(x,(360,640),interpolation=cv2.INTER_AREA) for x in p.map(frame,TS,1)]
    n=6;A_+=[A_[0]*0]*((-len(A_))%n);cv2.imwrite(D+'money_still.jpg',np.vstack([np.hstack(A_[i:i+n]) for i in range(0,len(A_),n)]))
  elif mode=='cover': cv2.imwrite(D+'money_map_cover.jpg',frame(0),[1,93])
  else:
    wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-i',D+'money_mix.wav','-map','0:v','-map','1:a','-c:a','aac','-b:a','192k','-c:v','libx264','-crf','20','-maxrate','9M','-bufsize','18M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',OUT],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for fr in p.imap(full,range(int(T*30)),4): wr.stdin.write(fr.tobytes())
    wr.stdin.close();wr.wait();print(OUT)
