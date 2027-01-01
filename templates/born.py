"""Countries with the same start as Israel: every light is 10 million dollars of foreign investment in 2025 (1 Jan 2027, second version of money.py).
Group: independent 1943 to 1948, no oil wealth, a war since. Numbers: UNCTAD World Investment Report 2026, annex table 1.
/tmp/li/wide2.jpg (the map made longer to the east, source/ext.py).   born.py still t,t,..|cover|full"""
import sys,os,math,subprocess
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import numpy as np,cv2
from multiprocessing import Pool
import lights as LI,stork as ST
from lights import D,W,H,e,seg,view,px,ground,Stream,tag,put,title,NAVY,GO,WH
from stork import halo,put2
mode=sys.argv[1];T=75.;OUT=D+'born.mp4'
IM=cv2.imread(D+'wide2.jpg').astype(np.float32);_l=72-np.arange(len(IM))/40.;_a=np.clip((_l-63)/4,0,1)[:,None,None];LI.IM=(IM*(1-_a)+np.array([52,26,10],np.float32)*_a).astype(np.uint8);LI.IM2=cv2.resize(LI.IM,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA);del IM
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
 EG=(15453,'Egypt',30.6,29.3,[(.5,0,30,.1),(.5,32,2,.1)]),
 JO=(2022,'Jordan',36.6,30.9,[(1,52,35,.1)]),
 LB=(2042,'Lebanon',35.85,33.95,[(1,48,42,.1)]),
 SA=(32628,'Saudi Arabia',45.2,24.4,[(.5,24,8,-.1),(.5,58,2,.1)]),
 AE=(48243,'Emirates',54.4,24.2,[(.6,70,-4,.1),(.4,62,48,-.1)]),
 PK=(1852,'Pakistan',69.5,30.2,[(.5,58,40,.1),(.5,62,12,.1)]),
 IN=(38891,'India',78.6,21.5,[(.45,64,-6,.1),(.35,96,2,-.1),(.2,100,34,.1)]),
 LK=(1044,'Sri Lanka',80.75,7.6,[(1,94,-8,.1)]),
 KR=(15804,'South Korea',127.8,36.4,[(.6,160,46,.1),(.25,150,16,-.1),(.15,108,44,.1)]),
 IL=(26222,'Israel',34.95,31.9,[(.9,-30,43,None),(.06,12,55,.08),(.04,58,46,.06)]))
def path(k,sh,lo,la,b):
  x,y=A[k][2:4]
  if b is None: return [(lo,la),(-12,39),(4,37.6),(19,35.2),(29,33.3),(x,y)]
  dx,dy=x-lo,y-la;return [(lo,la),(lo+dx*.5-dy*b,la+dy*.5+dx*b),(x,y)]
S={}
for i,(k,v) in enumerate(A.items()):
  S[k]=[]
  for j,(sh,lo,la,b) in enumerate(v[4]):
    s=Stream(path(k,sh,lo,la,b),max(1,round(v[0]*sh/10)),i*9+j+3,(3.6 if v[0]>60000 else 2.6) if b is not None else 2.0,.22 if v[0]>20000 and k!='IL' else .10,1.3,.13);s.S=np.maximum(1,np.round(s.S*T))/T;S[k].append(s)
K=[(0,20,41,5900),(2.8,21,41,5600),(6.0,27,38.5,5300),(7.2,51,27,2900),(10.0,51.2,26.8,2700),(11.6,80,29,9300),(18.4,81,29,9000),(19.6,36,32.6,1500),(22.0,36.1,32.5,1400),(23.3,70,29.4,2900),(26.2,70.2,29.2,2750),(27.5,79,21,4000),(30.4,79,21,3800),(32.2,127,37,2500),(38.0,127.4,36.6,2150),(39.8,35,32.6,1800),(43.4,34.9,32.3,1450),(44.8,36,36,5600),(58.9,36,36,5300),(60.2,35,32.4,2100),(61.6,35,32.2,2000),(63.2,35,33,6600),(70.6,35,33,6900),(72.2,20,41,5850),(75,20,41,5900)]
cam=lambda t:LI.cam(K,min(max(t,0),T))
# who is bright when; the rest step back
GR7='LB JO PK IN LK KR IL'
F=[(6.4,10.4,'AE SA'),(10.4,18.9,GR7),(18.9,22.4,'LB JO'),(22.4,26.6,'PK'),(26.6,31,'IN'),(31,38.6,'KR'),(38.6,44,'IL'),(59.3,61.9,'IL'),(61.9,71,'-')]
def amt(k,t):
  a=1.
  for t0,t1,s in F:
    if k not in s.split(): a=min(a,1-.80*seg(t,t0-.3,t0+.3)*(1-seg(t,t1-.3,t1+.3)))
  return a*(1-.8*seg(t,43.9,44.7)*(1-seg(t,58.9,59.5)))
# name, value, when it fills (in step with the narration). Two lists, best first: investment per person, then GDP per person (World Bank, 2025)
BAR=[(43.9,50.0,2600,10,[('Israel',2600,45.8),('Lebanon',350,48.1),('S. Korea',310,48.15),('Jordan',170,48.2),('Sri Lanka',48,48.25),('India',27,48.3),('Pakistan',7,48.35)]),
     (50.0,59.2,60900,100,[('Israel',60900,54.2),('Emirates',53400,56.7),('S. Korea',36400,52.4),('Lebanon',6300,51.7),('Jordan',5300,51.5),('Sri Lanka',5000,51.3),('India',2700,51.1),('Pakistan',1600,50.9)])]
g_=np.random.default_rng(3);BP=[g_.uniform(0,1,900),g_.normal(0,1,900),g_.uniform(.7,1.3,900)]
def bars(fr,t):
  for a0,b0,mx,rd,R in BAR:
    al=seg(t,a0+.15,a0+.6)*(1-seg(t,b0-.35,b0))
    if al<=0: continue
    base=max(al,seg(t,44.05,44.5)*(1-seg(t,58.8,59.2)));m=np.clip((LI._y-500)/60,0,1)*np.clip((1330-LI._y)/40,0,1);fr=fr*(1-.66*base*m);L=np.zeros((2,H//2,W//2),np.float32);dy=106 if len(R)==7 else 92
    for i,(n,v,b) in enumerate(R):
      y=585+i*dy;u=1-(1-seg(t,b,b+(1.1 if n=='Israel' else .6)))**3;ln=430*v/mx*u;x0=400;me=n=='Israel';on=seg(t,b-.1,b+.1);c=int(round(900*v/mx));p=(BP[0][:c]+t*.28*BP[2][:c])%1
      if on>0:
        X=((x0+p*ln)/2).astype(int);Y=((y+BP[1][:c]*9)/2).astype(int);np.maximum.at(L[int(me)],(Y,X),.9*al);cv2.line(L[int(me)],(x0//2,y//2),(int((x0+ln)/2),y//2),.55*al,10,cv2.LINE_AA)
      nm=tag(n,54,(0,0,0,0),GO if me else WH);put2(fr,nm,x0-2-nm.shape[1]/2,y,al*(1 if me else .55+.45*on))
      q=rd if v>99 else 1;tx=tag('$%s'%format(int(round(v*u/q)*q),',') if on>0 else '?',58,(0,0,0,0),GO if me else WH)
      if on>0 or me: put2(fr,tx,x0+ln+tx.shape[1]/2-16,y,al)
    for q,tint in ((0,(40,150,255)),(1,(255,165,50))):
      gl=cv2.resize(cv2.GaussianBlur(L[q],(0,0),5)*1.5,(W,H));o=cv2.resize(L[q],(W,H));fr=fr+o[...,None]*np.array([215,240,255],np.float32)*.8+gl[...,None]*np.array(tint,np.float32)
    fr=np.clip(fr,0,255)
  return fr
TI=[(0,2.8,'Every light is|*$10* *million*','כל אור כאן הוא 10 מיליון דולר.'),(2.8,6.2,'Foreign investment|in *2025*','השקעות זרות, בשנה אחת: 2025.'),(6.2,8.4,'Emirates:|*$48* *billion*','האמירויות: 48 מיליארד.'),(8.4,10.2,'But they sit|on *oil*','אבל הן יושבות על נפט.'),
 (10.2,13.6,'Who had the|*same* *start?*','ולמי הייתה התחלה כמו שלנו?'),(13.6,16,'Independent|*1943* to *1948*','קיבלו עצמאות בין 1943 ל-1948.'),(16,18.8,'No oil wealth.|All saw *war*','בלי עושר מנפט. וכולן עברו מלחמות.'),
 (18.8,22.4,'Lebanon, Jordan:|about *$2B* each','לבנון וירדן: בערך 2 מיליארד לכל אחת.'),(22.4,26.4,'Pakistan: *$2B* for|250M people','פקיסטן: 2 מיליארד, ל-250 מיליון איש.'),(26.4,30.8,'India: *$39B* for|1.5B people','הודו: 39 מיליארד, למיליארד וחצי איש.'),
 (30.8,33.8,'South Korea: born|*1948,* like Israel','דרום קוריאה: נולדה ב-1948, כמו ישראל.'),(33.8,36,'An *enemy*|next door, too','וגם לה יש אויב מעבר לגבול.'),(36,38.4,'South Korea:|*$16* *billion*','דרום קוריאה: 16 מיליארד.'),(38.4,41.3,'Tiny Israel:|*$26* *billion*','ישראל הקטנה: 26 מיליארד.'),(41.3,43.8,'A *record.*|In a year of *war*','שיא. ועוד בשנה של מלחמה.'),
 (43.8,50,'Investment|*per* *person*','ההשקעות, לכל תושב.'),(50,56.4,'And *GDP*|per person?','והתוצר לנפש?'),(56.4,59,'More than the|*Emirates*','יותר מהאמירויות, עם כל הנפט.'),
 (59,61.9,"Israel's *treasure?*|What people *build*",'האוצר של ישראל? מה שאנשים בונים.'),(61.9,65,'Mobileye: in|*230M* cars','מובילאיי: ביותר מ-230 מיליון מכוניות.'),(65,68,'Moovit: in|*112* countries','מוביט: ב-112 מדינות.'),(68,71,'PillCam: a *camera*|you swallow','פילקאם: מצלמה שבולעים.'),
 (71,73,'Which one have|*you* used?','במה מהם אתם השתמשתם?'),(73,74.6,'Now look at|the map *again*','ועכשיו תסתכלו שוב על המפה.')]
U='UNCTAD, World Investment Report 2026'
SC=[(0,13.6,U),(13.6,18.8,'Encyclopedia.com; World Bank (resources)'),(18.8,41.3,U+'; World Bank'),(41.3,43.8,'Israel Finance Ministry, 2026'),(43.8,50,'2025. UNCTAD; World Bank, UN'),(50,59,'World Bank, 2025, current US$'),(61.9,65,'Mobileye, 2026. Built in Jerusalem'),(65,68,'Moovit. Built in Israel, 2012'),(68,71,'European Patent Office. Inventor: Gavriel Iddan'),(71,75,U)]
B=lambda k:'%s $%dB'%(A[k][1],round(A[k][0]/1000))
# label, key, from, to, dx, dy
PL=[('Israel','IL',0,6.3,0,62),(B('AE'),'AE',7,10.3,0,105),(B('SA'),'SA',7,10.3,-60,90),
 ('Israel 1948','IL',13.7,18.5,0,-62),('Jordan 1946','JO',14.6,18.5,40,62),('Lebanon 1943','LB',14.2,18.5,90,-140),('Pakistan 1947','PK',15,18.5,30,-62),('India 1947','IN',15.4,18.5,40,62),('Sri Lanka 1948','LK',15.8,18.5,30,62),('South Korea 1948','KR',16.2,18.5,-60,-62),
 (B('LB'),'LB',19.5,22.3,60,-80),(B('JO'),'JO',19.5,22.3,90,85),(B('PK'),'PK',23.1,26.4,0,90),(B('IN'),'IN',27.2,30.8,0,120),('South Korea','KR',32,36,0,105),(B('KR'),'KR',36,38.4,0,105),(B('IL'),'IL',39.7,43.8,0,120),('Israel','IL',59.9,71,0,80),
 *[(B(k),k,71.5+.04*i,73,dx,dy) for i,(k,dx,dy) in enumerate((('IL',-70,-50),('UK',-20,-62),('DE',150,10),('FR',-70,52),('ES',40,58),('EG',-190,14)))],('Israel','IL',73.2,75,0,62)]
# the other way round: what was built here goes out to the world (green, so it isn't read as money)
def outp(lo,la,b): dx,dy=lo-34.95,la-31.9;return [(34.95,31.9),(34.95+dx*.5-dy*b,31.9+dy*.5+dx*b),(lo,la)]
GO_=[Stream(outp(*q),n,70+i,.1,2.6,.8,.16) for i,(q,n) in enumerate((((-28,44,.12),1100),((4,58,-.1),900),((36,68,.05),500),((84,54,-.12),600),((98,28,.12),900),((88,2,.1),600),((40,-24,-.06),600),((-10,-8,.12),700)))]
for q in GO_: q.S=np.maximum(1,np.round(q.S*T))/T
from PIL import Image,ImageDraw
def icon(k):
  z=4;im=Image.new('RGBA',(420*z,260*z));d=ImageDraw.Draw(im);R=lambda *a:[v*z for v in a];w=(255,255,255,255);n=(10,22,48,255);g=(120,255,170,255);y=(255,216,60,255)
  if k=='car':
    d.polygon(R(205,150,420,60,420,240),fill=(120,255,170,70));d.rounded_rectangle(R(10,120,230,190),26*z,fill=w);d.polygon(R(50,124,84,66,166,66,206,124),fill=w);d.polygon(R(68,120,92,80,120,80,120,120),fill=n);d.polygon(R(132,120,132,80,160,80,186,120),fill=n)
    for x in (68,178): d.ellipse(R(x-29,161,x+29,219),fill=n,outline=w,width=7*z);d.ellipse(R(x-9,181,x+9,199),fill=w)
    d.ellipse(R(196,134,222,160),fill=g)
  if k=='bus':
    d.rounded_rectangle(R(20,50,290,200),28*z,fill=w)
    for i in range(4): d.rounded_rectangle(R(40+i*61,74,90+i*61,126),9*z,fill=n)
    for x in (84,226): d.ellipse(R(x-29,170,x+29,228),fill=n,outline=w,width=7*z);d.ellipse(R(x-9,190,x+9,208),fill=w)
    d.polygon(R(316,92,394,92,355,172),fill=g);d.ellipse(R(308,20,402,114),fill=g);d.ellipse(R(336,48,374,86),fill=n)
  if k=='pill':
    d.rounded_rectangle(R(40,70,380,190),60*z,fill=w);d.rounded_rectangle(R(230,70,380,190),60*z,fill=(140,215,255,255));d.rectangle(R(226,70,300,190),fill=(140,215,255,255))
    d.ellipse(R(286,92,362,168),fill=n);d.ellipse(R(304,110,344,150),fill=g);d.ellipse(R(326,114,338,126),fill=w)
    for i in range(3): d.rounded_rectangle(R(80+i*42,104,104+i*42,156),8*z,fill=(40,60,100,255))
  return np.asarray(im.resize((420,260),Image.LANCZOS))
IC=[(61.9,65,icon('car')),(65,68,icon('bus')),(68,71,icon('pill'))]
def frame(t):
  c=cam(t);g,M=ground(c);t0=t+60
  wd=1-.42*seg(c[2],2600,5000)*seg(c[2],0,1)
  fr=LI.light(g,M,[(s,t0,wd*amt(k,t),99) for k in A if k!='IL' for s in S[k]]).astype(np.float32)
  blk=np.zeros((H,W,3),np.float32);fr=np.clip(fr+LI.light(blk,M,[(s,t0,(.55+.45*wd)*amt('IL',t),99) for s in S['IL']],None,(255,150,40)),0,255)
  z=(5600/c[2])**.55
  ga=seg(t,61.7,62.3)*(1-seg(t,70.8,71.3))
  if ga>0: blk[:]=0;fr=np.clip(fr+LI.light(blk,M,[(q,t0,.8*ga,t-61.7 if t<68 else 99) for q in GO_],None,(150,255,90)),0,255)
  for k,v in A.items():                                         # the pool of light: its AREA follows the amount
    x,y=px(M,*v[2:4]);r=2.9*math.sqrt(v[0]/1000)*z;a=amt(k,t)*(.92+.08*math.sin(t*4+v[2]));f=seg(y,430,540)
    if -200<x<W+200 and -200<y<H+200: halo(fr,x,y,r*1.5,(255,165,60) if k=='IL' else (60,170,255),.95*a*f);halo(fr,x,y,r*.62,(255,250,240),1.0*a*f)
  fr=bars(fr,t)
  for a0,b0,ic in IC:
    if a0<=t<b0: put2(fr,ic,540,640+6*math.sin(t*2.5),min(seg(t,a0,a0+.3),1-seg(t,b0-.2,b0)))
  for n,k,a0,b0,dx,dy in PL:
    if a0<=t<b0 or (a0==0 and t<0):
      X,Y=px(M,*A[k][2:4]);tg=tag(n,44,NAVY,GO if k=='IL' else WH);h=tg.shape[1]/2+24
      if 430<Y<1330 and -60<X<W+60: put2(fr,tg,min(max(X+dx,h),W-h),Y+dy,min(1 if a0==0 else seg(t,a0,a0+.25),1 if b0>74.9 else 1-seg(t,b0-.25,b0),seg(Y,430,490)))
  fr=fr*(1-.35*np.clip((560-LI._y)/110,0,1));fr=np.clip(fr,0,255).astype(np.uint8)
  for a0,b0,s,he in TI:
    if (a0<=t or a0==0) and t<b0: al=min(1 if a0==0 else seg(t,a0,a0+.15),1-seg(t,b0-.12,b0));fr=title(fr,s,350,124,al);put(fr,ST.hetag(he),540,1370,al)
  if t>=74.6: al=seg(t,74.6,74.8);fr=title(fr,TI[0][2],350,124,al);put(fr,ST.hetag(TI[0][3]),540,1370,al)
  for a0,b0,s in SC:
    if a0<=t<b0 or (a0==0 and t<0): put(fr,tag(s,36,(8,14,32,150),WH),540,1480)
  if 71.3<t<73: put(fr,tag('Follow @noamroz__',54,GO,(8,14,32,255)),540,1256,min(seg(t,71.3,71.5),1-seg(t,72.8,73)))
  return fr
def full(i):
  t=i/30;N=int(T*30);fr=frame(t);X=12
  if i>=N-X: a=(i-(N-X)+1)/(X+1);fr=cv2.addWeighted(fr,1-a,frame(t-T),a,0)
  return fr
if __name__=='__main__':
  if mode=='still':
    TS=[float(x) for x in sys.argv[2].split(',')]
    with Pool(4) as p: A_=[cv2.resize(x,(360,640),interpolation=cv2.INTER_AREA) for x in p.map(frame,TS,1)]
    n=6;A_+=[A_[0]*0]*((-len(A_))%n);cv2.imwrite(D+'born_still.jpg',np.vstack([np.hstack(A_[i:i+n]) for i in range(0,len(A_),n)]))
  elif mode=='cover': cv2.imwrite(D+'born_cover.jpg',frame(0),[1,93])
  else:
    wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-i',D+'born_mix.wav','-map','0:v','-map','1:a','-c:a','aac','-b:a','192k','-c:v','libx264','-crf','20','-maxrate','9M','-bufsize','18M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',OUT],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for fr in p.imap(full,range(int(T*30)),4): wr.stdin.write(fr.tobytes())
    wr.stdin.close();wr.wait();print(OUT)
