"""Pride parades, city by city, 2007 to 2026 (1 Jan 2027): a ring of 20 beads per city, one per summer, and a rainbow of lights where it marched.
Look: lights.py. /tmp/li: wide.jpg, med_b.jpg.   pride.py still T,T,..|cover|full A B OUT"""
import sys,os,math,subprocess
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import numpy as np,cv2
from multiprocessing import Pool
import lights as LI
from lights import D,W,H,FY,C,e,seg,view,px,tag,put,title,NAVY,GO,WH
from stork import halo,put2,hetag
mode=sys.argv[1];T=48.;G0,GT,PX=30.95,34.35,600
RB=np.array([(60,60,255),(40,150,255),(50,235,255),(90,220,80),(255,150,50),(240,80,190)],np.float32)   # BGR, red to violet
MB=cv2.imread(D+'med_b.jpg');_h,_w=MB.shape[:2];_yy,_xx=np.mgrid[0:_h,0:_w].astype(np.float32);FE=np.clip(np.minimum.reduce([_xx,_w-1-_xx,_yy,_h-1-_yy])/110,0,1)
PY=[(cv2.resize(MB,None,fx=1/d,fy=1/d,interpolation=cv2.INTER_AREA),cv2.resize(FE,None,fx=1/d,fy=1/d,interpolation=cv2.INTER_AREA),d) for d in (1,2,4)]
def land(c):
  M=view(c);d=40;A=np.array([[M[0]/d,0,540+(-30-M[2])*M[0]],[0,M[1]/d,FY-(72-M[3])*M[1]]])
  a=cv2.warpAffine(LI.IM,A,(W,H),flags=cv2.INTER_AREA if M[1]/d<.7 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
  if M[1]>70:
    mb,fe,dd=PY[0 if M[1]>420 else 1 if M[1]>210 else 2];p=PX/dd;A=np.array([[M[0]/p,0,540+(G0-M[2])*M[0]],[0,M[1]/p,FY-(GT-M[3])*M[1]]])
    b=cv2.warpAffine(mb,A,(W,H),flags=cv2.INTER_AREA if M[1]<p*.9 else cv2.INTER_CUBIC).astype(np.float32);al=(cv2.warpAffine(fe,A,(W,H))*seg(M[1],70,100))[...,None];a=a*(1-al)+b*al
  g=a.mean(-1,keepdims=True);return (g+(a-g)*.8)*.58*LI.SH,M
# ---- years with the city's main march through the streets, allowed by the authorities, 2007..2026
Y=lambda *off:[y not in off for y in range(2007,2027)]
ON=lambda *on:[y in on for y in range(2007,2027)]
R_=range
CI=dict(amm=(35.93,31.95,'Amman',ON()),dam=(36.3,33.51,'Damascus',ON()),cai=(31.24,30.04,'Cairo',ON()),bei=(35.5,33.89,'Beirut',ON()),
 ist=(28.98,41.01,'Istanbul',ON(*R_(2007,2015))),nic=(33.37,35.18,'Nicosia',ON(*R_(2014,2020),*R_(2022,2027))),
 tlv=(34.78,32.08,'Tel Aviv',Y(2020,2024,2025)),jer=(35.21,31.77,'Jerusalem',Y(2020)),
 lon=(-.12,51.5,'London',Y(2020,2021)),par=(2.35,48.86,'Paris',Y(2020)),ber=(13.4,52.52,'Berlin',Y(2020)),mad=(-3.7,40.42,'Madrid',Y(2020)),ath=(23.73,37.98,'Athens',Y(2020)),
 bel=(20.46,44.8,'Belgrade',ON(2010,*R_(2014,2020),*R_(2021,2027))),mos=(37.62,55.75,'Moscow',ON()))
N={k:sum(v[3]) for k,v in CI.items()}
K=[(-.6,35.0,32.1,0,1120),(0,35.0,32.1,0,1100),(3,35.0,32.0,0,980),(5.6,35.0,32.0,0,960),(14.6,34.9,32.1,0,900),(16.2,29.2,40.3,0,1000),(19.9,29.2,40.3,0,920),(21.2,33.3,34.9,0,720),(23.1,33.35,34.9,0,690),(24.5,34.93,31.94,0,142),(33.6,35.02,31.9,0,128),(35.2,17.5,42.6,0,4500),(43.2,17.6,42.7,0,4400),(45.2,35.0,32.1,0,1180),(48,35.0,32.1,0,1100)]
def cam(t):
  for a,b in zip(K,K[1:]):
    if t<=b[0]: break
  u=e((t-a[0])/(b[0]-a[0]));w=math.exp(math.log(a[4])+(math.log(b[4])-math.log(a[4]))*u)
  v=(w-a[4])/(b[4]-a[4]) if max(a[4],b[4])/min(a[4],b[4])>1.8 else u
  return a[1]+(b[1]-a[1])*v,a[2]+(b[2]-a[2])*v,w
_g=np.random.default_rng(7);_n=5200;PR,PA,PS,PZ=_g.uniform(0,1,_n),_g.uniform(0,6.283,_n),_g.uniform(.8,1.25,_n),_g.uniform(.35,1.,_n)
class Glow:
  def __init__(s): s.L=np.zeros((H//2,W//2,3),np.float32)
  def swirl(s,x,y,r,t,k,al,n):
    """a rainbow parade walking round the city: six colour bands, k = how full"""
    if al<=0 or k<=0: return
    n=int(n*k);b=(PR[:n]*6).astype(int);q=r*(1.28+.95*PR[:n]*(.55+.45*k)+.035*np.sin(PA[:n]*5+t*3))
    for lag,ab in ((0,1.),(.05,.5),(.10,.25)):
      a=PA[:n]+(t-lag)*(.55*PS[:n])+PR[:n]*2.2;tw=.72+.28*np.sin(t*5+PA[:n]*9);X=((x+q*np.cos(a))/2).astype(int);Yy=((y+q*np.sin(a))/2).astype(int)
      o=(X>1)&(X<W//2-2)&(Yy>1)&(Yy<H//2-2);v=(PZ[:n]*tw*ab*al)[o,None]*RB[b[o]]
      for dx,dy,w in ((0,0,1),(1,0,.7),(0,1,.7)): np.add.at(s.L,(Yy[o]+dy,X[o]+dx),v*w)
  def dot(s,x,y,r,col,a): 
    if a>0 and -40<x<W+40 and -40<y<H+40: cv2.circle(s.L,(int(x/2),int(y/2)),max(1,int(r/2)),tuple(float(c*a) for c in col),-1,cv2.LINE_AA)
  def ring(s,x,y,r,col,a):
    if a>0: cv2.circle(s.L,(int(x/2),int(y/2)),max(1,int(r/2)),tuple(float(c*a) for c in col),2,cv2.LINE_AA)
  def over(s,fr):
    mx=s.L.max(-1,keepdims=True);L=s.L*(np.minimum(mx,290*(1-np.exp(-mx/210)))/np.maximum(mx,1e-6));m=np.clip((LI._y-430)/130,0,1);g=cv2.GaussianBlur(L,(0,0),2.4)*.9+cv2.resize(cv2.GaussianBlur(cv2.resize(L,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),(0,0),3.4),(W//2,H//2))*1.5
    return np.clip(fr+m*(cv2.resize(L,(W,H))*.95+cv2.resize(g,(W,H))),0,255)
def num(fr,s,x,y,z,col,al): put2(fr,tag(s,z,(0,0,0,0),col),x,y+z*.02,al)
def city(fr,G,M,k,t,t0,t1,r,off=(0,0),full=False,dur=1.3,n=1500,lab='b',al0=1.):
  """ring of 20 beads that fills year by year from t0; returns what has to be drawn on top of the glow"""
  lo,la,nm,ys=CI[k];al=seg(t,t0,t0+.25)*(1-seg(t,t1-.3,t1))*al0
  if al<=0: return None
  cx,cy=px(M,lo,la);x,y=cx+off[0],cy+off[1];p=1 if full else seg(t,t0+.25,t0+.25+dur);i0=p*20;c=sum(ys[:int(i0+1e-6)]);tot=N[k];r=r*(1+.10*(1-seg(t,t0,t0+.3)) if not full else 1)
  yy,xx=np.ogrid[:H,:W];d=np.hypot(xx-x,yy-y);fr*=(1-.55*al*np.clip((r*1.18-d)/(r*.25),0,1))[...,None]
  ld=math.hypot(*off)>r*1.3 and k!='amm'
  if ld: cv2.line(fr,(int(cx),int(cy)),(int(x+(cx-x)*min(1,r*1.15/max(1,math.hypot(*off)))),int(y+(cy-y)*min(1,r*1.15/max(1,math.hypot(*off))))),(235,235,235),2,cv2.LINE_AA)
  cv2.circle(fr,(int(cx),int(cy)),6,(255,255,255),-1,cv2.LINE_AA) if ld else None
  G.swirl(x,y,r,t,c/20,al,n)
  for i in range(20):
    a=-math.pi/2+i*2*math.pi/20;bx,by=x+r*math.cos(a),y+r*math.sin(a);lit=ys[i] and i0>=i+.5;br=r*.085
    if lit: q=i*6/20;j=int(q);col=RB[j]*(1-(q-j))+RB[(j+1)%6]*(q-j);G.dot(bx,by,br*1.25,col*1.2,al);G.ring(x,y,r*(1+1.5*seg(i0,i,i+7)),RB[j],.28*al*(1-seg(i0,i,i+7))) if p<1 else None
    else: ov=fr.copy() if False else None;cv2.circle(fr,(int(bx),int(by)),max(2,int(br)),(150,150,155) if i0>=i+.5 else (80,80,85),-1 if i0>=i+.5 and not ys[i] else 1,cv2.LINE_AA)
  return (str(c),x,y,r,nm,al,lab,tot)
def top(fr,q):
  s,x,y,r,nm,al,lab,tot=q;z=int(r*(.92 if len(s)<2 else .82));num(fr,s,x,y,z,GO if tot else WH,al)
  put2(fr,tag(nm,40,NAVY,GO if nm in('Tel Aviv','Jerusalem','Israel') else WH),min(max(x,110),W-110),y+(r+46)*(1 if lab=='b' else -1),al)
NB=dict(amm=(250,45),dam=(215,-165),cai=(0,0),bei=(-175,-130))
def israel(fr,G,M,t,al):
  """both cities together: 36"""
  if al<=0: return None
  x,y=px(M,34.9,31.7);r=84;yy,xx=np.ogrid[:H,:W];fr*=(1-.6*al*np.clip((r*1.2-np.hypot(xx-x,yy-y))/(r*.3),0,1))[...,None];G.swirl(x,y,r,t,1.,al*.8,3600);return ('36',x,y,r*1.15,'Israel',al,'c',36)
TI=[(0,3,'*36* Pride parades.|*0* next door.','36 מצעדי גאווה. 0 אצל השכנים.'),(3,5.7,'City by city. The last|*20* *summers*','עיר אחרי עיר. 20 הקיצים האחרונים.'),(5.7,8.1,'Amman: *0*|Damascus: *0*','עמאן: 0. דמשק: 0.'),(8.1,10.1,'Cairo: *0*','קהיר: 0.'),(10.1,14.9,'Beirut planned one in|2017. It *never* marched','בביירות תכננו ב-2017. זה לא יצא לרחוב.'),
 (15.3,17.7,'Istanbul was *huge*|100,000 people','באיסטנבול צעדו 100,000 איש.'),(17.7,20.2,'*8* parades. Then,|in 2015, a ban','8 מצעדים. ואז, ב-2015, איסור.'),(20.4,23.5,'Nicosia started in|2014. Already *11*','ניקוסיה התחילה ב-2014. כבר 11.'),
 (23.5,25.3,'*Tel* *Aviv?*','ותל אביב?'),(25.3,29.7,'COVID and war took|*3.* Still *17*','קורונה ומלחמה ביטלו 3. ועדיין 17.'),(29.7,31.6,'And *Jerusalem?*|The holy city?','וירושלים? עיר הקודש?'),(31.6,34.6,'*19* out of 20','19 מתוך 20.'),
 (35,40.2,'Now look at *Europe*','ועכשיו תסתכלו על אירופה.'),(40.2,43.4,'Jerusalem marched as|often as *Paris*','בירושלים צעדו בדיוק כמו בפריז.'),(43.7,47.1,'How many in|*your* city?','וכמה היו בעיר שלכם?')]
SC=[(0,5.7,'Tel Aviv + Jerusalem, 2007 to 2026'),(5.7,10.1,'No march on record'),(10.1,14.9,'Beirut Pride, 2017'),(15.3,20.2,'Istanbul Pride, 2014 and 2015'),(20.4,23.5,'Cyprus Mail, 2022 and 2026'),(23.7,29.7,'Times of Israel, 2021 and 2026'),(29.7,34.6,'Times of Israel, 2026'),(35,43.4,'Main city march, 2007 to 2026')]
EU=dict(lon=(0,-20),par=(135,75),ber=(0,-10),mad=(50,20),ath=(-20,10),bel=(-30,0),mos=(-35,60),ist=(40,-45),jer=(-20,-45))
def frame(t):
  fr,M=land(cam(t));fr=np.ascontiguousarray(fr);G=Glow();Q=[];op=1-seg(t,14.5,15.1) if t<20 else seg(t,44.6,45.4)
  if op>0 and (t<15.1 or t>44.6):
    Q.append(israel(fr,G,M,t,op))
    for k,o in NB.items():
      a=dict(amm=5.8,dam=7.0,cai=8.2,bei=10.2)[k]
      Q.append(city(fr,G,M,k,t,-1 if t<15 else 44.6,99,70,o,True,al0=op*(1-.6*(seg(t,3.,3.5)*(1-seg(t,a,a+.3)) if t<15 else 0))))
      if t<15: g=seg(t,a,a+.15)*(1-seg(t,a+.5,a+1.3));q=Q[-1];G.ring(q[1],q[2],q[3]*(1+.9*seg(t,a,a+1.2)),(235,235,235),g*.7)
  Q.append(city(fr,G,M,'ist',t,14.9,20.5,150,n=4600,dur=1.9));Q.append(city(fr,G,M,'nic',t,20.9,23.9,120,n=2600))
  Q.append(city(fr,G,M,'tlv',t,24.5,34.5,128,(-30,-20),n=3600,dur=2.0));Q.append(city(fr,G,M,'jer',t,30.,34.5,128,(20,45),n=3600,dur=2.0))
  if 34.7<t<44.5:
    for i,(k,o) in enumerate(EU.items()):
      hi=k in('jer','par');dim=1-(0 if hi else .55)*seg(t,40.2,40.7);r=58*(1+(.22*seg(t,40.2,40.7) if hi else 0));Q.append(city(fr,G,M,k,t,34.75+i*.15,44.4,r,o,dur=.9,n=900 if not hi else 1500,lab='b',al0=dim))
  fr=G.over(fr)
  for q in Q:
    if q: 
      if q[6]=='c':
        num(fr,q[0],q[1],q[2],int(q[3]*.95),GO,q[5]);put2(fr,tag('Israel',42,NAVY,GO),q[1],q[2]+q[3]*2.05,q[5])
      else: top(fr,q)
  fr=np.clip(fr*(1-.35*np.clip((540-LI._y)/110,0,1)),0,255).astype(np.uint8)
  for a,b,s,he in TI:
    if (a<=t or a==0) and t<b: al=min(1 if a==0 else seg(t,a,a+.15),1-seg(t,b-.12,b));fr=title(fr,s,345,124,al);put(fr,hetag(he),540,1370,al)
  if t>=47.1: al=seg(t,47.1,47.3);fr=title(fr,TI[0][2],345,124,al);put(fr,hetag(TI[0][3]),540,1370,al)
  for a,b,s in SC:
    if a<=t<b or (a==0 and t<0): put(fr,tag(s,36,(8,14,32,150),WH),540,1475,1 if a==0 else seg(t,a,a+.2))
  if 44.4<t<47.1: put(fr,tag('Follow @noamroz__',54,GO,(8,14,32,255)),540,1475,min(seg(t,44.4,44.6),1-seg(t,46.9,47.1)))
  return fr
def full(i):
  t=i/30;n=int(T*30);fr=frame(t);X=12
  if i>=n-X: a=(i-(n-X)+1)/(X+1);fr=cv2.addWeighted(fr,1-a,frame(t-T),a,0)
  return fr
if __name__=='__main__':
  print({CI[k][2]:v for k,v in N.items()},'Israel',N['tlv']+N['jer'])
  if mode=='still':
    with Pool(4) as p: A=[cv2.resize(x,(360,640),interpolation=cv2.INTER_AREA) for x in p.map(frame,[float(x) for x in sys.argv[2].split(',')],1)]
    n=5;A+=[A[0]*0]*((-len(A))%n);cv2.imwrite(D+'pride_still.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]))
  elif mode=='cover': cv2.imwrite(D+'pride_cover.jpg',frame(0),[1,93])
  else:
    a0,a1,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
    wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-c:v','libx264','-crf','20','-maxrate','9M','-bufsize','18M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',o],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for fr in p.imap(full,range(a0,a1),4): wr.stdin.write(fr.tobytes())
    wr.stdin.close();wr.wait()
