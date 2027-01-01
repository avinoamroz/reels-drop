"""The birds look for other stories: thousands of lights streaming over a real satellite map (wide.jpg from land-from-above-27dec).
lights.py aliyah|torah still|cover|full"""
import sys,subprocess,math,os,numpy as np,cv2
from multiprocessing import Pool
R='/home/user/reels-drop';sys.path[:0]=[R+'/templates/core',R+'/templates/opener',R+'/templates']
import hook as HK
from PIL import Image,ImageDraw,ImageFont
from bidi.algorithm import get_display
W,H=1080,1920;FY=900.;D='/tmp/li/';C=math.cos(math.radians(36))
cv2.setNumThreads(1)
e=lambda u:(lambda u:u*u*(3-2*u))(min(1,max(0,u)))
seg=lambda t,a,b:min(1,max(0,(t-a)/(b-a)))
IM=cv2.imread(D+'wide.jpg').astype(np.float32);_l=72-np.arange(len(IM))/40.;_a=np.clip((_l-63)/4,0,1)[:,None,None];IM=(IM*(1-_a)+np.array([52,26,10],np.float32)*_a).astype(np.uint8);IM2=cv2.resize(IM,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
_y=np.arange(H,dtype=np.float32)[:,None,None];SH=1-.5*np.clip(1-_y/600,0,1)-.55*np.clip((_y-1150)/420,0,1)
def view(c): k=W/(c[2]/111.32);return k*C,k,c[0],c[1]
def px(M,lo,la): return 540+(lo-M[2])*M[0],FY-(la-M[3])*M[1]
def ground(c):
  M=view(c);im,d=(IM2,20) if M[1]<26 else (IM,40)
  a=cv2.warpAffine(im,np.array([[M[0]/d,0,540+(-30-M[2])*M[0]],[0,M[1]/d,FY-(72-M[3])*M[1]]]),(W,H),flags=cv2.INTER_AREA if M[1]/d<.7 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
  g=a.mean(-1,keepdims=True);return (g+(a-g)*.82)*.78*SH,M
class Stream:
  """particles along a path of lon/lat points; wide at the source, tight at the end"""
  def __init__(s,pts,n,seed,sp0=2.2,sp1=.12,pw=1.3,speed=.16):
    g=np.random.default_rng(seed);q=np.array(pts,float)
    t=np.linspace(0,1,len(q));u=np.linspace(0,1,400);from scipy.interpolate import PchipInterpolator as P
    x,y=P(t,q[:,0])(u),P(t,q[:,1])(u);l=np.r_[0,np.cumsum(np.hypot(np.diff(x)*C,np.diff(y)))];l/=l[-1];s.x,s.y=np.interp(u,l,x),np.interp(u,l,y);s.u=u
    nx,ny=-np.gradient(s.y),np.gradient(s.x);m=np.hypot(nx,ny)+1e-9;w=sp1+(sp0-sp1)*(1-u)**pw;s.nx,s.ny=nx/m*w/C,ny/m*w
    s.U=g.uniform(0,1,n);s.O=g.normal(0,1,n);s.S=g.uniform(.8,1.25,n)*speed;s.Z=g.uniform(.6,1.5,n)
  def pos(s,q): return np.interp(q,s.u,s.x)+np.interp(q,s.u,s.nx)*s.O,np.interp(q,s.u,s.y)+np.interp(q,s.u,s.ny)*s.O
def light(img,M,items,core=None,tint=(40,150,255)):
  """items: (stream,clock,alpha,age): age = seconds since it started, so the front moves out from the source"""
  L=np.zeros((H//2,W//2),np.float32)
  for s,ph,al,age in items:
    if al<=0: continue
    for b,ab in ((0,1.),(.035,.6),(.07,.35)):
      p=s.U+(ph-b)*s.S;q=p%1.;ok0=q<=max(0,age)*s.S*1.9 if age<8 else np.ones(len(q),bool)
      X,Y=s.pos(q);X,Y=px(M,X,Y);v=np.clip(np.minimum(q*9,(1-q)*25),0,1)*ab*al*s.Z*ok0
      X=(X/2).astype(int);Y=(Y/2).astype(int);k=(X>1)&(X<W//2-2)&(Y>1)&(Y<H//2-2)&(v>0)
      for dx,dy,w in ((0,0,1),(1,0,.8),(0,1,.8)): np.maximum.at(L,(Y[k]+dy,X[k]+dx),v[k]*w)
  if core:
    for lo,la,r,a in core:
      x,y=px(M,lo,la);t=np.zeros_like(L);cv2.circle(t,(int(x/2),int(y/2)),max(1,int(r/2)),1.,-1,cv2.LINE_AA);L=np.maximum(L,cv2.GaussianBlur(t,(0,0),max(1,r/5))*a)
  sm=cv2.GaussianBlur(cv2.resize(L,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),(0,0),3.2);gl=cv2.GaussianBlur(L,(0,0),2.2)*1.5+cv2.resize(sm,(W//2,H//2))*2.4
  tm=np.clip((_y[...,0]-400)/170,.22,1);o=cv2.resize(np.clip(L,0,1.4),(W,H))*tm;gl=cv2.resize(gl,(W,H))*tm
  return np.clip(img*.82+o[...,None]*np.array([215,240,255],np.float32)+gl[...,None]*np.array(tint,np.float32)*.8,0,255).astype(np.uint8)
NAVY=(8,14,32,225);GO=(255,216,60,255);WH=(255,255,255,255);_T={}
def tag(s,z,fill,fg,he=False):
  k=(s,z,fill,fg)
  if k not in _T:
    f=ImageFont.truetype(HK.HEEBO,z*2,layout_engine=ImageFont.Layout.BASIC);ls=s.split('|');v=[get_display(x,base_dir='R') if he else x for x in ls];a=int(max(f.getlength(x) for x in v))+int(z*1.5);h=int(z*(.7+2.3*len(v)))
    im=Image.new('RGBA',(a,h));d=ImageDraw.Draw(im);d.rounded_rectangle((0,0,a-1,h-1),int(z*.55),fill=fill)
    for i,x in enumerate(v): d.text((a/2,z*(1.5+2.3*i)),x,font=f,fill=fg,anchor='mm')
    _T[k]=np.asarray(im.resize((a//2,h//2),Image.LANCZOS))
  return _T[k]
def put(fr,im,cx,cy,al=1.,sc=1.):
  if al<=0: return
  if sc!=1: im=cv2.resize(im,None,fx=sc,fy=sc)
  h,a=im.shape[:2];x=int(cx-a/2);y=int(cy-h/2);x0,y0,x1,y1=max(0,x),max(0,y),min(W,x+a),min(H,y+h)
  if x1<=x0 or y1<=y0: return
  q=im[y0-y:y1-y,x0-x:x1-x].astype(np.float32);A=q[...,3:]/255*al;s=np.s_[y0:y1,x0:x1];fr[s]=np.clip(fr[s]*(1-A)+q[...,2::-1]*A+.5,0,255).astype(np.uint8)
_H={}
def title(fr,s,cy,z=124,al=1.):
  if al<=0: return fr
  if (s,z) not in _H: _H[s,z]=HK.make(s,z,960,font=HK.HEEBO)
  return np.clip(HK.paste(fr.astype(np.float32),_H[s,z],540,cy,1.,al),0,255).astype(np.uint8)
def camat(K,t):
  for a,b in zip(K,K[1:]):
    if t<b[0]: u=e((t-a[0])/(b[0]-a[0]));return tuple(a[i]+(b[i]-a[i])*u for i in (1,2)),None,math.exp(math.log(a[3])+(math.log(b[3])-math.log(a[3]))*u)
  return tuple(K[-1][1:3]),None,K[-1][3]
cam=lambda K,t:(lambda c:(c[0][0],c[0][1],c[2]))(camat(K,t))
mode=sys.argv[2] if len(sys.argv)>2 else ""
if sys.argv[1:2]==["aliyah"]:
  T=43.3333;J=(35.0,31.9);OUT=D+'from_everywhere.mp4';SRC=D+'src_aliyah.mp4'
  def arc(lo,la,b=.12):
    dx,dy=J[0]-lo,J[1]-la;return [(lo,la),(lo+dx*.5-dy*b,la+dy*.5+dx*b),J]
  S={k:Stream(arc(lo,la,b),n,i+5,sp,.13,1.1,v) for i,(k,lo,la,b,n,sp,v) in enumerate([
   ('ru',33,52,.05,700,3.4,.17),('pl',20,52,.05,600,2.0,.17),('de',10.5,51,.08,600,2.0,.17),('s1',26,46,.0,300,2.2,.2),('s2',19.5,47.3,.06,300,1.4,.19),('ye',44.5,15.5,-.16,650,1.5,.2),('iq',44,33.3,.1,800,1.3,.24),
   ('ma',-6.5,33,.1,800,2.0,.15),('tn',9.7,35.3,.1,350,1.1,.18),('eg',31,30.3,.1,350,.5,.3),('su',50,55,.0,1500,6.5,.16),('su2',69,41,.1,500,2.5,.14),('et',38.5,11.5,-.05,600,1.6,.18)])}
  ON=[('ru',7.7),('pl',10.3),('de',13.1),('s1',15.3),('s2',15.3),('ye',16.95),('iq',19.1),('ma',21.95),('tn',22.9),('eg',23.5),('su',26.9),('su2',27.1),('et',30.4)]
  # dimmed after their turn; all bright at the start, at "over 7 million" and at the end
  END=dict(ru=10.3,pl=13.1,de=16.9,s1=16.9,s2=16.9,ye=19.1,iq=21.9,ma=26.8,tn=24.3,eg=24.3,su=30.4,su2=30.4,et=34.4)
  def amt(k,t0,t):
    if t<7.7: return 1-seg(t,1.3,1.8)+(seg(t,4.4,4.9) if t>4.4 else 0)-seg(t,7.1,7.7)
    a=seg(t,t0,t0+.15);d=1-.62*seg(t,END[k],END[k]+.6);return a*(d+(1-d)*seg(t,34.4,35.2))
  K=[(0,24,31,6100),(1.3,25,31,5900),(2.1,34.6,32,1500),(3.7,34.7,32,1300),(4.9,24,31,6000),(7.2,25,31,5800),(8.3,31,41,3800),(10.3,31,41,3650),(11.2,28,41.5,4050),(13.0,28,41.5,3950),(14.0,23,41,4300),(16.8,24,41,4150),(17.9,40,21.5,3400),(19.0,40,21.7,3250),(19.9,39.5,32.3,1900),(21.9,39.5,32.3,1800),(22.9,14.5,32,5000),(26.7,15,32,4700),(27.9,45,43,5800),(30.3,45,42,5500),(31.3,37,20,4050),(34.3,37,20.2,3900),(36,24,31,6000),(39.6,24.5,31,5700),(43.34,24,31,6100)]
  TI=[(0,1.45,'*24,000* Jews became|*7* *million.* How?'),(1.6,3.55,'*1880*|24,000 Jews'),(4.5,5.85,'Today|*7* *million+*'),(5.95,7.7,'They came from|*everywhere*'),(7.95,10.3,'The first *pioneers*'),(10.5,13.05,'Poland|the *1920s*'),(13.3,15.3,'Nazi Germany|the *1930s*'),(15.4,17,'Holocaust|*survivors*'),(17.15,19.1,'Yemen|*49,000*'),(19.3,22,'Iraq|*120,000*'),(22.15,24.3,'*North Africa*'),(24.45,26.9,'Operation *Yachin*|1961 to 1964'),(27.1,30.4,'Soviet Union|*1* *million*'),(30.6,34.4,'*Ethiopia*|by air'),(34.7,39.7,'In my view|*one* *safe* *home*'),(39.85,43,'Where did *your*|family come from?')]
  PL=[('Russia',33,52,7.95,10.3),('Poland',20,52,10.5,13.05),('Germany',10.5,51,13.3,15.3),('Yemen',44.5,15.5,17.2,19.1),('Iraq',44,33.3,19.4,22),('Morocco',-6.5,33,22.15,26.9),('Tunisia',9.7,35.3,23,24.4),('Egypt',26.5,26.5,23.5,24.4),('Ethiopia',38.5,11.5,30.6,34.4)]
  SU=[(.33,'In 1880','ב-1880'),(1.5,'about 24,000 Jews lived here.','חיו כאן בערך 24,000 יהודים.'),(3.67,'Today?','והיום?'),(4.57,'Over 7 million.','יותר מ-7 מיליון.'),(5.93,'So where did we','אז מאיפה'),(6.73,'all come from?','כולנו הגענו?'),(7.9,'Pioneers fleeing pogroms in Russia.','חלוצים שברחו מפוגרומים ברוסיה.'),(10.47,'Then Poland','אחר כך פולין,'),(11.8,'in the 1920s.','בשנות ה-20.'),(13.23,'Refugees from Nazi Germany','פליטים מגרמניה הנאצית'),(15.4,'and Holocaust survivors.','וניצולי שואה.'),(17.1,'Operation Magic Carpet from Yemen','מבצע מרבד הקסמים מתימן'),(19.23,'and Ezra and Nehemiah from Iraq.','ומבצע עזרא ונחמיה מעיראק.'),(22.1,'Morocco','מרוקו,'),(22.97,'Tunisia and Egypt.','תוניסיה ומצרים.'),(24.43,'And Operation Yachin from Morocco.','ומבצע יכין, ממרוקו.'),(27.03,'A million Jews from the','מיליון יהודים'),(28.33,'Soviet Union in the 1990s.','מברית המועצות, בשנות ה-90.'),(30.57,'And Ethiopian Jews','ויהודי אתיופיה'),(32.13,'in Operations Moses and Solomon.','במבצעי משה ושלמה.'),(34.6,'In my view','לדעתי,'),(35.7,'Jews were pushed out','יהודים גורשו'),(36.6,'of many lands','מארצות רבות,'),(37.8,'so they built one safe home.','אז הם בנו בית אחד בטוח.'),(39.83,'Where did your family come from?','מאיפה הגיעה המשפחה שלכם?'),(41.9,None,None)]
  SC=[(1.6,7.7,'Estimate for 1880 to 1882; Israel CBS, 2026'),(17.15,22,'Jewish Agency; Jewish Virtual Library'),(27.1,34.4,'Israel CBS; Ministry of Aliyah and Integration')]
  def frame(t):
    c=cam(K,t);g,M=ground(c);small=seg(t,1.3,2)*(1-seg(t,4.3,4.8));grow=seg(t,7.7,34)
    it=[(S[k],t+30,amt(k,t0,t),99 if t<7.7 else t-t0+.15) for k,t0 in ON]
    fr=light(g,M,it,[(35.0,31.9,(15+12*grow+(8 if t<7.7 else 0))*(1-small)+12*small,1.1)])
    x,y=px(M,*J)
    for n,lo,la,a,b in PL:
      if a<=t<b: X,Y=px(M,lo,la);put(fr,tag(n,44,NAVY,WH),min(max(X,150),W-170),Y-62,min(seg(t,a,a+.2),1-seg(t,b-.2,b)))
    if t<1.3 or 1.9<t<7.3 or t>7.9: put(fr,tag('Israel',40,NAVY,GO),min(W-120,x+105),y+14,1 if t>1 else 1)
    for a,b,s in TI:
      if a<=t<b: fr=title(fr,s,350,124 if a==0 else 128,min(1 if a==0 else seg(t,a,a+.15),1-seg(t,b-.12,b)) if b<43 else seg(t,a,a+.15))
    for a,b,s in SC:
      if a<=t<b: put(fr,tag(s,30,(8,14,32,150),WH),540,1180)
    for (a,en,he),(b,_,_) in zip(SU,SU[1:]):
      if a<=t<b: put(fr,tag(en,54,NAVY,WH),540,1275);put(fr,tag(he,54,NAVY,GO,True),540,1370)
    if t>41.9: put(fr,tag('Follow @noamroz__',54,GO,(8,14,32,255)),540,1310,seg(t,41.9,42.1))
    return fr
  ST=(0,.9,2.6,5,6.6,9.3,12,14.6,16.5,18.6,20.9,24.2,26.2,29,33,37,40.5,43)
elif sys.argv[1:2]==["torah"]:
  OUT=D+'torah_map_p3_r3.mp4';SRC='/tmp/p3/src.mp4';CUT,XF,TURN=3.25,.25,2.1;T=0
  P=[(35.235,31.778),(35.6,32.8),(36.4,33.6),(36.7,34.9),(37.3,36.2),(39.0,36.1),(40.2,35.2),(42.0,34.3),(43.4,33.4),(44.42,32.54)]
  S=Stream(P,1900,4,.16,.16,1,.16);HM=Stream(P[::-1],1900,8,.16,.16,1,.30);RJ=(39.9,33.4,1420)
  def frame(t):
    c=(39.9,33.4-.0,1500-45*t);g,M=ground(c);h=seg(t,TURN,TURN+.35);a=(S,t+20,1-h,99);b=(HM,t+20,h,99 if t>TURN+.2 else 99)
    fr=light(g,M,[a,b],[(35.235,31.778,14+10*h,.9+.3*h),(44.42,32.54,22-8*h,1.1)],(40,150,255) if h<.5 else (255,190,70))
    x,y=px(M,35.235,31.778);put(fr,tag('Jerusalem',46,NAVY,WH),max(150,x+20),y+68);x,y=px(M,44.42,32.54);put(fr,tag('Babylon, today Iraq',46,NAVY,WH),W-245,y+72)
    fr=title(fr,'Exiled to *Iraq.*|70 years. Then *home.*',350,118)
    n=max(1,min(70,int(1+69*min(1,t/2.0))));put(fr,tag('YEAR %d'%n,110,(0,0,0,0),GO),540,1235)
    put(fr,tag('הוגלו לעיראק. 70 שנה. ואז הביתה.',54,NAVY,GO,True),540,1370);put(fr,tag('Jeremiah 29:10',34,NAVY,WH),540,1455);return fr
  ST=(0,.7,1.5,2.0,2.5,3.1)
def main():
  if mode=='still':
    with Pool(4) as p: A=[cv2.resize(x,(270,480),interpolation=cv2.INTER_AREA) for x in p.map(frame,ST)]
    n=6;A+=[A[0]*0]*((-len(A))%n);cv2.imwrite(D+sys.argv[1]+'_still.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]));return
  if mode=='cover': cv2.imwrite(D+sys.argv[1]+'_cover.jpg',frame(0),[1,93]);return
  N=int(subprocess.run(['ffprobe','-v','error','-select_streams','v','-count_packets','-show_entries','stream=nb_read_packets','-of','csv=p=0',SRC],capture_output=True,text=True).stdout.strip().strip(','))
  wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-i',SRC,'-map','0:v','-map','1:a','-c:a','copy','-c:v','libx264','-crf','20','-maxrate','9M','-bufsize','18M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',OUT],stdin=subprocess.PIPE)
  with Pool(4) as p:
    if sys.argv[1]=='aliyah':
      for fr in p.imap(frame,[i/30 for i in range(N)],4): wr.stdin.write(fr.tobytes())
    else:
      n0=int((CUT+XF)*30)+1;OP=p.map(frame,[i/30 for i in range(n0)]);K=14;last=None
      rd=subprocess.Popen(['ffmpeg','-v','error','-i',SRC,'-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE)
      for i in range(N):
        b=rd.stdout.read(W*H*3);t=i/30
        if len(b)<W*H*3: break
        if t<CUT: fr=OP[i]
        elif i>=N-K:
          if last is None: last=prev
          a=(i-(N-K)+1)/K;fr=cv2.addWeighted(last,1-a,OP[0],a,0)
        else:
          fr=np.frombuffer(b,np.uint8).reshape(H,W,3)
          if i<n0: a=(t-CUT)/XF;fr=cv2.addWeighted(fr,a,OP[i],1-a,0)
        prev=fr;wr.stdin.write(fr.tobytes())
      rd.kill()
  wr.stdin.close();wr.wait();print(OUT,N)
if __name__=="__main__": main()
