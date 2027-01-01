"""Tzfat: the song that left one small town (Lekha Dodi), 1 Jan 2027. Engine: citykit.py, jericho.py.
Ground: city_ground.py tzf S/YB/2025/4/S2C_36SYB_20250419_0_L2A/ 712000 3672000 3000 4700 15; globe: bmng.jpg (NASA Blue Marble, PyPI basemap-data) in /tmp/li
tzfat.py still t1,t2 | cover | full OUT"""
from citykit import *
from PIL import Image,ImageDraw,ImageFont
import hook as HK
from bidi.algorithm import get_display
T=VO['tzfat']['T'];L=[l[0]-.08 for l in VO['tzfat']['lines']];R0=J.R0
TZ=(35.4955,32.9668);TE=load('tzf',712000,3672000,TZ,150,1700,exag=3.2,water=lambda R,h:(h<-205)&(R[...,2]<700),gain=3900);X0,Y0=TE.xy(*TZ);Z0=float(hz(TE,X0,Y0));_g=np.random.default_rng(3)
NS=2600;SA,SU,SV,SZ,SO=_g.uniform(0,6.283,NS),_g.uniform(0,1,NS),_g.uniform(.8,1.25,NS),_g.uniform(.5,1.4,NS),_g.normal(0,1,NS);SA=(np.round(SA/6.283*17)/17)*6.283+_g.normal(0,.045,NS)
def song(fr,P,t,al=1.,age=99.,R_=15000.,v=.13):
  """the song: lights that leave the town in every direction"""
  if al<=0: return fr
  for b,a in ((0,1.),(.008,.7),(.016,.45),(.026,.25)):
    q=(SU+t*v*SV)%1-b;ok=(q>0)&(q<age*v*1.6);q=np.clip(q,0,1);r=R_*q**1.5;A=SA+.55*q;h=Z0+60+1500*np.sin(np.clip(q*1.25,0,1)*math.pi/2)+SO*70*q*2.
    x,y,z=proj(P,X0+r*np.cos(A),Y0+r*np.sin(A),h);fr=glow(fr,x,y,SZ*a*al*ok*(z>300)*np.minimum(1,q*14)*np.minimum(1,(1-q)*3),(25,150,255),(190,238,255),1 if a>.6 else 0,1.9 if a==1 else .4)
  return fr
CK=lambda u,a=0.:(35.4955+.004*math.sin(u),32.962,8.6-.5*u+a,30,168+7*u)
def s_hook(t):
  tt=t if t<20 else t-T;fr,P=J.ground3(CK(tt/3.5),None,t,.50,hz=480);fr=J.city(fr,P,t,.95,1);return song(fr,P,tt+40)
def s_high(t):
  u=seg(t,L[1],L[2]);fr,P=J.ground3((35.508+.004*u,32.945,15.0-1.5*u,24,166+5*u),None,t,.66,fog=42.,hz=640);fr=J.city(fr,P,t,.8,1);al=pl(t,L[1]+.3,L[2]);x,y,_=proj(P,np.array([X0]*2),np.array([Y0]*2),np.array([Z0+30,Z0+30]))
  lx,ly=TE.xy(35.585,32.835);kx,ky,_=proj(P,np.array([lx]),np.array([ly]),np.array([-211.]));halo(fr,x[0],y[0],70,(140,225,255),.8*al)
  put2(fr,tag('Tzfat: up to 937 m',52,NAVY,GO),min(max(x[0],300),780),y[0]+120,al);put2(fr,tag('Sea of Galilee: 211 m below sea level',40,NAVY,WH),min(max(kx[0],420),660),ky[0]-70,al*seg(t,L[1]+1.0,L[1]+1.3));return fr
SE=[Stream([(-3.7,39.9),(3,38.6),(10,37.6),(18,35.8),(25,34.6),(32,33.6),(35.1,32.95),TZ],1900,5,.9,.05,1,.15),Stream([(-3.7,39.9),(4,41.3),(12,41.2),(18,40.4),(22.9,40.5),(28.6,40.9),(33,37.2),(36.1,35.6),TZ],1700,6,.9,.05,1,.14)]
def s_spain(t):
  u=e(seg(t,L[2]+.9,L[3]+.1));w=5000*(700/5000)**u;k=(5000-w)/(5000-700);c=(15.5+(35.3-15.5)*k,37.6+(33.0-37.6)*k,w);fr,M=LI.ground(c);age=t-L[2]
  fr=LI.light(fr,M,[(s,t,1.,age*2.6) for s in SE],[(TZ[0],TZ[1],14+10*u,1.)],(30,140,255)).astype(np.float32)
  for s_,lo,la,dx,dy,t0 in (('Spain, 1492',-3.7,39.9,60,70,L[2]+.1),('Tzfat',*TZ,-10,-74,L[2]+.5)):
    x,y=px(M,lo,la)
    if x>-60: put2(fr,tag(s_,48,NAVY,GO if s_=='Tzfat' else WH),min(max(x+dx,170),W-120),y+dy,pl(t,t0,L[3]))
  return fr
# the ten spheres and twenty two paths of the Kabbalah
TR=np.array([(0,0),(1,.55),(-1,.55),(1,1.6),(-1,1.6),(0,2.1),(1,2.75),(-1,2.75),(0,3.2),(0,4.1)],float);PA=[(0,1),(0,2),(0,5),(1,2),(1,3),(1,5),(2,4),(2,5),(3,4),(3,5),(3,6),(4,5),(4,7),(5,6),(5,7),(5,8),(6,7),(6,8),(6,9),(7,8),(7,9),(8,9)]
def s_kab(t):
  u=seg(t,L[3],L[4]);fr,P=J.ground3((35.4955,32.9655,6.2-.5*u,24,190+14*u),None,t,.50,fog=34.,hz=600);fr=J.city(fr,P,t,1.,1);x,y,_=proj(P,np.array([X0]),np.array([Y0]),np.array([Z0+20]));x,y=x[0],y[0];Q=np.stack([x+TR[:,0]*112*math.cos(.12*math.sin(t*1.3)),y-40-(4.1-TR[:,1])*82],1);f=seg(t,L[3]+.1,L[3]+1.35)*len(PA)
  o=1-seg(t,L[4]-.2,L[4])*0
  for i,(a,b) in enumerate(PA[::-1]):
    k=min(1,max(0,f-i))
    if k>0: fr=line(fr,[Q[b],Q[b]+(Q[a]-Q[b])*k],(90,200,255),5,.75*o,1.2)
  for i in range(10): k=seg(f,(9-i)*2.1,(9-i)*2.1+1.5);halo(fr,*Q[i],34+4*math.sin(t*3+i),(110,215,255),k);cv2.circle(fr,(int(Q[i,0]),int(Q[i,1])),int(14*k),(215,242,255),-1,cv2.LINE_AA) if k>.1 else None
  return fr
PH=cv2.imread(R0+'/photos/as_safed.jpg').astype(np.float32)
def s_photo(t):
  u=seg(t,L[4],L[5]);h,w=PH.shape[:2];z=H/h*(1.03+.09*u);cx=(.27+.02*u)*w;M=np.array([[z,0,540-cx*z],[0,z,930-h*.5*z]]);f=cv2.warpAffine(PH,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
  f=f*np.array([.72,.72,.80],np.float32)*(1-.62*np.clip((620-YY)/220,0,1)-.5*np.clip((YY-1230)/300,0,1));put2(f,tag('Shlomo Alkabetz, 1500s',50,NAVY,GO),540,1255,pl(t,L[4]+.5,L[5]));return f
# ---------------------------------------------------------------- the verses
VS=['שמור וזכור בדיבור אחד','לקראת שבת לכו ונלכה','מקדש מלך עיר מלוכה','התנערי מעפר קומי','התעוררי התעוררי','לא תבושי ולא תכלמי','והיו למשיסה שוסיך','ימין ושמאל תפרוצי']
def txt(s,z,col):
  f=ImageFont.truetype(HK.HEEBO,z*2,layout_engine=ImageFont.Layout.BASIC);v=get_display(s,base_dir='R');a=int(f.getlength(v))+8;im=Image.new('RGBA',(a,int(z*2.9)));ImageDraw.Draw(im).text((4,z*1.45),v,font=f,fill=col,anchor='lm');return np.asarray(im.resize((max(1,a//2),int(z*2.9)//2),Image.LANCZOS)),f.getlength(v)/2
LT=[txt(s[0],80,GO) for s in VS];RS=[txt(s[1:],80,WH) for s in VS];BG_=[txt(s[0],190,GO) for s in VS];LD1=txt('לכה דודי',210,GO)[0]
NB=_g.uniform(0,1,(260,4))
def night(t,cn=1.):
  """Friday night: dark blue, two candles"""
  f=(np.array([54,26,14],np.float32)*(1-.35*np.abs(YY-900)/900))[:,:,:]*np.ones((1,W,1),np.float32);f=f.astype(np.float32)
  y=(1900-((NB[:,1]*1900+t*(20+40*NB[:,2]))%1900));f=glow(f,NB[:,0]*W,y,.35*NB[:,3]*(.6+.4*np.sin(t*2+NB[:,3]*40)),(30,130,230),(120,190,230),1,1.2)
  for i,x in enumerate((400,680)):
    if cn<=0: break
    fl=1+.06*math.sin(t*9+i*2)+.04*math.sin(t*23+i);b=f.copy();cv2.rectangle(b,(x-30,1065),(x+30,1300),(196,222,236),-1);b[1065:1300,x-30:x+30]*=np.linspace(1,.45,235,dtype=np.float32)[:,None,None]*np.clip(1.1-np.abs(np.linspace(-1,1,60,dtype=np.float32))**2*.55,0,1)[None,:,None];cv2.line(b,(x,1066),(x,1040),(40,50,60),5,cv2.LINE_AA)
    a=np.linspace(0,1,40);wd_=26*np.sin(a*math.pi)**.8*(1-a*.55);yy=1052-a*118*fl;sx=5*math.sin(t*5+i)*a**2;halo(b,x,1000,330,(40,140,255),.55);cv2.fillPoly(b,[np.r_[np.stack([x+wd_+sx,yy],1),np.stack([x-wd_+sx,yy],1)[::-1]].astype(np.int32)],(90,205,255),cv2.LINE_AA);cv2.fillPoly(b,[np.r_[np.stack([x+wd_*.5+sx,1050-a*72*fl],1),np.stack([x-wd_*.5+sx,1050-a*72*fl],1)[::-1]].astype(np.int32)],(225,248,255),cv2.LINE_AA);halo(b,x,1000,120,(70,180,255),.6);f=f*(1-cn)+b*cn
  return f
def s_song(t):
  f=night(t,1-seg(t,L[6]-.1,L[6]+.3))
  if t<L[6]+.3: al=seg(t,L[5]+.05,L[5]+.4)*(1-seg(t,L[6]-.1,L[6]+.2));halo(f,540,740,420,(30,120,220),.35*al);put2(f,LD1,540,740,al);put2(f,tag('"Come, my beloved"',46,NAVY,WH),540,905,al*seg(t,L[5]+.9,L[5]+1.2))
  if t>L[6]:
    m=e(seg(t,L[7]+.1,L[7]+1.2));xs=[];x=905.
    wb=[b[1] for b in BG_];tot=sum(wb)*.86+70;x=540+tot/2
    for i in range(8): xs.append(x-wb[i]*.43);x-=wb[i]*.86+(70 if i==3 else 0)
    for ps,i in [(0,i) for i in range(8)]+[(1,i) for i in range(8)]:
      a=seg(t,L[6]+.10*i,L[6]+.10*i+.25);y0=575+i*90;gx=905-LT[i][1]/2;on=seg(t,L[6]+1.0+.16*i,L[6]+1.15+.16*i)
      if m<1 and ps: put2(f,RS[i][0],905-LT[i][1]-RS[i][1]/2,y0,a*(1-seg(m,0,.45))*(1-.45*on))
      cx,cy=gx+(xs[i]-gx)*m,y0+(880-y0)*m
      if not ps: halo(f,cx,cy,(54+20*math.sin(on*math.pi))*(1+1.4*m),(40,160,255),on*.5*(1-.72*m));continue
      im=LT[i][0] if m<.5 else BG_[i][0];sc=(1+1.375*m) if m<.5 else (1+1.375*m)/2.375;put2(f,cv2.resize(im,None,fx=sc*(1+.25*math.sin(on*math.pi)*(m==0)),fy=sc*(1+.25*math.sin(on*math.pi)*(m==0)),interpolation=cv2.INTER_AREA if sc<1 else cv2.INTER_LINEAR),cx,cy,a*(.55+.45*on))
    put2(f,tag('Shlomo Halevi',60,NAVY,WH),540,1075,seg(t,L[7]+1.3,L[7]+1.6))
  return f
def s_quake(t):
  q=L[8]+.35;k=seg(t,q,q+.15)*(1-seg(t,q+2.2,q+3.3));fr,P=J.ground3((35.4955,32.9655,6.6,27,205+4*(t-L[8])),None,t,.46,hz=480);d=np.clip((t-q-_dl)/.3,0,1);x,y,z=proj(P,J.CL[:,0],J.CL[:,1],J.CZ+4);fr=glow(fr,x,y,np.where(z>0,J.CW*1.1*(1-d*(_df<.55))*(1-.35*d),0),r=1)
  if t>q:
    s=min(1,(t-q)/1.2);Lx=np.zeros((H//8,W//8),np.float32);k2=_df<.55;X_,Y_=x[k2]/8,y[k2]/8-6*s
    for a,b,c in zip(X_,Y_,_dl[k2]): cv2.circle(Lx,(int(a),int(b)),int(3+7*min(1,max(0,t-q-c)/1.5)),.5,-1) if t-q>c and 0<a<W//8 and 0<b<H//8 else None
    Lx=cv2.resize(cv2.GaussianBlur(Lx,(0,0),5),(W,H))*(1-.6*seg(t,q+1.5,q+4));n=1+.25*tex(N1,PXY[1]*.12+t*8,PXY[0]*.12);Lx=np.clip(Lx*n,0,.75)[...,None];fr=fr*(1-Lx)+np.array([88,108,126],np.float32)*Lx
  dx,dy=34*k*math.sin(t*47)+14*k*math.sin(t*83),22*k*math.sin(t*61+1);return cv2.warpAffine(fr.astype(np.float32),np.array([[1+.03*k,0,dx-16*k],[0,1+.03*k,dy-28*k]]),(W,H),borderMode=cv2.BORDER_REFLECT)
_dl=_g.uniform(0,1.4,len(J.CZ));_df=_g.uniform(0,1,len(J.CZ))
def s_out(t):
  u=seg(t,L[9],L[10]);fr,P=J.ground3((35.4955,32.9655-.01*u,7.+13*e(u),30+18*u,210+10*u),None,t,.46,hz=480);fr=J.city(fr,P,t,.7,1);return song(fr,P,t,1.,(t-L[9])*2.2+.3,19000,.20)
# ---------------------------------------------------------------- the globe and the sunset
BM=cv2.imread(D+'bmng.jpg');BM=cv2.GaussianBlur(BM,(0,0),.6);DS,DC=math.sin(math.radians(-16)),math.cos(math.radians(-16));RG=455.;CY=945.
CI=dict(Sydney=(151.2,-33.9),Jerusalem=(35.23,31.78));CI['New York']=(-74,40.7)
OT=np.array([(145,-37.8),(115.9,-32),(174.8,-36.8),(139.7,35.7),(114.2,22.3),(103.8,1.35),(72.8,19),(77.2,28.6),(69,41.3),(51.4,35.7),(44.8,41.7),(37.6,55.75),(30.5,50.45),(30.7,46.5),(28.9,41),(34.8,32.08),(35,32.8),(28,-26.2),(18.4,-33.9),(26,44.4),(19,47.5),(16.4,48.2),(13.4,52.5),(11.6,48.1),(4.9,52.4),(4.4,51.2),(2.35,48.85),(5.4,43.3),(7.3,43.7),(-.1,51.5),(-2.2,53.5),(-3.7,40.4),(12.5,41.9),(9.2,45.5),(-7.6,33.6),(10.2,36.8),(-46.6,-23.5),(-43.2,-22.9),(-58.4,-34.6),(-56.2,-34.9),(-70.6,-33.4),(-66.9,10.5),(-79.5,9),(-99.1,19.4),(-80.2,25.8),(-75.2,40),(-71,42.4),(-77,38.9),(-73.6,45.5),(-79.4,43.7),(-84.4,33.7),(-87.6,41.9),(-95.4,29.8),(-118.2,34),(-122.4,37.8),(-104.9,39.7)],float)
_ts=[L[10]-.4,wd('tzfat','sydney')-.1,wd('tzfat','jerusalem')+.05,wd('tzfat','new')+.1,L[12]+.4];SUNS=P1(_ts,[196,146,30,-80,-92])
def s_globe(t):
  s=float(SUNS(min(max(t,_ts[0]),_ts[-1])));lo0=s+4;la0=14.;y,x=PXY;X,Y=(x-540)/RG,(CY-y)/RG;r2=X*X+Y*Y;on=r2<1;Z=np.sqrt(np.maximum(1-r2,0));cf,sf=math.cos(math.radians(la0)),math.sin(math.radians(la0));la=np.arcsin(np.clip(Y*cf+Z*sf,-1,1));lo=np.arctan2(X,Z*cf-Y*sf)+math.radians(lo0)
  u=((np.degrees(lo)+180)%360)/360*5400;v=(90-np.degrees(la))/180*2700;g=cv2.remap(BM,u.astype(np.float32),np.clip(v,0,2699).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32)
  sun=np.sin(la)*DS+np.cos(la)*DC*np.cos(lo-math.radians(s-90));dn=np.clip((sun+.10)/.26,0,1)[...,None];gr=g.mean(-1,keepdims=True);day=(gr+(g-gr)*1.1)*1.15+8;nt=g*np.array([.42,.26,.20],np.float32)+np.array([30,13,5],np.float32);f=nt*(1-dn)+day*dn+np.exp(-((sun-.03)/.085)**2)[...,None]*np.array([24,80,160],np.float32)*.5
  f=f*(.35+.65*np.sqrt(Z))[...,None];rim=np.exp(-np.maximum(np.sqrt(r2)-1,0)/.045)[...,None];A=np.clip((1-np.sqrt(r2))*RG/1.5,0,1)[...,None];sky=rim*np.array([120,62,22],np.float32)*(.5+.5*np.clip(-X,0,1))[...,None];f=f*A+sky*(1-A);f=f.astype(np.float32)
  def pr(q):
    a,b=np.radians(q[:,0]-lo0),np.radians(q[:,1]);zz=np.sin(b)*sf+np.cos(b)*np.cos(a)*cf;return 540+RG*np.cos(b)*np.sin(a),CY-RG*(np.sin(b)*cf-np.cos(b)*np.cos(a)*sf),zz
  ar=np.radians;nn=lambda q:np.sin(ar(q[:,1]))*DS+np.cos(ar(q[:,1]))*DC*np.cos(ar(q[:,0]-(s-90)))
  q=np.r_[OT,np.array(list(CI.values()))];a,b,z=pr(q);k=np.clip(-(nn(q)-.02)/.10,0,1)*(z>.08);f=glow(f,a,b,1.5*k,(25,140,255),(205,242,255),2,3.0)
  for i in range(len(q)):
    if k[i]>.1 and z[i]>.1:
      for p in range(2):
        w=((t*.75+i*.37+p*.5)%1);ov=f.copy() if False else None;rr=int(8+(46 if i<len(OT) else 95)*w);al=(1-w)*.55*k[i];x0,x1,y0,y1=int(a[i])-rr-4,int(a[i])+rr+5,int(b[i])-rr-4,int(b[i])+rr+5
        if x0<0 or y0<0 or x1>W or y1>H: continue
        c=f[y0:y1,x0:x1].copy();cv2.ellipse(c,(rr+4,rr+4),(int(rr*max(.25,z[i]**.5)),rr),0,0,360,(90,205,255),3,cv2.LINE_AA);f[y0:y1,x0:x1]=f[y0:y1,x0:x1]*(1-al)+c*al
  for n,w in (('Sydney','sydney'),('Jerusalem','jerusalem'),('New York','new')):
    t0=wd('tzfat',w)-.05;a,b,z=pr(np.array([CI[n]]));t1={'Sydney':wd('tzfat','jerusalem')+.1,'Jerusalem':wd('tzfat','new')+.1,'New York':L[12]+.3}[n];al=pl(t,t0,t1,.12,.2);halo(f,a[0],b[0],70,(120,215,255),al*.8);put2(f,tag(n,58,NAVY,GO),min(max(a[0],180),900),b[0]-84,al)
  return f
def s_map(t): return J.s_map(37.3+(t-L[12])*1.25)
TI=cards('tzfat',T,[(0,0,'*1* song left|this small *town*','שיר אחד יצא מהעיר הקטנה הזאת.'),(1,1,'*Tzfat.* The highest|city in Israel','צפת. העיר הכי גבוהה בישראל.'),(2,2,'Thrown out of *Spain,*|they climbed up here','הם גורשו מספרד ועלו לכאן.'),(3,3,'The world center|of *Kabbalah*','המרכז העולמי של הקבלה.'),(4,4,'A rabbi here wrote a|song for *Friday* night','רב מהעיר כתב שיר לליל שבת.'),(5,5,'*Lecha* *Dodi*','לכה דודי.'),(6,6,'Look at the *first*|letter of every verse','תסתכלו על האות הראשונה בכל בית.'),(7,7,'They spell|his *name*','הן כותבות את השם שלו.'),(8,8,'*1837:* an earthquake|killed *2,000* people','1837. רעידת אדמה הרגה כאן 2,000 איש.'),(9,9,'But the *song*|was already out','אבל השיר כבר יצא לדרך.'),(10,10,'Every *Friday,* when|the sun goes down','בכל יום שישי, כשהשמש שוקעת.'),(11,11,'Somebody starts|*singing* it','מישהו מתחיל לשיר אותו.'),(12,12,'Which city next?|Write its *name*','איזו עיר הבאה? כתבו את השם שלה.'),(13,13,'Now, back *up*|the mountain','ועכשיו, חזרה למעלה להר.')])
SC=[(0,L[1],'Lecha Dodi, written in the 1500s'),(L[1],L[2],'Tzfat, 2024: 38,687 people'),(L[2],L[4],'After the expulsion of 1492'),(L[4],L[5],'The old city of Tzfat, real photo: Shlomo Rodad'),(L[5],L[8],'Lecha Dodi, Shlomo Halevi Alkabetz'),(L[8],L[9],'The earthquake of 1 January 1837'),(L[10],L[12],'Earth: NASA Blue Marble')]
SEG=[(0,L[1],s_hook),(L[1],L[2],s_high),(L[2],L[3],s_spain),(L[3],L[4],s_kab),(L[4],L[5],s_photo),(L[5],L[8],s_song),(L[8],L[9],s_quake),(L[9],L[10],s_out),(L[10],L[12],s_globe),(L[12],L[13],s_map),(L[13],T+.01,s_hook)]
if __name__=='__main__': run('tzfat',T,SEG,TI,SC,fol=(L[12]+1.6,L[13]-.05))
