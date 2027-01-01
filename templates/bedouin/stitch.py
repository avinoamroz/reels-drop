"""Embroidery: every picture is cross stitches on dark cloth, one grid cell = one stitch.
stitch.py still t1,t2 [OUT] | one t OUT | full OUT.mp4 | cover OUT"""
import sys,json,math,subprocess,numpy as np,cv2
sys.path.insert(0,'/tmp/bd');import sand as q
from multiprocessing import Pool
J=json.load(open('/tmp/b3/w.json'));B={k:J['w'][i]['s'] for k,i in zip(J['keys'],J['first'])};B['hook']=0.;ws=lambda k,n:J['w'][J['first'][J['keys'].index(k)]+n]['s'];T=round((J['w'][-1]['e']+.45)*30)/30
q.T=T;seg,e=q.seg,q.e
S=8;GW,GH=160,268                                   # stitch size in px, grid (bigger than the frame: 90 x 160)
RED,GOLD,CREAM,BLUE,GREEN,ORG,PINK,GREY,DK=[np.array(c[::-1],np.float32) for c in ((214,38,46),(255,196,48),(246,232,206),(66,142,206),(52,160,96),(236,120,36),(232,84,140),(104,104,122),(58,42,54))]
# one cross stitch: two thick threads, the second on top
def sprite():
  n=S*4;y,x=np.mgrid[0:n,0:n].astype(np.float32);x=(x+.5)/n;y=(y+.5)/n;c=np.zeros((n,n),np.float32);m=np.zeros((n,n),np.float32)
  for k,(d,l) in enumerate((((x-y)/1.414,(x+y)/1.414-.707),((x+y-1)/1.414,(x-y)/1.414))):
    w=.205;a=(np.abs(d)<w)&(np.abs(l)<.63);p=np.sqrt(np.clip(1-(d/w)**2,0,1));tw=.90+.10*np.sin((l*9+d*7)*2*np.pi);v=(.34+.78*p)*tw*(1.04-.5*(np.abs(l)>.5)*(np.abs(l)-.5)/.13)
    if k: sh=(np.abs(d)<w+.07)&(np.abs(l)<.6);c[sh&~a]*=.55;
    c[a]=v[a];m[a]=1
  f=lambda z:cv2.resize(z,(S,S),interpolation=cv2.INTER_AREA);return f(c),f(m)
SP,SM=sprite();rg=np.random.default_rng(4)
SPT=np.tile(SP,(GH,GW));SMT=np.tile(SM,(GH,GW))[...,None]
yy,xx=np.mgrid[0:GH*S,0:GW*S].astype(np.float32);wv=.72+.28*np.sin(xx*np.pi/3)*np.sin(yy*np.pi/3);CLOTH=(wv*(1+rg.normal(0,.10,wv.shape)))[...,None]*np.array([62,30,40],np.float32)
VAR=(1+rg.normal(0,.055,(GH,GW,1))).astype(np.float32)
up=lambda a:cv2.resize(a,(GW*S,GH*S),interpolation=cv2.INTER_NEAREST)
# ---- motifs, as rows of letters
WO=["...hhhhh...","..hhhhhhh..","..hsssssh..","..hsesesh..","..hsssssh..","..hhsssHh..",".hhhhhhhhh.",".hrgrgrghh.","rrrrgggrrrr","rr.rgogr.rr","rr.rgggr.rr","ss.rrrrr.ss","..rrgrgrr..","..rrrrrrr..",".rrgrgrgrr.",".rrrrrrrrr.","rgrgrgrgrgr"]
MA=["...........","....ddd....","...dsssd...","...sesess..","...sssss...","....sss....","..bbbbbbb..",".bbbbwbbbb.",".bb.bwb.bb.",".bb.bwb.bb.",".ss.bbb.ss.","...bbbbb...","...bb.bb...","...bb.bb...","...bb.bb...","...bb.bb...","...dd.dd..."]
TEAL=np.array([196,186,52],np.float32)
PAL=dict(s=np.array([96,140,196],np.float32),e=np.array([30,24,28],np.float32),H=TEAL*.75,r=RED,g=GOLD,f=np.array([150,190,232],np.float32),h=TEAL,b=BLUE,w=CREAM,o=ORG,n=GREEN,p=PINK,k=GREY,d=DK)
def canvas(): return np.zeros((GH,GW,3),np.float32),np.zeros((GH,GW),np.float32),np.zeros((GH,GW),np.float32) # colour, how much is stitched, glow
def motif(C,R,x,y,rows,on=1.,grey=0.,pal=None,glow=0.,k=1):
  p=pal or PAL;n=sum(len(r) for r in rows);c=0
  for j,r in enumerate(rows):
    for i,ch in enumerate(r):
      c+=1
      if ch=='.' or c/n>on+1e-6: continue
      col=p[ch]; 
      if grey>0: l=float(col.mean());g=np.array([.50,.44,.44],np.float32)*(l*.45+62);col=col*(1-grey)+g*grey
      for a in range(k):
        for b in range(k):
          Y,X=y+j*k+a,x+i*k+b
          if 0<=Y<GH and 0<=X<GW: C[0][Y,X]=col;C[1][Y,X]=1;C[2][Y,X]=max(C[2][Y,X],glow*(ch!='h'))
X0,Y0=(GW-135)//2,(GH-240)//2            # grid position of the frame's corner
def border(C,t,hue=0):
  """rich embroidered bands, running, at the top and the bottom"""
  def row(y,col):
    if 0<=y<GH: C[0][y]=col;C[1][y]=1
  def band(y0,h,c1,c2,c3,sp,per):
    s=int(t*sp);x=(np.arange(GW)+s)%per-per//2;m=h//2
    for d in range(h):
      Y=y0+d
      if not 0<=Y<GH: continue
      a=np.abs(x)+abs(d-m)
      for lim,c in ((m+1,c1),(m-1,CREAM),(m-3,c2),(m-6,c3),(m-9,c2)):
        k=a<lim
        if lim>0: C[0][Y][k]=c;C[1][Y][k]=1
      k=(a>=m+3)&(a<m+5)&(abs(d-m)>1);C[0][Y][k]=c3;C[1][Y][k]=1
  def zig(y0,c,sp,per=8):
    x=(np.arange(GW)+int(t*sp))%per;z=np.minimum(x,per-x)
    for k in range(3):
      for X in range(GW):
        Y=y0+z[X]+k
        if 0<=Y<GH: C[0][Y,X]=c[k];C[1][Y,X]=1
  for y,o in ((Y0-14,-1),(Y0+186,1)):
    if o<0: band(Y0-10,19,RED,GOLD,BLUE,6,22);row(Y0+11,GOLD);row(Y0+12,RED);zig(Y0+15,(ORG,RED,CREAM),-9)
    else: zig(Y0+186,(CREAM,RED,ORG),9);row(Y0+195,RED);row(Y0+196,GOLD);band(Y0+199,21,RED,GOLD,BLUE,-6,24);row(Y0+222,GOLD);row(Y0+223,RED);band(Y0+226,17,GREEN,ORG,RED,7,20)
ORDER=np.random.default_rng(11).permutation(100)
# small figures for the crowd of 100: 7 wide, 9 high
WS=[".hhh.","hhhhh","hsssh","hsssh",".hhh.","rrgrr","rgogr","rrgrr","s.r.s",".rrr.",".rgr.","rrrrr","rgrgr"]
MS=[".ddd.",".sss.",".sss.","..s..","bbbbb","bbwbb","bbwbb","b.b.b","s.b.s",".bbb.",".b.b.",".b.b.",".d.d."]
WH_=[".www.",".www.",".www.","..w..",".www.","wwwww","wwwww","w.w.w","w.w.w",".www.",".www.",".www.",".www."]   # not yet known: a plain figure
def hundred(C,t,nw,shown,wave=True):
  y0=Y0+71;x0=(GW-119)//2
  for k in range(100):
    r,c=divmod(k,20);iw=k<nw;x=x0+c*6;y=y0+r*15
    if (shown<=k) if iw else (shown<nw or shown-nw<.5*(c%2)+.2): 
      wv_=max(0,math.sin(t*3.2-c*.42-r*.5+1.9))**4;motif(C,None,x,y,WH_,1.,pal=dict(w=CREAM*(.80+.24*wv_*wave)),glow=wv_*.45*wave)
    else: pop=math.sin(math.pi*min(1,max(0,(shown-k)/6)));motif(C,None,x,y,WS if iw else MS,1.,grey=0 if iw else .15,glow=(.28+.6*pop) if iw else 0)
CAP=["......gg......","....gggggg....","..gggggggggg..","gggggggggggggg","..gggggggggg..","....gggggg..w.","...w..gg..w.w.","...wwwwwwww.w.","...wwwwwwww.w.","....wwwwww.ooo","...........ooo"]
STE=["..ww......ww..",".w..........w.",".w..........w.",".w..........w.",".w..........w.","..w........w..","...w......w...","....wwwwww....","......ww......","......ww...rr.","......ww..rggr","......w...rggr",".......w...rr.",".......w...w..","........www..."]
LAP=["..bbbbbbbbbb..","..bddddddddb..","..bdndddnddb..","..bddngnnddb..","..bdnddddndb..","..bddddddddb..","..bbbbbbbbbb..",".wwwwwwwwwwww.","wwkkkkkkkkkkww","wwwwwwwwwwwwww"]
STAR5=[GREEN,RED,GOLD,BLUE,CREAM]
def render(C,cam,t,zoom=1.):
  col,on,gl=C;A=up(col*VAR);M=up(on)[...,None]*SMT;im=CLOTH*(1-M)+A*(SPT[...,None]*1.02)*M
  sh=cv2.GaussianBlur(up(on)*SMT[...,0],(0,0),3.);im*=1-.35*np.clip(np.roll(sh,(4,3),(0,1))[...,None]-M,0,1)
  if gl.max()>.01:
    g=cv2.resize(cv2.GaussianBlur((col*gl[...,None]),(0,0),1.6),(GW*S,GH*S),interpolation=cv2.INTER_LINEAR);im+=g*.62+A*M*up(gl)[...,None]*.30
  # soft folds: light moves slowly over the cloth
  y,x=LY,LX;f=1+.13*np.sin(x*.0042+y*.0021+t*.55)+.07*np.sin(x*.009-y*.0035-t*.4);im*=cv2.resize(f,(GW*S,GH*S))[...,None]
  cx,cy,z,tilt,rot=cam;w,h=GW*S,GH*S
  F=1900.;a,b=math.radians(tilt),math.radians(rot);Rx=np.array([[1,0,0],[0,math.cos(a),-math.sin(a)],[0,math.sin(a),math.cos(a)]]);Rz=np.array([[math.cos(b),-math.sin(b),0],[math.sin(b),math.cos(b),0],[0,0,1]]);R=Rx@Rz
  K=np.array([[F,0,540],[0,F,960],[0,0,1.]]);H=K@np.c_[R[:,:2],[0,0,F/z]]@np.array([[1,0,-(w/2+cx)],[0,1,-(h/2+cy)],[0,0,1.]])
  return cv2.warpPerspective(im,H,(1080,1920),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
LY,LX=np.mgrid[0:GH*S:12,0:GW*S:12].astype(np.float32)
PH={k:cv2.imread(f'/tmp/bq/{k}.jpg') for k in('weave','lakiya')}
def photo(n,u,x0,x1,z0,z1,cy=.5):
  p=PH[n];h,w=p.shape[:2];z=1920/h*(z0+(z1-z0)*u);cx=w*(x0+(x1-x0)*u);return cv2.warpAffine(p,np.float32([[z,0,540-cx*z],[0,z,960-h*cy*z]]),(1080,1920),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT).astype(np.float32)
n84,n77=ws('hook',12),ws('quant',4);e16,e43=ws('eng',1),ws('eng',7)
CUT=[B['quant']-.05,B['eng']-.05,B['loom']-.05,ws('loom',7)-.05,B['deg']-.05,B['job']-.05,ws('job',14)-.05,B['lak']-.05,B['zar']-.05,B['cta']-.05,B['loop']-.1]
def scene(t):
  C=canvas();k=sum(t>=c for c in CUT)
  if k==0 or k==11:
    u=t if k==0 else t-T;border(C,u);hundred(C,u,84,84.*e(seg(u,n84-.05,n84+.75))+17*seg(u,n84+.8,n84+1.1) if k==0 else 0.);return render(C,(0,0,1.02+.012*u,9-.9*u*.5,1.2*math.sin(u*.45)),u)
  if k==1: border(C,t);hundred(C,t,77,77*e(seg(t,n77-.05,n77+.7))+24*seg(t,n77+.75,n77+1.));return render(C,(0,0,1.02+.01*(t-CUT[0]),7,-1.2),t)
  if k==2: border(C,t);s=16*e(seg(t,e16-.05,e16+.4))+27*e(seg(t,e43-.1,e43+.8));nw=16 if t<e43-.1 else 43;hundred(C,t,nw,s if s<nw-.01 else nw+(60*seg(t,e43+.9,e43+1.2) if nw==43 else 0),wave=False);return render(C,(0,0,1.02+.008*(t-CUT[1]),7,1.2),t)
  if k==3: return photo('weave',(t-CUT[2])/(CUT[3]-CUT[2]),.46,.40,1.04,1.12)
  if k==4:
    a=CUT[3];border(C,t)
    for i,(m,x,y) in enumerate(((CAP,GW//2-21,Y0+71),(STE,GW//2-50,Y0+109),(LAP,GW//2+8,Y0+110))): motif(C,None,x,y,m,seg(t,a+.05+.42*i,a+.75+.42*i),k=2 if i==1 else 3,glow=.3)
    return render(C,(0,0,1.02+.02*(t-a),6,-1+.4*(t-a)),t)
  if k==5:
    a=CUT[4];border(C,t);g=B['deg']
    # two columns of stitches: 11 and 6 out of 100
    for x,n,m,c in ((GW//2-50,11,WO,RED),(GW//2+14,6,MA,BLUE)):
      h=e(seg(t,ws('deg',6)-.3,ws('deg',6)+1.1))*n*4.8
      for j in range(int(round(h))):
        for i in range(20):
          Y=Y0+126-j;C[0][Y,x+i]=GOLD if (i+j)%8==0 or (i-j)%8==0 else c;C[1][Y,x+i]=1;C[2][Y,x+i]=.2
      motif(C,None,x+24,Y0+110,m,1.,k=1,glow=.2)
    return render(C,(0,0,1.02+.01*(t-a),6,1),t)
  if k==6:
    a=CUT[5];border(C,t);w=ws('job',9);l=e(seg(t,w-.05,w+.3))
    for i in range(3): motif(C,None,GW//2-59+i*43,Y0+78,WO,1.,grey=(1-l) if i==0 else 1.,glow=.6*l if i==0 else 0,k=3)
    return render(C,(0,0,1.02+.01*(t-a),5,-1),t)
  if k==7:
    a=CUT[6];border(C,t);w=ws('job',20)
    for i in range(10): r,c=divmod(i,5);l=e(seg(t,w-.1+.06*i,w+.15+.06*i)) if i<8 else 0;motif(C,None,GW//2-61+c*25,Y0+73+r*38,WO,1.,grey=1-l,glow=.6*l,k=2)
    return render(C,(0,0,1.02+.01*(t-a),5,1),t)
  if k==8: return photo('lakiya',(t-CUT[7])/(CUT[8]-CUT[7]),.30,.46,1.04,1.12)
  if k==9:
    a=CUT[8];border(C,t);w8,w14=ws('zar',17),ws('zar',20);n=8*e(seg(t,w8-.35,w8+.2))+6*e(seg(t,w14-.15,w14+.5));z=e(seg(t,B['zar']+1.2,B['zar']+2.6))
    motif(C,None,GW//2-21,Y0+70,LAP,seg(t,a,a+.9),k=3,glow=.3)
    for i in range(14): r,c=divmod(i,7);l=e(n-i);motif(C,None,GW//2-62+c*19,Y0+106+r*21,WO,seg(t,a+.05*i,a+.4+.05*i),grey=(1-l)*.9,glow=.5*l,k=1)
    return render(C,(0,0,1.02+.006*(t-a),5,-1),t)
  a=CUT[9];border(C,t);u=e(seg(t,a,a+.9))           # the five Druze colours, as a star
  cx,cy=GW//2,Y0+110
  for j in range(-40,41):
    for i in range(-40,41):
      rr=math.hypot(i,j);an=(math.atan2(i,-j)/(2*math.pi)*5+5.5)%5;s=int(an);f=abs(an-s-.5)*2;R_=39*(1-.56*f)/(1-.0*f)
      if rr<R_*u and rr>1: C[0][cy+j,cx+i]=STAR5[s]*(.82 if an-s>.5 else 1.);C[1][cy+j,cx+i]=1;C[2][cy+j,cx+i]=.22
  return render(C,(0,0,1.02+.01*(t-a),5,1),t)
TI=[('hook',0,'*100* Bedouin|students'),('hook',8,'How many|are *women?*'),('hook',12,'*84*'),('quant',0,'Quantitative|sciences?'),('quant',4,'*77*'),('eng',0,'*Engineering?*'),('eng',1,'2007: *16*'),('eng',7,'2019: *43*'),('loom',0,'They *wove*|the tents'),('loom',7,'Now? Something|*new*'),('deg',0,'Who has|a *degree?*'),('deg',9,'Almost *twice*|the men'),('job',0,'Still a|*steep* climb'),('job',9,'*1* in *3*|had a job'),('job',14,'Kept|*studying?*'),('job',20,'*8* in *10*'),('lak',0,'The loom?|A *business*'),('zar',0,'Her own|*tech* *hub*'),('zar',13,'Came to|hire *8*'),('zar',19,'Hired|all *14*'),('cta',0,'Comment|*DRUZE*'),('loop',0,'Picture a|*classroom*')]
SU=[('hook',0,'100 Bedouin students,','100 סטודנטים בדואים,'),('hook',4,'in medicine and health.','ברפואה ובמקצועות הבריאות.'),('hook',8,'How many are women?','כמה מהם נשים?'),('hook',12,'84','84'),('quant',0,'In the quantitative sciences?','ובמדעים הכמותיים?'),('quant',4,'77','77'),('eng',0,'Engineering? 16, back in 2007.','הנדסה? 16, בשנת 2007.'),('eng',7,'43, by 2019.','43, בשנת 2019.'),('loom',0,'For generations, Bedouin women wove the tents.','דורות של נשים בדואיות ארגו את האוהלים.'),('loom',7,"Now they're weaving something new.",'עכשיו הן אורגות משהו חדש.'),('deg',0,'In the Negev, young women hold degrees','בנגב, שיעור בעלות התואר הצעירות'),('deg',7,'at almost twice the rate of the men.','כמעט כפול מזה של הגברים.'),('job',0,"It's still a steep climb.",'זו עדיין עלייה תלולה.'),('job',5,'In 2018, only 1 in 3 had a job.','ב-2018 רק אחת מ-3 עבדה.'),('job',14,'But study past high school?','ומי שהמשיכה ללמוד אחרי התיכון?'),('job',20,'8 in 10.','8 מתוך 10.'),('lak',0,'In the town of Lakiya, they turned','בלקיה הן הפכו'),('lak',7,'the old loom into a business.','את הנול הישן לעסק.'),('zar',0,'And up north, in Zarzir,','ובצפון, בזרזיר,'),('zar',5,'one Bedouin woman opened a tech hub.','אישה בדואית אחת פתחה מרכז הייטק.'),('zar',13,'A company came to hire 8.','חברה באה לגייס 8.'),('zar',19,'It took all 14.','היא לקחה את כל ה-14.'),('cta',0,'Comment DRUZE, and meet','כתבו DRUZE ותכירו'),('cta',4,"the religion you can't join.",'דת שאי אפשר להצטרף אליה.'),('loop',0,'So. Picture a classroom.','אז תדמיינו כיתה.')]

f0=lambda k,n,d=0:0. if (k,n)==('hook',0) else ws(k,n)-d
TI=[(f0(k,n),x) for k,n,x in TI]+[(T,None)];SU=[(f0(k,n,.05),a,b) for k,n,a,b in SU]+[(T,None,None)]
SC=[(0.,CUT[0],'% of Bedouin students in medicine and health, 2020-21'),(CUT[0],CUT[1],'% of Bedouin students in the field, 2020-21'),(CUT[1],CUT[2],'% women, Bedouin engineering and architecture'),(CUT[2],CUT[3],'Museum display'),(CUT[4],CUT[5],'Negev, ages 25 to 40, 2018. Brookdale Institute'),(CUT[5],CUT[6],'Bedouin women, Negev, 2018. Brookdale'),(CUT[6],CUT[7],'13+ years of study: 83%, 2018. Brookdale'),(CUT[7],CUT[8],'Bedouin weaving, Lakiya'),(CUT[8],CUT[9],'Ynet, Feb 2025')]
y=np.arange(1920,dtype=np.float32)[:,None,None];GR=1-.30*np.clip(1-y/660,0,1)-.10*np.clip((y-1150)/350,0,1)
def frame(t):
  o=scene(t)*GR;X=.25
  if t>T-X: a=(t-(T-X))/X*.96;o=o*(1-a)+scene(t-T+.0)*GR*a if False else o
  o=np.ascontiguousarray(o.astype(np.float32))
  if CUT[4]<=t<CUT[5]:
    a=ws('deg',6)
    for x,n in ((338,11),(850,6)): q.put(o,q.tag('%d%%'%round(n*e(seg(t,a-.3,a+1.1))),70,q.GO,(8,14,32,255)),x,1100,seg(t,a-.3,a))
  for j,((a,s),(b,_)) in enumerate(zip(TI,TI[1:])):
    if a-.05<=t<b-.05: o=q.title(o,s,al=min(1 if j==0 else seg(t,a-.05,a+.08),1-seg(t,b-.13,b-.05)))
  for (a,en,he),(b,_,_) in zip(SU,SU[1:]):
    if a<=t<b: z=54 if len(en)<33 else 46 if len(en)<40 else 40;q.put(o,q.tag(en,z),540,1310);q.put(o,q.tag(he,z,q.NAVY,q.GO,True),540,1410)
  for a,b,s in SC:
    if a<=t<b-.05: q.put(o,q.tag(s,36,(8,14,32,200)),540,1218)
  if CUT[9]+1.3<t<CUT[10]: q.put(o,q.tag('Follow @noamroz__',50,q.GO,(8,14,32,255)),540,1510,seg(t,CUT[9]+1.3,CUT[9]+1.5))
  return np.clip(o,0,255).astype(np.uint8)
if __name__=='__main__':
  m=sys.argv[1]
  if m=='still':
    with Pool(2) as p: A=[cv2.resize(x,(360,640),interpolation=3) for x in p.map(frame,[float(x) for x in sys.argv[2].split(',')],1)]
    n=6;A+=[A[0]*0]*(-len(A)%n);cv2.imwrite('/tmp/b3/s.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]))
  elif m=='one': cv2.imwrite(sys.argv[3],frame(float(sys.argv[2])),[1,94])
  elif m=='full':
    N=round(T*30);w=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-c:v','libx264','-crf','22','-maxrate','12M','-bufsize','24M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',sys.argv[2]],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for f in p.imap(frame,[i/30 for i in range(N)],6): w.stdin.write(f.tobytes())
    w.stdin.close();w.wait();print(N)
