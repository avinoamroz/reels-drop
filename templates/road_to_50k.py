"""Road to 50,000: one light per follower on a real satellite map of Israel, filling from Eilat north.
python3 road.py still 1,5,8 | full     Data: israel_20160219_60m.jpg (Landsat 8, land-from-above-27dec), geo.json + fonts (reels-drop/templates)"""
import sys,json,subprocess,os,numpy as np,cv2
from multiprocessing import Pool
from PIL import Image,ImageDraw,ImageFont
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import unary_union
cv2.setNumThreads(1)
R='/home/user/reels-drop/templates/';D='/tmp/rd/';W,H,FPS,DUR=1080,1920,30,17.0
START,NOW,GOAL=5700,17500,50000
T=Transformer.from_crs(4326,32636,always_xy=True)
RES=100.;X0,Y1=520000.,3800000.;CW,CH=3800,6600      # canvas in UTM 36N
def cxy(lo,la): x,y=T.transform(lo,la);return (np.asarray(x)-X0)/RES,(Y1-np.asarray(y))/RES
def build():
  if os.path.exists(D+'base.npz'): z=np.load(D+'base.npz');return z['im'],z['P'],z['GL']
  g=json.load(open(R+'opener/data/geo.json'));S={k:shape(g[k]).buffer(0) for k in('isr49','wb','gaza','golan')}
  land=unary_union([s.buffer(.004) for s in S.values()])
  def mask(s):
    m=np.zeros((CH,CW),np.uint8)
    for p in (s.geoms if hasattr(s,'geoms') else [s]):
      if p.area<1e-4: continue
      a=np.array(p.exterior.coords);x,y=cxy(a[:,0],a[:,1]);cv2.fillPoly(m,[np.c_[x,y].round().astype(np.int32)],255)
    return m
  M=mask(land);wb=mask(S['wb'])|mask(S['gaza'])
  sat=cv2.imread(D+'israel_20160219_60m.jpg');k=60/RES
  A=np.array([[k,0,(600000-X0)/RES],[0,k,(Y1-3705000)/RES]])
  s=cv2.warpAffine(sat,A,(CW,CH),flags=cv2.INTER_AREA).astype(np.float32);ok=cv2.warpAffine((sat.max(-1)>6).astype(np.uint8)*255,A,(CW,CH))
  ok=cv2.erode(cv2.morphologyEx(ok,cv2.MORPH_CLOSE,np.ones((9,9))),np.ones((61,61)));ok=cv2.GaussianBlur(ok,(0,0),55).astype(np.float32)/255
  ok=np.clip((ok-.15)/.8,0,1)[...,None]
  gr=s.mean(-1,keepdims=True);s=gr+(s-gr)*.9
  nav=np.array([44,24,10],np.float32);a=cv2.GaussianBlur(M,(0,0),5).astype(np.float32)[...,None]/255
  near=cv2.GaussianBlur(cv2.resize(M,(CW//8,CH//8)),(0,0),55).astype(np.float32)/255;near=cv2.resize(near,(CW,CH))[...,None]
  out=nav*(1-ok)+(s*.52*np.array([1.3,1,.82],np.float32)*np.clip(near*3.2,0,1)+nav*(1-np.clip(near*3.2,0,1)))*ok
  inn=s*.62+np.array([26,14,6],np.float32)
  w=cv2.GaussianBlur(wb,(0,0),3).astype(np.float32)[...,None]/255;inn=inn*(1-w*.16)
  im=np.clip(out*(1-a)+inn*a,0,255).astype(np.uint8)
  # lights: 50,000 points on land, not on the lakes, lowest first
  b=cv2.GaussianBlur(s,(0,0),4);water=(b[...,0]>b[...,2]*1.12);use=(M>0)&~water
  ys,xs=np.nonzero(use);r=np.random.default_rng(5);i=r.choice(len(ys),GOAL,replace=False)
  P=np.c_[xs[i],ys[i]].astype(np.float32)+r.uniform(0,1,(GOAL,2));P=P[np.argsort(-(P[:,1]+r.normal(0,75,GOAL)))].astype(np.float32)
  e=np.array(S['wb'].exterior.coords);d=np.hypot(*(np.diff(e,axis=0).T));x,y=cxy(e[:,0],e[:,1]);GL=np.c_[x,y].astype(np.float32)
  np.savez(D+'base.npz',im=im,P=P,GL=GL);return im,P,GL
IM,P,GL=build()
IM2=cv2.resize(IM,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA);IM4=cv2.resize(IM2,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
g=np.random.default_rng(9);TW=g.uniform(0,6.28,GOAL);BR=.28+1.15*g.power(.55,GOAL)
sm=lambda u:(lambda u:u*u*u*(u*(6*u-15)+10))(np.clip(u,0,1));seg=lambda t,a,b:float(np.clip((t-a)/(b-a),0,1))
# camera keys: time, canvas x, canvas y at screen y=FY, screen px per canvas px
FY=1130.
def keys():
  ex,ey=cxy(34.93,29.95);mx,my=cxy(34.85,30.55);cx,cy=cxy(35.0,31.42)
  return [(0,ex,ey-95,.97),(3.1,ex,ey-125,.89),(6.5,mx,my-120,.6),(9.2,mx,my-150,.565),(11.4,cx,cy-90,.222),(17,cx,cy-90,.229)]
K=keys()
def cam(t):
  for a,b in zip(K,K[1:]):
    if t<=b[0]: break
  u=sm((t-a[0])/(b[0]-a[0]));z=np.exp(np.log(a[3])*(1-u)+np.log(b[3])*u);return a[1]+(b[1]-a[1])*u,a[2]+(b[2]-a[2])*u,z
def count(t): return START+(NOW-START)*float(sm(seg(t,3.1,6.3)))
SPK=[(12.9+.34*i,*q) for i,q in enumerate([(35.25,32.3),(34.95,31.6),(35.4,32.95),(34.95,32.1),(35.1,31.35),(35.6,33.0),(35.2,32.65),(34.75,31.45),(35.35,32.15)])]
_F={}
def font(f,z): return _F.setdefault((f,z),ImageFont.truetype(R+'fonts/'+f,z))
WH=(255,255,255);GO=(255,214,64);SK=(150,210,255)
def text(fr,items,al,dy=0):
  if al<=0: return fr
  L=Image.new('RGBA',(W,H),(0,0,0,0));d=ImageDraw.Draw(L)
  for s,y,z,c,f in items:
    he=f.startswith('Heebo');ft=font(f,z);s2=s
    assert ft.getlength(s2)<=W-110,(s,ft.getlength(s2));d.text((W/2,y+dy),s2,font=ft,fill=c+(255,),anchor='mm',**({'direction':'rtl'} if he else {}))
  a=np.asarray(L).astype(np.float32);A=a[...,3:]/255*al;sh=cv2.GaussianBlur(A[...,0],(0,0),14)[...,None]*.75
  return fr*(1-np.clip(sh,0,1))*(1-A)+a[...,2::-1]*A
PB='Poppins-Bold.ttf';HB='Heebo-800.ttf'
def fade(t,a,b,o=.3): return min(seg(t,a,a+o),1-seg(t,b-o,b)) if a>0 else 1-seg(t,b-o,b)
yy=np.arange(H,dtype=np.float32)[:,None,None];TOP=1-.62*np.clip(1-(yy-330)/520,0,1)
def frame(i):
  t=i/FPS;cx,cy,z=cam(t);im,d=(IM,1) if z>.6 else (IM2,2) if z>.3 else (IM4,4)
  fr=cv2.warpAffine(im,np.array([[z*d,0,540-cx*z],[0,z*d,FY-cy*z]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
  end=sm(seg(t,11.9,12.7));fr*=1-.12*end
  # Green Line
  ga=seg(t,9.6,11.0)
  if ga>0:
    o=fr.copy();cv2.polylines(o,[((GL-[cx,cy])*z+[540,FY]).round().astype(np.int32)],True,(90,200,90),2,cv2.LINE_AA);fr=fr*(1-.75*ga)+o*.75*ga
  Q=(P-[cx,cy])*z+[540,FY];n=count(t);idx=np.arange(GOAL)
  lit=np.clip((n-idx)/120.,0,1)*(1 if t>3.1 else 1);lit[:START]=1
  fresh=np.exp(-np.clip(n-idx,0,None)/500.)*(idx>=START)*(t<7)
  tw=.78+.22*np.sin(TW+t*2.4);v=lit*BR*tw*(1+1.6*fresh)
  L=np.zeros((H,W),np.float32);G=np.zeros((H,W),np.float32)
  rad=max(1,int(round(z*2.6)))
  def splat(B,q,val,r):
    x,y=q[:,0].round().astype(int),q[:,1].round().astype(int);k=(x>6)&(x<W-7)&(y>6)&(y<H-7)&(val>.01);x,y,val=x[k],y[k],val[k]
    for dx in range(-r,r+1):
      for dy in range(-r,r+1):
        w=max(0,1-np.hypot(dx,dy)/(r+.45))
        if w>0: np.maximum.at(B,(y+dy,x+dx),val*w**.7)
  splat(L,Q,np.clip(v,0,1.5)*(1 if z>.5 else .8),rad if z>.4 else 1)
  # empty places waiting for a light
  gh=sm(seg(t,9.5,11.3))
  if gh>0:
    wave=Q[:,1];front=FY+560-1350*seg(t,9.5,11.6);a=.34*np.clip((wave-front)/80,0,1)+.9*np.exp(-((wave-front)/45)**2)*(t<11.8)
    splat(G,Q[NOW:],(a*gh*(.6+.4*np.sin(TW+t*1.7)))[NOW:],0)
  # shares: a light flies north and switches on a new group
  for s,lo,la in SPK:
    if t<s: continue
    a=np.array([(c-o)*z+f for c,o,f in zip(cxy(34.9,30.5),(cx,cy),(540,FY))]);b=np.array([(c-o)*z+f for c,o,f in zip(cxy(lo,la),(cx,cy),(540,FY))]);side=70 if lo>35.15 else -70
    for j in range(16):
      u=sm((t-s-j*.016)/.75)
      if 0<u<1: q=a*(1-u)+b*u+np.array([side*np.sin(np.pi*u),0]);splat(L,q[None],np.array([1.5*(1-j/16)]),max(1,5-j//4))
    on=seg(t,s+.7,s+1.0)
    if on>0:
      r=np.hypot(*(Q-b).T);m=(r<75);splat(L,Q[m],(1.5*on*BR*tw*np.exp(-(r/(6+26*sm(seg(t,s+.7,s+1.5))))**2))[m],0)
  h4=cv2.resize(L,(W//4,H//4),interpolation=cv2.INTER_AREA);gl=cv2.resize(cv2.GaussianBlur(h4,(0,0),2)*1.1+cv2.GaussianBlur(h4,(0,0),9)*1.2,(W,H))
  fr=fr+gl[...,None]*np.array([30,140,255],np.float32)*(.75 if z>.5 else .6)+np.clip(L,0,1.2)[...,None]*np.array([105,205,255],np.float32)+G[...,None]*np.array([235,190,140],np.float32)
  fr*=TOP
  la=seg(t,10.9,11.6)
  if la>0:
    Z=Image.new('L',(W,H),0);d=ImageDraw.Draw(Z)
    for s,lo,lt in (('Mediterranean|Sea',33.75,32.15),('Egypt',33.9,30.2),('Jordan',36.1,31.0)):
      x,y=cxy(lo,lt);x,y=(x-cx)*z+540,(y-cy)*z+FY
      for j,w in enumerate(s.split('|')): d.text((x,y+j*46),w,font=font(PB,38),fill=255,anchor='mm')
    q=np.asarray(Z)[...,None]/255.*.62*la;fr=fr*(1-q)+np.array([255,225,200])*q
  # words
  fr=text(fr,[('Every light here',330,112,WH,PB),('is one of you.',462,112,WH,PB)],fade(t,0,3.0))
  fr=text(fr,[('1 December:',610,64,SK,PB),('about 5,700 followers',694,72,GO,PB)],fade(t,.7,3.0))
  if 3.0<t<6.9:
    n2=int(round(n/10)*10) if n<NOW else NOW
    fr=text(fr,[('One month later',318,84,WH,PB),(f'{n2:,}',490,236,GO,PB)],fade(t,3.0,6.9,.25))
    fr=text(fr,[('Tripled.',668,96,WH,PB)],fade(t,5.9,6.9,.25))
  fr=text(fr,[('In December alone:',318,76,WH,PB),('2 million+ views',446,110,GO,PB),('6,000+ shares',582,110,GO,PB)],fade(t,6.9,9.4))
  fr=text(fr,[('Next stop: the top',300,84,WH,PB),('50,000',446,212,GO,PB),('by the end of February',596,72,WH,PB)],fade(t,9.4,12.5))
  fr=text(fr,[('Help us light it up.',300,98,WH,PB),('Share this page',424,98,GO,PB),('with one friend.',536,98,GO,PB),('מכירים מישהו שיאהב את הדף? שתפו',650,56,WH,HB)],seg(t,12.5,12.9))
  fr=text(fr,[('@noamroz__',1745,64,WH,PB)],seg(t,12.5,12.9))
  return np.clip(fr,0,255).astype(np.uint8)
def chunk(a):
  c,i0,i1=a;p=subprocess.Popen(f'ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s {W}x{H} -r {FPS} -i - -c:v libx264 -crf 16 -preset fast -pix_fmt yuv420p {D}c{c}.mp4'.split(),stdin=subprocess.PIPE)
  for i in range(i0,i1): p.stdin.write(frame(i).tobytes())
  p.stdin.close();assert p.wait()==0
if __name__=='__main__':
  if sys.argv[1]=='still':
    ts=[float(x) for x in sys.argv[2].split(',')]
    with Pool(4) as p: f=p.map(frame,[int(t*FPS) for t in ts])
    cv2.imwrite(D+'sheet.jpg',np.hstack([cv2.resize(x,(480,853),interpolation=cv2.INTER_AREA) for x in f]))
  else:
    N=int(DUR*FPS);e=np.linspace(0,N,13).astype(int)
    with Pool(4) as p: p.map(chunk,[(c,e[c],e[c+1]) for c in range(12)],chunksize=1)
    open(D+'l.txt','w').write(''.join(f"file '{D}c{c}.mp4'\n" for c in range(12)))
    subprocess.run(f'ffmpeg -v error -y -f concat -safe 0 -i {D}l.txt -i {D}music.wav -af loudnorm=I=-16:TP=-1.5 -t {DUR} -c:v libx264 -crf 17 -preset medium -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:a aac -b:a 160k -ar 48000 -movflags +faststart {D}road_to_50k_story.mp4'.split(),check=True)
