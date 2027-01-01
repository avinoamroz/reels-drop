"""Footprints in the sand: a lit 3D sand ground where boots, bare feet and hoofs press in, one by one.
sand.py still t1,t2.. | full OUT.mp4 | cover OUT.jpg   (needs /tmp/bd/w.json word times)"""
import sys,json,math,subprocess,numpy as np,cv2
from multiprocessing import Pool
R='/home/user/reels-drop';sys.path[:0]=[R+'/templates/core',R+'/templates/opener',R+'/templates']
import hook as HK
from PIL import Image,ImageDraw,ImageFont
from bidi.algorithm import get_display
cv2.setNumThreads(1);W,H=1080,1920;G=cv2.GaussianBlur
J=json.load(open('/tmp/bd/w.json'));B={k:J['w'][i]['s'] for k,i in zip(J['keys'],J['first'])};B['hook']=0.
ws=lambda key,n:J['w'][J['first'][J['keys'].index(key)]+n]['s']
TE=J['w'][-1]['e'];T=round((TE+.5)*30)/30
e=lambda u:(lambda u:u*u*(3-2*u))(min(1,max(0,u)))
seg=lambda t,a,b:min(1,max(0,(t-a)/(b-a)))
def fade(t,a,b,d=.15): return min(seg(t,a,a+d),1-seg(t,b-d,b))
# ---------- shapes: depth maps, toe up, size in metres
def shape(kind,res):
  L=dict(boot=.31,foot=.19,hoof=.06)[kind];n=int(L*1.5*res)|1;y,x=np.mgrid[0:n,0:n].astype(np.float32);u=(x-n/2)/(L*res);v=(n/2-y)/(L*res)
  el=lambda cx,cy,a,b:1-np.sqrt(((u-cx)/a)**2+((v-cy)/b)**2)
  if kind=='boot':
    from scipy.interpolate import PchipInterpolator as PC
    c=.022*np.sin((v+.5)*3.1);hw=PC([-.5,-.485,-.44,-.34,-.2,-.07,.1,.25,.36,.44,.485,.5],[0,.055,.115,.145,.135,.112,.15,.187,.172,.125,.06,0])(np.clip(v,-.5,.5)).astype(np.float32);w=u-c
    sd=np.minimum(hw-np.abs(w),.6*(.5-np.abs(v)));m=np.clip(sd*13,0,1);m=m*m*(3-2*m);d=-m*.0125
    sole=np.clip((sd-.022)*60,0,1);arch=(v>-.19)&(v<-.055);p=(v*8.5+np.abs(w)*(2.6 if kind=='boot' else 0))%1;lug=((np.abs(p-.5)<.27)&(np.abs(w)>.017)&~arch).astype(np.float32)
    d-=G(lug*sole,(0,0),res*.0013)*.0075;d+=arch*sole*.006
  elif kind=='foot':
    m=np.maximum(np.maximum(el(0,-.33,.15,.17),el(.02,.16,.2,.19)),el(.05,-.08,.11,.3));m=np.clip(m*5,0,1)
    for i,(cx,cy,r) in enumerate(((-.13,.42,.075),(-.02,.45,.05),(.07,.43,.045),(.145,.38,.04),(.2,.31,.036))): m=np.maximum(m,np.clip(el(cx,cy,r,r*1.15)*5,0,1))
    d=-m*.011
  else:
    m=np.maximum(el(-.17,0,.14,.48),el(.17,0,.14,.48));m=np.clip(m*5,0,1);d=-m*.010
  s=L*res*.045;b=G(m,(0,0),s*1.1)
  rim=np.clip(G(m,(0,0),s*1.5)-m*1.2,0,1)
  return G(d.astype(np.float32),(0,0),max(.6,res*.0014))+rim*abs(d.min())*.75,m.astype(np.float32)
SUN=np.array([-.80,.38,.0]);EL=math.radians(25);SUN=SUN/np.hypot(*SUN[:2])*math.cos(EL);SUN[2]=math.sin(EL)
def shade(h,res,alb):
  """low sun from the upper left, soft shadows, blue sky light in the shade"""
  gx=cv2.Sobel(h,cv2.CV_32F,1,0,ksize=3)/8*res;gy=-cv2.Sobel(h,cv2.CV_32F,0,1,ksize=3)/8*res
  nz=1/np.sqrt(1+gx*gx+gy*gy);l=(-gx*SUN[0]-gy*SUN[1]+SUN[2])*nz
  sh=np.zeros_like(h);tan=math.tan(EL);hh,ww=h.shape
  for k in (.002,.004,.007,.010,.014,.019,.025,.032,.04,.05):
    dx,dy=SUN[0]/math.cos(EL)*k*res,-SUN[1]/math.cos(EL)*k*res
    q=cv2.warpAffine(h,np.float32([[1,0,-dx],[0,1,-dy]]),(ww,hh),borderMode=cv2.BORDER_REPLICATE);np.maximum(sh,(q-h)-k*tan,out=sh)
  lit=np.clip(l,0,1)*(1-np.clip(sh/.0035,0,1)*.88)/SUN[2]
  ao=np.clip(1+(h-G(h,(0,0),res*.012))*42,.55,1.25)
  c=lit[...,None]*np.array([.52,.74,.98],np.float32)*.80+ao[...,None]*np.array([.36,.27,.24],np.float32)
  return np.clip(c*alb*255,0,255).astype(np.uint8)
class Field:
  def __init__(s,w,l,res,seed,rip=1.):
    g=np.random.default_rng(seed);s.w,s.l,s.res=w,l,res;nx,ny=int(w*res),int(l*res)
    def nz(sc,a=1):
      q=g.normal(0,1,(max(4,int(l/sc*2)+3),max(4,int(w/sc*2)+3))).astype(np.float32);q=cv2.resize(q,(nx,ny),interpolation=cv2.INTER_CUBIC);return q/q.std()*a
    y,x=np.mgrid[0:ny,0:nx].astype(np.float32)/res;ph=(y*.93+x*.36)/.088+nz(.9,.62)+nz(.28,.13);p=ph%1;r=np.where(p<.68,p/.68,(1-p)/.32);r=r*r*(3-2*r)
    s.h=nz(1.6,.008)+nz(.5,.0032)+G(r,(0,0),res*.0032)*.0042*rip*np.clip(.75+nz(.7,.35),.15,1.4)+nz(.03,.00045);s.h+=G(g.normal(0,1,(ny,nx)).astype(np.float32),(0,0),1.)*.00055
    a=1+g.normal(0,.055,(ny,nx)).astype(np.float32)+nz(.6,.03);pb=g.random((ny,nx));a[pb>.99985]*=.55;a=G(a,(0,0),.7);s.alb=(a[...,None]*np.array([.66,.80,.95],np.float32)).astype(np.float32)
    s.base=shade(s.h,res,s.alb);s.P=[];s.c=None
  def add(s,x,y,ang,kind='boot',t=-9,left=False,deep=1.,d=.13): s.P.append(dict(x=x,y=y,a=ang,k=kind,t=t,f=left,z=deep,d=d))
  def patch(s,p):
    if 'D' in p: return p['D']
    D,m=SH(p['k'],s.res);n=D.shape[0]
    if p['f']: D,m=D[:,::-1],m[:,::-1]
    M=cv2.getRotationMatrix2D((n/2,n/2),-p['a'],1);px,py=p['x']*s.res,(s.l-p['y'])*s.res;x0,y0=int(px-n/2),int(py-n/2)
    p['D']=(cv2.warpAffine(D,M,(n,n)),cv2.warpAffine(m,M,(n,n)),x0,y0,n);return p['D']
  def press(s,h,im,p,u):
    D,m,x0,y0,n=s.patch(p);pad=int(.05*s.res);hh,ww=h.shape
    if x0-pad<0 or y0-pad<0 or x0+n+pad>=ww or y0+n+pad>=hh: return
    a=np.s_[y0-pad:y0+n+pad,x0-pad:x0+n+pad];q=h[a].copy();i=q[pad:pad+n,pad:pad+n];flat=G(i,(0,0),s.res*.012);i[:]=i*(1-m*.85*u)+flat*m*.85*u+D*u*p['z'];return a,q,shade(q,s.res,s.alb[a]),pad
  def at(s,t):
    """ground picture at time t; finished prints are kept, so time should run forward"""
    dn=[i for i,p in enumerate(s.P) if t>=p['t']+p['d']]
    if s.c is None or not s.c[0]<=set(dn): s.c=(set(),s.h.copy(),s.base.copy())
    k,h,im=s.c
    for i in sorted(set(dn)-k,key=lambda i:s.P[i]['t']):
      r=s.press(h,im,s.P[i],1.)
      if r: a,q,c,pad=r;b=np.s_[a[0].start+4:a[0].stop-4,a[1].start+4:a[1].stop-4];h[a]=q;im[b]=c[4:-4,4:-4]
      k.add(i)
    go=[p for p in s.P if p['t']<=t<p['t']+p['d']]
    if go:
      im=im.copy()
      for p in go:
        r=s.press(h,im,p,e((t-p['t'])/p['d']))
        if r: a,q,c,pad=r;im[a[0].start+4:a[0].stop-4,a[1].start+4:a[1].stop-4]=c[4:-4,4:-4]
    return im
  def glow(s,im,L,col=(60,190,255)):
    """L: (print index, strength)"""
    im=im.copy();hh,ww=im.shape[:2]
    for i,v in L:
      if v<=0: continue
      D,m,x0,y0,n=s.patch(s.P[i]);q=int(.09*s.res);X0,Y0,X1,Y1=max(0,x0-q),max(0,y0-q),min(ww,x0+n+q),min(hh,y0+n+q)
      if X1<=X0 or Y1<=Y0: continue
      M=np.zeros((n+2*q,n+2*q),np.float32);M[q:q+n,q:q+n]=m;f=(M*.26+np.clip(G(M,(0,0),s.res*.02)-M*.45,0,1)*1.25)[Y0-y0+q:Y1-y0+q,X0-x0+q:X1-x0+q,None]*v
      a=np.s_[Y0:Y1,X0:X1];im[a]=np.clip(im[a]*(1-.35*np.minimum(1,f))+f*np.array(col,np.float32),0,255)
    return im
_S={}
def SH(k,res):
  if (k,res) not in _S: _S[k,res]=shape(k,res)
  return _S[k,res]
F=1500.
def homo(s,cx,cy,dist,pitch,roll=0.):
  a=math.radians(pitch);f=np.array([0,math.cos(a),-math.sin(a)]);r=np.array([1.,0,0]);u=np.cross(r,f);C=np.array([cx,cy,0])-f*dist
  if roll: q=math.radians(roll);r,u=r*math.cos(q)+u*math.sin(q),u*math.cos(q)-r*math.sin(q)
  RR=np.stack([r,-u,f]);K=np.array([[F,0,540],[0,F,1000],[0,0,1.]]);P=K@np.c_[RR[:,:2],-RR@C]
  return P@np.array([[1/s.res,0,0],[0,-1/s.res,s.l],[0,0,1.]]),P
def see(s,im,cam): M,P=homo(s,*cam);o=cv2.warpPerspective(im,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT);return o,P
def pt(P,x,y): q=P@np.array([x,y,1.]);return q[0]/q[2],q[1]/q[2]
_y=np.arange(H,dtype=np.float32)[:,None,None];_x=np.arange(W,dtype=np.float32)[None,:,None]
GR=(1-.50*np.clip(1-_y/620,0,1)-.38*np.clip((_y-1120)/500,0,1))*(1-.20*((_x-540)/540)**2)
def grade(im,k=1.): return im.astype(np.float32)*GR*k
# ---------- walking trails
def trail(s,pts,t0,dt,kind='boot',step=.62,wid=.085,deep=1.,left=False,jit=.012,seed=1):
  g=np.random.default_rng(seed);q=np.array(pts,float);l=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];n=int(l[-1]/step)+1;ids=[]
  for i in range(n):
    d=i*step;x,y=np.interp(d,l,q[:,0]),np.interp(d,l,q[:,1]);x2,y2=np.interp(d+.05,l,q[:,0]),np.interp(d+.05,l,q[:,1]);x1,y1=np.interp(d-.05,l,q[:,0]),np.interp(d-.05,l,q[:,1]);a=math.atan2(x2-x1,y2-y1);sd=-1 if (i%2==0)==left else 1
    ids.append(len(s.P));s.add(x+math.cos(a)*wid*sd+g.normal(0,jit),y-math.sin(a)*wid*sd+g.normal(0,jit),math.degrees(a)+sd*6,kind,t0+i*dt if dt else -9,sd<0,deep)
  return ids
def build():
  S={};A=Field(3.2,9.,560,3);S['A']=A                       # the walk (opening and ending)
  A.ids=trail(A,[(1.6,.45),(1.62,3.),(1.52,6),(1.6,8.6)],-1.75,.5,step=.6)
  C=Field(4.4,8.,430,8);S['C']=C                            # the ranks, and the one who joins
  a=B['letter']+.1
  for i,x in enumerate((.95,1.6,2.25)): trail(C,[(x,.3),(x,7.7)],a+.02*i,.36,step=.64,seed=i+3)
  b=ws('choice',0);C.j=trail(C,[(3.5,.4),(3.47,2.2)],a+.2,.5,step=.6,seed=9)
  n0=len(C.P);C.add(3.38,2.33,-4,'boot',b-.25,True);C.add(3.57,2.34,6,'boot',b-.1)
  C.k=[n0,n0+1]+trail(C,[(3.43,2.75),(3.25,3.35),(3.0,3.95),(2.9,4.6),(2.9,7.7)],b+1.45,.3,step=.6,seed=12)
  D=Field(2.6,5.4,640,21);S['D']=D                          # the child and the herd
  c=B['child'];D.k=trail(D,[(1.42,.3),(1.3,2.2),(1.45,5.2)],c-1.2,.27,'foot',step=.36,wid=.05,seed=4)
  g=np.random.default_rng(5)
  for i in range(6):
    x0=g.uniform(.45,2.2);x0+= -.28 if abs(x0-1.38)<.2 else 0;x1=x0+g.normal(0,.12);o=g.uniform(-.3,.3)
    for j in range(30):
      y=.2+j*.165+o
      if .1<y<5.2:
        x=x0+(x1-x0)*j/30+.035*(1 if j%2 else -1)
        D.add(x,y,g.normal(0,7),'hoof',c-1.3+(y/5)*4.4+g.uniform(0,.2),d=.07)
  E=Field(3.6,7.,500,33);S['E']=E                           # what the tracker reads
  E.a=trail(E,[(1.28,.3),(1.3,6.8)],0,0,step=.58,seed=2);E.b=trail(E,[(1.8,.3),(1.81,6.8)],0,0,step=.62,left=True,seed=3);E.d=trail(E,[(2.32,.3),(2.32,6.8)],0,0,step=.95,seed=7)
  E.hv=trail(E,[(2.84,.3),(2.84,6.8)],0,0,step=.5,deep=1.9,wid=.12,seed=8)
  K=Field(7.6,24.,190,41,1.3);S['K']=K                      # 230
  g=np.random.default_rng(6);n=0
  for r in range(23):
    for c_ in range(10): K.add(.72+c_*.685+g.normal(0,.035),1.0+r*.58+g.normal(0,.04),g.normal(0,5),'boot',-9,(r+c_)%2==0);n+=1
  N=Field(3.4,9.,420,52,1.1);S['N']=N;g=np.random.default_rng(9)
  for k in range(17): N.add(.85+(k%4)*.5+(.25 if (k//4)%2 else 0)+(.75 if k==16 else 0)+g.normal(0,.025),2.3+(k//4)*.5+g.normal(0,.04),g.normal(0,6),'boot',-9,k%2==0)
  return S
S_=None
def S():
  global S_
  if S_ is None: S_=build()
  return S_
PH={}
def photo(n,t,a,b,x0,x1,z0,z1,cy=.5):
  if n not in PH: PH[n]=cv2.imread(f'{R}/photos/{n}.jpg')
  p=PH[n];h,w=p.shape[:2];u=(t-a)/(b-a);z=H/h*(z0+(z1-z0)*u);cx=w*(x0+(x1-x0)*u);M=np.float32([[z,0,540-cx*z],[0,z,960-h*cy*z]]);return cv2.warpAffine(p,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
NAVY=(8,14,32,225);GO=(255,216,60,255);WH=(255,255,255,255);_T={}
def tag(s,z,fill=NAVY,fg=WH,he=False):
  k=(s,z,fill,fg)
  if k not in _T:
    f=ImageFont.truetype(HK.HEEBO,z*2,layout_engine=ImageFont.Layout.BASIC);v=get_display(s,base_dir='R') if he else s;a=int(f.getlength(v))+int(z*1.5);h=int(z*3);im=Image.new('RGBA',(a,h));d=ImageDraw.Draw(im);d.rounded_rectangle((0,0,a-1,h-1),int(z*.55),fill=fill);d.text((a/2,z*1.5),v,font=f,fill=fg,anchor='mm');_T[k]=np.asarray(im.resize((a//2,h//2),Image.LANCZOS))
    if a//2>1010: print('WIDE',s,a//2)
  return _T[k]
def put(fr,im,cx,cy,al=1.,sc=1.):
  if al<=0: return
  if sc!=1: im=cv2.resize(im,None,fx=sc,fy=sc)
  h,a=im.shape[:2];x=int(cx-a/2);y=int(cy-h/2);x0,y0,x1,y1=max(0,x),max(0,y),min(W,x+a),min(H,y+h)
  if x1<=x0 or y1<=y0: return
  q=im[y0-y:y1-y,x0-x:x1-x].astype(np.float32);A=q[...,3:]/255*al;s=np.s_[y0:y1,x0:x1];fr[s]=fr[s]*(1-A)+q[...,2::-1]*A
_H={}
def title(fr,s,cy=370,z=128,al=1.):
  if al<=0: return fr
  if (s,z) not in _H: _H[s,z]=HK.make(s,z,960,font=HK.HEEBO)
  return HK.paste(fr.astype(np.float32),_H[s,z],540,cy,1.,al)
def arrow(fr,P,x,y0,y1,al,col=(60,216,255)):
  L=np.zeros((H,W),np.float32);w=.035;q=[(x-w,y0),(x-w,y1-.2),(x-.12,y1-.2),(x,y1),(x+.12,y1-.2),(x+w,y1-.2),(x+w,y0)];cv2.fillPoly(L,[np.int32([pt(P,*a) for a in q])],1.,cv2.LINE_AA);L=L[...,None]*al;fr[:]=fr*(1-L)+np.array(col,np.float32)*L
def cup(fr,t,a):
  """a small coffee cup seen from above: the coffee rises, and stops halfway"""
  x,y=540,900;r=285;sh=np.zeros((H,W),np.float32);cv2.ellipse(sh,(x+150,y+70),(r+70,r-10),25,0,360,1.,-1,cv2.LINE_AA);sh=G(sh,(0,0),30)[...,None];fr*=1-.6*sh
  def disc(R_,c,cx=x,cy=y):
    m=np.zeros((H,W),np.float32);cv2.circle(m,(int(cx),int(cy)),int(R_),1.,-1,cv2.LINE_AA);m=m[...,None];fr[:]=fr*(1-m)+np.asarray(c,np.float32)*m
  disc(r,(232,240,246));g=np.clip(.72+.28*((_x-x)*-.6+(_y-y)*-.5)/r,0,1.1)
  m=np.zeros((H,W),np.float32);cv2.circle(m,(x,y),r,1.,-1,cv2.LINE_AA);fr[:]=fr*(1-m[...,None])+fr*g*m[...,None]
  cv2.circle(fr,(x,y),r-12,(150,90,30),9,cv2.LINE_AA);cv2.circle(fr,(x,y),r-30,(60,190,240),4,cv2.LINE_AA)
  m=np.zeros((H,W),np.float32);cv2.circle(m,(x,y),r-44,1.,-1,cv2.LINE_AA);d=np.sqrt((_x-x)**2+(_y-y)**2)/(r-44);ins=np.array([226,238,246],np.float32)*np.clip(.55+.35*((_x-x)*.7+(_y-y)*.6)/r+.25*(1-d),.2,1);fr[:]=fr*(1-m[...,None])+ins*m[...,None]
  u=e(seg(t,a+.1,a+1.7));q=(r-44)*(.42+.26*u)*min(1,seg(t,a+.05,a+.3)+.001)
  if q>4:
    disc(q,(14,26,48));disc(q*.97,(18,36,66));rr=(t*120)%(q);ring=np.exp(-((np.sqrt((_x-x)**2+(_y-y)**2)-rr)/7)**2)*(1-rr/q)*(t<a+1.8);fr+=ring*np.array([30,55,90],np.float32)
    hl=np.exp(-(((_x-x+q*.42)/(q*.2))**2+((_y-y+q*.45)/(q*.12))**2));fr+=hl*np.array([120,140,160],np.float32)
  for i in range(3):
    yy=(t*.22+i*.33)%1;sx=x+(i-1)*70+40*math.sin(t*1.6+i*2+yy*4);st=np.exp(-(((_x-sx)/46)**2+((_y-(y-yy*330))/95)**2))*math.sin(yy*math.pi)*.24;fr[:]=fr*(1-st)+245*st
  return fr
TI=[('hook',0,'Nobody *drafts* them.|They *come.*'),('who',0,"Israel's|*Bedouins*"),('who',4,'*Muslim.* *Arab.*|*Israeli.*'),('negev',0,'*325,000*|in the Negev'),('letter',0,'Called up|at *18?*'),('letter',8,'*Not* *them.*'),('choice',0,'It is|a *choice*'),('choice',5,'*Hundreds*|every year'),('bring',0,'What do|they *bring?*'),('bring',6,'Look *down.*'),('child',0,'With the *herd*'),('child',12,'He reads|the *sand*'),('read1',0,'How *many?*'),('read2',0,'Which *way?*'),('read3',0,'How *fast?*'),('read4',0,'How *heavy?*'),('story',0,'You see *sand*'),('story',3,'He sees|a *story*'),('fallen',0,'Some never|*walked* *back*'),('fallen',5,'#'),('oct',0,'October *7*'),('oct',9,'*17* murdered|in one day'),('cta',0,'Comment|*COFFEE*'),('loop',0,'No letter.|No *order.*'),('loop',4,'Just|*footprints*')]
TI=[(ws(k,n) if (k,n)!=('hook',0) else 0.,s) for k,n,s in TI]+[(T,None)]
SU=[('hook',0,'Nobody drafts them.','אף אחד לא מגייס אותם.'),('hook',3,'They come anyway.','הם באים בכל זאת.'),('who',0,"These are Israel's Bedouins.",'אלה הבדואים של ישראל.'),('who',4,'Muslim. Arab. And Israeli.','מוסלמים. ערבים. וישראלים.'),('negev',0,'More than 300,000 of them','יותר מ-300,000 מהם'),('negev',7,'live in the Negev desert.','חיים במדבר הנגב.'),('letter',0,'At 18, the army calls up Jewish Israelis.','בגיל 18 הצבא מגייס ישראלים יהודים.'),('letter',8,"It doesn't call a Bedouin.",'לבדואי הוא לא קורא.'),('choice',0,"For him, it's a choice.",'אצלו זו בחירה.'),('choice',5,'And every year, hundreds say yes.','וכל שנה, מאות אומרים כן.'),('bring',0,'So what do they bring?','אז מה הם מביאים איתם?'),('bring',6,'Look down.','תסתכלו למטה.'),('child',0,'A Bedouin kid grows up','ילד בדואי גדל'),('child',5,'out in the field, with the herd.','בשטח, עם העדר.'),('child',12,'He learns to read the sand.','הוא לומד לקרוא את החול.'),('read1',0,'How many people passed.','כמה אנשים עברו.'),('read2',0,'Which way they went.','לאן הלכו.'),('read3',0,'Fast, or slow.','מהר, או לאט.'),('read4',0,'Even if they carried something heavy.','אפילו אם סחבו משהו כבד.'),('story',0,'You see sand.','אתם רואים חול.'),('story',3,'He sees a story.','הוא רואה סיפור.'),('fallen',0,'And some never walked back.','והיו כאלה שלא חזרו.'),('fallen',5,'At least 230 Bedouin soldiers,','לפחות 230 חיילים בדואים'),('fallen',12,'fallen since 1948.','נפלו מאז 1948.'),('oct',0,'Then came October 7th.','ואז הגיע 7 באוקטובר.'),('oct',4,'HAMAS murdered Bedouins too.','חמאס רצח גם בדואים.'),('oct',8,'At least 17, in one day.','לפחות 17, ביום אחד.'),('cta',0,'Comment COFFEE, and see why','כתבו COFFEE ותגלו למה'),('cta',5,'a Bedouin host never fills your cup.','מארח בדואי לא ממלא לכם את הכוס.'),('loop',0,'No letter. No order.','בלי מכתב. בלי צו.'),('loop',4,'Just footprints.','רק עקבות.')]
SU=[(0. if (k,n)==('hook',0) else ws(k,n)-.05,a,b) for k,n,a,b in SU]+[(T,None,None)]
SC=[('negev','letter','Israel CBS, end of 2023'),('choice','bring','IDF data, 2022-23, via Calcalist'),('read1','story','Times of Israel; Atlas Obscura'),('fallen','oct','Count up to 2022; ESRA Magazine'),('oct','cta','17 to 21 by source; +972, Davar')]
def scene(t):
  s=S()
  if t<B['negev']-.05:
    A=s['A'];u=t;im=A.at(t);im=A.glow(im,[(i,.9*max(0,1-(t-A.P[i]['t'])/1.3)) for i in A.ids if 0<=t-A.P[i]['t']<1.3]);o,_=see(A,im,(1.6,2.35+.62*t/1.03*.5*2*.97,1.4+.05*t,50,1.5*math.sin(t*.5)));return grade(o)
  if t<B['letter']-.05:
    a,b=B['negev']-.05,B['letter']-.05;m=(a+b)/2
    return grade(photo('mw_negev',t,a,m+.25,.36,.52,1.0,1.07) if t<m else photo('gs_rahat',t,m,b,.42,.56,1.04,1.12),.97)
  if t<B['bring']-.05:
    C=s['C'];b=B['choice'];a=B['letter'];im=C.at(t);g=.95*seg(t,a+1,a+1.6);im=C.glow(im,[(i,g*(.45+.55*max(0,1-(t-C.P[i]['t'])/1.5))) for i in C.j+C.k if t>=C.P[i]['t']])
    u=e(seg(t,a,b));v=e(seg(t,b+.6,B['bring']));o,_=see(C,im,(1.9+1.0*u-.2*v,1.9+.75*u+1.9*v,3.0-.35*u+.35*v,54,0));return grade(o)
  if t<B['child']-.3:
    A=s['A'];a=B['bring']-.05;im=A.at(30.);u=e(seg(t,a,ws('bring',5)+.55));p=A.P[A.ids[7]];im=A.glow(im,[(A.ids[7],.8*seg(t,ws('bring',5),ws('bring',5)+.3))]);o,_=see(A,im,(1.6+(p['x']-1.6)*u,4.3+(p['y']-4.3)*u,2.3-1.55*u,48+34*u,-5*u));return grade(o)
  if t<B['read1']-.05:
    D=s['D'];a=B['child']-.3;im=D.at(t);im=D.glow(im,[(i,.85*max(0,1-(t-D.P[i]['t'])/1.6)) for i in D.k if t>=D.P[i]['t']]);u=(t-a)/(B['read1']-a);o,_=see(D,im,(1.33,1.3+1.75*u,1.5,52,2-3*u));return grade(o)
  if t<B['fallen']-.05:
    E=s['E'];im=(E.at(t)*(1-.34*min(seg(t,B['read1'],B['read1']+.25),1-seg(t,B['story'],B['story']+.25)+seg(t,ws('story',3),ws('story',3)+.3)))).astype(np.uint8);r=[B[k] for k in('read1','read2','read3','read4','story')];gl=[]
    if t<r[1]: 
      for k,q in enumerate((E.a,E.b,E.d,E.hv)): gl+=[(i,.85*seg(t,r[0]+.1+.2*k,r[0]+.25+.2*k)) for i in q]
    elif t<r[2]: gl=[(i,.35) for i in E.a+E.b+E.d+E.hv]
    elif t<r[3]: gl=[(i,.95) for i in (E.d if t<r[2]+.62 else E.a)]
    elif t<r[4]: gl=[(i,.95) for i in E.hv]
    else: w=ws('story',3);gl=[(i,.9*seg(t,w+.0+.16*(E.P[i]['y']-1),w+.35+.16*(E.P[i]['y']-1))) for i in E.a+E.b+E.d+E.hv]
    im=E.glow(im,gl);f=e(seg(t,r[3]-.15,r[3]+.35))-e(seg(t,r[4]-.15,r[4]+.35));cam=(2.06+.55*f,2.75+.1*(t-r[0])-.0*f,3.35-1.35*f,55,0);o,P=see(E,im,cam);o=grade(o)
    if t<r[1]:
      for k,x in enumerate((1.29,1.805,2.32,2.84)):
        X,Y=pt(P,x,3.05+.1*(t-r[0]));put(o,tag(str(k+1),76,GO,(8,14,32,255)),X,Y,seg(t,r[0]+.1+.2*k,r[0]+.22+.2*k))
    elif t<r[2]:
      u=e(seg(t,r[1],r[1]+.45))
      for x in (1.55,2.06,2.58): arrow(o,P,x,2.35,2.65+1.3*u,.95*seg(t,r[1],r[1]+.1))
    elif t<r[3]:
      fa=t<r[2]+.62;q=E.d if fa else E.a;y=[E.P[i]['y'] for i in q if 2.75<E.P[i]['y']<4.8][:2];x=2.32 if fa else 1.29;X,Y=pt(P,x+(-.27 if fa else .27),sum(y)/2);put(o,tag('Fast' if fa else 'Slow',60,GO,(8,14,32,255)),X,Y,1)
    elif t<r[4]: X,Y=pt(P,2.5,3.25);put(o,tag('Deep',66,GO,(8,14,32,255)),X,Y,seg(t,r[3]+.3,r[3]+.45))
    return o
  if t<B['cta']-.05:
    K=s['K'];oc=t>=B['oct']-.05;a=B['fallen'];n5=ws('fallen',5);
    if not oc:
      im=K.at(0)
      c=230*e(seg(t,n5,n5+3.0));L=[(i,.95*min(1,max(0,c-i))) for i in range(230)];u=e(seg(t,a,n5+3.2));cam=(3.8,2.3+5.0*u,3.0+7.2*u,46+12*u,0);dk=.80-.25*seg(t,a,n5)
      im=(im*dk).astype(np.uint8);im=K.glow(im,L,(70,185,255))
    else:
      K=s['N'];o0=B['oct'];c=17*seg(t,ws('oct',4),ws('oct',4)+2.2);im=(K.at(0)*np.array([.46,.36,.32])).astype(np.uint8)
      im=K.glow(im,[(k,min(1,max(0,c-k))*(.85+.12*math.sin(t*5+k*1.7))) for k in range(17)],(60,150,255));cam=(1.72,2.48+.05*(t-o0),4.1-.08*(t-o0),54,0)
    o,_=see(K,im,cam);return grade(o,1. if oc else 1.)
  if t<B['loop']-.1:
    A=s['A'];a=B['cta'];o,_=see(A,A.base,(1.6,5.2,1.15-.02*(t-a),84,4));return cup(grade(o),t,a)
  return scene_loop(t)
def scene_loop(t): A=S()['A'];b=B['loop']-.1;u=e(seg(t,b,T));return grade(see(A,A.at(-.01),(1.6,1.55+.8*u,1.15+.25*u,58-8*u,0))[0])
CUTS=[B['negev']-.05,B['letter']-.05,B['bring']-.05,B['child']-.3,B['read1']-.05,B['fallen']-.05,B['oct']-.05,B['cta']-.05,B['loop']-.1]
def frame(t):
  o=scene(t)
  for c in CUTS:
    if c<=t<c+.2 and abs(c-B['cta']+.05)>.01: a=(t-c)/.2;o=o*a+scene(c-.02)*(1-a)
  if t>T-.3: a=(t-(T-.3))/.3*.97;o=o*(1-a)+grade(see(S()['A'],S()['A'].at(-.01),(1.6,2.35,1.4,50,0))[0])*a
  o=np.ascontiguousarray(o)
  for i,((a,s),(b,_)) in enumerate(zip(TI,TI[1:])):
    if a-.05<=t<b-.05:
      if s=='#': n=int(round(230*e(seg(t,a,a+3.))));s='*%d*|fallen'%max(1,n)
      o=title(o,s,al=min(1 if i==0 else seg(t,a-.05,a+.08),1-seg(t,b-.13,b-.05)))
  for (a,en,he),(b,_,_) in zip(SU,SU[1:]):
    if a<=t<b: z=54 if len(en)<33 else 48;put(o,tag(en,z),540,1310);put(o,tag(he,z,NAVY,GO,True),540,1410)
  for a,b,s in SC:
    if B[a]<=t<B[b]-.1: put(o,tag(s,36,(8,14,32,170)),540,1218)
  a,b=B['negev'],B['letter'];m=(a+b)/2
  if a<=t<b-.1: put(o,tag('Ramon Crater, Negev' if t<m else 'Rahat, Negev',40,(8,14,32,170)),540,1135)
  if t>B['cta']+2.2: put(o,tag('Follow @noamroz__',50,GO,(8,14,32,255)),540,1510,seg(t,B['cta']+2.2,B['cta']+2.4))
  return np.clip(o,0,255).astype(np.uint8)
def init(): S()
if __name__=='__main__':
  m=sys.argv[1];S()
  if m=='still':
    ts=[float(x) for x in sys.argv[2].split(',')]
    with Pool(4) as p: A=[cv2.resize(x,(324,576),interpolation=3) for x in p.map(frame,ts,1)]
    n=6;A+=[A[0]*0]*(-len(A)%n);cv2.imwrite(sys.argv[3] if len(sys.argv)>3 else '/tmp/bd/s.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]))
  elif m=='one': cv2.imwrite(sys.argv[3],frame(float(sys.argv[2])),[1,94])
  else:
    N=round(T*30);wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-c:v','libx264','-crf','22','-maxrate','10M','-bufsize','20M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',sys.argv[2]],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for i,f in enumerate(p.imap(frame,[i/30 for i in range(N)],6)): wr.stdin.write(f.tobytes())
    wr.stdin.close();wr.wait();print(N)
