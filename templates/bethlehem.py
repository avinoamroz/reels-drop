"""Bethlehem: 1.9 million people and one tiny door (1 Jan 2027). Engine: citykit.py, jericho.py. Ground: jericho_ground.py.
bethlehem.py still t1,t2 | cover | full OUT"""
from citykit import *
import cairo
T=VO['bethlehem']['T'];L=[l[0]-.08 for l in VO['bethlehem']['lines']];R0=J.R0
BE=(35.2050,31.7045);TE=load('jer',700000,3562000,BE,110,1300,water=lambda R,h:h<-425);X0,Y0=TE.xy(*BE);Z0=float(hz(TE,X0,Y0));_g=np.random.default_rng(3)
# ---------------------------------------------------------------- the door
ND=3200;DS=np.stack([_g.uniform(-13,13,ND),-_g.uniform(4,26,ND)],1);DU,DV,DZ,DH,DO=_g.uniform(0,1,ND),_g.uniform(.8,1.25,ND),_g.uniform(.5,1.35,ND),_g.uniform(.25,1.5,ND),_g.normal(0,1,ND)
def door(t,K,fl=1.,br=1.,pil=None):
  d=rays(K);A,ka,ha=plane(K,d,1,0.);G_,kg,hg=plane(K,d,2,0.);wl=ha&((A[...,2]>=0));P_=np.where(wl[...,None],A,G_);k=np.where(wl,ka,np.where(hg,kg,300));x,y,z=P_[...,0],P_[...,1],P_[...,2];pp=k/K[2]
  w=stone(x+30,z,.52,1.05,.028,pp);ar=np.hypot(x,np.maximum(z-2.5,0));rim=np.exp(-((ar-2.35)/.13)**2)*(z<4.95)+np.exp(-((z-5.35)/.10)**2)*(np.abs(x)<3.1);ins=(ar<2.28);w=np.where(ins,stone(x+61,z,.38,.62,.026,pp)*.86,w)*(1+.45*rim);buy=np.exp(-((np.abs(x)-6.6)/.25)**2);w=w*(1-.45*buy)
  f=stone(x+30.4,y+60,.8,1.1,.03,pp)*.8;wm=np.where(wl,w,f)
  dd=np.where(wl,np.hypot(x,(z-.6)*1.0),np.hypot(x*1.15,y));lamp=.17+1.5*fl/(1+(dd/1.35)**2)+.42*np.exp(-((x+5.2)**2+(np.where(wl,z,0)-3.2)**2+(np.where(wl,0,y))**2)/9)+.42*np.exp(-((x-5.2)**2+(np.where(wl,z,0)-3.2)**2+(np.where(wl,0,y))**2)/9)
  c=wm*lamp*np.exp(-k/70);fr=(c[...,None]*np.array([78,140,198],np.float32)+(wm*.10)[...,None]*np.array([150,90,50],np.float32))*br
  hole=wl&(np.abs(x)<.40)&(z<1.2);hm=cv2.GaussianBlur(hole.astype(np.float32),(0,0),1.)[...,None];fr=fr*(1-hm)+hm*np.array([96,186,250],np.float32)*np.where((x<-.27)|(z>1.09),.34+.2*tex(N3,z*60,x*60)*.3,.50+.62*np.exp(-((x-.06)**2/.07+(z-.55)**2/.28)))[...,None];fr_=np.exp(-((np.maximum(np.abs(x)-.40,0)**2+np.maximum(z-1.2,0)**2)/.13**2))*wl*(1-hole);fr=(fr*(1-.45*fr_[...,None])).astype(np.float32)
  q=(DU+t*.105*DV)%1
  for b,a in ((0,1.),(.010,.55),(.020,.28)):
    p=np.clip(q-b,0,1);s=p**.8;X=DS[:,0]*(1-s)**1.35+DO*.11*(1-s)+.16*np.sin(DO*9)*s;Y=DS[:,1]*(1-s);Z=DH*(1-s)+(.25+.55*((DO*.3)%1))*s;u,v,zz=pj(K,np.stack([X,Y,Z],1));fr=glow(fr,u,v,DZ*a*(zz>1.2)*np.minimum(1,p*9)*np.minimum(1,(1-p)*12)*(pil if pil is not None else 1.),(30,140,255),(185,234,255),1 if a==1 else 0,1.7 if a==1 else .4)
  x_,y_,_=pj(K,np.array([[0.,0,.6]]));halo(fr,x_[0],y_[0],int(1.5*K[2]/max(1.5,-K[0][1])),(60,170,255),.55*fl)
  for s_ in (-5.2,5.2): u,v,_=pj(K,np.array([[s_,-.3,3.2]]));halo(fr,u[0],v[0],70,(70,180,255),.8)
  return np.clip(fr,0,255)
def person(fr,K,x,y,bow,al=1.):
  """someone seen from the back; bow 0..1"""
  S=1.72;u,v,z=pj(K,np.array([[x,y,0.]]));k=K[2]/z[0]*S;h=1-.42*bow;s=cairo.ImageSurface(cairo.FORMAT_A8,W,H);c=cairo.Context(s);c.translate(u[0],v[0]);c.scale(k,-k);c.set_line_cap(cairo.LINE_CAP_ROUND);c.set_line_join(cairo.LINE_JOIN_ROUND)
  for m in (-1,1): c.set_line_width(.072);c.move_to(m*.042,.025);c.line_to(m*.05,.28);c.line_to(m*.045,.47*(1-.10*bow));c.stroke()
  hp=.47*(1-.10*bow);sh=hp+.335*(1-.70*bow);c.move_to(-.085,hp-.12);c.line_to(-.105,sh-.01);c.curve_to(-.085,sh+.045,.085,sh+.045,.105,sh-.01);c.line_to(.085,hp-.12);c.close_path();c.fill_preserve();c.set_line_width(.02);c.stroke()
  for m in (-1,1): c.set_line_width(.042);c.move_to(m*.108,sh-.015);c.line_to(m*(.125+.01*bow),sh-.19*(1-.35*bow));c.line_to(m*.112,sh-.345*(1-.45*bow));c.stroke()
  c.set_line_width(.055);c.move_to(0,sh);c.line_to(0,sh+.05*(1-.5*bow));c.stroke();c.arc(0,sh+.115*(1-.50*bow),.060,0,7);c.fill();a=np.ndarray((H,s.get_stride()),np.uint8,s.get_data())[:,:W].astype(np.float32)/255
  rim=np.clip(cv2.GaussianBlur(a,(0,0),4)*1.0-a*.25,0,1)*(1-a);e_=np.clip(a-cv2.erode(a,np.ones((5,5))),0,1);fr=fr*(1-a[...,None]*al)+a[...,None]*al*np.array([26,30,40],np.float32)+((e_*.9)[...,None]*np.array([90,170,235],np.float32))*al;return fr
def s_hook(t):
  if t<20: u=t/L[1];K=camera((-.9+.7*u,-17.5+6.3*e(u)*1.0,2.7-.5*u),(0,0,2.35-.3*u),1500.);return door(t,K)*SHADE
  u=seg(t,L[13],T-.15);K=camera((-.2*(1-u),-11+8.4*u**1.5,2.2-1.35*u),(0,0,2.0-1.25*u),1500.);fr=door(t,K)*SHADE;return fr*(1-u**4*.7)+np.array([120,205,255],np.float32)*u**4*.7*SHADE
def s_bow(t):
  u=seg(t,L[1],L[3]);K=camera((1.0-.5*u,-5.9+.7*u,1.55),(.12,0,1.22),1560.);fr=door(t,K,1.,.9,.35);al=pl(t,L[1]+.15,L[2]+.1);a,b,_=pj(K,np.array([[-.72,0,0.],[-.72,0,1.2]]))
  if al>0:
    fr=line(fr,np.stack([a,b],1),w=9,al=al)
    for i in (0,1): fr=line(fr,[(a[i]-28,b[i]),(a[i]+28,b[i])],w=9,al=al)
    put2(fr,tag('1.2 m',64,NAVY,GO),a[1]-60,b[1]-70,al)
  w=seg(t,L[1]+.5,L[2]+.2);g=seg(t,L[2]+.55,L[2]+1.7);b_=e(seg(t,L[2]+.15,L[2]+.8));x=1.05-.25*w-.72*e(seg(t,L[2]-.1,L[2]+.7));y=-1.5+.3*w+1.1*g;return person(fr,K,x,y,b_,1-seg(g,.8,1))*SHADE
def s_near(t):
  u=seg(t,L[3],L[4]);fr,P=J.ground3((35.213,31.742-.006*u,16.5-1.*u,40,172+9*u),None,t,.66);fr=J.city(fr,P,t,.9,1);f=e(seg(t,L[3]+.5,L[3]+1.5));x1,y1=TE.xy(35.2345,31.778);s=np.linspace(0,1,70);gx,gy=x1+(X0-x1)*s,y1+(Y0-y1)*s;x,y,_=proj(P,gx,gy,hz(TE,gx,gy)+40);al=pl(t,L[3]+.1,L[4]);n=max(2,int(70*f));fr=line(fr,np.stack([x,y],1)[:n],w=9,al=al);halo(fr,x[n-1],y[n-1],50,(140,225,255),al)
  put2(fr,tag('Jerusalem',50,NAVY,WH),min(max(x[0],180),900),min(y[0]+74,1262),al);put2(fr,tag('Bethlehem',54,NAVY,GO),min(max(x[-1],200),880),y[-1]-84,al*seg(t,L[3]+.9,L[3]+1.2));put2(fr,tag('10 km',50,NAVY,GO),x[35]+150,y[35],al*seg(t,L[3]+1.3,L[3]+1.5));return fr
# ---------------------------------------------------------------- the field
NW=1500;FD=np.sort(_g.uniform(0,1,NW))**1.0;FX=_g.uniform(-.1,1.1,NW);FH=_g.uniform(.8,1.2,NW);FP=_g.uniform(0,6.28,NW);ST_=_g.uniform(0,1,(150,3))
def field(t,dim=1.,ruth=None):
  yy=YY[...,0];hzn=960.;g=np.clip(yy/hzn,0,1)[...,None];fr=(np.array([66,30,20],np.float32)*(1-g**2)+np.array([70,120,222],np.float32)*g**5*.9+np.array([80,50,70],np.float32)*g**2*.5);fr=(fr*np.ones((1,W,1),np.float32)).astype(np.float32);halo(fr,700,950,420,(60,150,255),.8)
  xx=PXY[1];hl=hzn-46-34*np.sin(xx/210+1)-22*np.sin(xx/97);m=(yy>hl)[...,None];fr=np.where(m,np.array([40,36,46],np.float32),fr);m=np.clip((yy-hzn)/8,0,1)[...,None];fr=fr*(1-m)+np.array([20,52,84],np.float32)*m;done=ruth is None
  fr=fr.astype(np.float32)
  for i in range(NW):
    d=FD[i]
    if not done and d>.30: fr=robe(fr,ruth,1075,1.25,t);done=True
    s=.16+d**1.5*1.25;y0=hzn+10+d**1.4*1180;h=250*s*FH[i];x0=540+(FX[i]*W-540)*(1+.5*d)+0*t;sw=(.16*math.sin(t*1.5+x0/170+FP[i]*.25)+.05*math.sin(t*3.1+FP[i]))*h;b=(.42+.62*d)*(.8+.25*math.sin(FP[i]*7));p=np.array([(x0,y0),(x0+sw*.25,y0-h*.5),(x0+sw,y0-h)]);cv2.polylines(fr,[(p*8).astype(np.int32)],False,(38*b,128*b,190*b),max(1,int(5*s)),cv2.LINE_AA,3)
    an=math.atan2(sw*.75,h*.5);ux,uy=math.sin(an),-math.cos(an);n=7 if s>.33 else 3
    for q in range(n):
      m=(q%2*2-1)*(5.2*s if n>3 else 1.5*s)*(1-.5*q/n);l=(q-.5)*(68*s/n);v=b*(.86+.22*(q%2));cv2.ellipse(fr,(int((x0+sw+ux*l-uy*m)*8),int((y0-h+uy*l+ux*m)*8)),(int(max(1.2,5.6*s)*8),int(68*s/n*.95*8)),math.degrees(an)+(q%2*2-1)*16,0,360,(66*v,178*v,246*v),-1,cv2.LINE_AA,3)
    if s>.5: cv2.line(fr,(int(x0+sw*1.15),int(y0-h*1.18)),(int(x0+sw*1.4),int(y0-h*1.45)),(80*b,190*b,245*b),max(1,int(2*s)),cv2.LINE_AA)
  return fr*dim
def robe(fr,x,y,k,t):
  """Ruth: a woman in a robe with a bundle of grain"""
  s=cairo.ImageSurface(cairo.FORMAT_ARGB32,W,H);c=cairo.Context(s);c.translate(x,y);c.scale(k*330,k*330);b=.03*math.sin(t*1.4)
  def sh(p,col):
    c.new_path();c.move_to(*p[0])
    for i in range(1,len(p)-2,3): c.curve_to(*p[i],*p[i+1],*p[i+2])
    c.close_path();c.set_source_rgb(*col);c.fill()
  sh([(-.25,.45),(-.17,.1),(-.15,-.2),(-.13,-.50),(-.10,-.60),(.08,-.60),(.11,-.50),(.14,-.2),(.18,.1),(.27,.45),(.1,.47),(-.1,.47),(-.25,.45)],(.20,.13,.22));sh([(-.13,-.20),(-.05,-.17),(.07,-.17),(.145,-.20),(.14,-.15),(.14,-.14),(.14,-.13),(.05,-.10),(-.05,-.10),(-.13,-.13),(-.13,-.15),(-.13,-.18),(-.13,-.20)],(.70,.30,.20))
  c.set_source_rgb(.58,.40,.30);c.set_line_width(.07);c.move_to(.0,-.60);c.line_to(.01,-.68);c.stroke();c.save();c.translate(.035,-.765);c.scale(.066,.088);c.arc(0,0,1,0,7);c.restore();c.fill();sh([(.045,-.868),(-.03,-.89),(-.095,-.84),(-.095,-.76),(-.10,-.66),(-.17,-.55),(-.23,-.34),(-.16,-.36),(-.10,-.44),(-.06,-.55),(-.02,-.62),(-.02,-.72),(.0,-.80),(.02,-.84),(.06,-.84),(.045,-.868)],(.86,.74,.56))
  c.set_line_cap(cairo.LINE_CAP_ROUND)
  for i in range(17): a=-1.25+.026*i+b;c.set_source_rgb(.98,.78,.30);c.set_line_width(.012);c.move_to(.10,-.28);c.line_to(.10+.52*math.cos(a),-.28+.52*math.sin(a));c.stroke();c.set_line_width(.035);c.move_to(.10+.46*math.cos(a),-.28+.46*math.sin(a));c.line_to(.10+.58*math.cos(a),-.28+.58*math.sin(a));c.stroke()
  c.set_source_rgb(.30,.19,.30);c.set_line_width(.075);c.move_to(-.08,-.54);c.line_to(-.03,-.33);c.line_to(.13,-.29);c.stroke();a=np.ndarray((H,W,4),np.uint8,s.get_data()).astype(np.float32);return fr*(1-a[...,3:]/255)+a[...,:3]*1.0
import bigtext as TX
B1,B2=TX.txt('בית',230,GO),TX.txt('לחם',230,GO)
def s_name(t):
  fr=field(t,.62);a,b=seg(t,L[4]+.05,L[4]+.3),seg(t,L[4]+.05,L[4]+.3);h,br=seg(t,wd('bethlehem','house')-.1,wd('bethlehem','house')+.15),seg(t,wd('bethlehem','bread')-.1,wd('bethlehem','bread')+.15);halo(fr,750,760,210,(40,140,230),.35*h);halo(fr,320,760,210,(40,140,230),.35*br);put2(fr,B1[0],760,760,a*(.75+.25*h));put2(fr,B2[0],320,760,a*(.75+.25*br));put2(fr,tag('House',66,NAVY,WH),760,960,h);put2(fr,tag('Bread',66,NAVY,WH),320,960,br);return fr
def s_ruth(t): return field(t,1.,330+40*(t-L[5]))*(1-.35*np.clip((640-YY)/200,0,1))
def s_david(t):
  fr=field(t,.50);N=[('Ruth',L[6]+.05),('Obed',L[6]+.45),('Jesse',L[6]+.85),('David',wd('bethlehem','david')-.25)];X=[150,410,670,930];y=840
  f=sum(seg(t,a[1]-.25,a[1]) for a in N[1:]);fr=line(fr,[(150,y),(150+260*f,y)],w=9,al=1. if f>0 else 0)
  for i,(n,t0) in enumerate(N):
    a=seg(t,t0,t0+.2);k=i==3;halo(fr,X[i],y,(60 if not k else 120),(110,215,255),a);cv2.circle(fr,(X[i],y),int((20 if not k else 30)*a),(215,242,255),-1,cv2.LINE_AA) if a>0 else None;put2(fr,tag(n,54 if not k else 62,NAVY,GO if k else WH),min(X[i],910),y+100,a)
  a=seg(t,N[3][1]+.1,N[3][1]+.4)
  if a>0:
    x0=925;s=1+.1*math.sin(a*math.pi);p=np.array([(-85,40),(-100,-50),(-50,-5),(0,-80),(50,-5),(100,-50),(85,40)])*s+np.array([x0,y-150]);b=fr.copy();cv2.fillPoly(b,[(p*8).astype(np.int32)],(70,205,255),cv2.LINE_AA,3);[cv2.circle(b,(int(q[0]),int(q[1])),11,(190,240,255),-1,cv2.LINE_AA) for q in p[[1,3,5]]];fr=fr*(1-a)+b*a;halo(fr,x0,y-160,150,(60,170,255),.5*a)
  return fr
def s_star(t):
  u=seg(t,L[7],L[8]);fr,P=J.ground3((35.205,31.702,6.4-.8*u,27,20+12*u),None,t,.50,hz=480);fr=J.city(fr,P,t,1.,1);x,y,_=proj(P,np.array([X0]),np.array([Y0]),np.array([Z0]));x,y=x[0],y[0];a=seg(t,L[7]+.3,L[7]+1.1);sy=625;w=np.clip(1-np.abs(PXY[1]-x)/(10+np.clip((YY[...,0]-sy)/max(60,y-sy),0,1)*62),0,1)**1.3*((YY[...,0]>sy)&(YY[...,0]<y+20))*a*.75;w=cv2.GaussianBlur(w.astype(np.float32),(0,0),3);fr=fr+w[...,None]*np.array([150,205,235],np.float32);fr=fr.astype(np.float32)
  halo(fr,x,sy,170+12*math.sin(t*3),(150,215,255),.9*a);r=np.where(np.arange(28)%2==0,62,26)*(1+.07*math.sin(t*4))*a;th=np.arange(28)*math.pi/14-math.pi/2;cv2.fillPoly(fr,[(np.stack([x+r*np.cos(th),sy+r*np.sin(th)],1)*8).astype(np.int32)],(225,246,255),cv2.LINE_AA,3) if a>.05 else None
  halo(fr,x,y,80,(130,215,255),.8*a);return np.clip(fr,0,255)
PH=cv2.imread(R0+'/photos/mcr_nativity.jpg').astype(np.float32)
def s_photo(t):
  u=seg(t,L[8],L[9]);h,w=PH.shape[:2];z=H/h*(1.02+.08*u);cx=(.70+.03*u)*w;M=np.array([[z,0,540-cx*z],[0,z,1010-h*.5*z]]);M[1,2]=min(0,M[1,2]) if h*z+M[1,2]>=H else H-h*z;M[0,2]=max(W-w*z,M[0,2]);f=cv2.warpAffine(PH,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
  return f*.90*(1-.66*np.clip((640-YY)/220,0,1)-.5*np.clip((YY-1230)/300,0,1))
# ---------------------------------------------------------------- 614
PR=Stream([(44.58,33.1),(42.3,34.4),(40.1,35.4),(37.2,36.2),(36.5,35.0),(36.35,33.6),(35.6,32.7),(35.235,31.79)],2600,5,.55,.05,1,.16)
CHU=np.array([(35.235,31.778),(35.30,32.70),(35.53,32.79),(34.89,32.50),(34.895,31.95),(35.10,31.53),(35.46,31.86),(35.08,32.92),(35.19,33.27),(35.50,32.50),(35.19,32.28),(34.55,31.66),(35.58,32.88),(34.47,31.50),(34.95,31.75)])
def s_614(t):
  u=e(seg(t,L[9]+.3,L[9]+3.2));w=1350*(300/1350)**u;k=(1350-w)/1050;c=(38.8+(35.30-38.8)*k,33.6+(31.98-33.6)*k,w);fr,M=RI.ground(c);age=t-L[9];fq=seg(t,L[9]+.1,L[9]+3.3);al=1-.8*seg(t,L[10]-.1,L[10]+.3);fr=LI.light(fr,M,[(PR,t,al,age*1.9)],None,(20,50,255)).astype(np.float32)
  x,y=px(M,CHU[:,0],CHU[:,1]);off=L[9]+2.6+np.clip((32.9-CHU[:,1])/1.5,0,1)*1.5
  for i in range(len(CHU)): halo(fr,x[i],y[i],34*min(1,(420/w)**.9),(255,225,170),(1-seg(t,off[i],off[i]+.25))*.95);halo(fr,x[i],y[i],60*min(1,(420/w)**.9),(30,90,255),math.sin(math.pi*seg(t,off[i],off[i]+.5))*.9)
  bx,by=px(M,*BE);b=seg(t,L[10]-.1,L[10]+.2);halo(fr,bx,by,30+70*b,(255,235,190) if b<.5 else (120,220,255),.95);put2(fr,tag('Bethlehem',58,NAVY,GO),bx-60,by+92,b)
  X,Y=px(M,44.58,33.1)
  if X<W+80: put2(fr,tag('The Persian army',46,NAVY,WH),min(X,W-220),Y+70,pl(t,L[9]+.2,L[9]+2.2))
  return fr
# ---------------------------------------------------------------- the mosaic: three wise men in Persian dress, in small tiles
def mosaic():
  w,h=108,80;S=8;im=np.zeros((h*S,w*S,3),np.float32);im[:]=(60,168,222);P=lambda p,col:cv2.fillPoly(im,[(np.array(p,float)*S).astype(np.int32)],col,cv2.LINE_AA);C_=lambda x,y,r,col:cv2.circle(im,(int(x*S),int(y*S)),int(r*S),col,-1,cv2.LINE_AA);Ln=lambda a,b,wd_,col:cv2.line(im,(int(a[0]*S),int(a[1]*S)),(int(b[0]*S),int(b[1]*S)),col,int(wd_*S),cv2.LINE_AA)
  P([(0,66),(w,66),(w,h),(0,h)],(62,120,58));P([(0,64),(w,64),(w,67),(0,67)],(90,160,92))
  for i in range(9): C_(6+i*12,72,1.3,(70,70,214));C_(12+i*12,75,1.,(225,235,240))
  for (x,cape,tun,leg,beard) in ((20,(150,60,110),(214,224,232),(60,60,200),(225,230,235)),(54,(60,120,40),(60,110,230),(170,90,40),(40,70,110)),(88,(40,40,190),(110,190,240),(120,60,120),None)):
    P([(x-3,22),(x-15,34),(x-17,50),(x-6,52),(x+4,24)],cape);P([(x-13,38),(x-14,46),(x-9,47),(x-7,40)],tuple(c*1.25 for c in cape))
    for a,b in (((x-3,46),(x-9,64)),((x+3,46),(x+8,64))): Ln(a,b,5.2,leg);[C_(a[0]+(b[0]-a[0])*q,a[1]+(b[1]-a[1])*q,1.05,(190,232,250)) for q in (.3,.5,.7,.9)]
    Ln((x-10,65),(x-5,65),2.6,(40,40,150));Ln((x+7,65),(x+12,65),2.6,(40,40,150))
    P([(x-6,23),(x+6,23),(x+8,48),(x-9,48)],tun);P([(x-9,44),(x+8,44),(x+8,48),(x-9,48)],(60,190,240));P([(x-7.5,35),(x+7,35),(x+7.2,37.5),(x-7.8,37.5)],(50,70,170));Ln((x,24),(x,35),1.4,(60,190,240))
    Ln((x-1,27),(x+8,33),4.2,tuple(c*.86 for c in tun));Ln((x+8,33),(x+14,30),3.6,tuple(c*.86 for c in tun));C_(x+15,29.5,1.9,(130,170,224));P([(x+12,27.5),(x+20,27.5),(x+18.5,23),(x+13.5,23)],(70,210,250));P([(x+13,23),(x+19,23),(x+16,19.5)],(200,240,250))
    C_(x+1,17,5.0,(130,172,226));C_(x+2.6,16.4,.75,(30,40,60));P([(x+5.4,16.4),(x+7.2,18.6),(x+5.4,19)],(110,150,206))
    if beard: P([(x-2.5,18.5),(x+5.8,19.6),(x+4,25),(x+.5,25.5)],beard)
    P([(x-5,14.6),(x-5,8),(x-1,4.2),(x+5,3.4),(x+8,6.2),(x+5,8.0),(x+6,13.6)],(46,46,206));P([(x-5.4,13.2),(x+6.4,12.2),(x+6.4,14.6),(x-5.4,15.6)],(70,205,250));P([(x-5,14),(x-7,22),(x-3.6,20)],(46,46,206))
  for i in range(3): C_(37+i*34-(i==2)*70,10,1.,(240,250,255))
  a=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA);g=np.random.default_rng(4);a=a*g.uniform(.80,1.16,(h,w,1))+g.normal(0,7,(h,w,3));return np.clip(a,0,255).astype(np.float32),g.uniform(0,1,(h,w)).astype(np.float32)
MO,MR=mosaic()
def s_mos(t):
  u=seg(t,L[11],L[12]);z=12.6-1.6*e(u);cx,cy=54+6*math.sin(u*2.2),38.;y,x=PXY;gx,gy=(x-540)/z+cx,(y-905)/z+cy;i,j=np.floor(gx).astype(int),np.floor(gy).astype(int);fx,fy=gx-i,gy-j;ok=(j>=0)&(j<80);ii=np.clip(np.abs(i),0,None)%108;jj=np.clip(j,0,79);c=np.where(((i>=0)&(i<108)&ok)[...,None],MO[jj,ii],np.array([48,128,176],np.float32)*(.8+.35*MR[np.abs(j)%80,np.abs(i*7)%108])[...,None]);ed=np.minimum(np.minimum(fx,1-fx),np.minimum(fy,1-fy));gr=np.clip((ed-.045)/.06,0,1)[...,None]
  tl=MR[np.abs(j)%80,np.abs(i)%108];sx=-200+1500*((t-L[11])/3.2%1.);sp=np.exp(-((x-sx+(y-850)*.35)/150)**2)*(.35+1.3*tl**3);lg=.52+.34*np.exp(-((x-540-120*math.sin(t*1.7))**2+(y-1150)**2)/520**2)*(1+.10*math.sin(t*13))+.3*seg(t,L[11],L[11]+.8);fr=c*gr*(lg[...,None]*(.92+.16*fy[...,None]))+sp[...,None]*np.array([120,190,230],np.float32)*gr*.75+np.array([30,40,50],np.float32)*(1-gr)
  fr=fr.astype(np.float32)
  for k in range(6):                                            # the soldiers, looking up
    X=70+190*k+14*math.sin(k*5);Y=1235+18*math.sin(k*2.3)+4*math.sin(t*1.6+k);col=(16,18,26);cv2.line(fr,(int(X+70),1420),(int(X+74),int(Y-210)),(24,34,48),9,cv2.LINE_AA);cv2.fillPoly(fr,[np.array([(X+62,Y-205),(X+86,Y-205),(X+74,Y-262)]).astype(np.int32)],(70,100,130),cv2.LINE_AA);cv2.ellipse(fr,(int(X),int(Y+190)),(98,125),0,0,360,col,-1,cv2.LINE_AA);cv2.circle(fr,(int(X),int(Y+20)),50,col,-1,cv2.LINE_AA);cv2.fillPoly(fr,[np.array([(X-54,Y+12),(X+54,Y+12),(X+32,Y-44),(X,Y-86),(X-32,Y-44)]).astype(np.int32)],(26,32,44),cv2.LINE_AA);cv2.line(fr,(int(X-54),int(Y+12)),(int(X+54),int(Y+12)),(50,90,130),5,cv2.LINE_AA)
  for X in (165,735): halo(fr,X,1160+5*math.sin(t*11+X),150,(40,140,255),.85)
  return np.clip(fr,0,255)*(1-.45*np.clip((560-YY)/160,0,1)-.35*np.clip((YY-1330)/300,0,1))
def s_map(t): return J.s_map(37.3+(t-L[12])*1.25)
TI=cards('bethlehem',T,[(0,0,'*1.9* *million* people,|1 tiny *door*','1.9 מיליון איש בשנה, ודלת אחת קטנה.'),(1,1,'It\'s only|*1.2* *m* high','הגובה שלה רק 1.2 מטר.'),(2,2,'So almost everybody|has to *bow*','אז כמעט כולם חייבים להתכופף.'),(3,3,'*Bethlehem.* Right|next to Jerusalem','בית לחם. ממש ליד ירושלים.'),(4,4,'The name means|House of *Bread*','פירוש השם: בית של לחם.'),(5,5,'The Bible says *Ruth*|gathered grain here','לפי התנ"ך, רות ליקטה כאן שיבולים.'),(6,6,'Her great grandson?|King *David*','והנין שלה נולד כאן. דוד המלך.'),(7,7,'1,000 years later: *Jesus,*|Christians believe','אחרי כ-1,000 שנה, לפי הנצרות, נולד כאן ישו.'),(8,8,'Standing since the|*6th* century','הכנסייה הזאת עומדת מהמאה השישית.'),(9,9,'*614:* Persians destroyed|*many* churches','614. הפרסים הרסו כנסיות רבות בארץ.'),(10,10,'But *not* this one','אבל לא את זאת.'),(11,11,'Legend: the wise men|were dressed like *them*','האגדה: האמגושים בציור לבשו בגדים פרסיים.'),(12,12,'Which city next?|Write its *name*','איזו עיר הבאה? כתבו את השם שלה.'),(13,13,'Now, *bow* your head,|and go back in','ועכשיו, להוריד את הראש ולהיכנס שוב.')])
SC=[(0,L[1],'Church of the Nativity, 2019: NPR. A drawing.'),(L[1],L[3],'The door of the Church of the Nativity'),(L[3],L[4],'Under the Palestinian Authority since 1995'),(L[4],L[5],'In Hebrew: Beit Lehem'),(L[5],L[6],'Ruth 2'),(L[6],L[7],'Ruth 4:17; 1 Samuel 16'),(L[7],L[8],'Matthew 2. A star like the one in the church'),(L[8],L[9],'UNESCO. Real photo: Berthold Werner, 2008'),(L[9],L[11],'Persian conquest, 614. The map is a sketch.'),(L[11],L[12],'The legend of 614. The mosaic is a drawing.')]
SEG=[(0,L[1],s_hook),(L[1],L[3],s_bow),(L[3],L[4],s_near),(L[4],L[5],s_name),(L[5],L[6],s_ruth),(L[6],L[7],s_david),(L[7],L[8],s_star),(L[8],L[9],s_photo),(L[9],L[11],s_614),(L[11],L[12],s_mos),(L[12],L[13],s_map),(L[13],T+.01,s_hook)]
if __name__=='__main__': run('bethlehem',T,SEG,TI,SC,fol=(L[12]+1.6,L[13]-.05))
