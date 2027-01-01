"""What does Israel mean? Countries filled with a picture of their own name, on a real satellite map (1 Jan 2027).
names.py still [t,t,...] | cover | full.  Needs /tmp/cn (prep.py, photos in ph/), /tmp/li/wide.jpg"""
import sys,math,pickle,subprocess,numpy as np,cv2
from multiprocessing import Pool
R='/home/user/reels-drop';sys.path[:0]=[R+'/templates/core',R+'/templates/opener',R+'/templates']
sys.argv,ARG=[sys.argv[0]],sys.argv[1:]
sys.path.insert(0,'/mnt/project-files/reels/birds-look-1jan/source')
import lights as LI
from lights import tag,put,title,NAVY,GO,WH,W,H,e,seg
from PIL import Image,ImageDraw,ImageFont
import hook as HK
cv2.setNumThreads(1);D='/tmp/cn/';T=42.5;FY=880.;OUT=D+'country_names.mp4'
SH=pickle.load(open(D+'shapes.pkl','rb'));WD=cv2.imread(D+'tg/package/example/img/earth-blue-marble.jpg').astype(np.float32);_q=np.linspace(90,-90,2048)[:,None,None];_q=np.clip((84-_q)/14,0,1)*np.clip((_q+68)/12,0,1);WD=(WD*_q+np.array([38,16,8])*(1-_q)).astype(np.uint8);WI=LI.IM;IS=cv2.imread(D+'isr_ll.png')
_m=(IS.max(-1)>0).astype(np.uint8);FE=np.clip(cv2.distanceTransform(cv2.copyMakeBorder(_m,1,1,1,1,cv2.BORDER_CONSTANT),cv2.DIST_L2,3)[1:-1,1:-1]/45,0,1).astype(np.float32)
_wf=np.zeros(WI.shape[:2],np.float32);_wf[80:-80,80:-80]=1;_wf=cv2.GaussianBlur(cv2.resize(_wf,None,fx=.125,fy=.125),(0,0),8);_wf[:int(9*40/8)]=0;_wf=cv2.GaussianBlur(_wf,(0,0),6)
PH={k:(lambda i:i if i is not None else np.full((900,1200,3),(90,120,200),np.uint8))(cv2.imread(D+f'ph/{v}.jpg')) for k,v in dict(Israel='cn_jacob',USA='cn_wald',Canada='cn_village',Brazil='cn_ember',Argentina='cn_silver',Cameroon='cn_shrimp',Leone='cn_lion',Lebanon='cn_snow').items()}
# the part of each photo to show inside the country: centre x, centre y, zoom
CROP=dict(Israel=(.42,.38,1.0),USA=(.5,.5,1),Canada=(.5,.5,1),Brazil=(.5,.5,1),Argentina=(.5,.5,1),Cameroon=(.5,.5,1),Leone=(.5,.45,1.0),Lebanon=(.5,.5,1))
BOX=dict(USA=(-125,24.5,-67,49.5),Canada=(-141,42,-53,75),Argentina=(-73.6,-55,-53.6,-21.8))
def view(c): k=W/c[2];return k*math.cos(math.radians(c[1])),k,c[0],c[1]          # c = lon, lat, width in degrees of latitude
def px(M,lo,la): return 540+(np.asarray(lo)-M[2])*M[0],FY-(np.asarray(la)-M[3])*M[1]
def lay(M,im,lo0,la0,d,mode=cv2.BORDER_CONSTANT): return cv2.warpAffine(im,np.array([[M[0]/d,0,540+(lo0-M[2])*M[0]],[0,M[1]/d,FY-(la0-M[3])*M[1]]]),(W,H),flags=cv2.INTER_AREA if M[1]/d<.7 else cv2.INTER_CUBIC,borderMode=mode,borderValue=(38,16,8) if im.ndim==3 else 0).astype(np.float32)
def ground(M,dim=.6):
  a=lay(M,WD,-180,90,WD.shape[1]/360);
  if M[1]>14:
    al=lay(M,_wf,-30,72,5)[...,None];b=lay(M,WI,-30,72,40,cv2.BORDER_REPLICATE);a=a*(1-al)+b*al
  if M[1]>300:
    al=lay(M,FE,33.5,33.6,300);al=(al*seg(M[1],300,480)*(1-seg(M[3],32.3,33.2)))[...,None];b=lay(M,IS,33.5,33.6,300);a=a*(1-al)+b*al
  g=a.mean(-1,keepdims=True);return np.clip(g+(a-g)*.8,0,255)*dim
_y=np.arange(H,dtype=np.float32)[:,None,None];VG=1-.55*np.clip(1-_y/640,0,1)-.5*np.clip((_y-1180)/420,0,1)
def box(M,n):
  if n in BOX: b=BOX[n]
  else: p=np.vstack(SH[n]);b=(*p.min(0),*p.max(0))
  x0,y1=px(M,b[0],b[1]);x1,y0=px(M,b[2],b[3]);return x0,y0,x1,y1
def fill(fr,M,n,t,al=1.,pop=1.,full=0.):
  """the country cut out of its picture, lifted off the map, gold light round the edge. full 0..1: the picture opens to the whole screen"""
  if al<=0: return fr
  x0,y0,x1,y1=box(M,n);cx,cy=(x0+x1)/2,(y0+y1)/2;m=np.zeros((H,W),np.uint8);s=pop
  P=[]
  for r in SH[n]:
    X,Y=px(M,r[:,0],r[:,1]);X=cx+(X-cx)*s;Y=cy+(Y-cy)*s
    if X.max()<-50 or X.min()>W+50 or Y.max()<-50 or Y.min()>H+50 or max(np.ptp(X),np.ptp(Y))<2: continue
    P.append(np.round(np.c_[X,Y]*16).astype(np.int32).reshape(-1,1,2))
  cv2.fillPoly(m,P,255,cv2.LINE_AA,4);a=m.astype(np.float32)/255
  im=PH[n];ih,iw=im.shape[:2];u,v,z=CROP[n];bw,bh=(x1-x0)*s,(y1-y0)*s;k=max(bw/iw,bh/ih)*1.12*z*(1+.05*math.sin(t*.9))
  ox,oy=cx,cy
  if full>0: kf=max(W/iw,H/ih)*(1.02+.05*full);k=math.exp(math.log(k)*(1-full)+math.log(kf)*full);ox,oy=cx*(1-full)+540*full,cy*(1-full)+960*full
  tx,ty=ox-u*iw*k,oy-v*ih*k
  if full>0: tx=tx*(1-full)+min(0,max(W-iw*k,tx))*full;ty=ty*(1-full)+min(0,max(H-ih*k,ty))*full
  p=cv2.warpAffine(im,np.array([[k,0,tx],[0,k,ty]]),(W,H),flags=cv2.INTER_AREA if k<.7 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT).astype(np.float32)
  sm=cv2.resize(a,(W//4,H//4),interpolation=cv2.INTER_AREA);gl=cv2.resize(cv2.GaussianBlur(sm,(0,0),9),(W,H));gs=cv2.resize(cv2.GaussianBlur(sm,(0,0),3),(W,H))
  sd=cv2.warpAffine(gl,np.float32([[1,0,14],[0,1,30]]),(W,H));pu=.85+.15*math.sin(t*3.1)
  fr=fr*(1-.55*sd*al)[...,None]+((gl*.55+gs*.5)*(1-a)*al*pu)[...,None]*np.array([40,170,255],np.float32)
  ln=np.zeros((H,W),np.uint8);cv2.polylines(ln,P,True,255,3 if bw>150 else 2,cv2.LINE_AA,4);ln=ln.astype(np.float32)/255
  A=a*al
  if full>0: A=np.maximum(A,np.clip(full*2.2-.9+gl*.8,0,1)*al*seg(full,0,.35));ln*=1-full
  fr=fr*(1-A[...,None])+p*A[...,None];fr=fr*(1-ln[...,None]*al)+np.array([150,225,255],np.float32)*(ln*al)[...,None]
  if n=='Israel' and full<1:
    for g in SH['green']:
      X,Y=px(M,g[:,0],g[:,1]);g2=np.zeros((H,W),np.uint8);cv2.polylines(g2,[np.round(np.c_[cx+(X-cx)*s,cy+(Y-cy)*s]*16).astype(np.int32)],False,255,4,cv2.LINE_AA,4);q=(g2.astype(np.float32)/255*al*(1-full)*.95)[...,None];fr=fr*(1-q)+np.array([113,204,46],np.float32)*q
  return fr
_HW={}
def heb(fr,word,gold,cy,z,al,t):
  """a glowing Hebrew word; the letters at the given places are gold"""
  if al<=0: return fr
  k=(word,gold)
  if k not in _HW:
    f=ImageFont.truetype(HK.HEEBO,z,layout_engine=ImageFont.Layout.BASIC);im=Image.new('RGBA',(W,z*2));d=ImageDraw.Draw(im);w=[f.getlength(c) for c in word];g=14;x=540+(sum(w)+g*(len(w)-1))/2
    for i,c in enumerate(word): x-=w[i];d.text((x,z),c,font=f,fill=(255,216,60,255) if i in gold else (255,255,255,255),anchor='lm');x-=g
    q=np.asarray(im).astype(np.float32);_HW[k]=(q,cv2.GaussianBlur(q[...,3]/255,(0,0),26))
  q,gl=_HW[k];y=int(cy-z);r=fr[y:y+q.shape[0]];r+=(gl*al*(1.0+.25*math.sin(t*3)))[...,None]*np.array([40,150,255],np.float32);a=q[...,3:]/255*al;r[:]=r*(1-a)+q[...,2::-1]*a;return fr
# ---- camera: time, lon, lat, degrees of latitude across the screen
K=[(0,35.05,31.82,4.9),(2.8,35.05,31.82,4.55),(5.5,35.1,31.75,3.6),(8.9,35.1,31.75,3.2),(10.2,35.2,31.75,1.9),(15.3,35.25,31.7,1.25),(17.2,-96,38,58),(19.0,-96,38,54),(21.8,-96,38,54),
   (23.1,-86,66,74),(24.4,-86,66,72),(25.5,-53,-11,52),(26.8,-53,-11,49),(27.9,-64,-35,42),(29.2,-64,-35,40),(30.3,12.5,8.2,17),(31.6,12.5,8.2,16),(32.7,-11.8,8.45,5.9),(34.0,-11.8,8.45,5.5),(34.9,35.9,33.9,2.9),(36.3,35.9,33.9,2.7),(37.9,-41,26,172),(40.2,-40,26,170),(42.5,35.05,31.82,4.9)]
def cam(t):
  for a,b in zip(K,K[1:]):
    if t<=b[0]: break
  u=e((t-a[0])/(b[0]-a[0]));w=math.exp(math.log(a[3])+(math.log(b[3])-math.log(a[3]))*u);far=math.hypot(b[1]-a[1],b[2]-a[2])
  hop=max(0,math.log(max(1,far*1.15/max(a[3],b[3]))))*math.sin(math.pi*u)**2;w*=math.exp(hop)
  if max(a[3],b[3])/min(a[3],b[3])>4: u=(w-a[3])/(b[3]-a[3])      # a long zoom keeps its target in view
  u=min(1,max(0,u));return a[1]+(b[1]-a[1])*u,a[2]+(b[2]-a[2])*u,w
ON=[('Canada',22.3,25.0),('Brazil',24.8,27.4),('Argentina',27.2,29.8),('Cameroon',29.6,32.2),('Leone',32.0,34.5),('Lebanon',34.4,36.9)]
RUN=[(22.75,24.75,'*CANADA*','Village','כפר','What the locals called their home'),(25.15,27.15,'*BRAZIL*','Red as embers','אדום כמו גחלים','Named after a tree with red wood'),(27.55,29.55,'*ARGENTINA*','Silver','כסף','Explorers came looking for it'),
   (29.95,31.95,'*CAMEROON*','Shrimp','שרימפס','Sailors found a river full of them'),(32.35,34.3,'*SIERRA* *LEONE*','Lion mountains','הרי האריות','Named by Portuguese sailors, 1462'),(34.7,36.7,'*LEBANON*','White','לבן','Like the snow on its mountains')]
TX=[(-1,2.75,'What does|*ISRAEL* mean?','מה המשמעות של ישראל?',''),(3.2,5.75,'Jacob fought|an angel. *All night.*','יעקב נאבק במלאך. כל הלילה.','Rembrandt, about 1659'),(5.9,8.75,'ISRAEL:|*Wrestles with God*','ישראל: נאבק עם אלוהים','Genesis 32:28'),
    (9.3,11.2,'And *JEWISH?*','ומה זה יהודי?',''),(11.35,13.1,'From *Judah.* Like|*toda:* thank you','מהשם יהודה. אותו שורש כמו תודה',''),(13.2,15.5,'JEWISH:|*Thankful*','יהודי: מודה','Genesis 29:35'),
    (16.2,18.1,'And *AMERICAN?*','ומה זה אמריקאי?',''),(18.6,20.5,'1507. A mapmaker|writes one *name*','1507. מישהו כותב שם על מפה','Waldseemüller map, 1507'),(20.6,22.3,'AMERICA:|Land of *Amerigo*','אמריקה: הארץ של אמריגו','Amerigo Vespucci, Italian explorer'),
    (37.2,39.3,'Where are *you*|from?','מאיפה אתם?',''),(39.4,41.3,'Write your *country.*|Get its *meaning.*','כתבו את המדינה שלכם|ותקבלו את המשמעות','')]
def fade(t,a,b): return min(1 if a<0 else seg(t,a,a+.18),1-seg(t,b-.15,b))
def frame(t):
  M=view(cam(t));jew=seg(t,9.0,9.5)*(1-seg(t,15.2,15.6));fr=ground(M,.62-.16*jew)
  fi=e(seg(t,2.75,3.7))*(1-e(seg(t,8.6,9.2)));fa=e(seg(t,18.2,19.1))*(1-e(seg(t,22.1,22.6)))
  end=seg(t,36.9,37.5);al=1-seg(t,8.9,9.4) if t<20 else max(end,0)
  if fi<1 and end>0:
    for n,_,_ in ON: fr=fill(fr,M,n,t,end*(1-seg(t,41.2,41.8)))
  ua=max(seg(t,15.9,16.5)*(1-seg(t,22.2,22.8)),end*(1-seg(t,41.2,41.8)))
  fr=fill(fr,M,'USA',t,ua,1.,fa)
  if fa>0: fr=wald(fr,t,fa)
  for n,a,b in ON:
    if a<t<b: fr=fill(fr,M,n,t,min(seg(t,a,a+.4),1-seg(t,b-.35,b)),.9+.1*(1-(1-seg(t,a+.1,a+.6))**3)+.05*math.sin(math.pi*seg(t,a+.2,a+.8)))
  fr=fill(fr,M,'Israel',t if t<30 else t-T,al,1.,fi)
  if jew>0:
    sw=seg(t,11.2,11.6);fr=heb(fr,'יהודי',() if t<11.2 else (1,2,3),900-150*e(sw),330,jew,t)
    fr=heb(fr,'תודה',(1,2,3),1040,250,seg(t,11.9,12.3)*jew,t)
  fr=np.clip(fr*VG,0,255).astype(np.uint8)
  for a,b,s,he,src in TX:
    if a<=t<b:
      v=fade(t,a,b);fr=title(fr,s,1180 if 3<a<6 else 350,136 if a<0 else 128,v);put(fr,tag(he,56,NAVY,GO,True),540,1430,v)
      if src: put(fr,tag(src,36,(8,14,32,170),WH),540,1560,v)
  for a,b,s,en,he,why in RUN:
    if a<=t<b: v=fade(t,a,b);fr=title(fr,s+'|'+en,370,136,v);put(fr,tag(he,64,NAVY,GO,True),540,1430,v);put(fr,tag(why,46,(8,14,32,200),WH),540,1290,v)
  if t>41.6: v=seg(t,41.9,42.3);fr=title(fr,TX[0][2],350,136,v);put(fr,tag(TX[0][3],56,NAVY,GO,True),540,1430,v)
  if 37.4<t<41.4: put(fr,tag('Follow @noamroz__',46,GO,(8,14,32,255)),540,1560,fade(t,37.4,41.4))
  return fr
def wald(fr,t,al):
  """fly into the 1507 map, down to the word America (pixel 600,1513)"""
  u=e(seg(t,18.7,20.7));k=math.exp(math.log(.92)*(1-u)+math.log(7.6)*u)*(1+.03*seg(t,20.7,22.6));im=PH['USA'];q=(k-.92)/(7.6-.92);q=min(1,q*(.92*0+7.6)/k) if k>0 else 0
  cx,cy=1500*(1-q)+600*q,1063*(1-q)+1513*q
  p=cv2.warpAffine(im,np.array([[k,0,540-cx*k],[0,k,900-cy*k]]),(W,H),flags=cv2.INTER_AREA if k<.8 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=(120,165,190)).astype(np.float32)*np.array([.62,.74,.8],np.float32)
  h=seg(t,20.5,20.9)
  if h>0:
    m=np.zeros((H,W),np.float32);x0,y0=540-36*k,900-10*k;cv2.rectangle(m,(int(x0),int(y0)),(int(540+36*k),int(900+10*k)),1.,-1);gl=cv2.GaussianBlur(cv2.resize(m,(W//4,H//4)),(0,0),9);gl=cv2.resize(gl,(W,H));p=p*(1-.45*h*(1-gl))[...,None]+(gl*h)[...,None]*p*np.array([-.45,.15,.25],np.float32)
  a=seg(al,.45,1);return fr*(1-a)+p*a
if __name__=='__main__':
  m=ARG[0]
  if m=='still':
    ts=[float(x) for x in ARG[1].split(',')]
    with Pool(4) as p: A=[cv2.resize(x,(360,640),interpolation=cv2.INTER_AREA) for x in p.map(frame,ts)]
    n=6;A+=[A[0]*0]*((-len(A))%n);cv2.imwrite(D+'still.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]))
  elif m=='one': cv2.imwrite(D+'one.jpg',frame(float(ARG[1])),[1,93])
  else:
    wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-i',D+'mix.wav','-c:a','aac','-b:a','192k','-c:v','libx264','-crf','20','-maxrate','9M','-bufsize','18M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart','-shortest',OUT],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for fr in p.imap(frame,[i/30 for i in range(int(T*30))],6): wr.stdin.write(fr.tobytes())
    wr.stdin.close();print(wr.wait())
