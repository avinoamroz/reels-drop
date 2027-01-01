"""Months of army service by law, country by country (1 Jan 2027): every light is one month, orbiting its country in a ring of 36 slots.
Look: lights.py and pride.py. /tmp/li: wide.jpg, med_b.jpg.   army.py still T,T,..|cover|full A B OUT"""
import sys,os,math,subprocess
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import numpy as np,cv2
from multiprocessing import Pool
import lights as LI
from lights import D,W,H,FY,e,seg,px,tag,put,title,NAVY,GO,WH
import pride as PR
from pride import land,Glow,put2,hetag
mode=sys.argv[1];T=48.;SKY=(255,205,95);PINK=(190,120,255);GOLD=(60,205,255);ORG=(120,190,255)
PK=(255,150,205,255)
# name, ring anchor (lon,lat), ring radius at 950 km width, real spot for the pointer
CO=dict(il=('Israel',34.95,31.4,150),lb=('Lebanon',35.9,34.0,84),sy=('Syria',38.4,33.9,84),jo=('Jordan',37.6,30.55,84),eg=('Egypt',30.75,29.9,112))
K=[(0,34.35,32.15,0,960),(3.0,34.35,32.15,0,930),(4.4,35.2,32.6,0,690),(5.6,35.2,32.6,0,680),(7.3,34.35,32.15,0,950),(7.7,34.5,32.2,0,930),(9.2,35.9,33.2,0,690),(11.3,35.95,33.2,0,670),(12.8,37.3,33.1,0,690),(15.1,37.35,33.1,0,670),(16.6,36.8,31.1,0,690),(19.4,36.8,31.1,0,670),(21.2,34.3,32.1,0,950),(22.0,34.0,32.0,0,930),(23.4,32.2,30.5,0,760),(26.6,32.2,30.5,0,740),(28.3,34.35,32.1,0,950),(32.0,34.35,32.1,0,930),(33.3,34.95,31.55,0,620),(34.2,34.95,31.55,0,610),(41.0,34.95,31.5,0,560),(45.0,34.95,31.5,0,530),(46.9,34.35,32.15,0,965),(48,34.35,32.15,0,960)]
def cam(t):
  for a,b in zip(K,K[1:]):
    if t<=b[0]: break
  u=e((t-a[0])/(b[0]-a[0]));w=math.exp(math.log(a[4])+(math.log(b[4])-math.log(a[4]))*u);v=(w-a[4])/(b[4]-a[4]) if max(a[4],b[4])/min(a[4],b[4])>1.3 else u
  return a[1]+(b[1]-a[1])*v,a[2]+(b[2]-a[2])*v,w
def dark(fr,x,y,r,al):
  yy,xx=np.ogrid[:H,:W];fr*=(1-.62*al*np.clip((r*1.3-np.hypot(xx-x,yy-y))/(r*.35),0,1))[...,None]
def orbit(fr,G,x,y,r,t,n,slots,col,al,dr=1,k=None,keep=None,slotcol=(120,122,130),br=.072):
  """n lights out of `slots` going round; n may grow (float). keep: lights past this index are dim"""
  if al<=0: return
  a0=-math.pi/2+dr*5*2*math.pi*t/T;s=2*math.pi/slots;b=max(2.5,r*br*min(1,40/slots))
  for i in range(slots):
    a=a0+dr*i*s;o=seg(n,i,i+1);q=1
    if o<1: cv2.circle(fr,(int(x+r*math.cos(a)),int(y+r*math.sin(a))),max(2,int(b*.72)),tuple(c*al+(1-al)*40 for c in slotcol),2 if b>6 else 1,cv2.LINE_AA)
    if o<=0: continue
    if keep is not None and i>=keep[0]: q=1-.9*keep[1]
    rr=r*(1+.9*(1-o)**2)                                        # a new light falls in from outside
    for j in range(7,0,-1): aa=a-dr*j*s*.13;G.dot(x+rr*math.cos(aa),y+rr*math.sin(aa),b*(1-.09*j),col,al*o*q*.5*(1-j/8))
  for i in range(slots):
    o=seg(n,i,i+1)
    if o<=0: continue
    q=1-.9*keep[1] if keep is not None and i>=keep[0] else 1
    a=a0+dr*i*s;rr=r*(1+.9*(1-o)**2);X,Y=x+rr*math.cos(a),y+rr*math.sin(a);G.dot(X,Y,b*1.15,col,al*o*q*1.05);G.dot(X,Y,b*.55,(255,250,240),al*o*q*1.1)
def grow(t,a,b,n): return n*seg(t,a,b)
# when each neighbour speaks: start, end
ON=dict(lb=(7.8,11.5),sy=(11.6,15.3),jo=(15.4,19.5),eg=(21.9,26.8))
WO=dict(lb=28.6,sy=29.25,jo=29.95,eg=30.6)
LB=[(35.10,33.09),(35.2,33.09),(35.32,33.11),(35.42,33.06),(35.5,33.09),(35.53,33.2),(35.58,33.28),(35.63,33.28)]
def men(k,t):
  if k=='il': return 32
  if k=='jo': return 3
  if k=='eg': return grow(t,22.2,23.9,36) if 21.0<t<24.6 else 36
  return 0
TI=[(0,3.8,'Israel: *32* months|Lebanon: *0*','ישראל: 32 חודשים. לבנון: 0.'),(3.85,5.9,'Cross *this* border?|*0*','עוברים את הגבול הזה? 0.'),(5.95,7.75,'Every light is|*one* *month*','כל אור הוא חודש אחד בצבא.'),(7.8,11.5,'Lebanon: *0*|No draft since 2007','לבנון: 0. אין גיוס חובה מ-2007.'),
 (11.6,15.3,'Syria: *0*|Scrapped in 2024','סוריה: 0. גיוס החובה בוטל ב-2024.'),(15.4,19.5,'Jordan: *3* months|Picked by *lottery*','ירדן: 3 חודשים, לפי הגרלה.'),(19.65,22.0,'So is Israel the|*longest?* No','אז ישראל הכי ארוכה? לא.'),(22.1,24.45,'Egypt: up to|*36* months','מצרים: עד 36 חודשים.'),(24.5,26.85,'With a degree:|*12* months','עם תואר אקדמי: 12.'),
 (26.95,28.5,'Now, the|*women*','ועכשיו, הנשים.'),(28.55,32.25,'Women, next door:|*0*','נשים, אצל השכנים: 0.'),(32.3,34.4,'Women in Israel:|*24* months','נשים בישראל: 24 חודשים.'),(34.45,37.2,'Not everyone|*serves*','לא כולם משרתים.'),(37.25,41.0,'*2* in *3* men|*Over* *half* the women','שניים מכל שלושה גברים, יותר ממחצית הנשים.'),
 (41.1,42.8,'And then come|the *reserves*','ואז מגיעים המילואים.'),(42.85,45.85,'*78* days on|average, in 2025','78 ימים בממוצע ב-2025.'),(45.9,47.5,'How many months|did *you* serve?','וכמה חודשים אתם שירתתם?')]
SC=[(0,7.75,'Men, by law. 32 months: Knesset, July 2026'),(7.8,11.5,"L'Orient Today, 2026"),(11.6,15.3,'EU Asylum Agency, 2026'),(15.4,19.5,'Men only. Jordan Times, 2026'),(19.65,26.85,'Men only. UK Home Office, 2025'),(28.55,34.4,'Compulsory service, by law'),(34.45,41.0,'Of those called. Knesset, 2022. Average: our estimate'),(41.1,45.85,'Average per reservist called up. IDF, 2026')]
_g=np.random.default_rng(5);QX,QY,QT=_g.uniform(-300,300,200),_g.uniform(-420,-200,200),_g.uniform(0,.8,200)
def crowd(fr,G,t,al):
  """100 men and 100 women who can be called: 68 and 55 light up"""
  for sx,n,col,i0 in ((-1,68,SKY,0),(1,55,PINK,100)):
    for i in range(100):
      u=e(seg(t,34.5+QT[i+i0]*.7,35.5+QT[i+i0]*.7));cx,cy=540+sx*225-176+(i%10)*39,690+(i//10)*39;x,y=cx+QX[i+i0]*(1-u),cy+QY[i+i0]*(1-u)*-1;j=(9-i//10)*10+i%10
      ton=(37.3 if sx<0 else 39.3)+j/n*1.1;o=seg(t,ton,ton+.15) if j<n else 0;a=al*u
      cv2.circle(fr,(int(x),int(y)),11,tuple(c*a+40*(1-a) for c in (135,137,145)),2,cv2.LINE_AA)
      if o: tw=.85+.15*math.sin(t*4+i*1.7);G.dot(x,y,13,col,a*o*tw);G.dot(x,y,7,(255,250,240),a*o*.9)
def frame(t):
  fr,M=land(cam(t));fr=np.ascontiguousarray(fr)*1.18;G=Glow();Q=[];z=(950/cam(t)[2])**.62
  cr=seg(t,34.2,34.7)*(1-seg(t,40.9,41.3));nb=(1-seg(t,32.0,32.6))+seg(t,45.6,46.3);rs=seg(t,41.2,41.8)*(1-seg(t,45.7,46.2));wm=seg(t,26.9,27.6)*(1-seg(t,40.9,41.3))
  if cr>0: fr*=1-.6*cr
  b=seg(t,3.7,4.1)*(1-seg(t,5.6,6.1))
  if b>0:
    P=np.array([px(M,*p) for p in LB])/2;n=max(2,int(2+seg(t,3.8,4.4)*(len(P)-2)));cv2.polylines(G.L,[P[:n].astype(np.int32)],False,tuple(c*b*(.8+.2*math.sin(t*9)) for c in (90,110,255)),4,cv2.LINE_AA)
  for k,(nm,lo,la,r0) in CO.items():
    il=k=='il';al=(1-cr) if il else nb;x,y=px(M,lo,la);r=r0*z
    if il and t>40: r*=1+.1*rs
    al*=min(1,max(0,(y-r*.5-470)/70))*min(1,max(0,(1345-y-r)/50))*min(1,max(0,(x-r+45)/45))*min(1,max(0,(W+45-x-r)/45))
    if al<=.01: continue
    foc=1.
    if not il and 7.5<t<26.8: a,bb=ON[k];foc=.38+.62*seg(t,a-.3,a)*(1-seg(t,bb,bb+.3))
    if il and 7.9<t<19.4: foc=1-.55*seg(t,7.9,8.3)*(1-seg(t,19.2,19.6))
    if not il and 3.8<t<6: foc=1 if k=='lb' else .4
    al*=foc;dark(fr,x,y,r,al*.9)
    n=men(k,t);col=SKY if il else ORG;kp=None;num=str(int(round(n)));nc=GO if n>=1 else WH
    if k=='eg': d=seg(t,24.5,25.1)*(1-seg(t,26.8,27.3));kp=(12,d);num='12' if d>.5 else num;num=num if 21.9<t<26.9 else '12-36'
    if k=='jo' and 15.4<t<17.2: num='?';n=0
    if k=='jo' and 17.2<=t<18.2: n=3*seg(t,17.2,18.0);num=str(int(n))
    mal=al*(1-.72*wm);orbit(fr,G,x,y,r,t,n,36,col,mal,keep=kp)
    if wm>0:                                                   # the women's ring, inside
      wn=24*seg(t,33.0,34.0) if il else 0;orbit(fr,G,x,y,r*.74,t,wn,24,PINK,al*wm,dr=-1,slotcol=(150,105,190),br=.085)
      sh=seg(t,WO.get(k,32.3),WO.get(k,32.3)+.15);num=(str(int(wn)) if il else '0') if sh>0 else '?';nc=PK
      if k in WO: g=sh*(1-seg(t,WO[k]+.5,WO[k]+1.2));G.ring(x,y,r*(1+.8*seg(t,WO[k],WO[k]+1.1)),PINK,g*.7)
    elif k in('lb','sy'): a=ON[k][0]+.75;G.ring(x,y,r*(1+.8*seg(t,a,a+1.1)),(235,235,235),.7*seg(t,a,a+.1)*(1-seg(t,a+.5,a+1.1)))
    if il and rs>0: orbit(fr,G,x,y,r*1.36,t,78*seg(t,42.9,44.4),78,GOLD,rs,dr=-1,br=.07);num='32' if t<42.9 else str(int(78*seg(t,42.9,44.4)))
    zz=r*(.86 if len(num)==1 else .8 if len(num)==2 else .44);Q.append((num,x,y,zz,nc,nm,r*(1.36 if rs>.5 and il else 1),al,il,k))
  if cr>0: crowd(fr,G,t,cr)
  fr=G.over(fr)
  for num,x,y,zz,nc,nm,r,al,il,k in Q:
    put2(fr,tag(num,int(zz),(0,0,0,0),nc),x,y+zz*.02,al)
    if il and rs>.5 and t>=42.9: put2(fr,tag('days',46,(0,0,0,0),GO),x,y+zz*.62,rs)
    put2(fr,tag(nm,42,NAVY,GO if il else WH),min(max(x,115),W-115),(yl:=y+(r+48)*(-1 if k in('lb','sy','eg') else 1)),al*min(1,max(0,(1318-yl)/20))*min(1,max(0,(yl-478)/20)))
  if cr>0:
    a=seg(t,35.2,35.6)*cr
    for sx,nm,pc,t0,av,c in ((-1,'Men','68%',37.6,'22',(125,205,255,255)),(1,'Women','55%',39.6,'13',PK)):
      X=540+sx*225;put(fr,tag(nm,56,NAVY,c),X,600,a);put(fr,tag(pc,108,(0,0,0,0),c),X,1135,a*seg(t,t0,t0+.3));put(fr,tag('average: '+av+' months',42,NAVY,WH),X,1250,a*seg(t,t0+.35,t0+.6))
  if t<7.7 or 27.5<t<32 or t>46.8: x,y=px(M,32.2,33.3);put(fr,tag('Mediterranean Sea',36,(0,0,0,0),(190,215,240,255)),x+40,y,.9*min(1,max(0,(y-520)/40)))
  fr=np.clip(fr*(1-.35*np.clip((540-LI._y)/110,0,1)),0,255).astype(np.uint8)
  for a,b,s,he in TI:
    if (a<=t or a==0) and t<b: al=min(1 if a==0 else seg(t,a,a+.15),1-seg(t,b-.12,b));fr=title(fr,s,345,124,al);put(fr,hetag(he),540,1370,al)
  if t>=47.5: al=seg(t,47.5,47.7);fr=title(fr,TI[0][2],345,124,al);put(fr,hetag(TI[0][3]),540,1370,al)
  for a,b,s in SC:
    if (a<=t or a==0) and t<b: put(fr,tag(s,36,(8,14,32,150),WH),540,1475,1 if a==0 else seg(t,a,a+.2))
  if 45.9<t<47.5: put(fr,tag('Follow @noamroz__',54,GO,(8,14,32,255)),540,1475,min(seg(t,45.9,46.1),1-seg(t,47.3,47.5)))
  return fr
def full(i):
  t=i/30;n=int(T*30);fr=frame(t);X=12
  if i>=n-X: a=(i-(n-X)+1)/(X+1);fr=cv2.addWeighted(fr,1-a,frame(t-T),a,0)
  return fr
if __name__=='__main__':
  if mode=='still':
    with Pool(4) as p: A=[cv2.resize(x,(405,720),interpolation=cv2.INTER_AREA) for x in p.map(frame,[float(x) for x in sys.argv[2].split(',')],1)]
    n=int(sys.argv[3]) if len(sys.argv)>3 else 5;A+=[A[0]*0]*((-len(A))%n);cv2.imwrite(D+'army_still.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]))
  elif mode=='cover': cv2.imwrite(D+'army_cover.jpg',frame(0),[1,93])
  else:
    a0,a1,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
    wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-c:v','libx264','-crf','20','-maxrate','9M','-bufsize','18M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',o],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for fr in p.imap(full,range(a0,a1),4): wr.stdin.write(fr.tobytes())
    wr.stdin.close();wr.wait()
