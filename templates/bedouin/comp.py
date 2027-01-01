"""overlays for the coffee reel: comp.py FRAMES still t1,t2 | full OUT"""
import sys,json,subprocess,numpy as np,cv2
sys.path.insert(0,'/tmp/bd');import sand as q
from multiprocessing import Pool
J=json.load(open('/tmp/b2/w.json'));B={k:J['w'][i]['s'] for k,i in zip(J['keys'],J['first'])};ws=lambda k,n:J['w'][J['first'][J['keys'].index(k)]+n]['s'];T=round((J['w'][-1]['e']+.5)*30)/30
q.T=T;seg,e=q.seg,q.e;D=sys.argv[1]
TI=[('hook',0,'The host|*stops* *pouring*'),('hook',9,'Is that *rude?*'),('opp',0,"It's the|*opposite*"),('full',0,'A *full* cup|means: *go*'),('little',0,'A *little*|means: *stay*'),('taste',0,'He sips|*first*'),('taste',7,"So you know|it's *safe*"),('three',0,'*3* cups'),('three',3,'1. For the|*guest*'),('three',9,'2. For *joy*'),('three',13,'And the|*third?*'),('three',16,'3. For the|*sword*'),('three',19,'"Now I|*protect* *you*"'),('shake',0,'Had *enough?*'),('shake',6,'*Shake*|the cup'),('days',0,'*3* days.|*0* questions.'),('roof',0,'Look *up*'),('roof',3,'*Goat* *hair*'),('roof',8,'When it *rains*'),('roof',12,'It *shuts*'),('who',0,'Who *wove* it?'),('who',4,'The *women*'),('cta',0,'Comment|*DEGREE*'),('loop',0,'One more|*coffee?*')]
SU=[('hook',0,'Your host stops pouring.','המארח מפסיק למזוג.'),('hook',4,'The cup is almost empty.','הכוס כמעט ריקה.'),('hook',9,'Is that rude?','זה לא מנומס?'),('opp',0,"In a Bedouin tent, it's the opposite.",'באוהל בדואי זה בדיוק הפוך.'),('full',0,'A full cup means: drink up, and go.','כוס מלאה אומרת: תשתה ולך.'),('little',0,'Just a little means: stay.','קצת קפה אומר: תישאר.'),('little',5,"I'll pour again.",'אני עוד אמזוג לך.'),('taste',0,'But first, he takes a sip himself.','אבל קודם הוא לוגם בעצמו.'),('taste',7,"So you know it's safe.",'כדי שתדע שזה בטוח.'),('three',0,'Then, three cups.','ואז, שלוש כוסות.'),('three',3,'The first is for the guest.','הראשונה לאורח.'),('three',9,'The second, for joy.','השנייה להנאה.'),('three',13,'And the third?','והשלישית?'),('three',16,'For the sword.','לחרב.'),('three',19,'It means: now, I protect you.','כלומר: עכשיו אני מגן עליך.'),('shake',0,'Had enough?','הספיק לך?'),('shake',2,"Don't say a word.",'לא צריך להגיד כלום.'),('shake',6,'Just shake the cup.','פשוט מנענעים את הכוס.'),('days',0,'A stranger could stay three days,','אדם זר היה יכול להישאר שלושה ימים,'),('days',6,'before anyone asked where he was going.','לפני ששאלו אותו לאן הוא הולך.'),('roof',0,'Now look up.','עכשיו תסתכלו למעלה.'),('roof',3,'The roof is goat hair.','הגג עשוי משיער עיזים.'),('roof',8,'When it rains, the threads swell,','כשיורד גשם, החוטים מתנפחים'),('roof',14,'and shut the water out.','והמים נשארים בחוץ.'),('who',0,'And who wove it?','ומי ארג אותו?'),('who',4,'The women.','הנשים.'),('cta',0,'Comment DEGREE, and see','כתבו DEGREE ותראו'),('cta',4,'what Bedouin women are doing now.','מה נשים בדואיות עושות היום.'),('loop',0,'One more coffee?','עוד קפה?'),('loop',3,'Hold out your cup.','תושיטו את הכוס.')]
f0=lambda k,n,d=0:0. if (k,n)==('hook',0) else ws(k,n)-d
TI=[(f0(k,n),s) for k,n,s in TI]+[(T,None)];SU=[(f0(k,n,.05),a,b) for k,n,a,b in SU]+[(T,None,None)]
SC=[('full','taste','Arava Institute'),('three','shake','Hanauer, 1907; Arava Institute'),('days','roof','bedawi.com'),('roof','who','Ancient Hebrew Research Center')]
PH={k:cv2.imread(f'/tmp/bq/{k}.jpg') for k in('weave','lakiya')}
def photo(n,u,x0,x1,z0,z1,cy):
  p=PH[n];h,w=p.shape[:2];z=1920/h*(z0+(z1-z0)*u);cx=w*(x0+(x1-x0)*u);return cv2.warpAffine(p,np.float32([[z,0,540-cx*z],[0,z,960-h*cy*z]]),(1080,1920),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
y=np.arange(1920,dtype=np.float32)[:,None,None];GR=1-.50*np.clip(1-y/640,0,1)-.30*np.clip((y-1150)/450,0,1)-.34*np.exp(-((y-375)/150)**4)
P0,P1,P2=B['who']-.05,B['cta']-.05,B['loop']-.1
def base(i):
  t=i/30
  if P0<=t<P1: return photo('weave',(t-P0)/(P1-P0),.46,.40,1.04,1.14,.5)
  if P1<=t<P2: return photo('lakiya',(t-P1)/(P2-P1),.30,.44,1.04,1.10,.5)
  return cv2.imread(f'{D}/{i:05d}.jpg')
def frame(i):
  t=i/30;o=(base(i).astype(np.float32)-8*(1-GR))*GR;tg=lambda s,x,y,al,z=62:q.put(o,q.tag(s,z,q.GO,(8,14,32,255)),x,y,al)
  a,b=B['full'],B['taste']-.05
  if a-.05<=t<b: v=e(seg(t,B['little']-.15,B['little']+.5));tg('Go',303-99*v,LY,seg(t,ws('full',7)-.1,ws('full',7)+.1));tg('Stay',845-73*v,LY,seg(t,ws('little',4)-.1,ws('little',4)+.1))
  a,b=B['days']-.05,B['roof']-.05
  if a<=t<b: tg(f'Day {min(3,int((t-a)/(b-a)*3)+1)}',540,672,1,66)
  o=np.ascontiguousarray(o)
  for j,((a,s),(b,_)) in enumerate(zip(TI,TI[1:])):
    if a-.05<=t<b-.05: o=q.title(o,s,al=min(1 if j==0 else seg(t,a-.05,a+.08),1-seg(t,b-.13,b-.05)))
  for (a,en,he),(b,_,_) in zip(SU,SU[1:]):
    if a<=t<b: z=54 if len(en)<33 else 48;q.put(o,q.tag(en,z),540,1310);q.put(o,q.tag(he,z,q.NAVY,q.GO,True),540,1410)
  for a,b,s in SC:
    if B[a]<=t<B[b]-.1: q.put(o,q.tag(s,36,(8,14,32,190)),540,1218)
  if P0<=t<P2: q.put(o,q.tag('Museum display' if t<P1 else 'Bedouin weaving, Lakiya',40,(8,14,32,190)),540,1218)
  if B['cta']+1.4<t<B['loop']-.1: q.put(o,q.tag('Follow @noamroz__',50,q.GO,(8,14,32,255)),540,1510,seg(t,B['cta']+1.4,B['cta']+1.6))
  return np.clip(o,0,255).astype(np.uint8)
LX=(330,830);LD=60;LY=1060
if __name__=='__main__':
  if sys.argv[2]=='still':
    A=[cv2.resize(frame(round(float(x)*30)),(360,640),interpolation=3) for x in sys.argv[3].split(',')];n=6;A+=[A[0]*0]*(-len(A)%n);cv2.imwrite('/tmp/b2/s.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]))
  else:
    N=round(T*30);w=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-c:v','libx264','-crf','21','-maxrate','12M','-bufsize','24M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',sys.argv[3]],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for f in p.imap(frame,range(N),6): w.stdin.write(f.tobytes())
    w.stdin.close();w.wait();print(N)
