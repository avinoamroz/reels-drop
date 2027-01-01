"""comp.py REEL still t,t | full : glow, titles, subtitles over the rendered frames"""
import sys,os,json,subprocess,cv2,numpy as np
REEL,mode=sys.argv[1],sys.argv[2];ARG=sys.argv[3:];sys.argv=['x']
sys.path.insert(0,'/mnt/project-files/reels/birds-look-1jan/source')
from multiprocessing import Pool
import lights as LI
from lights import tag,put,title,seg,NAVY,GO,WH
import texts
W,H=1080,1920;TM=json.load(open(f'/tmp/sh/web/{REEL}.json'));T=TM['T'];st=TM['st'];w=TM['w'];N=round(T*30);DIR=f'/tmp/sh/f_{REEL}'
TX=texts.TX[REEL](st);SU=[];i=0
for n,en,he in texts.SU[REEL]: SU.append([max(0,w[i]['s']-.08),en,he]);i+=n
assert i==len(w),(i,len(w))
SU[0][0]=-1;SU.append([T+9,None,None])
PILL=(8,14,32,205)
_y=np.arange(H,dtype=np.float32)[:,None,None];SH=1-.38*np.clip((470-_y)/260,0,1)-.35*np.clip((_y-1180)/260,0,1)
def bloom(f):
  f=f.astype(np.float32);s=cv2.resize(f,(W//4,H//4),interpolation=cv2.INTER_AREA);b=np.clip(s-95,0,160)*np.array([.55,.85,1.05],np.float32)
  g=cv2.GaussianBlur(b,(0,0),2.2)*.75+cv2.GaussianBlur(b,(0,0),7)*.7+cv2.GaussianBlur(b,(0,0),20)*.55
  return f+cv2.resize(g,(W,H))
def frame(k,im=None,lab=None):
  t=k/30;f=cv2.imread(f'{DIR}/{k:05d}.jpg') if im is None else im
  if f.shape[1]!=W: f=cv2.resize(f,(W,H),interpolation=cv2.INTER_CUBIC)
  L=json.load(open(f'{DIR}/{k:05d}.json')) if lab is None else lab
  f=np.clip(bloom(f)*SH,0,255).astype(np.uint8)
  for n,key,a,b,dx,dy,z,col in TX['labels']:
    b=min(b,T-.34)
    if a<=t<b and key in L and L[key][2]:
      tg=tag(n,z,PILL,GO if col else WH);h=tg.shape[1]/2+20;x,y=L[key][0]+dx,L[key][1]+dy
      if -80<x<W+80 and 250<y<1230: put(f,tg,min(max(x,h),W-h),y,min(seg(t,a,a+.2),1-seg(t,b-.2,b)))
  for a,b,fn,x,y,z in TX['count']:
    if a<=t<b: put(f,tag(fn(t),z,PILL if REEL=='salt' else (0,0,0,0),GO),x,y,min(seg(t,a,a+.2),1-seg(t,b-.2,b)))
  for a,b,s,z in TX['titles']:
    b=min(b,T-.34)
    al=(1 if a==0 else seg(t,a,a+.15))*(1-seg(t,b-.12,b)) if t<b else 0
    if a<=t<b: f=title(f,s,360,z,al)
  al=seg(t,T-.2,T-.05)
  if al>0: f=title(f,TX['titles'][0][2],360,TX['titles'][0][3],al)
  for (a,en,he),(b,_,_) in zip(SU,SU[1:]):
    if a<=t<min(b,T-.34): put(f,fit(en),540,1290);put(f,fit(he,True),540,1388)
  for a,b,s in TX['src']:
    if a<=t<b: put(f,tag(s,36,(0,0,0,0),(215,222,235,255)),540,1485,min(seg(t,a,a+.2),1-seg(t,b-.2,b)) if a>0 else 1)
  return f
def fit(s,he=False):
  z=56
  while tag(s,z,PILL,GO if he else WH,he).shape[1]>980: z-=2
  return tag(s,z,PILL,GO if he else WH,he)
X=10
def full(k):
  f=frame(k)
  if k>=N-X:
    a=(k-(N-X)+1)/(X+1);g=frame(0);f=cv2.addWeighted(f,1-a,g,a,0)
  return f
if __name__=='__main__':
  cv2.setNumThreads(1)
  if mode=='still':
    fs=sorted(x[:5] for x in os.listdir(DIR) if x.endswith('.json'))
    with Pool(4) as p: A=[cv2.resize(x,(324,576),interpolation=3) for x in p.map(frame,[int(x) for x in fs])]
    n=int(ARG[0]) if ARG else 6;A+=[A[0]*0]*((-len(A))%n);cv2.imwrite(f'/tmp/sh/c_{REEL}.jpg',np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)]),[1,88])
  elif mode=='cover': cv2.imwrite(f'/tmp/sh/{REEL}_cover.jpg',frame(0),[1,94])
  else:
    wr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-','-c:v','libx264','-crf','20','-maxrate','9M','-bufsize','18M','-preset','fast','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',f'/tmp/sh/{REEL}_v.mp4'],stdin=subprocess.PIPE)
    with Pool(4) as p:
      for f in p.imap(full,range(N),4): wr.stdin.write(f.tobytes())
    wr.stdin.close();wr.wait();print('video',REEL,N)
