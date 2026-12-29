"""Calmer sound for a finished reel. python3 calm.py IN OUT [level A|B]
Video is copied untouched. Sound: harsh highs (2-8 kHz) brought down to a soft target, loudest words held back, whole mix set to a lower level."""
import sys,subprocess,re,numpy as np
from scipy.signal import welch
SR=48000
LV={'A':dict(lufs=-19,t24=-20.5,t48=-24.5,t8=-31,maxcut=7,ratio=1.8),'B':dict(lufs=-22,t24=-22.5,t48=-27,t8=-33,maxcut=9,ratio=2.2)}
def ff(a,**k): return subprocess.run(['ffmpeg','-hide_banner','-nostdin',*a],capture_output=True,check=True,**k)
def lufs(f):
    o=ff(['-nostats','-i',f,'-vn','-af','ebur128=peak=true','-f','null','-']).stderr.decode()
    g=lambda k:float(re.findall(k+r':\s+(-?[\d.]+)',o)[-1]); return g('I'),g('LRA'),g('Peak')
def bands(f):
    x=np.frombuffer(ff(['-v','error','-i',f,'-vn','-ac','1','-ar',str(SR),'-f','f32le','-']).stdout,np.float32)
    h=1920; b=x[:len(x)//h*h].reshape(-1,h); db=20*np.log10(np.sqrt((b**2).mean(1))+1e-9); y=b[db>db.max()-25].ravel()
    F,P=welch(y,SR,nperseg=4096); t=P[(F>80)&(F<14000)].sum(); q=lambda a,c:10*np.log10(P[(F>=a)&(F<c)].sum()/t)
    return q(2000,4000),q(4000,8000),q(8000,14000),float(np.percentile(db,80))
def run(i,o,lv='A'):
    L=LV[lv]; b=bands(i); I0=lufs(i); c=[float(np.clip(x-t,1,L['maxcut'])) for x,t in zip(b,(L['t24'],L['t48'],L['t8']))]
    eq=f"firequalizer=gain_entry='entry(80,0);entry(1200,0);entry(2400,{-c[0]:.2f});entry(3600,{-c[0]:.2f});entry(5000,{-c[1]:.2f});entry(7500,{-c[1]:.2f});entry(10000,{-c[2]:.2f});entry(16000,{-c[2]:.2f})':zero_phase=1"
    th=10**((b[3])/20)
    pre=f"{eq},acompressor=threshold={min(1,max(.001,th)):.4f}:ratio={L['ratio']}:attack=12:release=220:knee=6:detection=rms"
    w=o+'.tmp.wav'; ff(['-v','error','-y','-i',i,'-vn','-af',pre,'-ar',str(SR),'-c:a','pcm_f32le',w]); g=L['lufs']-lufs(w)[0]
    ff(['-v','error','-y','-i',i,'-i',w,'-map','0:v:0','-map','1:a:0','-c:v','copy','-af',f'volume={g:.2f}dB,alimiter=limit=0.8:level=0','-c:a','aac','-b:a','192k','-ar',str(SR),'-movflags','+faststart',o])
    subprocess.run(['rm','-f',w]); I1=lufs(o); b1=bands(o)
    print(i.split('/')[-1],lv,'LUFS %.1f>%.1f LRA %.1f>%.1f peak %.1f>%.1f'%(I0[0],I1[0],I0[1],I1[1],I0[2],I1[2]),'2-4k %.1f>%.1f 4-8k %.1f>%.1f'%(b[0],b1[0],b[1],b1[1]),flush=True)
if __name__=='__main__': run(*sys.argv[1:])
