# music bed + mix: python3 mus.py still|moving
import numpy as np,soundfile as sf,sys,json,subprocess
r=sys.argv[1];SR=48000;v,_=sf.read(f'{r}.vo.wav');J=json.load(open('web/data.json'))[r];D=J['dur'];N=int(np.ceil(D*30)/30*SR);v=np.pad(v,(0,max(0,N-len(v))))[:N]
rng=np.random.default_rng(3);M=np.zeros((N+SR*6,2));W=[(a.lower().strip('.,?'),b) for a,b,_ in J['w']]
def at(w):return [b for a,b in W if a==w]
def add(t,y,g,pan=0):
    i=int(t*SR)
    if 0<=i<N:M[i:i+len(y),0]+=y[:len(M)-i]*g*(1-pan*.5);M[i:i+len(y),1]+=y[:len(M)-i]*g*(1+pan*.5)
hz=lambda m:440*2**((m-69)/12)
def pad(m,d):
    x=np.arange(int(d*SR))/SR;y=sum(np.sin(2*np.pi*hz(m)*k*x*(1+e))/k**1.6 for k in(1,2,3,4) for e in(-.0015,.0015));e=np.minimum(1,np.minimum(x/1.2,(d-x)/1.2));return y*e*.25
def pluck(m,d=1.6):
    x=np.arange(int(d*SR))/SR;return sum(np.sin(2*np.pi*hz(m)*k*x)*np.exp(-x*(3+2.2*k))/k**1.2 for k in(1,2,3,4,5))*np.minimum(1,x*400)
def thud():
    x=np.arange(int(1.1*SR))/SR;return np.sin(2*np.pi*(46*x+5*(1-np.exp(-x*22))))*np.exp(-x*5)+rng.normal(0,.25,len(x))*np.exp(-x*45)
def hiss():
    x=np.arange(int(.9*SR))/SR;y=rng.normal(0,1,len(x));return np.convolve(y,np.ones(6)/6,'same')*np.exp(-x*6)*np.minimum(1,x*30)
if r=='still':
    for i,t in enumerate(np.arange(-1,D,5.45)):
        for m in[(38,45,50,53),(34,41,50,53),(36,43,48,55),(33,45,49,52)][i%4]:add(max(0,t),pad(m,7),.28)
    on=at('now')[0]
    for b in at('out')+[at('twelve')[0]+.3]:add(b,thud(),1.1);add(b+.08,hiss(),.10)
    for i,t in enumerate(np.arange(10.3,on-.4,.62)):add(t,pluck(38 if i%4 else 26+12,1),.16)
    for i,t in enumerate(np.arange(on,D-.3,.42)):add(t,pluck([62,65,69,74,72,69,65,69][i%8],2),.17,.5 if i%2 else -.5)
else:
    a,b=at('nazis')[0]-.2,at('nineteen')[1]
    for i,t in enumerate(np.arange(0,D-.2,.3)):
        if a<t<b:continue
        c=[(45,57,60,64),(41,57,60,65),(48,55,60,64),(43,55,59,62)][int(t/2.4)%4];k=i%8
        add(t,pluck([c[1],c[2],c[3],c[2]+12,c[3],c[2],c[1],c[3]][k],1.3),.2 if k%2==0 else .13,.5 if k%2 else -.5)
        if k in(0,3,6):add(t,pluck(c[0]-12 if c[0]>45 else c[0],1.4),.42)
        if t>5.4 and k%4==0:add(t,thud(),.22)
    for m in(33,40,45,48):add(a,pad(m,b-a+1.4),.33)
    for w in('five','seventy'):add(at(w)[0],thud(),.8)
    add(b,thud(),1)
M=M[:N];d=np.zeros_like(M)
for dl,g in((.037,.25),(.071,.18),(.127,.13),(.211,.08)):
    q=int(dl*SR);d[q:]+=M[:-q,::-1]*g
M+=d;M/=np.percentile(abs(M),99.8);w=int(.25*SR);k=np.convolve(abs(v),np.ones(2400)/2400,'same')>.012;k=k.astype(float);cs=np.cumsum(np.pad(k,(w,w)));k=(cs[2*w:]-cs[:-2*w])[:N]/(2*w)
M*=(.30-.17*k)[:,None];f=int(.05*SR);M[-f:]*=np.linspace(1,0,f)[:,None]
sf.write(f'{r}.pre.wav',(M+(v/np.percentile(abs(v),99.9)*.8)[:,None])/2,SR,subtype='FLOAT')
subprocess.run(['ffmpeg','-y','-v','error','-i',f'{r}.pre.wav','-af','loudnorm=I=-15.5:TP=-1.5:LRA=9','-ar','48000',f'{r}.mix.wav'])
