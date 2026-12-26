import numpy as np,cv2,glob,os,json,concurrent.futures as cf
from scipy import ndimage as ndi
H,W=3500,2500
ks=sorted({os.path.basename(f).rsplit('_',1)[0].replace('_S2_YV','_S2').replace('_S2_YA','_S2') for f in glob.glob('ds/*.npy')})
def load(k):
    s=k.split('_')[1]
    if s=='S2':
        o=[]
        for b in ('B04','B03','B02','B08'):
            a=np.load(f'ds/{k}_YV_{b}.npy').astype(np.float32);c=np.load(f'ds/{k}_YA_{b}.npy').astype(np.float32)
            m=(a>0)&(c>0);d=np.median((a-c)[m][::50]) if m.any() else 0
            o.append(np.where(a>0,a,np.where(c>0,c+d,0)))
        return o,o[1],o[3]
    bb={'LM':('B5','B4','B6','B7'),'LT':('B3','B2','B1','B4'),'LE':('B3','B2','B1','B4'),'LC':('B4','B3','B2','B5')}[s[:2]]
    o=[np.load(f'ds/{k}_{b}.npy').astype(np.float32) for b in bb]
    return o,o[1],o[3]
rk=[k for k in ks if k.startswith('2021')][0];ro,rg,rn=load(rk)
def tone(o):
    r=np.stack(o[:3],-1);lo=np.array([np.percentile(x[x>0][::97],.3) for x in o[:3]])*.97;hi=np.array([np.percentile(x[x>0][::97],99.6) for x in o[:3]])
    hi2=(hi-lo).max();return np.clip((r-lo)/(hi-lo),0,1.3)
R=tone(ro)
def go(k):
    o,g,n=load(k);valid=np.all([x>0 for x in o],0)
    # water: near infrared dark against green, threshold by Otsu on the ratio
    nd=(g-n)/(g+n+1e-3); s=nd[valid][::31]; 
    q=np.clip((nd+1)*127.5,0,255).astype(np.uint8);t,_=cv2.threshold(q[valid][::7].reshape(-1,1),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    w=(q>t)&valid
    w=cv2.morphologyEx(w.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3)));w=cv2.medianBlur(w*255,5)
    X=np.stack(o+[np.ones_like(g)],-1);m=valid&(w==0);m[::1]=m;ii=np.flatnonzero(m.ravel())[::211]
    A=X.reshape(-1,5)[ii];B=R.reshape(-1,3)[ii];sc=A.std(0)+1e-6;sc[-1]=1
    c=np.linalg.solve((A/sc).T@(A/sc)+np.eye(5)*len(ii)*1e-3,(A/sc).T@B)
    im=(X/sc)@c
    # keep contrast: match std
    a=im.reshape(-1,3)[ii];im=(im-a.mean(0))/(a.std(0)+1e-6)*B.std(0)+B.mean(0)
    im=np.clip(im,0,1);im[~valid]=0
    np.save(f'nm/{k}.npy',(im*255).astype(np.uint8));cv2.imwrite(f'nm/{k}_w.png',w)
    lab,num=ndi.label(w>0);cy,cx=int((3531000-3512000)/30),int((736500-700000)/30)
    l=lab[cy,cx];north=(lab==l)&(np.arange(H)[:,None]<int((3531000-3463000)/30)) if l else np.zeros_like(w,bool)
    return k,round(north.sum()*.0009,1),round(t/127.5-1,2),round(float(valid.mean()),3)
os.makedirs('nm',exist_ok=True)
if __name__=='__main__':
    with cf.ProcessPoolExecutor(4) as ex: r=list(ex.map(go,ks))
    for x in r:print(*x)
    json.dump(r,open('area.json','w'))
