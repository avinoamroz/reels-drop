# yearly natural-colour frames: deep blue sea, teal pools, desert as it is
import numpy as np,cv2,glob,json,os,datetime,concurrent.futures as cf
from scipy import ndimage as ndi
O='/home/user/land_data/ds';os.makedirs(O,exist_ok=True)
skip=('19730119','19730630','19750909','19760614','19770125','19780526','19781219','19790503','19820117','1986','20000521','2009','2012')
fs=[f for f in sorted(glob.glob('nm/*.npy')) if not os.path.basename(f).startswith(skip)]
def tint(im,w):
    im=im.astype(np.float32);l=im.mean(-1);wm=cv2.GaussianBlur(w,(0,0),1.0).astype(np.float32)/255
    H=im.shape[0];ys=np.arange(H)[:,None]
    lab,n=ndi.label(w>0);k=lab[633,1216-500];sea=(lab==k)
    d=cv2.distanceTransform((w>0).astype(np.uint8),cv2.DIST_L2,5)
    sh=np.exp(-d/14)[...,None]
    deep=np.array([10,58,104.]);shal=np.array([44,150,178.])
    seaC=deep*(1-sh)+shal*sh + (cv2.GaussianBlur(l,(0,0),6)[...,None]-30).clip(0,40)*.25
    poolC=np.array([24,128,140.])*.55+im*.62
    south=1/(1+np.exp(-(ys-(2330))/25.))[...,None]   # pools lie south of the strait
    c=seaC*(1-south)+poolC*south
    out=im*(1-wm[...,None])+c*wm[...,None]
    # a little more life in the land
    g=out.mean(-1,keepdims=True);out=np.where(wm[...,None]>.5,out,g+(out-g)*1.18)
    return np.clip(out*1.04,0,255).astype(np.uint8)
def go(f):
    k=os.path.basename(f)[:-4];im=np.load(f)[:,500:2200];w=cv2.imread(f[:-4]+'_w.png',0)[:,500:2200].copy()
    for _ in(0,):
        lab,n=ndi.label(w>0);s=np.bincount(lab.ravel());w[(s<60)[lab]&(lab>0)]=0
    lab,n=ndi.label(w>0);kk=lab[633,716];f_=ndi.binary_fill_holes(lab==kk);h_=f_&(lab!=kk);l2,n2=ndi.label(h_);s2=np.bincount(l2.ravel());w[(s2<3000)[l2]&h_]=255
    d=k[:8];y=int(d[:4])+(datetime.date(int(d[:4]),int(d[4:6]),int(d[6:])).timetuple().tm_yday-1)/365
    o=tint(im,w);cv2.imwrite(f'{O}/{d}.jpg',o[...,::-1],[1,91]);cv2.imwrite(f'{O}/{d}_w.png',w);return d,round(y,2)
with cf.ProcessPoolExecutor(4) as ex:r=list(ex.map(go,fs))
json.dump(dict(x0=700000+500*30,y1=3531000,res=30,frames=r),open(O+'/index.json','w'));print(len(r),r[:4],r[-2:])
a=[cv2.resize(cv2.imread(f'{O}/{d}.jpg'),None,fx=.28,fy=.28,interpolation=cv2.INTER_AREA) for d in('19720915','19840618','20040524','20260618')]
cv2.imwrite('look.jpg',np.hstack(a))
