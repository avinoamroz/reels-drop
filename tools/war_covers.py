"""Covers for the war reels: one sharp photo, dark lower half, big hook."""
import cv2,numpy as np,sys,os
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,R+"/templates/core"); os.chdir(R)
from common import *
G="#FFCF4A"
def cover(id,photo,fx,fy,lines,label,size,y0=1090,step=None):
    im=cv2.imread(photo); k=max(1080/im.shape[1],1920/im.shape[0]); im=cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC if k>1 else cv2.INTER_AREA)
    x=int((im.shape[1]-1080)*fx); y=int((im.shape[0]-1920)*fy); im=im[y:y+1920,x:x+1080].astype(np.float32)
    g=np.interp(np.arange(1920),[0,300,700,1000,1300,1920],[.75,.95,.85,.42,.25,.12]).astype(np.float32)[:,None,None]
    tint=np.array([48,23,11],np.float32); im=im*g+tint*(1-g)*.8
    cv=Canvas(im); step=step or size*1.12
    for j,l in enumerate(lines):
        y=y0+j*step; parts=[(p,i%2) for i,p in enumerate(l.split("*")) if p]; w=sum(cv.tw(p,size) for p,_ in parts); x=540-w/2
        for p,h in parts: cv.text(p,x,y,size,G if h else "#FFFFFF",1,align="l",maxw=2000); x+=cv.tw(p,size)
    cv.text(label,540,y0+len(lines)*step+10,54,"#DDE3EC",1,maxw=900)
    o=cv.out(); cv2.imwrite(f"covers/{id}_cover.jpg",o,[1,92])
if __name__=="__main__":
    cover("wars_overview_8","photos/gl_tanks67.jpg",.22,.5,["*8* wars.","One map."],"Israel since 1948",190)
    cover("war_1948","photos/n8_dec_bg.jpg",.52,.5,["*1* day old.","*5* armies."],"Israel's wars: 1948",170)
    cover("war_1956",sys.argv[1] if len(sys.argv)>1 else "photos/sv3_gaza.jpg",.5,.5,["*3* countries.","*1* secret."],"Israel's wars: 1956",150)
    cover("war_1967","photos/hic_67.jpg",.45,.5,["*6* days.","Map *x3.*"],"Israel's wars: 1967",180)
    cover("war_1969","photos/hic_khar.jpg",.42,.3,["The war","*nobody*","talks about."],"Israel's wars: 1969",140,y0=1060)
    cover("war_1982","photos/bc_ps_beirut.jpg",.5,.5,["*40* km planned.","*18* years."],"Israel's wars: 1982",118)
    cover("war_2006","photos/ia_hezb_weapons.jpg",.5,.5,["*34* days.","*4,000* rockets."],"Israel's wars: 2006",130)
    cover("war_2023","photos/fr_nova2.jpg",.7,.5,["October *7*.","*6:29* a.m."],"Israel's wars: 2023",165)
    cover("war_1973","photos/dg_golan73.jpg",.1,.4,["*2* p.m.","Yom Kippur."],"Israel's wars: 1973",160)
