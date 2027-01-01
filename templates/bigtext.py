"""big Hebrew words as pictures"""
import numpy as np,hook as HK
from PIL import Image,ImageDraw,ImageFont
from bidi.algorithm import get_display
def txt(s,z,col):
  f=ImageFont.truetype(HK.HEEBO,z*2,layout_engine=ImageFont.Layout.BASIC);v=get_display(s,base_dir='R');a=int(f.getlength(v))+8;im=Image.new('RGBA',(a,int(z*2.9)));ImageDraw.Draw(im).text((4,z*1.45),v,font=f,fill=col,anchor='lm');return np.asarray(im.resize((max(1,a//2),int(z*2.9)//2),Image.LANCZOS)),f.getlength(v)/2
