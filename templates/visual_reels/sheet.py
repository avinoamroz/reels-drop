from PIL import Image
import glob,sys
f=sorted(glob.glob(f'st/{sys.argv[1]}_*'));n=int(sys.argv[2]);S=Image.new('RGB',(n*285,-(-len(f)//n)*507))
for i,p in enumerate(f):m=Image.open(p).resize((280,498));S.paste(m,(i%n*285,i//n*507))
S.save(f'/tmp/w/{sys.argv[1]}.jpg')
