import sys,re,json,numpy as np
sys.path[:0]=['/tmp/al','/tmp/sh']
from prep import prep,level
from scripts import S
import json as J
E='/tmp/al/dict.json';d=J.load(open(E));d.update(shabbat="SH AH B AA T",shalom="SH AA L OW M",mazal="M AA Z AH L",tov="T OW V",tel="T EH L",aviv="AH V IY V",challah="HH AA L AH",guinness="G IH N AH S",mumbai="M UH M B AY",aires="EH R EH Z",buenos="B W EY N AH S");J.dump(d,open(E,'w'))
import align;align.EXTRA.update(d)
k=sys.argv[1]
for v in 'ab':
  P=[];fi=[]
  for s in S[k]:
    fi.append(len(P));P+=[(w,re.sub(r'[^A-Za-z\' ]','',w.replace('-',' '))) for w in re.sub(r'\[[^\]]*\]','',s).split()]
  a,w,dur=prep(f'/tmp/sh/{k}_{v}.mp3',P,.34);a=level(a);np.savez(f'/tmp/sh/{k}_{v}.npz',v=a)
  st=[w[i]['s'] for i in fi];json.dump(dict(st=st,end=w[-1]['e'],w=w),open(f'/tmp/sh/{k}_{v}.json','w'))
  print(k,v,round(dur,2),'sent starts',[round(x,1) for x in st],'end',round(w[-1]['e'],2))
