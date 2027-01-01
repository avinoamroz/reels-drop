import json
for k,v,tail in (('wave','b',.45),('record','a',.35),('salt','a',.35)):
  j=json.load(open(f'/tmp/sh/{k}_{v}.json'));st=[max(0,x-.1) for x in j['st']];st[0]=0
  json.dump(dict(st=st,T=round((j['end']+tail)*30)/30,w=j['w']),open(f'/tmp/sh/web/{k}.json','w'));print(k,round(j['end']+tail,2))
