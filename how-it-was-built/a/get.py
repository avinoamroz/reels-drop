import json,glob,urllib.request,subprocess
for f in glob.glob('/tmp/claude-tool-results/*/*.json'):
    try:o=json.load(open(f)); d=json.loads(o[0]['text'])
    except Exception as e: continue
    if 'audio_url' not in d: continue
    ch=d['original_characters'];t=''.join(c['text'] for c in ch)
    n={'Two':'tun','How':'har','The':'tab','Wha':'mas','Thi':'sky'}[t[:3]]
    urllib.request.urlretrieve(d['audio_url'],n+'.wav')
    W=[];cur=None
    for c in ch:
        if c['text'].isspace(): 
            if cur: W.append(cur);cur=None
        elif cur: cur['w']+=c['text'];cur['e']=c['end_time']
        else: cur=dict(w=c['text'],s=c['start_time'],e=c['end_time'])
    if cur:W.append(cur)
    json.dump(dict(words=W,dur=d['duration']),open(n+'.json','w')); print(n,len(W),d['duration'],list(d.keys()))
