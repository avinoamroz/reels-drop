# Scripts of reels 13, 14, 15 and estimated word times (pace measured on the two finished reels).
# When the voice exists: save <name>.src.wav + <name>.json (original_words) and add the name to the list in aud.py; its real times replace these.
import json,re
S=dict(
line="There are fewer Jews today than in nineteen thirty-nine. Watch the line. Two thousand years ago, about five million. Then wars, massacres, conversions. By the year six-fifty, about one million. And for a thousand years, the line barely moves. Crusades. The Black Death. Spain. Still about one million. Then, the eighteen hundreds. Eight million. Eleven. Sixteen and a half. Nineteen thirty-nine. And then, in six years, eleven. Six million Jews, murdered. The line starts to climb again. Slowly. Nineteen seventy, under thirteen. Two thousand, thirteen and a half. Today, fifteen point eight. And nearly half of them live in one country. Want to see the biggest Jewish cities in history? Comment CITIES. The dashed line is nineteen thirty-nine. And we're still under it.",
candle="One flame. Two thousand years. Keep your eye on the flame. Only the lamp will change. Rome, first century. A poet complains about Jewish lamps, smoking on the windowsills. Galilee, the year two hundred. Clay, and olive oil. But what about the Jews of Babylon? They only have sesame oil. In Egypt, radish oil. So the rabbis rule: those are fine too. Now the flame can travel. Germany, the Middle Ages. A brass star, hanging over the table. Then wax gets cheap, and the lamp becomes a candle. Warsaw, the eighteen hundreds. Silver candlesticks. America. Out of a suitcase. Tel Aviv, this Friday. A little glass cup. That's about a hundred thousand Fridays. Want to see how the moon runs the Jewish calendar? Comment MOON. The lamp keeps changing. The flame doesn't.",
scroll="This burnt lump is a book. Ein Gedi, by the Dead Sea. Around the year six hundred, fire destroys the village, and its synagogue. In nineteen seventy, archaeologists find the ark. The scrolls inside are charcoal. Touch them, and they crumble. So they wait. Forty-five years. Then a computer unrolls one, without opening it. And letters appear. Leviticus, chapter one. Now lay today's Torah on top. The same letters. Every one they could read. Not every ancient copy matched. This one did. How? The scribe's rule: never write from memory. One letter missing, and the scroll can't be used. Three hundred and four thousand, eight hundred and five letters. And Yemen's scrolls, copied far away for centuries? About ten letters different. Ten. Want to see how it got from Mount Sinai to your phone? Comment SINAI. The fire took the book. Not the words.")
D=json.load(open('web/data.json'))
def est(s):
    t=.05;W=[]
    for w in s.split():
        n=len(re.sub(r'[^A-Za-z]','',w));d=max(.1,(.035+.057*n)*.765);W.append([w,round(t,3),round(t+d,3)]);t+=d+.027
        t+={'.':.28,'?':.28,',':.12,':':.15}.get(w[-1],0)
    return dict(w=W,dur=round(t+.05,2),est=True)
for n in('still','moving'):
    r=est(' '.join(w[0] for w in D[n]['w']));print('check',n,'real',round(D[n]['dur'],1),'estimate',r['dur'])
for n,s in S.items():
    if n in D and not D[n].get('est'):continue
    D[n]=est(s);print(n,len(s.split()),'words',D[n]['dur'],'s')
json.dump(D,open('web/data.json','w'))
