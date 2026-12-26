# sound mix for the five "How it was built" reels: narration + quiet bed + effects tied to word times
import sys,json,numpy as np
sys.path.insert(0,'/tmp/w');import music16 as M
SR=M.SR;assert SR==48000
def whoosh(d=.5):
    n=int(d*SR);t=np.arange(n)/SR;f=300+2600*np.sin(np.pi*t/d);return M.norm(M.sweep(M.rng.standard_normal(n),f))*np.sin(np.pi*t/d)**1.5
def pick(k=0):
    n=int(.18*SR);t=np.arange(n)/SR;r=np.random.default_rng(k);return M.norm(M.bp(r.standard_normal(n),900,3800)*np.exp(-t*55)+.6*np.sin(2*np.pi*(1500+90*(k%3))*t)*np.exp(-t*38))
def crumble(d=1.4):
    n=int(d*SR);t=np.arange(n)/SR;r=np.random.default_rng(4);x=M.lp(r.standard_normal(n),420)*np.exp(-t*2.2)
    for _ in range(26):
        k=int(r.random()**1.5*(n-3000));x[k:k+2400]+=.35*r.random()*M.bp(r.standard_normal(2400),200,1800)*np.exp(-np.arange(2400)/500)
    return M.norm(x)
def ting(f=2100):
    n=int(.5*SR);t=np.arange(n)/SR;return M.norm(sum(a*np.sin(2*np.pi*f*q*t)*np.exp(-t*d) for q,a,d in [(1,1,9),(2.76,.5,14),(5.4,.25,22)]))
hit=M.soft_hit(1.6);st=M.stamp();wh=whoosh();pop=M.bubble_pop()
def run(id,ev,mutes,seed,bpm):
    v=np.fromfile(f'{id}_v.f32','f4').astype('f8');w=json.load(open(f'{id}_t.json'));W=[x['s'] for x in w['words']];dur=round((w['dur']+.35)*30)/30
    E=[(max(0,t(W) if callable(t) else t),x,db) for t,x,db in ev]
    bed=np.asarray(M.doc_music(dur,bpm=bpm,seed=seed,end_ring=.6))[:,:int(dur*SR)]
    if bed.shape[1]<int(dur*SR):bed=np.pad(bed,((0,0),(0,int(dur*SR)-bed.shape[1])))
    print(id,dur,M.mix(v,dur,E,f'{id}.wav',bed=bed,mutes=mutes(W),sfx_db=-15))
S={}
at=lambda k,o=0:(lambda W:W[k]+o)
def rep(k0,k1,n,f,db):return [((lambda W,i=i:W[k0]+(W[k1]-W[k0])*i/n),f(i),db) for i in range(n)]
S['tun']=([(0,hit,-3)]+rep(0,6,5,pick,-7)+[(at(6,-.25),whoosh(.8),-3),(at(17,-.1),wh,-5),(at(24),hit,-3),(at(41,-.1),whoosh(.6),-5),(at(48,-.1),whoosh(1.0),-2),(at(60),pop,-5),(at(66),pop,-5),(at(95),st,-4),(at(98),st,-4),(at(99),st,-4),(at(99,.7),wh,-5)]+rep(110,117,5,pick,-3)+[(at(118),crumble(),-1),(at(123),whoosh(.8),-5),(at(141),M.water_rush(2.6),-7),(at(147),hit,-4),(at(155),M.water_rush(2.2),-7)],lambda W:[(W[99]+.7,W[110])],41,88)
S['har']=([(0,hit,-3),(0,M.waves(5),-9),(at(10,-.1),M.waves(4),-6),(at(29,-.1),hit,-1),(at(30,-.1),wh,-5)]+rep(42,50,7,lambda i:pop,-7)+[(at(53),hit,-5),(at(57,-.1),wh,-5),(at(67,-.1),M.water_rush(1.6),-8),(at(77),M.water_rush(2.0),-5),(at(79),hit,-1),(at(83),hit,-2),(at(85),hit,-2),(at(90,-.2),whoosh(1.0),-4),(at(101),st,-4),(at(109),hit,-5),(at(127,-.1),whoosh(.7),-3),(at(131),hit,-2),(at(134,-.2),M.waves(4),-5),(at(142),crumble(1.8),-1),(at(145),crumble(1.2),-2),(at(148),wh,-5),(at(162),st,-4)],lambda W:[(W[120]-.05,W[127])],52,84)
S['tab']=([(0,hit,-3),(at(6,-.1),whoosh(.9),-2),(at(8,.2),hit,-3)]+rep(11,15,6,lambda i:ting(1700+60*i),-9)+[(at(16),wh,-5),(at(23),hit,-4)]+rep(27,32,8,lambda i:M.norm(pick(i)),-9)+[(at(33),st,-5),(at(41),whoosh(.6),-5),(at(45),ting(1300),-7),(at(46),hit,-4),(at(52,-.1),whoosh(.7),-4),(at(54,-.1),whoosh(.7),-4),(at(56,-.1),whoosh(.7),-4),(at(60),whoosh(.9),-4),(at(63),hit,-3),(at(80),whoosh(.9),-3),(at(90),hit,-3),(at(91),pop,-4),(at(93),pop,-4),(at(95),pop,-4),(at(104),ting(900),-3),(at(105),whoosh(.9),-4),(at(121),whoosh(.9),-2),(at(125),hit,-3),(at(143),crumble(1.6),-7),(at(148),wh,-5),(at(151),st,-3),(at(163),st,-4)],lambda W:[(W[59]-.1,W[66])],63,92)
S['mas']=([(0,hit,-3),(at(4),whoosh(.9),-1),(at(6),crumble(1.6),-2),(at(20),wh,-5),(at(26),M.water_rush(1.4),-9),(at(35),whoosh(.4),-1),(at(36),hit,-1)]+rep(37,42,12,lambda i:pop,-9)+[(at(44),M.water_rush(2.4),-7),(at(50),M.waves(4),-6),(at(61),hit,-4),(at(69,-.1),whoosh(.7),-4),(at(71),wh,-5),(at(77),pop,-5),(at(78),pop,-5),(at(79),st,-5),(at(90),whoosh(.6),-5),(at(107),hit,-4),(at(112),st,-3),(at(123),hit,-2),(at(128),whoosh(.7),-1),(at(130),crumble(1.5),-2),(at(138),st,-5),(at(142),st,-3),(at(156),st,-4)],lambda W:[(W[27]+.4,W[35])],74,86)
S['sky']=([(0,hit,-3),(at(3),whoosh(.8),-4),(at(7),st,-4)]+rep(22,26,8,lambda i:ting(2300+40*(i%4)),-14)+rep(27,31,8,lambda i:ting(1500+40*(i%4)),-14)+rep(33,36,8,lambda i:pop,-9)+[(at(37),hit,-4),(at(50),whoosh(1.0),-4),(at(56),st,-6),(at(64),crumble(2.2),2),(at(69),whoosh(1.4),-3),(at(73),hit,-3),(at(79),st,-5),(at(86),wh,-6),(at(96),pop,-3),(at(98),pop,-3),(at(101),pop,-3),(at(106),hit,-3),(at(107),whoosh(1.2),-4),(at(110),st,-5),(at(115),whoosh(1.2),-4),(at(120),st,-5),(at(122),whoosh(1.0),-5),(at(131),st,-4),(at(136),whoosh(1.4),-2),(at(141),hit,-1),(at(155),st,-4)],lambda W:[(W[61]-.1,W[68]+.1)],85,94)
for id in sys.argv[1:]:run(id,*S[id])
