// 14 "One candle, 2,000 years": the flame never leaves its place, everything that holds it changes
PH.push('st_candC','st_csticks','st_cand1')
REELS.candle=(()=>{const GOLD='#FFC65C',CREAM='#FFF1D6',FX=CX,FY=850,FS=1.5
let n,ST,tCount,tCta,tEnd
const lg=(x0,y0,x1,y1,...k)=>{const g=c.createLinearGradient(x0,y0,x1,y1);k.forEach((v,i)=>g.addColorStop(i/(k.length-1),v));return g}
// every holder is drawn with its wick at 0,0
function wick(){c.strokeStyle='#3A1A08';c.lineWidth=7;c.beginPath();c.moveTo(0,14);c.lineTo(0,-22);c.stroke()}
function wax(w,h){wick();c.fillStyle=lg(-w/2,0,w/2,0,'#D9B98A','#FFF3D9','#E8CFA2','#B58B55');c.beginPath();c.roundRect(-w/2,8,w,h,12);c.fill();c.fillStyle='#FFE9B8';c.beginPath();c.ellipse(0,12,w/2-4,8,0,0,TAU);c.fill()}
function turned(P,col){c.fillStyle=lg(-130,0,130,0,...col);c.beginPath();P.forEach((p,i)=>i?c.lineTo(p[0],p[1]):c.moveTo(p[0],p[1]));[...P].reverse().forEach(p=>c.lineTo(-p[0],p[1]));c.closePath();c.fill();c.strokeStyle='rgba(20,8,0,.35)';c.lineWidth=3;for(const p of P)if(p[2]){c.beginPath();c.moveTo(-p[0],p[1]);c.lineTo(p[0],p[1]);c.stroke()}}
const smooth=K=>{const o=[];for(let i=1;i<K.length;i++)for(let j=0;j<8;j++){const k=io(j/8);o.push([lerp(K[i-1][0],K[i][0],k),lerp(K[i-1][1],K[i][1],j/8),j==0&&i%2])}o.push(K.at(-1));return o}
const SILVER=smooth([[34,95],[50,110],[30,130],[56,165],[24,195],[24,215],[62,250],[22,290],[44,318],[20,345],[70,385],[112,405],[118,425]]),SC=['#5E6670','#F4F7FA','#A9B2BC','#FFFFFF','#59616B'],BC=['#5B3610','#F2C565','#B8812E','#FFE19A','#4E2D0C']
function stick(col=SC){wax(52,95);turned(SILVER,col)}
const H={
 candle(){wax(92,250);turned(smooth([[60,252],[66,262],[24,285],[24,330],[120,360],[132,382]]),BC)},
 clay(){LIT.lampB(104*1.5,14*1.5,1.5)},
 rome(){c.fillStyle=lg(0,120,0,420,'#8A5A32','#2E1708');c.fillRect(-460,124,920,46);c.fillStyle='#4A270F';c.fillRect(-420,170,840,240);LIT.lampB(104*1.35,14*1.35,1.35);for(const[x,y]of[[-330,80],[-285,60],[-250,92],[335,84],[375,58],[405,92],[-375,96]]){for(let i=0;i<5;i++){const a=i/5*TAU;c.fillStyle='#8E5BD0';c.beginPath();c.ellipse(x+Math.cos(a)*15,y+Math.sin(a)*15,14,10,a,0,TAU);c.fill()}c.fillStyle='#FFD23F';c.beginPath();c.arc(x,y,7,0,TAU);c.fill()}},
 babylon(){c.filter='hue-rotate(128deg) saturate(.8)';LIT.lampB(104*1.5,14*1.5,1.5);c.filter='none';jar(-290,70,'SESAME','#2E7C8C')},
 egypt(){c.filter='hue-rotate(20deg) brightness(1.15)';LIT.lampB(104*1.5,14*1.5,1.5);c.filter='none';jar(-290,70,'RADISH','#A9442E')},
 star(){const sx=0,sy=-52;c.fillStyle=lg(-20,0,20,0,...BC);c.fillRect(-13,-350,26,100);c.beginPath();
  c.fillStyle=lg(-13,0,13,0,...BC);c.beginPath();c.ellipse(0,-262,34,40,0,0,TAU);c.fill();
  // two arms that carry the bowl, so the flame burns free in the middle
  c.strokeStyle='#C99238';c.lineWidth=15;c.beginPath();c.moveTo(0,-240);c.bezierCurveTo(-250,-220,-250,-60,-205,45);c.moveTo(0,-240);c.bezierCurveTo(250,-220,250,-60,205,45);c.stroke();
  const R=300,cy=60,e=.34,p=[];for(let i=0;i<14;i++){const a=Math.PI/2+i/14*TAU,r=i%2?150:R;p.push([Math.cos(a)*r,cy+Math.sin(a)*r*e])}
  c.fillStyle='#4E2D0C';c.beginPath();p.forEach((q,i)=>i?c.lineTo(q[0],q[1]+42):c.moveTo(q[0],q[1]+42));c.closePath();c.fill();c.fillStyle=lg(-R,0,R,0,...BC);c.beginPath();p.forEach((q,i)=>i?c.lineTo(q[0],q[1]):c.moveTo(q[0],q[1]));c.closePath();c.fill();c.fillStyle='#5B3208';c.beginPath();c.ellipse(0,cy-6,120,34,0,0,TAU);c.fill();c.fillStyle='#F2C565';c.beginPath();c.moveTo(-14,cy);c.lineTo(0,-14);c.lineTo(14,cy);c.fill();
  turned(smooth([[60,150],[110,175],[30,215],[16,240],[70,275],[54,310],[4,330]]),BC)},
 wax(){wax(64,210);turned(smooth([[46,210],[120,232],[110,250],[40,262],[30,300],[140,345],[150,368]]),BC)},
 silver(){stick();c.save();c.translate(270,0);stick();c.restore()},
 america(){c.save();c.scale(.66,.66);stick();c.translate(311,0);stick();c.restore();c.fillStyle=lg(0,275,0,440,'#8B4A22','#3A1A08');c.beginPath();c.roundRect(-210,276,625,150,22);c.fill();c.fillStyle='#C98B4A';for(const x of[-110,280])c.fillRect(x,276,42,150);c.fillStyle='#E8C27A';c.fillRect(68,320,70,38)}}
function jar(x,y,s,col){c.fillStyle=lg(x-90,0,x+90,0,'#1E1008',col,'#1E1008');c.beginPath();c.moveTo(x-34,y-100);c.lineTo(x+34,y-100);c.bezierCurveTo(x+34,y-50,x+105,y-30,x+100,y+60);c.bezierCurveTo(x+95,y+130,x+50,y+160,x+45,y+175);c.lineTo(x-45,y+175);c.bezierCurveTo(x-50,y+160,x-95,y+130,x-100,y+60);c.bezierCurveTo(x-105,y-30,x-34,y-50,x-34,y-100);c.fill();T(s,x,y+42,44,{c:CREAM,mw:170});T('OIL',x,y+92,44,{c:CREAM})}
// skylines behind, dark on dark
const SK={rome(){for(let i=0;i<8;i++){c.fillRect(60+i*130,930,34,330);c.fillRect(48+i*130,915,58,22)}c.fillRect(20,870,1040,48);c.beginPath();c.moveTo(20,866);c.lineTo(540,740);c.lineTo(1060,866);c.fill()},
 galilee(){c.beginPath();c.moveTo(0,1300);c.lineTo(0,1040);c.bezierCurveTo(200,860,330,980,480,1010);c.bezierCurveTo(660,900,800,860,1080,1030);c.lineTo(1080,1300);c.fill()},
 babylon(){for(let i=0;i<5;i++)c.fillRect(120+i*85,1200-i*85,840-i*170,90);c.fillRect(490,790,100,70)},
 egypt(){for(const[x,y,w]of[[260,870,360],[760,950,280],[990,1040,170]]){c.beginPath();c.moveTo(x-w,1300);c.lineTo(x,y);c.lineTo(x+w,1300);c.fill()}},
 germany(){[[0,980,190],[190,900,170],[360,1010,200],[560,930,180],[740,860,150],[890,990,190]].forEach(([x,y,w])=>{c.fillRect(x+6,y+70,w-12,400);c.beginPath();c.moveTo(x-8,y+74);c.lineTo(x+w/2,y-70);c.lineTo(x+w+8,y+74);c.fill()})},
 warsaw(){[[0,900,200],[200,960,180],[380,860,210],[590,940,170],[760,880,200],[960,950,140]].forEach(([x,y,w])=>{c.fillRect(x+4,y,w-8,500);c.beginPath();c.arc(x+w/2,y,w*.28,Math.PI,0);c.fill()})},
 america(){[[0,900,110],[110,780,90],[200,960,120],[320,840,80],[400,700,95],[495,930,110],[605,800,85],[690,900,120],[810,740,90],[900,860,100],[1000,950,90]].forEach(([x,y,w])=>c.fillRect(x+3,y,w-6,600));c.fillRect(444,620,8,90)}}
function sky(k,dx,a){if(!SK[k])return;c.save();c.translate(dx,0);c.globalAlpha=a;c.fillStyle=lg(0,1000,0,1290,'#4A2008','rgba(74,32,8,0)');SK[k]();c.restore()}
const cred=s=>T(s,CX,1332,36,{w:700,c:'#E9D3AE',halo:'rgba(11,6,3,.75)',hw:10})
function moon(x,y,r,p){c.save();c.translate(x,y);c.fillStyle='#2B2018';c.beginPath();c.arc(0,0,r,0,TAU);c.fill();const lit=p<.5?p*2:(1-p)*2,s=p<.5?1:-1;c.scale(s,1);c.fillStyle='#FFE9B8';c.beginPath();c.arc(0,0,r,-Math.PI/2,Math.PI/2);const kx=r*(1-2*lit);c.ellipse(0,0,Math.abs(kx),r,0,Math.PI/2,-Math.PI/2,kx>0);c.fill();c.restore()}
return{init(){n=w$;const f=n('one')
 // start, holder, skyline, line 1, line 2, source
 ST=[[f-1,'candle',0,'One flame','2,000 years'],[n('rome'),'rome','rome','Rome','1st century','Persius, Satire 5: lamps, violets, smoke'],[n('galilee'),'clay','galilee','Galilee','The year 200','Mishnah Shabbat, chapter 2'],[n('babylon')-.35,'babylon','babylon','Babylon','Sesame oil','Talmud, Shabbat 26a'],[n('in'),'egypt','egypt','Egypt','Radish oil','Talmud, Shabbat 26a'],[n('germany'),'star','germany','Germany','Middle Ages','Judenstern, the hanging Sabbath lamp'],[n('then'),'wax','germany','Wax gets cheap','15th century','Source: Jewish Action'],[n('warsaw'),'silver','warsaw','Warsaw','The 1800s','Source: Jewish Action'],[n('america'),'america','america','America','Out of a suitcase','Source: Jewish Action']].map(e=>[e[0]-.12,...e.slice(1)])
 ST[0][0]=-9;tCount=n("that's")-.05;tCta=n('want')-.05;tEnd=n('the',13)-.05;return[0,n('keep'),n('only'),...ST.slice(1).map(e=>e[0]+.2),n('so'),n('now'),n('silver'),n('tel'),n('a',4),tCount,n('hundred',1),tCta,n('comment'),tEnd]},
draw(t){const tel=n('tel')-.1
 if(t<tel){LIT.room(t,.62,900);let i=ST.length-1;while(t<ST[i][0])i--;const e=ST[i],p=ST[i-1],k=io((t-e[0])/.42)
  if(p&&k<1)sky(p[2],-W*k,.9*(1-k));sky(e[2],W*(1-k)*(p?1:0),.9);glow(FX,FY-80,620,'#FF9A2E',.3)
  if(e[1]=='silver'&&t>n('silver')-.1){c.save();c.globalAlpha=.42*pr(t,n('silver')-.1,.4);cover(IM.st_csticks,0,0,W,1920,1.15,[.5,.45]);c.restore();glow(FX,FY-80,620,'#FF9A2E',.3)}
  c.save();c.translate(FX,FY);if(p&&k<1){c.save();c.translate(-W*k,0);HH(p[1]);c.restore()}c.translate(p?W*(1-k):0,0);HH(e[1]);c.restore()
  LIT.flame(FX,FY-8,FS,t)
  if(e[1]=='silver'||e[1]=='star'){const q=e[1]=='star'?[[-300,60,.45],[300,60,.45]]:[[270,-8,.95]];for(const[x,y,s]of q)LIT.flame(FX+x+W*(1-k),FY+y,s*FS*.7,t+x)}if(e[1]=='america')LIT.flame(FX+205+W*(1-k),FY-8,FS*.7,t+3)
  if(!i&&t>n('keep')-.05){const o=t>n('only')-.05;T(o?'Only the lamp':'Keep your eye',CX,300,120,{c:CREAM});T(o?'will change':'on the flame',CX,430,130,{c:GOLD,k:pop(t,n(o?'only':'keep')-.05,.25)})}
  else if(i==4&&t>n('so')-.05){const b=t>n('now')-.05;T(b?'So the flame':'The rabbis:',CX,300,110,{c:CREAM});T(b?'can travel':'fine too',CX,430,150,{c:GOLD,k:pop(t,n(b?'now':'so')-.05,.25)});cred('Mishnah Shabbat 2:2')}
  else{T(e[3],CX,300,i?140:150,{c:i?CREAM:GOLD,k:i?pop(t,e[0],.25):1});T(e[4],CX,i?430:445,i?104:130,{c:i?GOLD:CREAM,k:i?pop(t,e[0]+.1,.25):1});if(e[5])cred(e[5])}}
 else if(t<tCount){const m=IM.st_candC,u=t-tel,z=1.95;c.fillStyle='#0B0603';c.fillRect(0,0,W,H);const k=pr(t,tel,.35);c.save();c.globalAlpha=k;c.drawImage(m,0,0,m.width,2,FX-PF[0]*z,-2,m.width*z,FY-70-PF[1]*z+4);c.drawImage(m,FX-PF[0]*z,FY-70-PF[1]*z,m.width*z,m.height*z);let g=c.createLinearGradient(0,0,0,620);g.addColorStop(0,'rgba(11,6,3,.93)');g.addColorStop(.75,'rgba(11,6,3,.6)');g.addColorStop(1,'rgba(11,6,3,0)');c.fillStyle=g;c.fillRect(0,0,W,620);g=c.createLinearGradient(0,1150,0,1500);g.addColorStop(0,'rgba(11,6,3,0)');g.addColorStop(1,'rgba(11,6,3,.94)');c.fillStyle=g;c.fillRect(0,1150,W,800);c.restore();LIT.flame(FX,FY-8,lerp(FS,.95,k),t);T('Tel Aviv',CX,300,140,{c:CREAM,k:pop(t,tel,.25)});T('This Friday',CX,430,120,{c:GOLD});cred('Photo: Commons, CC BY-SA 3.0')}
 else if(t<tCta){const u=cl((t-tCount)/1.5),N=Math.round(Math.pow(10,5*io(u)));LIT.room(t,.4,900);
  const cell=lerp(420,27,io(u)),nx=Math.ceil(620/cell),ny=Math.ceil(1100/cell);c.save();c.beginPath();c.rect(0,520,W,770);c.clip();for(let j=-ny;j<=ny;j++)for(let i=-nx;i<=nx;i++){if(!i&&!j)continue;const x=FX+i*cell,y=FY+30+j*cell;if(x<-20||x>W+20||y<510||y>1310)continue;const f=1+.18*Math.sin(t*9+i*3.1+j*5.7),h=cell*.62*f,w=cell*.2;c.fillStyle=(i*7+j*13)%3?'#FFB13B':'#FFD98A';c.beginPath();c.moveTo(x,y+h*.4);c.quadraticCurveTo(x-w*1.5,y,x,y-h*.6);c.quadraticCurveTo(x+w*1.5,y,x,y+h*.4);c.fill()}c.restore();
  glow(FX,FY-40,330,'#0B0603',.95);LIT.flame(FX,FY+50,FS,t);T('About '+(N>=99000?'100,000':N.toLocaleString('en-US')),CX,300,124,{c:GOLD});T('Fridays',CX,430,124,{c:CREAM});cred('2,000 years x 52 weeks')}
 else if(t<tEnd){LIT.room(t,.6,850);LIT.flame(FX,FY+60,FS,t);for(let i=0;i<12;i++){const a=-Math.PI/2+i/12*TAU+(t-tCta)*.12,k=pop(t,tCta+i*.03,.3);if(k>0)moon(FX+Math.cos(a)*335,FY-20+Math.sin(a)*285,56*k,i/12)}T('How the moon runs',CX,300,100,{c:CREAM});T('the Jewish calendar',CX,415,104,{c:GOLD});if(t>n('comment')-.05){const k=pop(t,n('comment')-.05);c.save();c.translate(CX,1272);c.scale(k,k);rr(-385,-60,770,120,34,GOLD);T('Comment MOON',0,5,86,{c:'#2A1204',mw:710});c.restore()}}
 else{const L=['clay','babylon','star','wax','silver','america','candle'],d=n('the',14)-.1,u=cl((t-tEnd)/Math.max(.4,d-tEnd)),q=t>=d?6:Math.min(6,Math.floor(u*7));LIT.room(t,.62,900);glow(FX,FY-80,620,'#FF9A2E',.3);c.save();c.translate(FX,FY);HH(L[q]);c.restore();LIT.flame(FX,FY-8,FS,t);const z=DUR-.12;if(t<z){T(t<d?'The lamp':'The flame',CX,300,140,{c:CREAM});T(t<d?'keeps changing':"doesn't",CX,435,130,{c:GOLD})}else{T('One flame',CX,300,150,{c:GOLD});T('2,000 years',CX,445,130,{c:CREAM})}}
 subs(t,'rgba(11,6,3,.82)',CREAM)}}
function HH(k){c.save();H[k]();c.restore()}
})();const PF=[466,265]
