// 13 "The population line": one glowing line on black, the camera rides it. World Jewish population, millions
PH.push('bI_ej_warsaw34','nt_auschwitz2','or_iq_immig1951')
REELS.line=(()=>{
const Y='#FFD23F',B='#4DB8FF',R='#FF3B3B',G2='#8A93A3',PT=[[65,5],[650,1.2],[1170,1.1],[1490,1],[1700,1.1],[1820,3.1],[1880,7.8],[1900,10.6],[1914,13.5],[1922,14.4],[1931,15.7],[1939,16.5],[1945,11],[1950,11.297],[1960,12.079],[1970,12.735],[1980,13.034],[1990,13.103],[2000,13.575],[2010,14.299],[2020,15.381],[2026,15.8]]
const val=y=>{let i=PT.findIndex(p=>p[0]>=y);if(i<0)return 15.8;if(!i)return PT[0][1];const a=PT[i-1],b=PT[i];return lerp(a[1],b[1],(y-a[0])/(b[0]-a[0]))}
// camera window [year left, year right, millions bottom, millions top] and head year, both keyed on the voice
let CAM,HEAD,n,tC,tL,tD,t45,tM,tUp,tToday,tHalf
const X0=70,X1=970,YB=1232,YT=560
let cam;const px=y=>X0+(y-cam[0])/(cam[1]-cam[0])*(X1-X0),py=v=>YB-(v-cam[2])/(cam[3]-cam[2])*(YB-YT)
const key=(K,t)=>{let i=K.findIndex(k=>k[0]>t);if(i<0)return K.at(-1)[1];if(!i)return K[0][1];const k=io((t-K[i-1][0])/(K[i][0]-K[i-1][0])),a=K[i-1][1],b=K[i][1];return Array.isArray(a)?a.map((v,j)=>lerp(v,b[j],k)):lerp(a,b,k)}
const FULL=[1876,2034,0,18.5]
function grid(a=1){c.save();c.globalAlpha=a;const s=cam[1]-cam[0],st=s>1200?500:s>500?200:s>110?40:s>45?20:10;for(let y=Math.ceil(cam[0]/st)*st;y<=cam[1];y+=st){const x=px(y);if(x<40||x>1000||y<1)continue;c.strokeStyle='#1B2230';c.lineWidth=2;c.beginPath();c.moveTo(x,YT-20);c.lineTo(x,YB);c.stroke();T(''+y,x,YB+36,38,{w:700,c:G2})}for(let v=0;v<=18;v+=5){const y=py(v);if(y<YT-30||y>YB+2)continue;c.strokeStyle=v?'#1B2230':'#3A4356';c.lineWidth=v?2:4;c.beginPath();c.moveTo(0,y);c.lineTo(W,y);c.stroke();if(v)T(v+'M',16,y+26,38,{w:700,c:'#B4BCCB',al:'left',halo:'#05070C',hw:8})}c.restore()}
function path(a,b,col,lw,fill){if(b<=a)return;const Q=[[a,val(a)],...PT.filter(p=>p[0]>a&&p[0]<b),[b,val(b)]];c.save();c.lineJoin=c.lineCap='round';const tr=()=>{c.beginPath();Q.forEach((p,i)=>i?c.lineTo(px(p[0]),py(p[1])):c.moveTo(px(p[0]),py(p[1])))};
 if(fill){tr();c.lineTo(px(b),py(0));c.lineTo(px(a),py(0));c.closePath();const g=c.createLinearGradient(0,YT,0,YB);g.addColorStop(0,col+'66');g.addColorStop(1,col+'08');c.fillStyle=g;c.fill()}
 tr();c.strokeStyle=col+'33';c.lineWidth=lw*3.2;c.stroke();tr();c.strokeStyle=col+'55';c.lineWidth=lw*1.9;c.stroke();tr();c.strokeStyle=col;c.lineWidth=lw;c.stroke();c.restore()}
function line(h){path(65,Math.min(h,1939),B,13,1);if(h>1939)path(1939,Math.min(h,1945),R,17,1);if(h>1945)path(1945,h,B,13,1)}
function mark(t,a=1,lab=1){if(a<=0)return;const y=py(16.5);c.save();c.globalAlpha=a;c.strokeStyle=Y;c.lineWidth=6;c.setLineDash([22,16]);c.lineDashOffset=-t*30;c.beginPath();c.moveTo(0,y);c.lineTo(W,y);c.stroke();c.restore();if(lab)T('1939: 16.5 million',60,y-44,56,{al:'left',c:Y,a,halo:'#05070C'})}
function dot(h,t,col=B){const x=px(h),y=py(val(h));glow(x,y,150,col,.55+.1*Math.sin(t*8));c.fillStyle='#fff';c.beginPath();c.arc(x,y,17,0,TAU);c.fill();c.strokeStyle=col;c.lineWidth=7;c.stroke()}
function photo(m,a,z,f,x=[0,W]){if(a<=0)return;c.save();c.globalAlpha=a;cover(IM[m],0,0,W,H,z,f);c.fillStyle='rgba(5,7,12,.62)';c.fillRect(0,0,W,H);c.restore()}
const cred=s=>T(s,CX,1332,36,{w:700,c:'#C3CAD6',halo:'#05070C',hw:10})
return{init(){n=w$;const m=n('million'),m2=n('million',1)
 tC=n('want');tL=n('the',7);tD=n('and',2);t45=n('eleven',1);tM=n('six',1);tUp=n('the',5);tToday=n('today',1);tHalf=n('nearly')
 HEAD=[[n('two'),65],[n('then')-.1,65],[n('conversions')+.3,420],[m2,650],[n('barely'),1000],[n('crusades'),1100],[n('black')+.2,1350],[n('spain')+.1,1492],[n('still')+.3,1700],[n('eighteen'),1760],[n('eight')-.1,1862],[n('eight')+.25,1880],[n('eleven')-.15,1882],[n('eleven')+.2,1900],[n('sixteen')-.05,1902],[n('sixteen')+.55,1939],[tD+.25,1939],[t45+.15,1945],[tUp,1945],[n('slowly')+.3,1954],[n('seventy'),1970],[n('two',1)-.1,1970],[n('two',1)+.4,2000],[tToday-.1,2000],[n('fifteen')+.2,2026]]
 CAM=[[n('watch')-.05,FULL],[n('two')-.05,[-60,760,0,7]],[m2,[60,900,0,7]],[n('barely'),[300,1200,0,7]],[n('spain'),[700,1640,0,7]],[n('still')+.5,[1100,1900,0,7]],[n('eight')+.2,[1700,1920,0,12]],[n('sixteen')+.5,[1868,1952,0,18.5]],[tD,[1916,1956,0,18.5]],[t45+.3,[1924,1960,0,18.5]],[tUp,[1928,1964,0,18.5]],[tToday,[1928,2040,0,18.5]],[tToday+.6,FULL]]
 return[0,n('watch'),n('two')+.1,n('then'),n('by'),n('and'),n('crusades'),n('black'),n('spain'),n('still'),n('then',1),n('eight'),n('eleven'),n('sixteen'),n('nineteen',1),tD,t45,tM,tUp,n('nineteen',2),n('two',1),tToday,tHalf,tC,n('comment'),tL]},
draw(t){c.fillStyle='#05070C';c.fillRect(0,0,W,H);cam=key(CAM,t);let h=key(HEAD,t);const hook=t<n('watch')-.05,end=t>=tL-.06
 if(hook||end){cam=FULL;grid();line(2026);mark(t);dot(2026,t);const g=py(16.5),y=py(15.8);
  T('Fewer Jews today',CX,320,112,{k:1});T('than in 1939',CX,440,132,{c:Y});T('today: 15.8M',900,y+165,54,{c:B,al:'right',halo:'#05070C'});T('Millions of Jews in the world',CX,1330,36,{w:700,c:'#C3CAD6'})}
 else if(t<n('two')-.05){const a=pr(t,n('watch')-.05,.4);grid();line(2026);mark(t,1-a);T('Watch the line',CX,380,130,{k:pop(t,n('watch')-.05),c:B})}
 else if(t>=tC-.06){const b=t>n('comment')-.05,K=[['?',1],['?',.83],['?',.7],['?',.52],['?',.4]];T('Biggest Jewish cities',CX,330,94);T('in history',CX,440,120,{c:Y});['#FFD23F','#4DB8FF','#FF7AB8','#6BE58C','#FF9A3D'].forEach((k,i)=>{const w=(330+170*Math.abs(Math.sin(t*.9+i*1.7)))*pr(t,tC+i*.08,.6)*1.45;rr(70,560+i*124,w,96,18,k);T('?',70+w-46,612+i*124,70,{c:'#05070C',a:pr(t,tC+.4)})});if(b){const k=pop(t,n('comment')-.05);c.save();c.translate(CX,1262);c.scale(k,k);rr(-385,-62,770,124,34,Y);T('Comment CITIES',0,5,84,{c:'#05070C',mw:710});c.restore()}}
 else{
  const isM=t>=tD-.05&&t<tUp-.1;if(t>=tM-.1&&t<tUp-.05)photo('nt_auschwitz2',pr(t,tM-.1,.4)*(1-pr(t,tUp-.3,.25)),1.05+.02*(t-tM),[.5,.5]);
  const ph=n('nineteen',1);if(t>=ph-.1&&t<tD+.1)photo('bI_ej_warsaw34',pr(t,ph-.1,.3)*(1-pr(t,tD-.1,.2)),1.1,[.66,.5]);
  if(t>=tUp&&t<n('nineteen',2)-.05)photo('or_iq_immig1951',pr(t,tUp,.4)*(1-pr(t,n('nineteen',2)-.35,.3)),1.05,[.5,.4]);
  grid();line(h);mark(t,pr(t,ph,.3),t>tToday||t<tD);dot(h,t,h>1939&&h<=1945?R:B)
  const v=val(h),yr=Math.round(h);
  if(t<n('nineteen',1)-.1){const lab=h<1800?(t<n('then')?'about 5 million':v>1.6?'':'about 1 million'):v.toFixed(1)+' million';
   const e=t<n('then')-.05?['2,000 years ago',Y]:t<n('by')-.05?[t<n('massacres')-.05?'Wars':t<n('conversions')-.05?'Massacres':'Conversions',R]:t<n('and')-.05?['The year 650',Y]:t<n('crusades')-.05?['1,000 years',Y]:t<n('black')-.05?['The Crusades',R]:t<n('spain')-.05?['The Black Death',R]:t<n('still')-.05?['Expelled from Spain',R]:t<n('then',1)-.05?['Still about 1 million',Y]:['The '+(h<1900?'1800s':'1900s'),Y];
   T(e[0],CX,330,118,{c:e[1]});if(t<n('still')-.05||t>n('then',1))T(lab,CX,455,96);cred(h<1815?'Before 1880: rough estimates by historians':'Sources: Jewish Virtual Library, S. DellaPergola')}
  else if(t<tD-.05){T('1939',CX,320,170,{c:Y,k:pop(t,ph-.1)});T('16.5 million',CX,455,110);cred('Warsaw, 1934. Photo: Nationaal Archief')}
  else if(t<tM-.1){T(''+yr,CX,320,170,{c:R});T(v.toFixed(1)+' million',CX,455,110);cred('Source: S. DellaPergola')}
  else if(t<tUp-.05){T('6 million Jews',CX,320,130);T('murdered',CX,450,150,{c:R,a:pr(t,n('murdered')-.1)});cred('Birkenau. Photo: Commons, CC BY-SA')}
  else if(t<tHalf-.05){const td=t>=n('fifteen')+.1;T(td?'Today':''+yr,CX,320,td?160:170,{c:td?Y:B});T(v.toFixed(1)+' million',CX,455,110);cred(t<n('nineteen',2)-.4?'New arrivals in Israel, 1951':'Source: S. DellaPergola, Jewish Agency')}
  else{T('Nearly half',CX,320,130,{k:pop(t,tHalf-.05)});T('live in Israel',CX,450,120,{c:Y,a:pr(t,n('one',2)-.4)});cred('About 7.3 of 15.8 million. Source: Jewish Agency')
   const k=io((t-tHalf)/.6),x=px(2026);c.save();c.globalAlpha=1;const y0=py(0),y1=py(15.8),y2=lerp(y0,py(7.3),k);rr(x-34,y1,68,y0-y1,10,'#23405C');rr(x-34,y2,68,y0-y2,10,Y);c.restore();dot(2026,t)}}
 subs(t,'rgba(20,26,38,.94)','#fff')}}})()
