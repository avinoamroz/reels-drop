// "The map that kept moving": one bold red line on a clean light map, drawn stop by stop, that ends where it began
PH.push('em_exiles','em_titus','nt_auschwitz2','n8_mc_walk','mr_haifa1','or_iq_immig1951','prb_post1948')
let GEO;BOOT.push(async()=>{const j=await(await fetch('countries-50m.json')).json(),i=await(await fetch('isr.json')).json();GEO={all:G.feature(j,j.objects.countries).features.filter(f=>f.properties.name!='Antarctica'),i}})
REELS.moving=(()=>{const RED='#E3242B',NV='#163261',SEA='#CFE3EE',LAND='#FBF8F0',BD='#D8D0BE',GO='#F3D27A',GO2='#E0B85A'
const C={jer:[35.22,31.78],bab:[44.42,32.54],rome:[12.48,41.9],col:[6.96,50.94],lon:[-.13,51.5],par:[2.35,48.86],tol:[-4.02,39.86],sal:[22.94,40.64],aus:[19.2,50.03]}
// from, to, bend, start/end filled in init
const L=[['jer','bab',-.32],['bab','jer',-.32],['jer','rome',.22],['rome','col',.12],['col','lon',.18],['lon','par',.25],['par','tol',-.16],['tol','sal',.3],['sal','aus',-.2],['aus','jer',-.3]]
const IN=[['Iraq',[44.4,33.3],-.45,95,-70],['Yemen',[44.2,15.35],.2,20,62],['Morocco',[-7.6,33.57],.22,60,75],['Poland',[21,52.2],.28,118,-4],['Ethiopia',[37.5,12.6],-.12,-150,14]]
const my=a=>Math.log(Math.tan(Math.PI/4+a*Math.PI/360))*180/Math.PI,km=(a,b)=>G.geoDistance(a,b)*6371
let S,K,cam,TOT,tFull,tStart,t48,tCta,tEnd,inT
const q=(p,o)=>[540+(p[0]-cam[0])*cam[2],(cam[3]||860)-(my(p[1])-my(cam[1]))*cam[2]]
function ring(r){r.forEach((p,i)=>{const z=q(p);i&&Math.abs(p[0]-r[i-1][0])<180?c.lineTo(z[0],z[1]):c.moveTo(z[0],z[1])})}
function poly(f){for(const P of f.geometry.type=='Polygon'?[f.geometry.coordinates]:f.geometry.coordinates)for(const r of P)ring(r.map(p=>[p[0],cl(p[1],-80,84)]))}
let bb;function vis(f){const b=bb.get(f);const a=q([b[0],b[3]]),z=q([b[2],b[1]]);return a[0]<W&&z[0]>0&&a[1]<H&&z[1]>0}
function map(border,home,names){c.fillStyle=SEA;c.fillRect(0,0,W,H);c.lineJoin='round';c.beginPath();for(const f of GEO.all)if(vis(f))poly(f);c.fillStyle=LAND;c.fill();c.strokeStyle=LAND;c.lineWidth=2;c.stroke();
 if(border>0){c.save();c.globalAlpha=border;c.beginPath();for(const f of GEO.all)if(vis(f)&&!['Israel','Palestine'].includes(f.properties.name))poly(f);c.strokeStyle=BD;c.lineWidth=3;c.stroke();c.restore()}
 c.save();c.beginPath();for(const f of GEO.all)if(vis(f))poly(f);c.globalCompositeOperation='multiply';c.restore()
 if(home>0){c.save();c.globalAlpha=home;const I=GEO.i;c.fillStyle=GO;c.strokeStyle=GO;c.lineWidth=1.5;c.beginPath();[...I.isr49,...I.golan].forEach(ring);c.fill();c.stroke();c.fillStyle=GO2;c.beginPath();[...I.wb,...I.gaza].forEach(ring);c.fill();c.strokeStyle='#1E9E57';c.lineWidth=Math.max(2,cam[2]*.035);for(const r of[...I.wb,...I.gaza]){const w=r.length>20;for(let i=1;i<r.length;i++){if(w&&r[i][0]>35.45&&r[i-1][0]>35.45&&r[i][1]<32.42)continue;const a=q(r[i-1]),b=q(r[i]);if(!w&&r[i][0]<34.36&&r[i-1][0]<34.36)continue;c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke()}}c.restore()}
 if(names>0)for(const[n,p,s,col]of[['Mediterranean',[33.92,32.6],50,'#5E8FAB'],['Sea',[33.92,32.3],50,'#5E8FAB'],['Lebanon',[35.6,33.5],50],['Syria',[36.75,33.2],56],['Jordan',[36.55,31.35],56],['Egypt',[33.85,29.72],56],['Gaza',[33.98,31.55],44],['Israel',[34.72,31.22],50,NV]]){const z=q(p);T(n,z[0],z[1],s,{c:col||'#8C8371',a:names,halo:n=='Israel'?GO:0,hw:8})}}
function curve(a,b,k){const A=q(a),B=q(b),dx=B[0]-A[0],dy=B[1]-A[1],M=[(A[0]+B[0])/2-dy*k,(A[1]+B[1])/2+dx*k];return u=>{const v=1-u;return[v*v*A[0]+2*v*u*M[0]+u*u*B[0],v*v*A[1]+2*v*u*M[1]+u*u*B[1]]}}
function line(a,b,k,u,w=15,col=RED,from=0){if(u<=from)return;const f=curve(a,b,k),n=44;c.lineCap='round';c.lineJoin='round';for(const[cc,ww]of[['rgba(255,255,255,.95)',w+9],[col,w]]){c.strokeStyle=cc;c.lineWidth=ww;c.beginPath();for(let i=0;i<=n;i++){const p=f(from+(u-from)*i/n);i?c.lineTo(...p):c.moveTo(...p)}c.stroke()}return f(u)}
function dot(p,t,r=24){const k=(t*1.1)%1;c.save();c.globalAlpha=.55*(1-k);c.strokeStyle=RED;c.lineWidth=7;c.beginPath();c.arc(...p,r+k*60,0,TAU);c.stroke();c.restore();c.fillStyle='#fff';c.beginPath();c.arc(...p,r+8,0,TAU);c.fill();c.fillStyle=RED;c.beginPath();c.arc(...p,r,0,TAU);c.fill()}
function city(n,p,dx,dy,a,s=62){const z=q(p);T(n,z[0]+dx,z[1]+dy,s,{c:NV,a,halo:'#fff',hw:14})}
function top(a,b,t,t0,col=RED){c.save();const h=b?600:440,g=c.createLinearGradient(0,0,0,h);g.addColorStop(0,'rgba(207,227,238,1)');g.addColorStop(.8,'rgba(207,227,238,.92)');g.addColorStop(1,'rgba(207,227,238,0)');c.fillStyle=g;c.fillRect(0,0,W,h);c.restore();T(a,CX,315,150,{c:col,k:pop(t,t0,.3)});if(b)T(b,CX,450,88,{c:NV,a:pr(t,t0+.12,.25)})}
function card(n,cap,t,a,b,x,y,w,h,r,f){const k=pop(t,a,.32)*(1-pr(t,b-.18,.18));if(k<=.01)return;c.save();c.translate(x,y);c.rotate(r);c.scale(k,k);c.shadowColor='rgba(22,50,97,.4)';c.shadowBlur=36;c.shadowOffsetY=14;c.fillStyle='#fff';c.fillRect(-w/2-16,-h/2-16,w+32,h+80);c.shadowColor='transparent';c.save();c.beginPath();c.rect(-w/2,-h/2,w,h);c.clip();cover(IM[n],-w/2,-h/2,w,h,1.02+.06*(t-a)/3,f);c.restore();T(cap,0,h/2+32,36,{w:700,c:NV,mw:w});c.restore()}
const CAMS=()=>[[0,[21,33,16.8,1050]],[tStart,[35.3,32.2,150,900],1.5],[w$('five')-.1,[39.8,33.2,66,800],1.1],[w$('seventy')-.1,[24.5,37.4,33,860],1.1],[w$('north')-.35,[6,46.6,44,1010],1.1],[w$('france')-.4,[.6,49.2,66,860],.9],[w$('spain')-.5,[-.6,43.5,54,930],1],[w$('so')-.1,[11,41.5,30,930],1.1],[w$('until')-.1,[21,45.3,42,930],1.1],[t48-.1,[25,41,29,880],1],[w$('and',3)-.1,[21,33,16.4,925],1.1],[tCta,[35.15,32.05,215,960],1.6],[tEnd,[21,33,16.8,1050],Math.max(.8,DUR-tEnd-.03)]]
function camera(t){let v=CAMK[0][1].slice();for(const[a,to,d]of CAMK.slice(1)){if(t<a)break;const k=io((t-a)/d);v=v.map((x,i)=>i==2?Math.exp(lerp(Math.log(x),Math.log(to[2]),k)):lerp(x,to[i],k))}cam=v}
let CAMK
return{init(){const w=w$;tFull=w('imagine')-.1;tStart=w('imagine')-.25;t48=w('nineteen',1);tCta=w('want')-.15;tEnd=w('and',4)-.05
 bb=new Map(GEO.all.map(f=>{let b=[999,99,-999,-99];const F=f.geometry.type=='Polygon'?[f.geometry.coordinates]:f.geometry.coordinates;for(const P of F)for(const p of P[0]){b=[Math.min(b[0],p[0]),Math.min(b[1],p[1]),Math.max(b[2],p[0]),Math.max(b[3],p[1])]}return[f,[b[0],cl(b[1],-80,84),b[2],cl(b[3],-80,84)]]}))
 S=[w('marches')-.1,w('it',1)-.1,w('takes')-.1,w('then')-.05,w('to',2)-.1,w('throws')+.1,w('thrown')-.05,w('crosses')-.25,w('send')-.1,w('it',2)];K=[1.1,1.0,1.4,.65,.55,.8,.75,1.5,1.1,.9]
 inT=['iraq','yemen','morocco','poland','ethiopia'].map((n,i)=>w(n,n=='iraq'?1:0)-.08);TOT=L.reduce((s,l)=>s+km(C[l[0]],C[l[1]]),0);CAMK=CAMS();return[0,...CAMK.slice(1).map(k=>k[0]),...inT].sort((a,b)=>a-b)},
draw(t){const n=w$;camera(t);const full=t<tStart?1:t>tEnd?1:0;let bord=pr(t,t48,.8);if(full)bord=1;if(t<tStart+1)bord=1-pr(t,tStart,.8);const home=bord;map(bord,home,pr(t,tCta+1.35,.4)*(1-pr(t,tEnd,.25)))
 const back=t<tStart+1.4?io((t-tStart)/1.25):0 // the finished drawing rewinds into the first dot
 let head=null,dist=0
 const intro=t<tStart+1.4
 if(t>=tCta-.01&&t<tEnd){}
 IN.forEach((a,i)=>{const u=intro?1-cl(back*3):io((t-inT[i])/.7);if(u>0){c.save();c.globalAlpha=1-.7*pr(t,tCta+.5,.6)*(1-pr(t,tEnd,.5));line(a[1],C.jer,a[2],u,11,'#F0625F');c.restore()}})
 L.forEach((l,i)=>{const N=L.length,u=intro?cl((1-back)*N-i):t>S[i]?io((t-S[i])/K[i]):0;if(u>0){c.save();c.globalAlpha=1-.7*pr(t,tCta+.5,.6)*(1-pr(t,tEnd,.5));const p=line(C[l[0]],C[l[1]],l[2],u,15,i==8?'#2B2B33':RED);c.restore();head=p;dist+=u*km(C[l[0]],C[l[1]])}})
 const pos=head||q(C.jer);dot(pos,t,intro&&!back?20:24)
 const lab=(k,nm,dx,dy,a,b,s)=>{if(!intro&&t>a-.05&&t<b)city(nm,C[k],dx,dy,pr(t,a-.05,.25),s)}
 lab('jer','Jerusalem',0,88,n('here'),n('then'),62);lab('jer','Jerusalem',30,88,n('home',1)-.2,n('and',3),62)
 lab('bab','Babylon',-10,84,n('babylon'),n('rome'));lab('rome','Rome',0,84,n('rome'),n('then'));lab('lon','England',-20,-74,n('england')-.3,n('spain')-.3);lab('par','France',110,54,n('france'),n('spain')+.6);lab('tol','Spain',10,84,n('spain'),n('jews'));lab('sal','Salonica',30,86,n('salonica')-.2,n('nineteen',1));lab('aus','Auschwitz',195,0,n('auschwitz')-.2,n('nineteen',1))
 IN.forEach((a,i)=>{if(!intro&&t>inT[i]&&t<tCta+.2){const z=q(a[1]);T(a[0],cl(z[0]+a[3],130,900),z[1]+a[4],64,{c:NV,k:pop(t,inT[i],.25),halo:'#fff',hw:14})}})
 // headline + cards
 if(t<tStart+.1){top('This line took','',t,-1,NV);T('3,000 years',CX,470,160,{c:RED,halo:'#fff',hw:18})}
 else if(t<n('it')-.1)top('1 people','= 1 dot',t,n('one')-.15)
 else if(t<n('five')-.1)top('1000 BCE','King David\'s capital',t,n('it')-.05,NV)
 else if(t<n('about')-.1)top('586 BCE','Babylon burns Jerusalem',t,n('five'))
 else if(t<n('seventy')-.08)top('538 BCE','The walk home',t,n('about'),NV)
 else if(t<n('then')-.08)top('70 CE','Rome burns it again',t,n('seventy'))
 else if(t<n('france')-.08)top('1290','England: all Jews out',t,n('in',2)-.05)
 else if(t<n('spain')-.08)top('1306','France: all Jews out',t,n('france'))
 else if(t<n('so')-.06){if(t<n('then',1)-.05)top('Spain','Poets and doctors',t,n('spain'),NV);else top('1492','Convert, or leave',t,n('then',1))}
 else if(t<n('until')-.08)top('Salonica',t>n('jews')-.05?'Most of the city is Jewish':'A new home in Greece',t,n('so'),NV)
 else if(t<n('the',9)-.06)top('1943','45,000+ sent to Auschwitz',t,n('until'),'#2B2B33')
 else if(t<t48-.06)top('The end?','',t,n('the',9),'#2B2B33')
 else if(t<n('and',3)-.06)top('1948','It goes home',t,t48)
 else if(t<tCta)top(t<n('so',1)-.05?'And not alone':t<n('one',2)-.05?'So many lines':'One dot.','',t,t<n('so',1)-.05?n('and',3):t<n('one',2)-.05?n('so',1):n('one',2),t<n('one',2)-.05?NV:RED)
 else if(t<tEnd){top('How small?','On your country',t,tCta+.1,NV);if(t>n('comment')-.05){const k=pop(t,n('comment')-.05);c.save();c.translate(CX,1270);c.scale(k,k);rr(-330,-66,660,132,36,RED);T('Comment SIZE',0,5,88,{mw:600});c.restore()}}
 else top('Now you know','why...',t,tEnd,NV)
 card('em_exiles','Painting: E. Bendemann, 1832',t,n('babylon')-.05,n('about')-.05,CX,1185,470,235,-.03,[.5,.45])
 card('em_titus','Arch of Titus, Rome. A. Hunter Wright',t,n('takes')-.2,n('then')-.05,265,1165,400,240,-.03,[.45,.6])
 card('nt_auschwitz2','Birkenau. M. Zacharz, CC BY-SA',t,n('almost')-.15,n('nineteen',1)-.1,275,1010,400,240,-.02,[.5,.55])
 card('prb_post1948','The Palestine Post, 16 May 1948',t,t48+.05,n('and',3)-.05,270,1170,410,240,-.03,[.5,.15])
 card('or_iq_immig1951','From Iraq, 1951. GPO',t,inT[0]+.05,inT[1],245,1160,380,240,-.03)
 card('n8_mc_walk','From Yemen. Z. Kluger',t,inT[1],inT[3],245,1160,380,240,-.04,[.5,.6])
 card('mr_haifa1','Haifa port. PikiWiki',t,inT[3],n('so',1),245,1155,370,250,-.04,[.5,.6])
 // distance counter
 if(!intro&&t>S[0]&&t<tCta){const s=Math.round(dist/10)*10;const x=CX,y=1515;T(s.toLocaleString('en-US')+' km',x,y,66,{c:RED,halo:'#fff',hw:14})}
 subs(t,'rgba(22,50,97,.95)','#fff')}}})()
