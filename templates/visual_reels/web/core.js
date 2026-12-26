// photos, fonts, g.js and countries-50m.json: /mnt/project-files/reels/survival-visuals-27dec/source/web
const W=1080,H=1920,CX=520,TAU=Math.PI*2,cv=document.getElementById('c');let c=cv.getContext('2d',{alpha:false})
const cl=(v,a=0,b=1)=>Math.max(a,Math.min(b,v)),lerp=(a,b,k)=>a+(b-a)*k,out=k=>1-Math.pow(1-cl(k),3),io=k=>{k=cl(k);return k*k*(3-2*k)},pr=(t,a,d=.35)=>out((t-a)/d)
const pop=(t,a,d=.38)=>{const k=cl((t-a)/d),s=1.4;return k<=0?0:1+(s+1)*Math.pow(k-1,3)+s*Math.pow(k-1,2)}
let sd=7;const rnd=()=>{sd=sd*16807%2147483647;return sd/2147483647};const P=Array.from({length:400},()=>[rnd(),rnd(),rnd()])
let IM={},DATA,WD,DUR,REEL;const REELS={}
// n-th time a word is said -> its start
const w$=(s,n=0)=>{const m=WD.filter(w=>w[0].toLowerCase().replace(/[^a-z'-]/g,'')==s.toLowerCase());if(!m[n])throw Error('word '+s+' '+n);return m[n][1]}
function T(s,x,y,sz,o={}){if((o.a??1)<=0||o.k===0)return;c.save();c.globalAlpha*=cl(o.a??1);c.font=`${o.w||900} ${sz}px HL`;const mx=o.mw||850,w=c.measureText(s).width;if(w>mx)c.font=`${o.w||900} ${sz*mx/w}px HL`
 c.textAlign=o.al||'center';c.textBaseline='middle';c.translate(x,y);if(o.r)c.rotate(o.r);const k=o.k??1;c.scale(k,k);if(o.halo){c.lineJoin='round';c.lineWidth=o.hw||sz*.2;c.strokeStyle=o.halo;c.strokeText(s,0,0)}if(o.glow){c.shadowColor=o.glow;c.shadowBlur=40}c.fillStyle=o.c||'#fff';c.fillText(s,0,0);c.restore()}
const mw=(s,sz,w=900)=>{c.font=`${w} ${sz}px HL`;return c.measureText(s).width}
function rr(x,y,w,h,r,f,st,lw){c.beginPath();c.roundRect(x,y,w,h,r);if(f){c.fillStyle=f;c.fill()}if(st){c.strokeStyle=st;c.lineWidth=lw||4;c.stroke()}}
function glow(x,y,r,col,a=1){if(a<=0)return;c.save();c.globalAlpha*=cl(a);const g=c.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,col);g.addColorStop(1,col.slice(0,7)+'00');c.fillStyle=g;c.fillRect(x-r,y-r,2*r,2*r);c.restore()}
function cover(m,x,y,w,h,z=1,f=[.5,.5]){const s=Math.max(w/m.width,h/m.height)*z,iw=m.width*s,ih=m.height*s;c.drawImage(m,cl(x+w/2-iw*f[0],x+w-iw,x),cl(y+h/2-ih*f[1],y+h-ih,y),iw,ih)}
let CH;function chunks(){CH=[];const S=[[]];for(const w of WD){S.at(-1).push(w);if(/[.?]$/.test(w[0]))S.push([])}
 for(const q of S){if(!q.length)continue;const L=q.map(a=>a[0]).join(' ').length,n=Math.ceil(L/27),per=L/n;let cur=[],l=0,k=1;for(const w of q){cur.push(w);l+=w[0].length+1;if(k<n&&l>=per*k-3){CH.push(cur);cur=[];k++}}if(cur.length)CH.push(cur)}
 CH=CH.map(q=>[q.map(a=>a[0]).join(' ').replace('...',''),q[0][1],0]);CH.forEach((q,i)=>q[2]=CH[i+1]?CH[i+1][1]:DUR)}
function subs(t,bg,fg){const q=CH.find(q=>t>=q[1]-.03&&t<q[2]-.03);if(!q)return;const w=mw(q[0],58)+56;rr(CX-w/2,1376,w,92,24,bg);T(q[0],CX,1425,58,{c:fg,mw:860})}
async function boot(){for(const w of[700,900])await document.fonts.load(`${w} 50px HL`);DATA=await(await fetch('data.json')).json();const L=PH;await Promise.all(L.map(async n=>{const r=await fetch('ph/'+n+'.jpg');IM[n]=await createImageBitmap(await r.blob())}));await Promise.all(BOOT.map(f=>f()))}
const PH=[],BOOT=[]
function setup(r){REEL=REELS[r];WD=DATA[r].w;DUR=DATA[r].dur;chunks();const s=REEL.init();return[DUR,s]}
function drawAt(t){c.setTransform(1,0,0,1,0,0);c.globalAlpha=1;REEL.draw(t)}
