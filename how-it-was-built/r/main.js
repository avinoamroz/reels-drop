import * as E from './engine.js';
const id=new URLSearchParams(location.search).get('id');
await document.fonts.load('40px Pop');await document.fonts.load('40px Hee','א');
const TJ=await (await fetch(id+'_t.json')).json();const S=await import('./'+id+'.js');
const wd=TJ.words;let i=0;const C=[];for(const [n,en,he] of S.SUBS){const ws=wd.slice(i,i+n);let sh=en?en.split(' '):ws.map(x=>x.w);const words=sh.map((w,k)=>({w,s:ws[Math.min(ws.length-1,Math.floor(k*ws.length/sh.length))].s}));C.push({s:ws[0].s,words,he});i+=n}
if(i!=wd.length)console.error('SUB COUNT',i,wd.length);C.forEach((c,k)=>c.e=k<C.length-1?C[k+1].s-.03:TJ.dur+.3);
const w=k=>wd[k].s;await S.init(E,w,TJ);
window.DUR=Math.round((TJ.dur+(S.TAIL||.6))*30)/30;window.E=E;
window.at=(t,q=.93)=>{E.BOX.length=0;const g=E.g;g.setTransform(1,0,0,1,0,0);g.globalAlpha=1;g.filter='none';E.U.T.value=t;S.frame(E,t,w,window.DUR);E.frameArt(S.NO);E.subs(C,t,S.HOOK_END(w));return q?E.cv.toDataURL('image/jpeg',q):0};
window.cover=()=>{E.g.setTransform(1,0,0,1,0,0);E.g.globalAlpha=1;S.coverArt(E,w);return E.cv.toDataURL('image/jpeg',.93)};window.boxes=()=>E.BOX;window.READY=1;
