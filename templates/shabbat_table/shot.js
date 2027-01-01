// node shot.js PAGE REEL OUTDIR SCALE t,t,..|all i n
const {chromium}=require('playwright'),fs=require('fs'),http=require('http'),path=require('path');
(async()=>{const [pg,reel,out,sc,ts,I,N]=process.argv.slice(2);fs.mkdirSync(out,{recursive:true});
const srv=http.createServer((q,r)=>{const f=path.join('/tmp/sh/web',path.basename(q.url.split('?')[0]));fs.readFile(f,(e,d)=>{r.writeHead(e?404:200,{'content-type':f.endsWith('js')?'text/javascript':f.endsWith('html')?'text/html':f.endsWith('json')?'application/json':'image/jpeg'});r.end(d)})}).listen(0);
const b=await chromium.launch({args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']}),p=await b.newPage({viewport:{width:200,height:200}});p.on('console',m=>{if(m.type()=='error')console.log('ERR',m.text().slice(0,1500))});p.on('pageerror',e=>{console.log('PE',e.message,e.stack.slice(0,600));process.exit(1)});
await p.goto(`http://localhost:${srv.address().port}/${pg}?reel=${reel}&s=${sc}`);await p.waitForFunction('window.ok',null,{timeout:60000});
const T=JSON.parse(fs.readFileSync(`/tmp/sh/web/${reel}.json`)).T;let L=ts=='all'?[...Array(Math.round(T*30)).keys()].filter(k=>k%+N==+I).map(k=>[k,k/30]):ts.split(',').map(x=>[Math.round(x*30),+x]);
const t0=Date.now();for(const [k,t] of L){const f=`${out}/${String(k).padStart(5,'0')}`;if(ts=='all'&&fs.existsSync(f+'.json'))continue;const r=await p.evaluate(t=>window.fr(t),t);fs.writeFileSync(f+'.jpg',Buffer.from(r.d.split(',')[1],'base64'));fs.writeFileSync(f+'.json',JSON.stringify(r.l))}
console.log(L.length,'frames',((Date.now()-t0)/L.length).toFixed(0),'ms each');await b.close();srv.close()})()
