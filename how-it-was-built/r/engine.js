import * as THREE from 'three';import {mergeGeometries} from './bgu.js';
export {THREE,mergeGeometries};
export const W=1080,H=1920,CX=490,YEL='#FFD93D',SKY='#6CC5FF',WH='#FFFFFF';
export const cv=document.getElementById('c'),g=cv.getContext('2d');
export const cl=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),ez=x=>{x=cl(x);return x*x*(3-2*x)},eo=x=>1-Math.pow(1-cl(x),3),ei=x=>Math.pow(cl(x),2.2),lerp=(a,b,u)=>a+(b-a)*u;
export const seg=(t,a,b)=>cl((t-a)/(b-a)),win=(t,a,b,i=.2,o=.2)=>Math.min(cl((t-a)/i),cl((b-t)/o));
export const back=x=>{x=cl(x);const c=1.6;return 1+(c+1)*Math.pow(x-1,3)+c*Math.pow(x-1,2)};
export const rng=s=>()=>(s=(s*16807)%2147483647)/2147483647;
export const BOX=[],IM={};
export async function img(n,src){const i=new Image();i.src=src;await i.decode();IM[n]=i}
// ---------- 3D
export const R=new THREE.WebGLRenderer({antialias:false,preserveDrawingBuffer:true});R.setSize(W,H,false);R.shadowMap.enabled=true;R.shadowMap.type=THREE.PCFShadowMap;R.autoClear=true;
const RT=new THREE.WebGLRenderTarget(W,H,{count:2,samples:4,type:THREE.HalfFloatType,minFilter:THREE.NearestFilter,magFilter:THREE.NearestFilter});
export const U={T:{value:0},night:{value:0}};
const NOISE=`
float h31(vec3 p){p=fract(p*.1031);p+=dot(p,p.zyx+31.32);return fract((p.x+p.y)*p.z);}
float h21(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
float vn(vec3 p){vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(mix(h31(i),h31(i+vec3(1,0,0)),f.x),mix(h31(i+vec3(0,1,0)),h31(i+vec3(1,1,0)),f.x),f.y),mix(mix(h31(i+vec3(0,0,1)),h31(i+vec3(1,0,1)),f.x),mix(h31(i+vec3(0,1,1)),h31(i+vec3(1,1,1)),f.x),f.y),f.z);}
float fb(vec3 p){return .5*vn(p)+.3*vn(p*2.1+7.)+.2*vn(p*4.3+3.);}
vec2 tri(vec3 p,vec3 n){vec3 a=abs(n);return a.y>a.x&&a.y>a.z?p.xz:(a.x>a.z?p.zy:p.xy);}`;
let ID=1;
// kind: plain rock ashlar sand gold wood water cloth glass emis strata white
const K={plain:0,rock:1,ashlar:2,sand:3,gold:4,wood:5,water:6,cloth:7,glass:8,emis:9,strata:10,white:11,concrete:12};
export function mat(col,kind='plain',o={}){const m=new THREE.MeshLambertMaterial({color:col,side:o.side??THREE.FrontSide});
 const u=m.u={fill:{value:o.fill??0},dir:{value:new THREE.Vector4(...(o.dir||[0,0,0,0]))},soft:{value:o.soft??.02},id:{value:(ID++*.137)%1},sz:{value:new THREE.Vector2(...(o.sz||[1,.5]))},col2:{value:new THREE.Color(o.col2??col)},op:{value:o.op??1},clip:{value:new THREE.Vector4(...(o.clip||[0,0,0,1e9]))},line:{value:o.line??1},bump:{value:o.bump??1},T:U.T,night:U.night};
 m.defines={KIND:K[kind]};if(o.inst)m.defines.AF=1;
 if(o.op!==undefined){m.transparent=true;m.depthWrite=false;m.blending=THREE.CustomBlending;m.blendSrc=THREE.OneFactor;m.blendDst=THREE.OneMinusSrcAlphaFactor;m.defines.TR=1}
 m.customProgramCacheKey=()=>kind+(o.inst?'i':'')+(o.op!==undefined?'t':'');
 m.onBeforeCompile=s=>{Object.entries(u).forEach(([k,v])=>s.uniforms['u_'+k]=v);
  s.vertexShader=s.vertexShader.replace('#include <common>',`#include <common>
varying vec3 vW2,vP2,vN2;varying float vF2,vD2;
#ifdef AF
attribute float aF;
#endif
uniform float u_T;`).replace('#include <project_vertex>',`mat4 mm=modelMatrix;
#ifdef USE_INSTANCING
mm=mm*instanceMatrix;
#endif
vW2=(mm*vec4(transformed,1.)).xyz;vP2=mat3(mm)*transformed;vN2=normalize(mat3(mm)*objectNormal);vF2=0.;
#ifdef AF
vF2=aF;
#endif
#include <project_vertex>
vD2=-mvPosition.z;`);
  s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
layout(location=1) out highp vec4 gN;
varying vec3 vW2,vP2,vN2;varying float vF2,vD2;uniform float u_fill,u_soft,u_id,u_op,u_T,u_line,u_night,u_bump;uniform vec4 u_dir,u_clip;uniform vec2 u_sz;uniform vec3 u_col2;${NOISE}`)
  .replace('#include <color_fragment>',`#include <color_fragment>
if(dot(vW2,u_clip.xyz)>u_clip.w)discard;
vec3 em=vec3(0);vec3 nn=normalize(vN2);vec2 tq=tri(vP2,nn);vec3 c=diffuseColor.rgb;
#if KIND==1
{float f=fb(vW2*u_sz.x);float s=vn(vec3(vW2.xz*u_sz.x*.4,vW2.y*u_sz.y*6.));c=mix(c*.62,u_col2*1.12,f*.75+s*.25);float cr=smoothstep(.46,.5,vn(vW2*u_sz.x*3.))*smoothstep(.54,.5,vn(vW2*u_sz.x*3.));c*=1.-.1*cr;}
#elif KIND==2
{vec2 q=tq/u_sz;float r=floor(q.y);q.x+=.5*mod(r,2.);vec2 b=floor(q),f=fract(q);vec2 e=min(f,1.-f)*u_sz;float ln=smoothstep(.0,.045*u_sz.y*2.,min(e.x,e.y));c*=(.8+.35*h21(b+floor(nn.xz*3.)))*mix(.55,1.,ln)*(.88+.24*vn(vP2*9./u_sz.x));}
#elif KIND==3
{float f=fb(vW2*u_sz.x);float rp=sin((vW2.x*.8+vW2.z*.5+f*3./u_sz.x)*u_sz.y);c=mix(c*.8,u_col2,f)*(.96+.06*rp);}
#elif KIND==4
{vec3 v=normalize(cameraPosition-vW2);float fr=pow(1.-max(dot(nn,v),0.),2.);vec3 r=reflect(-v,nn);float s=.5+.5*sin(r.y*7.+r.x*4.+vP2.y*.4);c=mix(c*.55,u_col2*1.35,s*.75+fr*.5);em=u_col2*.10*s;}
#elif KIND==5
{float pl=floor(tq.y/u_sz.x);float gr=vn(vec3(tq.x*1.2/u_sz.x,tq.y*22./u_sz.x,pl));c*=(.72+.4*gr)*(.85+.3*h21(vec2(pl,2.)))*mix(.5,1.,smoothstep(0.,.08,min(fract(tq.y/u_sz.x),1.-fract(tq.y/u_sz.x))));}
#elif KIND==6
{float a=fb(vec3(vW2.xz*u_sz.x+u_T*.25,u_T*.35)),b=fb(vec3(vW2.zx*u_sz.x*2.2-u_T*.3,u_T*.5));vec3 v=normalize(cameraPosition-vW2);float fr=pow(1.-max(v.y,0.),3.);c=mix(c,u_col2,smoothstep(.35,.8,a*.6+b*.4)*.8+fr*.35);float sp=smoothstep(.68,.76,a*.5+b*.5);em=vec3(.55)*sp;}
#elif KIND==7
{float st=.92+.08*sin(tq.x*u_sz.x);float w=.9+.1*vn(vP2*u_sz.y);c*=st*w;}
#elif KIND==8
{vec2 q=tq/u_sz;vec2 b=floor(q),f=fract(q);float wx=step(.12,f.x)*step(.2,f.y);if(abs(nn.y)>.6)wx=0.;float r=h21(b+floor(vW2.xz*0.)+u_id*77.);vec3 gl=mix(u_col2*.55,u_col2*1.25,r);c=mix(c,gl,wx);em=wx*step(.62,r)*vec3(1.,.78,.42)*u_night*.9;}
#elif KIND==9
em=c*u_bump;
#elif KIND==10
{float f=fb(vW2*u_sz.x);float y=vW2.y*u_sz.y+f*1.2+vn(vec3(vW2.xz*u_sz.x*.3,1.))*1.5;float b=h21(vec2(floor(y),3.));c=mix(c,u_col2,b*.7)*(.84+.3*f)*mix(.78,1.,smoothstep(0.,.12,fract(y)));}
#elif KIND==11
{vec2 q=tq/u_sz;vec2 f=fract(q);float wx=step(.22,f.x)*step(f.x,.78)*step(.35,f.y)*step(f.y,.78);if(abs(nn.y)>.6)wx=0.;c=mix(c,u_col2,wx);em=wx*vec3(1.,.75,.4)*u_night*.6*step(.5,h21(floor(q)+u_id*9.));}
#elif KIND==12
{c*=.82+.3*fb(vP2*u_sz.x)+.1*vn(vP2*u_sz.x*8.);}
#endif
diffuseColor.rgb=c;`)
  .replace('#include <opaque_fragment>',`outgoingLight+=em;
#include <opaque_fragment>`)
  .replace('#include <dithering_fragment>',`float fc=max(u_fill,vF2);float ff=fc;
if(dot(u_dir.xyz,u_dir.xyz)>0.){float q=(dot(vW2,u_dir.xyz)-u_dir.w);ff=max(vF2,smoothstep(u_soft,0.,q-u_fill));}
gl_FragColor.a=clamp(ff,0.,1.);
#ifdef TR
gl_FragColor=vec4(gl_FragColor.rgb*u_op,u_op);gN=vec4(0.);
#else
vec3 vv=normalize(vNormal);gN=vec4(vv.xy*.5+.5,u_id*u_line,vD2*(u_line>0.?1.:-1.));
#endif`)};
 return m}
const quad=new THREE.Scene(),qcam=new THREE.OrthographicCamera(-1,1,1,-1,0,1);
export const C={sky0:{value:new THREE.Color('#9fd0f2')},sky1:{value:new THREE.Color('#3f86c9')},sky:{value:0},eds:{value:1},grid:{value:1},gcol:{value:new THREE.Color('#0A2E66')},exp:{value:1}};
const qm=new THREE.ShaderMaterial({glslVersion:THREE.GLSL3,uniforms:{a:{value:RT.textures[0]},b:{value:RT.textures[1]},...C},vertexShader:'out vec2 v;void main(){v=uv;gl_Position=vec4(position.xy,0,1);}',
fragmentShader:`precision highp float;in vec2 v;out vec4 o;uniform sampler2D a,b;uniform vec3 sky0,sky1,gcol;uniform float sky,eds,grid,exp;
vec4 B(ivec2 p){return texelFetch(b,clamp(p,ivec2(0),ivec2(1079,1919)),0);}
float gl(vec2 p,float s,float w){vec2 f=abs(fract(p/s+.5)-.5)*s;return max(1.-smoothstep(w,w+1.,f.x),1.-smoothstep(w,w+1.,f.y));}
void main(){ivec2 p=ivec2(gl_FragCoord.xy);vec4 A=texelFetch(a,p,0),c=B(p);bool bg=c.w==0.;
 vec2 P=vec2(p);float y=v.y;vec3 bp=mix(vec3(.012,.075,.20),vec3(.03,.16,.38),smoothstep(-.1,.9,1.-length((v-.5)*vec2(1.,1.25))*1.25));
 float g1=gl(P,54.,.2)*.10+gl(P,270.,.5)*.16;vec3 bpg=bp+vec3(.35,.62,1.)*g1*grid*.55;
 float e=0.;{vec4 n=B(p+ivec2(2,0)),s=B(p-ivec2(2,0)),u=B(p+ivec2(0,2)),d=B(p-ivec2(0,2));float dc=abs(c.w)+1e-4;
  float lap=max(abs(abs(n.w)+abs(s.w)-2.*abs(c.w)),abs(abs(u.w)+abs(d.w)-2.*abs(c.w)))/dc;
  float nd=max(length(n.xy-s.xy),length(u.xy-d.xy));float id=max(abs(n.z-s.z),abs(u.z-d.z));
  float on=(c.w<0.&&n.w<=0.&&s.w<=0.&&u.w<=0.&&d.w<=0.)?0.:1.;
  e=clamp(max(smoothstep(.02,.05,lap),max(smoothstep(.12,.3,nd),smoothstep(.01,.03,id)))*on,0.,1.);}
 vec3 real=A.rgb;if(bg)real=mix(sky0,sky1,smoothstep(.35,1.,y));
 float f=bg?sky:A.a;if(!bg&&A.a>.001)real=A.rgb;
 float lum=dot(A.rgb,vec3(.3,.55,.15));vec3 blue=bg?bpg:mix(bpg*.8,bpg+vec3(.05,.17,.34)*1.0,clamp(lum*1.1,0.,1.));
 blue=mix(blue,vec3(.80,.93,1.),e*.92*eds);real=mix(real,real*.35,e*.38);
 vec3 col=mix(blue,real*exp,f);float ed=bg?0.:f*(1.-f)*4.;col+=vec3(.35,.8,1.)*ed*.7;
 col=mix(col*12.92,1.055*pow(max(col,vec3(0)),vec3(1./2.4))-.055,step(.0031308,col));
 float vg=smoothstep(1.25,.45,length((v-.5)*vec2(1.1,1.2)));col*=mix(.72,1.,vg);o=vec4(col,1.);}`,depthTest:false,depthWrite:false});
quad.add(new THREE.Mesh(new THREE.PlaneGeometry(2,2),qm));
export class Stage{constructor(o={}){this.scene=new THREE.Scene();this.cam=new THREE.PerspectiveCamera(o.fov||34,W/H,o.near||.5,o.far||4000);
  this.sun=new THREE.DirectionalLight(o.sunc||0xfff0d8,o.sun||3.1);this.sun.position.set(...(o.sunp||[60,90,50]));const s=this.sun.shadow;this.sun.castShadow=o.shadow!==false;const r=o.sr||80;s.camera.left=-r;s.camera.right=r;s.camera.top=r;s.camera.bottom=-r;s.camera.near=1;s.camera.far=o.sf||400;s.mapSize.set(2048,2048);s.bias=-.0006;s.normalBias=o.nb??.05;this.scene.add(this.sun,this.sun.target);
  this.hemi=new THREE.HemisphereLight(o.h0||0xbfdcff,o.h1||0x8a6a45,o.hemi||1.5);this.scene.add(this.hemi)}
 add(...m){this.scene.add(...m);return m[0]}
 look(o){const a=o.az*Math.PI/180,e=o.el*Math.PI/180,c=this.cam;c.position.set(o.x+Math.sin(a)*Math.cos(e)*o.d,o.y+Math.sin(e)*o.d,o.z+Math.cos(a)*Math.cos(e)*o.d);c.up.set(0,1,0);c.lookAt(o.x,o.y,o.z);if(o.roll)c.rotateZ(o.roll);
  c.setViewOffset(W,H,W/2-(o.cx||CX),o.sy===undefined?60:o.sy,W,H);c.updateMatrixWorld();c.updateProjectionMatrix()}
 p(x,y,z){const v=new THREE.Vector3(x,y,z).project(this.cam);return [(v.x+1)/2*W,(1-v.y)/2*H,v.z]}
 draw(){R.setRenderTarget(RT);R.setClearColor(0,0);R.clear();R.render(this.scene,this.cam);R.setRenderTarget(null);R.render(quad,qcam);g.drawImage(R.domElement,0,0)}}
export function mesh(G,m,o={}){const x=new THREE.Mesh(G,m);x.castShadow=o.cast!==false;x.receiveShadow=o.recv!==false;x.position.set(...(o.p||[0,0,0]));if(o.r)x.rotation.set(...o.r);x.frustumCulled=false;return x}
export function box(w,h,d,x=0,y=0,z=0,ry=0){const G=new THREE.BoxGeometry(w,h,d);if(ry)G.rotateY(ry);G.translate(x,y,z);return G}
export function cyl(r0,r1,h,x=0,y=0,z=0,n=20){const G=new THREE.CylinderGeometry(r0,r1,h,n);G.translate(x,y,z);return G}
export function person(h=1.7){const a=new THREE.CylinderGeometry(.13*h,.2*h,.72*h,8);a.translate(0,.36*h,0);const b=new THREE.SphereGeometry(.12*h,10,8);b.translate(0,.86*h,0);const c=new THREE.CylinderGeometry(.05*h,.05*h,.44*h,6);c.rotateZ(.5);c.translate(.2*h,.56*h,0);const d=c.clone();d.rotateY(Math.PI);return mergeGeometries([a,b,c,d])}
const _m=new THREE.Matrix4(),_q=new THREE.Quaternion(),_e=new THREE.Euler(),_v=new THREE.Vector3(),_s=new THREE.Vector3();
export function inst(G,m,n,o={}){G=G.clone();const af=new THREE.InstancedBufferAttribute(new Float32Array(n),1);if(m.defines.AF)G.setAttribute('aF',af);const I=new THREE.InstancedMesh(G,m,n);I.castShadow=o.cast!==false;I.receiveShadow=true;I.frustumCulled=false;I.af=af;
 I.put=(i,x,y,z,sx=1,sy=sx,sz=sx,ry=0,rx=0,rz=0)=>{_e.set(rx,ry,rz);_q.setFromEuler(_e);I.setMatrixAt(i,_m.compose(_v.set(x,y,z),_q,_s.set(sx,sy,sz)));I.instanceMatrix.needsUpdate=true};I.hide=i=>I.put(i,0,-9999,0,.0001);I.f=(i,v)=>{af.array[i]=v;af.needsUpdate=true};for(let i=0;i<n;i++)I.hide(i);return I}
export function height(w,d,nx,nz,f){const G=new THREE.PlaneGeometry(w,d,nx,nz);G.rotateX(-Math.PI/2);const p=G.attributes.position;for(let i=0;i<p.count;i++)p.setY(i,f(p.getX(i),p.getZ(i)));G.computeVertexNormals();return G}
export function n2(x,y,s=1){const f=(a,b)=>{const q=Math.sin(a*127.1+b*311.7+s*74.7)*43758.5453;return q-Math.floor(q)};const i=Math.floor(x),j=Math.floor(y);let u=x-i,v=y-j;u=u*u*(3-2*u);v=v*v*(3-2*v);return lerp(lerp(f(i,j),f(i+1,j),u),lerp(f(i,j+1),f(i+1,j+1),u),v)}
export const fbm=(x,y,s=1)=>.5*n2(x,y,s)+.25*n2(x*2.03,y*2.03,s+1)+.125*n2(x*4.1,y*4.1,s+2)+.0625*n2(x*8.2,y*8.2,s+3);
export function cams(K,t){let i=0;while(i<K.length-1&&t>=K[i+1][0])i++;if(i>=K.length-1)return K[K.length-1][1];const a=K[i],b=K[i+1],d=b[3]?b[3]:b[0]-a[0],u=b[2]=='lin'?cl((t-a[0])/(b[0]-a[0])):ez((t-(b[0]-d))/d);const o={};for(const k in {...a[1],...b[1]}){const p=a[1][k]??b[1][k],q=b[1][k]??a[1][k];o[k]=k=='d'?Math.exp(lerp(Math.log(p),Math.log(q),u)):lerp(p,q,u)}return o}
// ---------- 2D
export function cover(im,k=1,fx=.5,fy=.5,a=1,bright=1,sat=1){const s=Math.max(W/im.width,H/im.height)*k,w=im.width*s,h=im.height*s;g.save();g.globalAlpha=a;if(bright!==1||sat!==1)g.filter=`brightness(${bright}) saturate(${sat})`;g.drawImage(im,(W-w)*fx,(H-h)*fy,w,h);g.restore()}
export function shade(top=.55,bot=.6){let q=g.createLinearGradient(0,0,0,700);q.addColorStop(0,`rgba(3,16,44,${top})`);q.addColorStop(.65,`rgba(3,16,44,${top*.7})`);q.addColorStop(1,'rgba(3,16,44,0)');g.fillStyle=q;g.fillRect(0,0,W,700);q=g.createLinearGradient(0,1120,0,1920);q.addColorStop(0,'rgba(3,16,44,0)');q.addColorStop(.35,`rgba(3,16,44,${bot})`);q.addColorStop(1,`rgba(3,16,44,${bot})`);g.fillStyle=q;g.fillRect(0,1120,W,800)}
export function text(s,x,y,sz,o={}){const {col=WH,a=1,al='center',font='Pop',maxw=860,k=1,sh=1,he=false,rot=0}=o;if(a<=0||k<=0)return 0;g.save();g.globalAlpha=a;g.font=`${sz}px ${he?'Hee':font}, Hee`;g.direction=he?'rtl':'ltr';
 const segs=s.split(/(\*[^*]+\*)/).filter(Boolean).map(p=>p[0]=='*'?[p.slice(1,-1),YEL]:[p,col]);let w=segs.reduce((q,p)=>q+g.measureText(p[0]).width,0);if(w>maxw){sz*=maxw/w;g.font=`${sz}px ${he?'Hee':font}, Hee`;w=maxw}
 let x0=al=='center'?x-w/2:al=='right'?x-w:x;if(!rot)BOX.push([s,x0,y-sz*.76,x0+w,y+sz*.22,a]);
 if(k!==1||rot){g.translate(x0+w/2,y-sz*.3);g.scale(k,k);g.rotate(rot);g.translate(-x0-w/2,-y+sz*.3)}
 if(sh){g.shadowColor='rgba(0,8,30,.8)';g.shadowBlur=sz*.2;g.shadowOffsetY=sz*.04}
 g.textAlign='left';if(he){g.fillStyle=col;g.textAlign='right';g.fillText(s,x0+w,y)}else for(const [p,c] of segs){g.fillStyle=c;g.fillText(p,x0,y);x0+=g.measureText(p).width}
 g.restore();return w}
export function head(t,a,b,L,o={}){const v=Math.min(cl((t-a)/.12),cl((b-t)/.12));if(v<=0)return;const k=.9+.1*back((t-a)/.28);const n=L.length;const sz=o.sz||(n>1?108:124);L.forEach((s,i)=>text(s,CX,(o.y||(n>1?405:440))+i*sz*1.1,sz,{a:v,k:o.flat?1:k,maxw:o.maxw||850}))}
export function rr(x,y,w,h,r,fill,a=1,stroke,lw=3){g.save();g.globalAlpha=a;g.beginPath();g.roundRect(x,y,w,h,r);if(fill){g.fillStyle=fill;g.fill()}if(stroke){g.strokeStyle=stroke;g.lineWidth=lw;g.stroke()}g.restore()}
export function pill(s,x,y,sz,o={}){const {fill='rgba(4,26,66,.92)',stroke='#BFE6FF',col=WH,a=1,k=1}=o;if(a<=0||k<=0)return;g.save();g.font=`${sz}px Pop, Hee`;const w=Math.min(850,g.measureText(s.replaceAll('*','')).width+sz*1.1),h=sz*1.55;x=cl(x,60+w/2,920-w/2);g.translate(x,y);g.scale(k,k);g.translate(-x,-y);rr(x-w/2,y-h/2,w,h,10,fill,a,stroke,3);g.restore();text(s,x,y+sz*.35,sz,{col,a,sh:0,maxw:w-sz*.8,k})}
export function line(P,o={}){const {col=WH,w=4,a=1,dash}=o;if(a<=0||P.length<2)return;g.save();g.globalAlpha=a;g.strokeStyle=col;g.lineWidth=w;g.lineCap='round';g.lineJoin='round';if(dash)g.setLineDash(dash);if(o.glow){g.shadowColor=col;g.shadowBlur=o.glow}g.beginPath();P.forEach((p,i)=>i?g.lineTo(p[0],p[1]):g.moveTo(p[0],p[1]));g.stroke();g.restore()}
export function dot(p,r,col,a=1){g.save();g.globalAlpha=a;g.fillStyle=col;g.beginPath();g.arc(p[0],p[1],r,0,7);g.fill();g.restore()}
export function glow(p,r,col,a=1){if(a<=0)return;g.save();g.globalCompositeOperation='lighter';g.globalAlpha=a;const q=g.createRadialGradient(p[0],p[1],0,p[0],p[1],r);q.addColorStop(0,col);q.addColorStop(1,'rgba(0,0,0,0)');g.fillStyle=q;g.fillRect(p[0]-r,p[1]-r,2*r,2*r);g.restore()}
// blueprint dimension line between two screen points, u = drawn part, label in the middle
export function dim(p,q,u,label,o={}){if(u<=0)return;const {col=YEL,sz=52,side=0,off=0}=o;const dx=q[0]-p[0],dy=q[1]-p[1],L=Math.hypot(dx,dy)||1,nx=-dy/L,ny=dx/L;p=[p[0]+nx*off,p[1]+ny*off];q=[q[0]+nx*off,q[1]+ny*off];const m=[(p[0]+q[0])/2,(p[1]+q[1])/2],h=eo(u);const a=[lerp(m[0],p[0],h),lerp(m[1],p[1],h)],b=[lerp(m[0],q[0],h),lerp(m[1],q[1],h)];line([a,b],{col,w:6});for(const e of [a,b])line([[e[0]-nx*22,e[1]-ny*22],[e[0]+nx*22,e[1]+ny*22]],{col,w:6});if(label)pill(label,m[0]+(o.lx||0),m[1]+(o.ly||0),sz,{col:YEL,stroke:YEL,a:cl(u*3)})}
export function src(s,a=1){if(a>0)text(s,CX,1300,36,{col:'#D6E6F7',a,maxw:850})}
export function subs(C,t,skipTo){let c=null;for(const q of C)if(t>=q.s-.03&&t<q.e)c=q;if(!c||t<skipTo)return;let sz=64;g.save();g.font=`${sz}px Pop`;const ws=c.words;let sp=sz*.27,w=ws.map(x=>g.measureText(x.w).width),tot=w.reduce((a,b)=>a+b,0)+sp*(ws.length-1);if(tot>820){const k=820/tot;sz*=k;g.font=`${sz}px Pop`;w=w.map(x=>x*k);sp*=k;tot=820}g.restore();
 let x=CX-tot/2;const y=1396;rr(CX-tot/2-26,y-sz*1.02,tot+52,sz*1.5,14,'rgba(3,18,48,.88)',1);BOX.push(['SUB',CX-tot/2-26,y-sz*1.02,CX+tot/2+26,y+sz*.48,1]);g.save();g.font=`${sz}px Pop`;ws.forEach((q,i)=>{const on=t>=q.s-.02&&(i==ws.length-1||t<ws[i+1].s-.02);g.fillStyle=on?YEL:WH;g.fillText(q.w,x,y);x+=w[i]+sp});g.restore();
 if(c.he)text(c.he,CX,1480,46,{he:true,col:'#CFEAFF',maxw:830})}
export function frameArt(no){g.save();g.strokeStyle='rgba(191,230,255,.55)';g.lineWidth=3;for(const [x,y,a,b] of [[36,232,1,1],[1044,232,-1,1],[36,1884,1,-1],[1044,1884,-1,-1]]){g.beginPath();g.moveTo(x+a*60,y);g.lineTo(x,y);g.lineTo(x,y+b*60);g.stroke()}g.restore();text('HOW IT WAS BUILT',60,290,36,{al:'left',col:'#BFE6FF'});text('No. '+no,920,290,36,{al:'right',col:'#BFE6FF'})}
export function photo(im,t,a,b,o={}){const u=(t-a)/(b-a);cover(IM[im],lerp(o.k0||1.03,o.k1||1.15,u),lerp(o.fx??.5,o.fx1??o.fx??.5,u),o.fy??.5,cl((t-a)/(o.fade||.18)),o.br||.95,o.sat||1.05);shade(o.top??.6,o.bot??.65)}
export function cta(t,a,l1,l2,word){const k=cl((t-a)/.2);text(l1,CX,405,96,{a:k});text(l2,CX,512,96,{a:k})}
export function ctaWord(t,a,word){const k=back((t-a)/.25);if(t>a)pill('Comment *'+word+'*',CX,1150,84,{k,stroke:YEL,fill:'rgba(4,26,66,.97)'})}
