import {infer,argmax,normalizeInk,imageToInk,classMetrics,occlusionSensitivity} from './inference.mjs';
const $=id=>document.getElementById(id);
let W,E,model='neural',pixels=Array(64).fill(0),sample=null,cell=null,page=0,drawing=false,ready=false,inputMode='freehand',pointerId=null,imageRevision=0;
const canvas=$('pad'),ctx=canvas.getContext('2d',{willReadFrequently:true});
const pct=n=>(n*100).toFixed(1)+'%';
const label=k=>k==='linear'?'Logistic regression':'Neural network';
function pixelCanvas(node,p,scale){const c=node.getContext('2d');for(let i=0;i<64;i++){let v=Math.round(255*(1-p[i]/16));c.fillStyle='rgb('+v+','+v+','+v+')';c.fillRect(i%8*scale,Math.floor(i/8)*scale,scale,scale);}}
function clearPad(){ctx.fillStyle='#000';ctx.fillRect(0,0,280,280);}
function paintPad(){clearPad();for(let i=0;i<64;i++){let v=Math.round(pixels[i]/16*255);ctx.fillStyle='rgb('+v+','+v+','+v+')';ctx.fillRect(i%8*35,Math.floor(i/8)*35,35,35);} }
function cancelImage(){imageRevision++;$('image-status').textContent='Use a tightly framed single digit on a plain background. Stays in this browser.';}
// Replacing the active input must also terminate its pointer gesture.
// Clear state before releasing capture: lostpointercapture must not resample the new input.
function stopDrawing(){const previous=pointerId;drawing=false;pointerId=null;if(previous!==null&&canvas.hasPointerCapture(previous))canvas.releasePointerCapture(previous);}
function showSample(s){cancelImage();stopDrawing();sample=s;inputMode='sample';pixels=s.pixels.slice();paintPad();$('prompt').hidden=true;$('origin').textContent='HELD-OUT #'+s.id;render();}
function clear(){cancelImage();sample=null;inputMode='freehand';stopDrawing();clearPad();pixels.fill(0);$('prompt').hidden=false;$('origin').textContent='FREEHAND';render();}
function render(){refreshEditor();renderOcclusion();pixelCanvas($('pixels'),pixels,10);const blank=pixels.every(x=>x<.01),p=blank?Array(10).fill(0):infer(pixels,W[model]),pred=argmax(p),other=model==='linear'?'neural':'linear',otherP=blank?[]:infer(pixels,W[other]);$('otherScore').textContent=blank?'':label(other)+': '+argmax(otherP)+' ('+pct(otherP[argmax(otherP)])+' score)';$('digit').textContent=blank?'—':pred;$('confidence').textContent=blank?'Waiting for ink':pct(p[pred])+' score';$('bars').replaceChildren(...p.map((v,i)=>{const row=document.createElement('div');row.className='bar'+(!blank&&i===pred?' top':'');const a=document.createElement('span');a.textContent=i;const track=document.createElement('div');track.className='track';const f=document.createElement('div');f.className='fill';f.style.width=v*100+'%';track.append(f);const score=document.createElement('span');score.textContent=pct(v);row.append(a,track,score);return row;}));$('comparison').textContent=blank?'Both classifiers use the same input.':'Linear predicts '+argmax(infer(pixels,W.linear))+' · Neural predicts '+argmax(infer(pixels,W.neural));$('status').textContent=sample?'Actual label: '+sample.label+' — '+(pred===sample.label?'correct prediction':'misclassified'):blank?'':(inputMode==='edited'?'Custom pixel input':inputMode==='image'?'Local image input':'Freehand mode')+': model scores are not validated handwriting accuracy.';}
function pos(e){const r=canvas.getBoundingClientRect();return [(e.clientX-r.left)*280/r.width,(e.clientY-r.top)*280/r.height];}
canvas.addEventListener('pointerdown',e=>{if(!ready||drawing||e.button!==0)return;cancelImage();if(inputMode!=='freehand')clear();sample=null;drawing=true;pointerId=e.pointerId;canvas.setPointerCapture(e.pointerId);$('prompt').hidden=true;const [x,y]=pos(e);ctx.strokeStyle='#fff';ctx.fillStyle='#fff';ctx.lineWidth=25;ctx.lineCap='round';ctx.lineJoin='round';ctx.beginPath();ctx.arc(x,y,12.5,0,Math.PI*2);ctx.fill();ctx.beginPath();ctx.moveTo(x,y);updateInk();});
canvas.addEventListener('pointermove',e=>{if(!ready||!drawing||e.pointerId!==pointerId)return;const [x,y]=pos(e);ctx.lineTo(x,y);ctx.stroke();ctx.beginPath();ctx.moveTo(x,y);updateInk();});
for(const kind of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(kind,e=>{if(!ready||!drawing||e.pointerId!==pointerId)return;drawing=false;pointerId=null;updateInk();});
function updateInk(){pixels=normalizeInk(ctx.getImageData(0,0,280,280).data,280,280);render();}
function refreshEditor(){Array.from($('editGrid').children).forEach((b,i)=>{const v=pixels[i];const shade=Math.round(255*(1-v/16));b.style.background='rgb('+shade+','+shade+','+shade+')';b.setAttribute('aria-label','Row '+(Math.floor(i/8)+1)+', column '+(i%8+1)+', ink '+Math.round(v/16*100)+' percent');});}
function setupEditor(){for(let i=0;i<64;i++){let b=document.createElement('button');b.type='button';b.tabIndex=i===0?0:-1;b.addEventListener('focus',()=>{for(const x of $('editGrid').children)x.tabIndex=x===b?0:-1;});b.onclick=()=>{cancelImage();stopDrawing();sample=null;inputMode='edited';pixels[i]=pixels[i]<4?8:pixels[i]<12?16:0;paintPad();$('prompt').hidden=true;$('origin').textContent='CUSTOM PIXELS';render();};b.onkeydown=e=>{let j=i;if(e.key==='ArrowLeft'&&i%8)j--;else if(e.key==='ArrowRight'&&i%8<7)j++;else if(e.key==='ArrowUp'&&i>=8)j-=8;else if(e.key==='ArrowDown'&&i<56)j+=8;else if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key))return;e.preventDefault();$('editGrid').children[j].focus();};$('editGrid').append(b);} }
function renderReport(){ $('digitCaption').textContent=label(model)+' / held-out images'; $('digitMetrics').replaceChildren(...classMetrics(E.models[model].confusion).map(({digit,support,precision,recall})=>{let row=document.createElement('tr');[digit,support,precision===null?'N/A':pct(precision),recall===null?'N/A':pct(recall)].forEach((value,i)=>{let el=document.createElement(i===0?'th':'td');if(i===0)el.scope='row';el.textContent=value;row.append(el);});return row;}));}
function renderMatrix(){renderReport();const m=E.models[model].confusion,grid=document.createElement('div');grid.className='matrix';for(let a=-1;a<10;a++)for(let b=-1;b<10;b++){if(a<0||b<0){let n=document.createElement('span');n.className='axis';n.textContent=a<0?b<0?'':b:a;grid.append(n);continue;}const n=document.createElement('button'),v=m[a][b];n.className='cell';n.textContent=v;n.setAttribute('aria-label','Actual '+a+', predicted '+b+': '+v+' samples');n.setAttribute('aria-pressed',String(cell?.[0]===a&&cell?.[1]===b));n.style.background=a===b?'rgba(52,77,64,'+(.08+v/50)+')':'rgba(200,65,25,'+(.06+Math.min(1,v/5)*.65)+')';n.style.color=a===b&&v>24?'white':'#292d29';n.onclick=()=>{cell=[a,b];page=0;$('filter').value='all';renderMatrix();renderGallery();$('matrix').querySelector('[aria-pressed=true]')?.focus();};grid.append(n);} $('matrix').replaceChildren(grid);}
function renderGallery(){const mode=$('filter').value;const all=E.samples.filter(s=>{let pr=argmax(s[model]);return (!cell||(s.label===cell[0]&&pr===cell[1]))&&(mode==='all'||mode==='wrong'&&pr!==s.label||mode==='disagree'&&argmax(s.linear)!==argmax(s.neural));});const count=all.length;page=Math.min(page,Math.max(0,Math.ceil(count/12)-1));$('galleryCount').textContent=count+' examples'+(cell?' · actual '+cell[0]+' → predicted '+cell[1]:'')+'. Select an image to inspect it.';const nodes=all.slice(page*12,page*12+12).map(s=>{let b=document.createElement('button');b.className='sample'+(argmax(s[model])!==s.label?' wrong':'');let c=document.createElement('canvas');c.width=c.height=48;pixelCanvas(c,s.pixels,6);let txt=document.createElement('span');txt.textContent=s.label+' → '+argmax(s[model]);b.setAttribute('aria-label','Sample '+s.id+', actual '+s.label+', predicted '+argmax(s[model]));b.append(c,txt);b.onclick=()=>{showSample(s);$('studio').focus({preventScroll:true});$('studio').scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth'});};return b;});$('gallery').replaceChildren(...nodes);$('page').textContent=count? (page+1)+' / '+Math.ceil(count/12):'0 / 0';$('prev').disabled=page===0;$('next').disabled=(page+1)*12>=count;}
async function init(){[W,E]=await Promise.all(['model','evaluation'].map(n=>fetch('assets/'+n+'.json').then(r=>{if(!r.ok)throw new Error('Asset unavailable');return r.json();})));$('linearAcc').textContent=pct(E.models.linear.accuracy);$('neuralAcc').textContent=pct(E.models.neural.accuracy);for(const k of ['linear','neural']){let tr=document.createElement('tr');for(const v of [label(k),pct(E.models[k].accuracy),E.models[k].macroF1.toFixed(3),E.models[k].logLoss.toFixed(3)]){let td=document.createElement('td');td.textContent=v;tr.append(td);}$('metrics').append(tr);}document.querySelectorAll('[data-model]').forEach(b=>b.onclick=()=>{model=b.dataset.model;document.querySelectorAll('[data-model]').forEach(x=>{x.classList.toggle('selected',x===b);x.setAttribute('aria-pressed',String(x===b));});cell=null;page=0;render();renderMatrix();renderGallery();});$('clear').onclick=clear;$('random').onclick=()=>showSample(E.samples[Math.floor(Math.random()*E.samples.length)]);$('resetFilter').onclick=()=>{cell=null;page=0;$('filter').value='all';renderMatrix();renderGallery();};$('filter').onchange=()=>{cell=null;page=0;renderMatrix();renderGallery();};$('prev').onclick=()=>{page--;renderGallery();};$('next').onclick=()=>{page++;renderGallery();};setupEditor();ready=true;canvas.setAttribute('aria-disabled','false');document.querySelectorAll('#clear,#random,#resetFilter,#filter,#local-image,[data-model]').forEach(el=>el.disabled=false);clear();renderMatrix();renderGallery();}
init().catch(e=>{$('status').textContent='Could not initialize: '+e.message;});

function renderOcclusion(){
 if(!$('occlusion').open||!ready)return;
 const grid=$('occlusionGrid');
 if(pixels.every(v=>v<.01)){grid.replaceChildren();$('occlusionSummary').textContent='Draw or choose a labeled sample to inspect.';return;}
 const {target,baseScore,deltas}=occlusionSensitivity(pixels,W[model]);
 const actualMax=Math.max(...deltas.map(Math.abs)),max=Math.max(.001,actualMax);
 $('occlusionSummary').textContent=label(model)+' / target '+target+' / original score '+pct(baseScore)+'. Strongest absolute change: '+(actualMax*100).toFixed(1)+' percentage points.';
 grid.replaceChildren(...deltas.map((d,i)=>{
   const el=document.createElement('span');el.className='occlusion-tile';
   el.style.background=d>=0?'rgba(186,70,30,'+(.04+.9*d/max)+')':'rgba(48,111,103,'+(.04+.9*-d/max)+')';
   el.title='Row '+(Math.floor(i/8)+1)+', column '+(i%8+1)+': '+(d*100).toFixed(2)+' percentage point score decrease';
   el.textContent=(d*100).toFixed(1);
   return el;
 }));
}
$('occlusion').addEventListener('toggle',renderOcclusion);

$('local-image').addEventListener('change',async e=>{
 const file=e.target.files[0];e.target.value='';if(!file||!ready)return;
 const token=++imageRevision,polarity=$('ink-polarity').value;let bitmap;
 $('image-status').textContent='Reading local image…';
 try{
  if(!['image/png','image/jpeg','image/webp'].includes(file.type)||file.size>2*1024*1024)throw Error('Choose a PNG, JPEG or WebP image no larger than 2 MB.');
  bitmap=await createImageBitmap(file);
  if(token!==imageRevision)return;
  if(bitmap.width*bitmap.height>16000000)throw Error('Image dimensions are too large. Resize to under 16 megapixels.');
  // Analyze the actual image perimeter, not artificial letterbox padding.
  const scale=280/Math.max(bitmap.width,bitmap.height),w=Math.max(1,Math.round(bitmap.width*scale)),h=Math.max(1,Math.round(bitmap.height*scale));
  const tmp=document.createElement('canvas');tmp.width=w;tmp.height=h;let c=tmp.getContext('2d',{willReadFrequently:true});
  c.fillStyle=polarity==='dark'?'#fff':'#000';c.fillRect(0,0,w,h);
  c.drawImage(bitmap,0,0,w,h);
  const ink=imageToInk(c.getImageData(0,0,w,h).data,w,h,polarity),next=normalizeInk(ink,w,h);
  if(!next.some(x=>x>=.01))throw Error('No visible digit ink found. Check the polarity or choose another image.');
  if(token!==imageRevision)return;
  stopDrawing();sample=null;pixels=next;inputMode='image';paintPad();$('prompt').hidden=true;$('origin').textContent='LOCAL IMAGE';render();
  $('image-status').textContent='Image analyzed locally. Scores are not validated photo recognition accuracy.';
 }catch(err){if(token===imageRevision)$('image-status').textContent=err.message||'Unable to decode image.';}
 finally{bitmap?.close();}
});

$('ink-polarity').addEventListener('change',()=>{if($('image-status').textContent==='Reading local image…')cancelImage();});
