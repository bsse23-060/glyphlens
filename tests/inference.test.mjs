import test from 'node:test';import assert from 'node:assert/strict';import fs from 'node:fs';import {infer, argmax, normalizeInk, classMetrics, occlusionSensitivity} from '../inference.mjs';
const W=JSON.parse(fs.readFileSync(new URL('../assets/model.json',import.meta.url))),E=JSON.parse(fs.readFileSync(new URL('../assets/evaluation.json',import.meta.url)));
test('both exported models reproduce all 450 held-out Python probabilities',()=>{for(const m of ['linear','neural'])for(const s of E.samples){let p=infer(s.pixels,W[m]);assert.ok(Math.abs(p.reduce((a,b)=>a+b,0)-1)<1e-12);assert.equal(argmax(p),argmax(s[m]));p.forEach((v,i)=>assert.ok(Math.abs(v-s[m][i])<1e-7));}});
test('metrics and confusion are exact recomputations',()=>{for(const k of ['linear','neural']){let matrix=Array.from({length:10},()=>Array(10).fill(0));for(const s of E.samples)matrix[s.label][argmax(infer(s.pixels,W[k]))]++;assert.deepEqual(matrix,E.models[k].confusion);assert.equal(matrix.reduce((sum,row,i)=>sum+row[i],0)/450,E.models[k].accuracy);}});
test('empty drawing and translated stroke',()=>{let a=new Uint8ClampedArray(32*32*4),b=a.slice();assert.deepEqual(normalizeInk(a,32,32),Array(64).fill(0));for(let y=2;y<12;y++)for(let x=3;x<5;x++){a[(y*32+x)*4]=255;b[((y+8)*32+x+6)*4]=255;}assert.deepEqual(normalizeInk(a,32,32),normalizeInk(b,32,32));});
test('invalid inputs rejected',()=>{assert.throws(()=>infer([1],W.linear));assert.throws(()=>infer(Array(64).fill(17),W.linear));});

test('class metrics handle absent predictions and absent actual classes',()=>{
 const result=classMetrics([[2,1,0],[0,0,0],[0,1,0]]);
 assert.deepEqual(result,[{digit:0,support:3,precision:1,recall:2/3},{digit:1,support:0,precision:0,recall:null},{digit:2,support:1,precision:null,recall:0}]);
});
test('per-digit metrics match held-out predictions for both models',()=>{
 for(const m of ['linear','neural']){
  const metrics=classMetrics(E.models[m].confusion);
  assert.equal(metrics.reduce((n,x)=>n+x.support,0),450);
  for(const {digit,support,precision,recall} of metrics){
   const actual=E.samples.filter(s=>s.label===digit),predicted=E.samples.filter(s=>argmax(s[m])===digit),correct=actual.filter(s=>argmax(s[m])===digit).length;
   assert.equal(support,actual.length);assert.equal(precision,correct/predicted.length);assert.equal(recall,correct/actual.length);
  }
 }
});

test('occlusion fixes original top class, leaves input intact and matches direct rescoring',()=>{
 const pixels=E.samples[0].pixels.slice(),before=pixels.slice();
 for(const k of ['linear','neural']){
  const r=occlusionSensitivity(pixels,W[k]),p=infer(pixels,W[k]);assert.equal(r.target,argmax(p));assert.equal(r.baseScore,p[r.target]);assert.equal(r.deltas.length,64);
  for(let i=0;i<64;i++){const q=pixels.slice();q[i]=0;assert.ok(Math.abs(r.deltas[i]-(p[r.target]-infer(q,W[k])[r.target]))<1e-12);}
 }
 assert.deepEqual(pixels,before);
});

test('local images handle both ink polarities and transparent pixels',async()=>{
 const {imageToInk,normalizeInk}=await import('../inference.mjs');
 for(const polarity of ['dark','light']){
  const bg=polarity==='dark'?255:0,fg=255-bg,data=new Uint8ClampedArray(32*32*4);
  for(let y=0;y<32;y++)for(let x=0;x<32;x++){
   const v=x>=14&&x<18&&y>=6&&y<26?fg:bg;data.set([v,v,v,255],(y*32+x)*4);
  }
  const pixels=normalizeInk(imageToInk(data,32,32,polarity),32,32);
  assert.ok(pixels.some(x=>x>8));
  assert.ok(pixels.filter(x=>x>8).length<20);
  assert.deepEqual(normalizeInk(imageToInk(new Uint8ClampedArray(32*32*4),32,32,polarity),32,32),Array(64).fill(0));
 }
});
