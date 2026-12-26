export function infer(pixels,layers){
 if(pixels.length!==64||pixels.some(x=>!Number.isFinite(x)||x<0||x>16))throw new Error("Expected 64 pixels in [0,16]");
 let a=pixels.map(x=>x/16);
 layers.forEach(({w,b},i)=>{a=b.map((bias,j)=>bias+a.reduce((sum,v,k)=>sum+v*w[k][j],0));if(i<layers.length-1)a=a.map(v=>Math.max(0,v));});
 const m=Math.max(...a),e=a.map(v=>Math.exp(v-m)),s=e.reduce((a,b)=>a+b,0);return e.map(v=>v/s);
}
export const argmax=p=>p.reduce((best,v,i)=>v>p[best]?i:best,0);
export function normalizeInk(data,width,height){
 if(data.length!==width*height*4)throw new Error("Unexpected image data");
 let x0=width,y0=height,x1=-1,y1=-1;
 for(let y=0;y<height;y++)for(let x=0;x<width;x++)if(data[(y*width+x)*4]>10){x0=Math.min(x,x0);x1=Math.max(x,x1);y0=Math.min(y,y0);y1=Math.max(y,y1);}
 if(x1<x0)return Array(64).fill(0);
 const bw=x1-x0+1,bh=y1-y0+1,s=7/Math.max(bw,bh),ox=(8-bw*s)/2,oy=(8-bh*s)/2;
 const out=Array(64).fill(0),n=12;
 // Supersample within each output cell; maintain aspect ratio.
 for(let y=0;y<8;y++)for(let x=0;x<8;x++){let sum=0;for(let j=0;j<n;j++)for(let i=0;i<n;i++){let xx=Math.floor(x0+(x+(i+.5)/n-ox)/s),yy=Math.floor(y0+(y+(j+.5)/n-oy)/s);if(xx>=x0&&xx<=x1&&yy>=y0&&yy<=y1)sum+=data[(yy*width+xx)*4]/255;}out[y*8+x]=16*sum/(n*n);}
 return out;
}


// Matrix rows are true classes; columns are predicted classes.
export function classMetrics(matrix){
 return matrix.map((row,digit)=>{
  const support=row.reduce((a,b)=>a+b,0), predicted=matrix.reduce((sum,r)=>sum+r[digit],0),tp=row[digit];
  return {digit,support,precision:predicted?tp/predicted:null,recall:support?tp/support:null};
 });
}

// Local perturbation test: erase a single input pixel, keep the target class fixed.
export function occlusionSensitivity(pixels,layers){
 const p=infer(pixels,layers),target=argmax(p),baseScore=p[target];
 return {target,baseScore,deltas:pixels.map((v,i)=>{
   if(v===0)return 0;
   const changed=pixels.slice();changed[i]=0;
   return baseScore-infer(changed,layers)[target];
 })};
}

// Input RGBA -> white ink on black. Flatten transparency against the selected
// background and estimate its luminance from the perimeter median.
export function imageToInk(data,width,height,polarity='dark'){
 if(!Number.isInteger(width)||!Number.isInteger(height)||width<1||height<1||data.length!==width*height*4||!['dark','light'].includes(polarity))throw Error('Invalid image data');
 const bg=polarity==='dark'?255:0,light=new Float64Array(width*height),border=[];
 for(let i=0;i<light.length;i++){
  const k=i*4,a=data[k+3]/255;
  light[i]=(0.2126*data[k]+0.7152*data[k+1]+0.0722*data[k+2])*a+bg*(1-a);
  const x=i%width,y=Math.floor(i/width);
  if(x===0||x===width-1||y===0||y===height-1)border.push(light[i]);
 }
 border.sort((a,b)=>a-b);const level=border[Math.floor(border.length/2)],out=new Uint8ClampedArray(data.length);
 for(let i=0;i<light.length;i++){const delta=polarity==='dark'?level-light[i]:light[i]-level,range=polarity==='dark'?level:255-level;
  const value=delta<12||range<12?0:255*delta/range;out.set([value,value,value,255],i*4);}
 return out;
}
