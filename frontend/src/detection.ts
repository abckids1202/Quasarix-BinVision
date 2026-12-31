export type Geometry={width:number;height:number;left:number;top:number;scaledWidth:number;scaledHeight:number};
export type Box={x1:number;y1:number;x2:number;y2:number;score:number};
export function letterbox(width:number,height:number):Geometry {
 if(width<=0||height<=0) throw Error('Invalid frame dimensions');
 const scale=Math.min(640/width,640/height);
 const scaledWidth=Math.round(width*scale),scaledHeight=Math.round(height*scale);
 return {width,height,scaledWidth,scaledHeight,left:Math.floor((640-scaledWidth)/2),top:Math.floor((640-scaledHeight)/2)};
}
export function iou(a:Box,b:Box){
 const intersection=Math.max(0,Math.min(a.x2,b.x2)-Math.max(a.x1,b.x1))*Math.max(0,Math.min(a.y2,b.y2)-Math.max(a.y1,b.y1));
 const union=(a.x2-a.x1)*(a.y2-a.y1)+(b.x2-b.x1)*(b.y2-b.y1)-intersection;
 return union>0?intersection/union:0;
}
export function decode(data:Float32Array,dims:readonly number[],g:Geometry):Box[]{
 if(dims.length!==3||dims[0]!==1||dims[1]!==5||dims[2]!==8400) throw Error('Unexpected model output shape');
 const n=dims[2],candidates:Box[]=[];
 for(let i=0;i<n;i++){
  const score=data[4*n+i],cx=data[i],cy=data[n+i],w=data[2*n+i],h=data[3*n+i];
  if(score<.05||score>1||![score,cx,cy,w,h].every(Number.isFinite)||w<=0||h<=0)continue;
  candidates.push({x1:cx-w/2,y1:cy-h/2,x2:cx+w/2,y2:cy+h/2,score});
 }
 candidates.sort((a,b)=>b.score-a.score);
 const kept:Box[]=[];
 for(const box of candidates.slice(0,1000)){
  if(kept.every(other=>iou(box,other)<=.45))kept.push(box);
  if(kept.length>=100)break;
 }
 const clip=(v:number,max:number)=>Math.max(0,Math.min(v,max));
 return kept.map(b=>({score:b.score,x1:clip((b.x1-g.left)*g.width/g.scaledWidth,g.width),x2:clip((b.x2-g.left)*g.width/g.scaledWidth,g.width),y1:clip((b.y1-g.top)*g.height/g.scaledHeight,g.height),y2:clip((b.y2-g.top)*g.height/g.scaledHeight,g.height)})).filter(b=>b.x2>b.x1&&b.y2>b.y1);
}
export function prepare(source:CanvasImageSource,g:Geometry,canvas:HTMLCanvasElement){
 canvas.width=640;canvas.height=640;
 const ctx=canvas.getContext('2d',{willReadFrequently:true})!;
 ctx.fillStyle='rgb(114,114,114)';ctx.fillRect(0,0,640,640);
 ctx.drawImage(source,g.left,g.top,g.scaledWidth,g.scaledHeight);
 const rgba=ctx.getImageData(0,0,640,640).data,pixels=640*640,tensor=new Float32Array(pixels*3);
 for(let i=0;i<pixels;i++){tensor[i]=rgba[i*4]/255;tensor[pixels+i]=rgba[i*4+1]/255;tensor[2*pixels+i]=rgba[i*4+2]/255;}
 return tensor;
}
