import {useCallback,useEffect,useRef,useState} from 'react';
import {letterbox,prepare,type Box,type Geometry} from './detection';
type Mode='off'|'opening'|'live'|'sample';
const cameraIcon=<svg viewBox="0 0 64 48" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M23 8l4-6h12l4 6h12a6 6 0 016 6v26a6 6 0 01-6 6H9a6 6 0 01-6-6V14a6 6 0 016-6z"/><circle cx="32" cy="26" r="11"/></svg>;
export default function App(){
 const video=useRef<HTMLVideoElement>(null),image=useRef<HTMLImageElement>(null),overlay=useRef<HTMLCanvasElement>(null),stage=useRef<HTMLDivElement>(null);
 const worker=useRef<Worker|null>(null),stream=useRef<MediaStream|null>(null),generation=useRef(0),modeRef=useRef<Mode>('off'),busy=useRef(false),timer=useRef(0),thresholdRef=useRef(.25);
 const last=useRef<{boxes:Box[];geometry:Geometry}|null>(null),preprocess=useRef(document.createElement('canvas'));
 const [mode,setMode]=useState<Mode>('off'),[model,setModel]=useState<'loading'|'ready'|'error'>('loading'),[backend,setBackend]=useState(''),[error,setError]=useState(''),[threshold,setThreshold]=useState(25),[boxes,setBoxes]=useState<Box[]>([]),[latency,setLatency]=useState<number|null>(null),[revision,setRevision]=useState(0),[processed,setProcessed]=useState(false);
 const changeMode=useCallback((next:Mode)=>{modeRef.current=next;setMode(next);},[]);
 const draw=useCallback(()=>{
  const canvas=overlay.current,container=stage.current;if(!canvas||!container)return;
  const {width,height}=container.getBoundingClientRect(),dpr=Math.min(window.devicePixelRatio||1,2);
  canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);
  const ctx=canvas.getContext('2d')!;ctx.scale(dpr,dpr);ctx.clearRect(0,0,width,height);
  if(!last.current)return;
  const {geometry:g}=last.current,scale=Math.min(width/g.width,height/g.height),left=(width-g.width*scale)/2,top=(height-g.height*scale)/2;
  ctx.font='600 14px Arial';ctx.lineWidth=2;ctx.strokeStyle='#4c83ff';
  const badge=container.querySelector('.view-label')?.getBoundingClientRect();
  const containerRect=container.getBoundingClientRect();
  const occupied=badge?[{x:badge.left-containerRect.left,y:badge.top-containerRect.top,w:badge.width,h:badge.height}]:[];
  for(const b of last.current.boxes.filter(b=>b.score>=thresholdRef.current)){
   const x=left+b.x1*scale,y=top+b.y1*scale,w=(b.x2-b.x1)*scale,h=(b.y2-b.y1)*scale;
   ctx.strokeRect(x,y,w,h);
   const label=`waste ${Math.round(b.score*100)}%`,labelWidth=ctx.measureText(label).width+14,labelX=Math.max(0,Math.min(x,width-labelWidth));
   let labelY=Math.max(0,y-25);
   while(labelY+25<height&&occupied.some(r=>labelX<r.x+r.w&&labelX+labelWidth>r.x&&labelY<r.y+r.h&&labelY+25>r.y))labelY+=26;
   labelY=Math.min(labelY,height-25);occupied.push({x:labelX,y:labelY,w:labelWidth,h:25});
   ctx.fillStyle='#002fa7';ctx.fillRect(labelX,labelY,labelWidth,25);ctx.fillStyle='#fff';ctx.fillText(label,labelX+7,labelY+17);
  }
 },[]);
 const clear=useCallback(()=>{last.current=null;setBoxes([]);setLatency(null);setProcessed(false);draw();},[draw]);
 const stop=useCallback(()=>{
  generation.current++;window.clearTimeout(timer.current);
  stream.current?.getTracks().forEach(track=>track.stop());stream.current=null;
  if(video.current){video.current.pause();video.current.srcObject=null;}
  changeMode('off');clear();
 },[changeMode,clear]);
 const submit=useCallback(()=>{
  if(busy.current||!worker.current)return;
  const source=modeRef.current==='live'?video.current:modeRef.current==='sample'?image.current:null;
  const width=source instanceof HTMLVideoElement?source.videoWidth:source instanceof HTMLImageElement?source.naturalWidth:0;
  const height=source instanceof HTMLVideoElement?source.videoHeight:source instanceof HTMLImageElement?source.naturalHeight:0;
  if(!source||!width||!height)return;
  try{const geometry=letterbox(width,height),tensor=prepare(source,geometry,preprocess.current);busy.current=true;worker.current.postMessage({type:'frame',id:generation.current,geometry,buffer:tensor.buffer},[tensor.buffer]);}
  catch(e){setError(e instanceof Error?e.message:'Could not process this frame.');stop();}
 },[stop]);
 const submitRef=useRef(submit);submitRef.current=submit;
 useEffect(()=>{
  setModel('loading');setError('');busy.current=false;
  const instance=new Worker(new URL('./inference.worker.ts',import.meta.url),{type:'module'});worker.current=instance;
  instance.onmessage=event=>{
   const m=event.data;
   if(m.type==='ready'){setModel('ready');setBackend(m.backend);return;}
   busy.current=false;
   if(m.type==='error'){
    if(m.id===undefined){setModel('error');setError(`Detector unavailable: ${m.message}`);}
    else if(m.id===generation.current){stop();setError(`Detection stopped: ${m.message}`);}
   }else if(m.type==='result'&&m.id===generation.current&&modeRef.current!=='off'){
    last.current={boxes:m.boxes,geometry:m.geometry};setBoxes(m.boxes);setLatency(m.ms);setProcessed(true);draw();
   }
   if(modeRef.current==='live')timer.current=window.setTimeout(()=>submitRef.current(),80);
   else if(modeRef.current==='sample'&&m.id!==generation.current)submitRef.current();
  };
  instance.onerror=()=>{setModel('error');stop();setError('Detector could not start. Reload or retry the model.');};
  instance.postMessage({type:'init',base:new URL(import.meta.env.BASE_URL,window.location.href).href});
  return()=>{stop();instance.terminate();worker.current=null;};
 },[revision,draw,stop]);
 useEffect(()=>{
  const resize=new ResizeObserver(draw);if(stage.current)resize.observe(stage.current);
  const hide=()=>{if(document.hidden&&modeRef.current!=='off')stop();};
  document.addEventListener('visibilitychange',hide);window.addEventListener('pagehide',stop);
  return()=>{resize.disconnect();document.removeEventListener('visibilitychange',hide);window.removeEventListener('pagehide',stop);};
 },[draw,stop]);
 async function start(){
  stop();setError('');
  if(!window.isSecureContext||!navigator.mediaDevices?.getUserMedia){setError('Camera access needs HTTPS or localhost. Open this site over HTTPS on your phone.');return;}
  const id=generation.current;changeMode('opening');
  try{
   const media=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},width:{ideal:1280},height:{ideal:720}}});
   if(id!==generation.current){media.getTracks().forEach(track=>track.stop());return;}
   stream.current=media;const element=video.current!;element.srcObject=media;
   await element.play();
   if(id!==generation.current){media.getTracks().forEach(track=>track.stop());return;}
   media.getVideoTracks().forEach(track=>track.addEventListener('ended',()=>{if(id===generation.current){stop();setError('Camera disconnected. Start it again to continue.');}},{once:true}));
   changeMode('live');submitRef.current();
  }catch(e){
   if(id!==generation.current)return;stop();
   const name=e instanceof DOMException?e.name:'';
   setError(name==='NotAllowedError'?'Camera permission was denied. Allow camera access in your browser, then try again.':name==='NotFoundError'?'No camera found. Connect a camera or try the sample image.':name==='NotReadableError'?'The camera is busy. Close other apps using it and try again.':'Could not start the camera. Try again or use the sample image.');
  }
 }
 function sample(){stop();setError('');changeMode('sample');if(image.current?.complete)submitRef.current();}
 const visible=boxes.filter(b=>b.score>=threshold/100),active=mode==='live'||mode==='sample';
 const status=active?(processed?(visible.length?'Waste detected':'No waste detected'):'Scanning…'):mode==='opening'?'Opening camera…':model==='loading'?'Loading detector…':model==='error'?'Detector unavailable':'Ready to scan';
 return <div className="shell">
  <header><a className="brand" href="./" aria-label="BinVision AI home">BinVision <span>AI</span></a><span className="header-note">On-device detection</span></header>
  <main><div className="intro"><h1>Live waste detection</h1><p>Point your camera at waste to detect it in real time.</p></div>
  <div className="workspace"><section className="viewer" aria-label="Detection preview">
   <div ref={stage} className="stage" data-mode={mode}>
    <video ref={video} playsInline muted autoPlay hidden={mode!=='live'}/>
    <img ref={image} src={`${import.meta.env.BASE_URL}samples/taco_000000.jpg`} alt="TACO validation sample: a glass bottle on a table" hidden={mode!=='sample'} onLoad={()=>{if(modeRef.current==='sample')submitRef.current();}}/>
    <canvas ref={overlay} className="overlay" aria-label={`${visible.length} waste bounding boxes`}/>
    <span className="view-label">{mode==='live'?'LIVE CAMERA':mode==='sample'?'TACO SAMPLE IMAGE':mode==='opening'?'OPENING CAMERA':'CAMERA OFF'}</span>
    {!active&&<div className="idle">{cameraIcon}<h2>{mode==='opening'?'Opening camera…':'Camera is off'}</h2><p>{mode==='opening'?'Allow camera access in your browser.':'Start your camera or try a sample below.'}</p></div>}
   </div>
   <div className="sample-row"><button className="sample-button" onClick={mode==='sample'?stop:sample} disabled={model!=='ready'||mode==='opening'}>{mode==='sample'?'Clear sample':'Try a sample'}</button><span>TACO sample image</span></div>
  </section>
  <aside><h2>Camera controls</h2><div className="camera-buttons"><button className="primary" onClick={start} disabled={model!=='ready'||mode==='live'||mode==='opening'}>{mode==='opening'?'Opening camera…':'Start camera'}</button><button onClick={stop} disabled={mode==='off'}>Stop camera</button></div>
   <div className="filter"><label htmlFor="confidence">Confidence threshold <strong>{threshold}%</strong></label><input id="confidence" type="range" min="5" max="95" step="5" value={threshold} onChange={e=>{const value=Number(e.target.value);setThreshold(value);thresholdRef.current=value/100;draw();}}/><p>Only show detections above this score.</p></div>
   <div className={`status ${visible.length&&active?'detected':''}`} role="status" aria-live="polite"><h3>{status}</h3>{active&&processed&&<p>{visible.length} {visible.length===1?'object':'objects'}{visible.length>0?` · highest confidence ${Math.round(visible[0].score*100)}%`:''}</p>}</div>
   <p className="privacy">No camera frames leave your device.</p>
   {error&&<div className="error" role="alert"><p>{error}</p>{model==='error'&&<button onClick={()=>{stop();setRevision(v=>v+1);}}>Retry detector</button>}</div>}
   <p className="runtime">{model==='ready'?`Detector ready · ${backend}`:model==='loading'?'Loading 12.2 MB model…':'Model not ready'}{active&&latency!==null?<><br/>{Math.round(latency)} ms / inference</>:null}</p>
  </aside></div>
  </main><footer><span>Model YOLOv8n · waste</span><span>Browser inference · ONNX</span></footer>
 </div>;
}

