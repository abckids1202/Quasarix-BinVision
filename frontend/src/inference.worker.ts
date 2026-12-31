import * as ort from 'onnxruntime-web/webgpu';
import {decode,type Geometry} from './detection';
let session:ort.InferenceSession|undefined;
let busy=false;
self.onmessage=async(event:MessageEvent)=>{
 const message=event.data;
 try{
  if(message.type==='init'){
   ort.env.wasm.numThreads=1;
   ort.env.wasm.proxy=false;
   ort.env.wasm.wasmPaths=message.base+'ort/';
   const [modelResponse,metadataResponse]=await Promise.all([fetch(message.base+'models/waste.onnx'),fetch(message.base+'models/model_metadata.json')]);
   if(!modelResponse.ok||!metadataResponse.ok)throw Error('Model files could not be loaded.');
   const [model,metadata]=await Promise.all([modelResponse.arrayBuffer(),metadataResponse.json()]);
   const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',model)),b=>b.toString(16).padStart(2,'0')).join('');
   if(digest!==metadata.sha256)throw Error('Model checksum mismatch.');
   let backend='WASM';
   if('gpu' in navigator){try{session=await ort.InferenceSession.create(model,{executionProviders:['webgpu']});backend='WebGPU';}catch{session=undefined;}}
   if(!session)session=await ort.InferenceSession.create(model,{executionProviders:['wasm']});
   if(session.inputNames[0]!=='images'||session.outputNames[0]!=='output0')throw Error('Unsupported model interface.');
   self.postMessage({type:'ready',backend});
  }else if(message.type==='frame'&&session&&!busy){
   busy=true;
   const start=performance.now();
   const input=new ort.Tensor('float32',new Float32Array(message.buffer),[1,3,640,640]);
   const outputs=await session.run({images:input});
   const output=outputs.output0;
   const boxes=decode(output.data as Float32Array,output.dims,message.geometry as Geometry);
   input.dispose();for(const tensor of Object.values(outputs))tensor.dispose();
   self.postMessage({type:'result',id:message.id,boxes,geometry:message.geometry,ms:performance.now()-start});
  }
 }catch(error){self.postMessage({type:'error',id:message.id,message:error instanceof Error?error.message:String(error)});}
 finally{busy=false;}
};
