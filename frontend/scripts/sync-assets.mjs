import {copyFile,mkdir,readdir,readFile,writeFile} from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const localTraining=path.resolve(root,'../runs/waste_yolov8n_seed42/browser_model');
// Local training artifacts are optional: a clean Git clone uses the bundled export.
const source=existsSync(path.join(localTraining,'waste.onnx'))?localTraining:path.join(root,'public/models');
const expectedSha='a366c938befdf150d5251775473096135de6bd8d85ded3d0d1a78f980486dee4';
const metadata=JSON.parse(await readFile(path.join(source,'model_metadata.json'),'utf8'));
const model=await readFile(path.join(source,'waste.onnx'));
if(metadata.sha256!==expectedSha||createHash('sha256').update(model).digest('hex')!==expectedSha)throw Error('Model checksum mismatch');
const models=path.join(root,'public/models');
await mkdir(models,{recursive:true});
if(path.resolve(source)!==path.resolve(models)){
 await writeFile(path.join(models,'waste.onnx'),model);
 await copyFile(path.join(source,'model_metadata.json'),path.join(models,'model_metadata.json'));
}
await mkdir(path.join(root,'public/ort'),{recursive:true});
const ort=path.join(root,'node_modules/onnxruntime-web/dist');
for(const file of await readdir(ort))if(/^ort-wasm.*\.(wasm|mjs)$/.test(file))await copyFile(path.join(ort,file),path.join(root,'public/ort',file));
const sample=path.join(root,'public/samples/taco_000000.jpg');
const localSample=path.resolve(root,'../datasets/taco_waste/images/val/taco_000000.jpg');
await mkdir(path.dirname(sample),{recursive:true});
if(existsSync(localSample))await copyFile(localSample,sample);
else if(!existsSync(sample))throw Error('Bundled TACO sample is missing');
console.log('Verified trained ONNX and sample; copied matching ORT assets. Training folders are optional.');
