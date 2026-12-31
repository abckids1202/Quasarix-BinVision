import {chromium,expect} from '@playwright/test';
import {mkdir,writeFile} from 'node:fs/promises';
import path from 'node:path';
const base=process.env.BINVISION_TEST_URL||'http://localhost:4173/';
const out=path.resolve(process.env.BINVISION_QA_DIR||'../work/frontend-qa');
await mkdir(out,{recursive:true});
const browser=await chromium.launch({headless:true,args:['--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream']});
const results=[],errors=[],warnings=[],external=[];
const context=await browser.newContext({viewport:{width:1440,height:900},permissions:['camera']});
const page=await context.newPage();
page.on('pageerror',e=>errors.push(e.message));
page.on('console',m=>{if(m.type()==='error'){if(/\[W:onnxruntime:Default, cpuid_info.cc:91 LogEarlyWarning\] Unknown CPU vendor/.test(m.text()))warnings.push(m.text());else errors.push(m.text());}if(m.type()==='warning')warnings.push(m.text());});
page.on('request',request=>{if(!new URL(request.url()).origin.startsWith(new URL(base).origin)&&!request.url().startsWith('blob:'))external.push(request.url());});
async function check(name,action){await action();results.push({name,status:'PASS'});console.log('PASS',name);}
try{
 await page.addInitScript(()=>{window.qaInferenceResults=0;const NativeWorker=window.Worker;window.Worker=class extends NativeWorker{constructor(...args){super(...args);this.addEventListener('message',event=>{if(event.data.type==='result')window.qaInferenceResults++;});}};});
 await page.goto(base);
 await check('production identity, meaningful content, model ready',async()=>{await expect(page).toHaveTitle(/BinVision AI/);await expect(page.getByRole('heading',{name:'Live waste detection'})).toBeVisible();await expect(page.getByRole('button',{name:'Start camera',exact:true})).toBeEnabled({timeout:90000});});
 await page.screenshot({path:path.join(out,'desktop-idle.png')});
 await check('real ONNX sample inference produces scored boxes',async()=>{await page.getByRole('button',{name:'Try a sample'}).click();await expect(page.getByRole('heading',{name:'Waste detected',exact:true})).toBeVisible({timeout:90000});await expect(page.locator('.status')).toContainText(/highest confidence \d+%/);await expect(page.locator('canvas.overlay')).not.toHaveAttribute('aria-label','0 waste bounding boxes');});
 const observed=await page.locator('.status').innerText();
 await page.screenshot({path:path.join(out,'desktop-sample.png')});
 await check('confidence threshold removes scored sample boxes',async()=>{await page.getByRole('slider').fill('95');await expect(page.getByRole('heading',{name:'No waste detected',exact:true})).toBeVisible();await expect(page.locator('canvas.overlay')).toHaveAttribute('aria-label','0 waste bounding boxes');await page.getByRole('slider').fill('25');});
 await check('mobile 390px layout and reprojected sample overlay',async()=>{await page.setViewportSize({width:390,height:844});await expect(page.locator('canvas.overlay')).toBeVisible();expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBeTruthy();await page.screenshot({path:path.join(out,'mobile-sample.png'),fullPage:true});});
 await check('320px and landscape layout have no horizontal overflow',async()=>{for(const viewport of [{width:320,height:740},{width:844,height:390}]){await page.setViewportSize(viewport);expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBeTruthy();}});
 await page.setViewportSize({width:390,height:844});
 await page.getByRole('button',{name:'Clear sample'}).click();
 await page.evaluate(()=>scrollTo(0,0));
 await page.screenshot({path:path.join(out,'mobile-idle.png'),fullPage:true});
 await check('synthetic camera starts and real inference completes repeatedly',async()=>{const before=await page.evaluate(()=>window.qaInferenceResults);await page.getByRole('button',{name:'Start camera',exact:true}).click();await expect(page.locator('.view-label')).toHaveText('LIVE CAMERA',{timeout:30000});await page.waitForFunction(n=>window.qaInferenceResults>=n+3,before,{timeout:90000});await expect(page.locator('.runtime')).toContainText('ms / inference',{timeout:90000});expect(await page.locator('video').evaluate(video=>video.srcObject.getVideoTracks()[0].readyState)).toBe('live');});
 const firstLatency=await page.locator('.runtime').innerText();
 await page.screenshot({path:path.join(out,'synthetic-camera.png'),fullPage:true});
 await check('stop releases media stream and clears boxes',async()=>{await page.evaluate(()=>{window.qaTracks=document.querySelector('video').srcObject.getTracks();});await page.getByRole('button',{name:'Stop camera',exact:true}).click();expect(await page.evaluate(()=>window.qaTracks.every(t=>t.readyState==='ended')&&document.querySelector('video').srcObject===null)).toBeTruthy();await expect(page.locator('.view-label')).toHaveText('CAMERA OFF');await expect(page.locator('canvas.overlay')).toHaveAttribute('aria-label','0 waste bounding boxes');});
 await check('late camera permission grant after stop releases tracks',async()=>{
  await page.evaluate(()=>{const native=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);window.qaNative=native;navigator.mediaDevices.getUserMedia=async constraints=>{const media=await native(constraints);window.qaDelayedTracks=media.getTracks();await new Promise(resolve=>window.qaRelease=resolve);return media;};});
  await page.getByRole('button',{name:'Start camera',exact:true}).click();await expect(page.locator('.view-label')).toHaveText('OPENING CAMERA');await page.waitForFunction(()=>typeof window.qaRelease==='function');await page.getByRole('button',{name:'Stop camera',exact:true}).click();await page.evaluate(()=>window.qaRelease());await page.waitForFunction(()=>window.qaDelayedTracks.every(t=>t.readyState==='ended'));await expect(page.locator('.view-label')).toHaveText('CAMERA OFF');await page.evaluate(()=>navigator.mediaDevices.getUserMedia=window.qaNative);
 });
 await check('permission denial shows actionable message and permits retry',async()=>{await page.evaluate(()=>{navigator.mediaDevices.getUserMedia=async()=>{throw new DOMException('Denied for test','NotAllowedError');};});await page.getByRole('button',{name:'Start camera',exact:true}).click();await expect(page.getByRole('alert')).toContainText('Camera permission was denied');await expect(page.getByRole('button',{name:'Start camera',exact:true})).toBeEnabled();await page.evaluate(()=>navigator.mediaDevices.getUserMedia=window.qaNative);});
 await check('camera restarts after cancellation and denial',async()=>{await page.getByRole('button',{name:'Start camera',exact:true}).click();await expect(page.locator('.view-label')).toHaveText('LIVE CAMERA');await expect(page.getByRole('alert')).toHaveCount(0);await page.getByRole('button',{name:'Stop camera',exact:true}).click();});
 await check('no external requests, framework overlay or uncaught errors',async()=>{expect(external).toEqual([]);expect(errors).toEqual([]);await expect(page.locator('vite-error-overlay')).toHaveCount(0);});
 await check('model load failure is actionable and retry loads real model',async()=>{
  const recovery=await context.newPage();
  let fail=true;await recovery.route('**/models/waste.onnx',route=>fail?route.abort('failed'):route.continue());
  await recovery.goto(base);await expect(recovery.getByRole('alert')).toContainText('Detector unavailable',{timeout:30000});
  await expect(recovery.getByRole('button',{name:'Start camera',exact:true})).toBeDisabled();
  fail=false;await recovery.getByRole('button',{name:'Retry detector'}).click();
  await expect(recovery.getByRole('button',{name:'Start camera',exact:true})).toBeEnabled({timeout:90000});await recovery.close();
 });
 await writeFile(path.join(out,'results.json'),JSON.stringify({base,syntheticCamera:true,observedSample:observed,observedRuntime:firstLatency,results,errors,warnings,external},null,2));
 console.log(JSON.stringify({out,observed,firstLatency,warnings},null,2));
}finally{await browser.close();}
