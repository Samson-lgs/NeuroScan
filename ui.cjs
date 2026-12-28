// Offline unit tests for UI templates, event paths, upload validation and model calculations.
const fs=require('fs'),vm=require('vm'),assert=require('node:assert');
const {parseHTML}=require('linkedom');
const sharp=require('sharp');
const src=fs.readFileSync('index.html','utf8');
const {document,window}=parseHTML(src);
const elements=document.querySelectorAll('[id]');
assert(new Set([...elements].map(e=>e.id)).size===elements.length);
const js=[...document.querySelectorAll('script')].at(-1).textContent;
const blobs=new Map();
const URL={createObjectURL(f){let id='blob:'+blobs.size;blobs.set(id,f);return id},revokeObjectURL(id){blobs.delete(id)}};
class Image{
 async decode(){
  const data=this.src.startsWith('blob:')?Buffer.from(await blobs.get(this.src).arrayBuffer()):Buffer.from(this.src.split(',')[1],'base64');
  const {data:pixels,info}=await sharp(data).ensureAlpha().raw().toBuffer({resolveWithObject:true});
  this.naturalWidth=info.width;this.naturalHeight=info.height;this.data=pixels;
 }
}
const dl=document.getElementById('dialog');
dl.close=function(){this.open=false};dl.showModal=function(){this.open=true};
const e=document.getElementById('model');
Object.defineProperty(e,'value',{value:'ET',writable:true});
window.scrollTo=()=>{};
window.HTMLElement.prototype.scrollIntoView=function(){};
window.HTMLCanvasElement.prototype.getContext=function(){return {
    createImageData(w,h){return {data:new Uint8ClampedArray(w*h*4)}}, putImageData(d){this.data=d.data},
    drawImage(d){this.data=d.data},getImageData(){return {data:this.data}}
}};
window.HTMLCanvasElement.prototype.toDataURL=()=>'data:image/png;base64,';
const file=p=>new File([fs.readFileSync(p)],'Local upload.jpg',{type:'image/jpeg'});
class FileReader{async readAsDataURL(f){this.result="data:image/jpeg;base64,"+Buffer.from(await f.arrayBuffer()).toString('base64');this.onload()}}
const env={document,window,Image,URL,File,FileReader,assert,console,atob,setTimeout,file,process,fs};
vm.runInNewContext(js.replace('catch(e){if(token===state.epoch)','catch(e){console.error(e);if(token===state.epoch)')+String.raw`
(async()=>{
 await loadScan(0);
 assert(by('error').hidden,by('error').textContent);
 assert.equal($('.predicted').textContent,'Glioma');
 function check(){
  const nodes=all('[id]');assert.equal(new Set(nodes.map(e=>e.id)).size,nodes.length);
  assert(!/NaN|undefined|\\uFFFD/.test(document.body.textContent.slice(0,8000)));
 }
 for(const k of keys){
  by('model').value=k;
  for(let j=0;j<4;j++){
    await loadScan(j);assert(by('error').hidden);
    mode(1);zoom(1);zoom(0);mode(0);
    explain();check();assert(by('detail').textContent.includes('Final scores'));by('dialog').close();
  }
  for(const src of ['report','colab','demo']){
     perf(src);selectPerf(k);
     if(src!=='report')for(let i=0;i<4;i++){matrix(i);check()}
  }
  method(k);check();
 }
 console.log('PASS all model, sample and metrics views');
 for(let i=0;i<4;i++){dataset(i);check();probe(i);check();by('dialog').close()}
 about();by('dialog').close();scoring();by('dialog').close();
 for(const p of ['analysis','performance','dataset','method','analysis'])go(p);
 console.log('PASS all tabs, dataset, probe and dialogs');
 by('model').value='KNN';
 let p=process.env.USERPROFILE+'/Desktop/Brain-tumor-dataset/Testing/';
 for(let name of ['glioma/Te-gl_0026.jpg','meningioma/Te-me_0024.jpg','notumor/Te-no_0104.jpg','pituitary/Te-pi_0018.jpg','glioma/Te-gl_0037.jpg']){
   await loadScan(-1,file(p+name));
   assert(by('error').hidden,by('error').textContent);assert.equal(state.idx,-1);assert.equal(state.a.length,76800);
   console.log(name,$('.predicted').textContent,latest.p.map(score));
 }
 for(const k of keys){by('model').value=k;predict();assert($('.predicted'))}
 await loadScan(-1,new File(['invalid'],'a.jpg'));assert(!by('error').hidden);
 await loadScan(0);assert(by('error').hidden);
 console.log('PASS new scans, bad upload, sample reset');
})().catch(e=>{console.error(e);process.exitCode=1})
`,env);
