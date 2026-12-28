const fs=require('fs'),vm=require('vm'),assert=require('node:assert');
const sharp=require('sharp');
const src=fs.readFileSync('index.html','utf8');
const textContent=src.match(/<script id="payload" type="application\/json">(.+)<\/script>/)[1];
const document={getElementById(){return {textContent,remove(){}}},createElement(){return {getContext(){return {drawImage(im){this.source=im},getImageData(){return {data:this.source.data}}}}}}};
const context={document,console,atob,assert,require,fs};
const fn=vm.runInNewContext(src.split('<script>')[1].split('start();')[0]+';({run,rgb,models,chooseClass,compactNeighbors})',context)
const root=process.env.USERPROFILE+'/Desktop/Brain-tumor-dataset/Testing/';
const keys=['ET','RF','MLP','DT','KNN'];
// const ref=Object.fromEntries(keys.map(k=>[k,JSON.parse(fs.readFileSync(k+'pred.json','utf8'))]));
const folders=['glioma','meningioma','notumor','pituitary'];
const stats=Object.fromEntries(keys.map(k=>[k,{n:0,wrongVsPython:0,topError:0,correct:0,noLabel:0,multi:0}]));
async function main(){
 let files=folders.flatMap((d,j)=>fs.readdirSync(root+d).filter(n=>n.endsWith('.jpg')).map(name=>({name,path:root+d+'/'+name,j})));
 assert.equal(files.length,701);
 for (let start=0;start<files.length;start+=10){
  const chunk=files.slice(start,start+10);
  const img=await Promise.all(chunk.map(async ({path})=>{const {data,info}=await sharp(path).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true});return {naturalWidth:info.width,naturalHeight:info.height,data}}));
  for (const [i,{name,j}] of chunk.entries()){
   const input=Float32Array.from(fn.rgb(img[i]), v=>v*Math.fround(1/255));
   for(const k of keys){
    const near=k==='KNN'?fn.compactNeighbors(fn.rgb(img[i])):null;
    const p=fn.run(k,input,near).p;
    assert(p.length===4 && p.every(Number.isFinite));
    const chosen=fn.chooseClass(p,near);
    assert(chosen>=0 && chosen<4);
    const a=stats[k];
    a.counts??=[0,0,0,0];
    a.counts[j]+=+(chosen===j);
    a.correct+=+(chosen===j);
   }
  }
 }
 for(const k of keys)console.log(k,stats[k].counts,stats[k].correct);
}
main().catch(e=>{console.error(e);process.exitCode=1});
