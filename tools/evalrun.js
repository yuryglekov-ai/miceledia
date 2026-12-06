const { chromium } = require('playwright');
const fs=require('fs');
(async()=>{
  const files=fs.readdirSync('fresh').filter(f=>f.endsWith('.jpg')).sort();
  const N=3, chunks=Array.from({length:N},(_,i)=>files.filter((_,j)=>j%N===i));
  const b=await chromium.launch();const out={};let done=0;
  await Promise.all(chunks.map(async ch=>{
    const p=await (await b.newContext()).newPage();
    await p.goto("http://localhost:8766/index.html");
    await p.evaluate(()=>ML.init());
    const r=await p.evaluate(async list=>{
      const o={};
      for(const f of list){const blob=await (await fetch("_fresh/"+f)).blob();o[f]=Array.from(await ML.embed(blob));}
      return o;
    },ch);
    Object.assign(out,r);done+=ch.length;console.log("chunk done",done,"/",files.length);
    await p.close();
  }));
  fs.writeFileSync('fresh_emb.json',JSON.stringify(out));console.log("saved",Object.keys(out).length);await b.close();
})();
