/* Определение гриба на устройстве: BioCLIP (энкодер изображений, ONNX int8) + эталонные эмбеддинги */
const ML=(function(){
  let session=null, data=null, loading=null;
  const MEAN=[0.48145466,0.4578275,0.40821073], STD=[0.26862954,0.26130258,0.27577711];
  async function init(onStatus){
    if(session&&data) return;
    if(loading) return loading;
    loading=(async()=>{
      onStatus&&onStatus("Загружаю данные…");
      const meta=await (await fetch("data/meta.json")).json();
      const buf=await (await fetch("data/emb.bin")).arrayBuffer();
      const f=new Float32Array(buf);
      const D=meta.dim, nT=meta.ids.length;
      data={meta,D,text:f.subarray(0,nT*D),protos:f.subarray(nT*D),labels:meta.labels};
      onStatus&&onStatus("Запускаю модель…");
      ort.env.wasm.wasmPaths=new URL("ort/",document.baseURI).href; ort.env.wasm.numThreads=1; ort.env.wasm.proxy=false;
      const parts=await Promise.all(Array.from({length:meta.modelParts},(_,i)=>fetch(`model/vis.onnx.part${i+1}`).then(r=>{if(!r.ok)throw new Error("нет файла модели");return r.arrayBuffer();})));
      const total=parts.reduce((t,p)=>t+p.byteLength,0), bytes=new Uint8Array(total); let off=0;
      for(const p of parts){bytes.set(new Uint8Array(p),off);off+=p.byteLength;}
      parts.length=0;
      session=await ort.InferenceSession.create(bytes,{executionProviders:["wasm"],graphOptimizationLevel:"all"});
    })();
    try{await loading;}finally{loading=null;}
  }
  /* ресайз как в Pillow (bicubic, a=-0.5, с учётом масштаба), чтобы эмбеддинги совпадали с расчётными */
  function cubic(x){x=Math.abs(x);const a=-0.5;if(x<1)return((a+2)*x-(a+3))*x*x+1;if(x<2)return(((x-5)*x+8)*x-4)*a;return 0;}
  function coeffs(inSize,outSize){
    const scale=inSize/outSize, fs=Math.max(scale,1), support=2*fs, out=[];
    for(let xx=0;xx<outSize;xx++){
      const center=(xx+0.5)*scale;
      let xmin=Math.max(0,Math.trunc(center-support+0.5)), xmax=Math.min(inSize,Math.trunc(center+support+0.5));
      const w=[];let sum=0;
      for(let x=xmin;x<xmax;x++){const v=cubic((x+0.5-center)/fs);w.push(v);sum+=v;}
      for(let k=0;k<w.length;k++)w[k]/=sum;
      out.push({xmin,w});
    }
    return out;
  }
  function resizeRGB(src,W,H,nw,nh){
    // src: RGBA Uint8ClampedArray; результат: Float32 RGB (0..255, округлено), сначала по горизонтали, потом по вертикали
    const cx=coeffs(W,nw), cy=coeffs(H,nh);
    const tmp=new Float32Array(nw*H*3);
    for(let y=0;y<H;y++){
      for(let x=0;x<nw;x++){
        const {xmin,w}=cx[x]; let r=0,g=0,b=0;
        for(let k=0;k<w.length;k++){const o=(y*W+xmin+k)*4;r+=w[k]*src[o];g+=w[k]*src[o+1];b+=w[k]*src[o+2];}
        const t=(y*nw+x)*3; tmp[t]=Math.min(255,Math.max(0,Math.round(r)));tmp[t+1]=Math.min(255,Math.max(0,Math.round(g)));tmp[t+2]=Math.min(255,Math.max(0,Math.round(b)));
      }
    }
    const out=new Float32Array(nw*nh*3);
    for(let y=0;y<nh;y++){
      const {xmin,w}=cy[y];
      for(let x=0;x<nw;x++){
        let r=0,g=0,b=0;
        for(let k=0;k<w.length;k++){const t=((xmin+k)*nw+x)*3;r+=w[k]*tmp[t];g+=w[k]*tmp[t+1];b+=w[k]*tmp[t+2];}
        const o=(y*nw+x)*3; out[o]=Math.min(255,Math.max(0,Math.round(r)));out[o+1]=Math.min(255,Math.max(0,Math.round(g)));out[o+2]=Math.min(255,Math.max(0,Math.round(b)));
      }
    }
    return out;
  }
  async function pixels(blob){
    const bmp=await createImageBitmap(blob);
    let W=bmp.width,H=bmp.height;
    const c=document.createElement("canvas"); c.width=W; c.height=H;
    const g=c.getContext("2d",{willReadFrequently:true}); g.drawImage(bmp,0,0); bmp.close&&bmp.close();
    const src=g.getImageData(0,0,W,H).data, S=224;
    let nw,nh; if(W<=H){nw=S;nh=Math.trunc(S*H/W);}else{nh=S;nw=Math.trunc(S*W/H);}
    const rs=resizeRGB(src,W,H,nw,nh);
    const left=Math.round((nw-S)/2), top=Math.round((nh-S)/2), N=S*S, out=new Float32Array(3*N);
    for(let y=0;y<S;y++)for(let x=0;x<S;x++){
      const o=((y+top)*nw+(x+left))*3;
      for(let ch=0;ch<3;ch++) out[ch*N+y*S+x]=(rs[o+ch]/255-MEAN[ch])/STD[ch];
    }
    return out;
  }
  async function embed(blob){
    const x=await pixels(blob);
    const r=await session.run({pixel:new ort.Tensor("float32",x,[1,3,224,224])});
    const e=Float32Array.from(r.emb.data); let n=0;for(const v of e)n+=v*v;n=Math.sqrt(n);
    for(let i=0;i<e.length;i++)e[i]/=n; return e;
  }
  function dot(a,b,off){let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[off+i];return s;}
  /* возвращает [{idx,conf}] по убыванию; embs — эмбеддинги всех фото одного гриба */
  function classify(embs){
    if(!embs||!embs.length) throw new Error("Нет фото для анализа");
    const {D,text,protos,labels,meta}=data, nT=meta.ids.length;
    const q=new Float32Array(D); for(const e of embs)for(let i=0;i<D;i++)q[i]+=e[i];
    let n=0;for(const v of q)n+=v*v;n=Math.sqrt(n);if(n===0) throw new Error("Пустой вектор признаков");for(let i=0;i<D;i++)q[i]/=n;
    const zs=new Float32Array(nT), knn=new Float32Array(nT).fill(-1);
    for(let k=0;k<nT;k++) zs[k]=dot(q,text,k*D);
    for(let p=0;p<labels.length;p++){const s=dot(q,protos,p*D);if(s>knn[labels[p]])knn[labels[p]]=s;}
    const {wz,wk,T}=meta.mix, sc=new Float32Array(nT);
    let mx=-1e9;
    for(let k=0;k<nT;k++){sc[k]=(wz*zs[k]+wk*(knn[k]<-0.5?zs[k]:knn[k]))*T;if(sc[k]>mx)mx=sc[k];}
    let z=0;for(let k=0;k<nT;k++){sc[k]=Math.exp(sc[k]-mx);z+=sc[k];}
    const res=[];for(let k=0;k<nT;k++)res.push({idx:k,conf:sc[k]/z*100,zs:zs[k],knn:knn[k]});
    res.sort((a,b)=>b.conf-a.conf); res.maxSim=Math.max(...Array.from(knn));
    return res;
  }
  return {init,embed,classify,pixels,get ids(){return data.meta.ids;},get minSim(){return data.meta.minSim;}};
})();
