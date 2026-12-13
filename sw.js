/* Miceledia: кеширует всё приложение при первом запуске, дальше работает без сети */
const VERSION="miceledia-v6";
const TILES="miceledia-tiles-v1";
async function notify(msg){const cs=await self.clients.matchAll({includeUncontrolled:true});cs.forEach(c=>c.postMessage(msg));}
self.addEventListener("install",e=>{
  e.waitUntil((async()=>{
    try{
      const list=await (await fetch("files.json",{cache:"no-store"})).json();
      const cache=await caches.open(VERSION);
      let done=0;
      for(const u of list){
        if(!(await cache.match(u))){
          const r=await fetch(u,{cache:"reload"});
          if(!r.ok) throw new Error("fetch "+u);
          await cache.put(u,r);
        }
        done++; if(done%5===0||done===list.length) notify({type:"progress",done,total:list.length});
      }
      await self.skipWaiting();
      notify({type:"ready"});
    }catch(err){
      notify({type:"error",message:String(err)});
      throw err;
    }
  })());
});
self.addEventListener("activate",e=>{
  e.waitUntil((async()=>{
    for(const k of await caches.keys()) if(k!==VERSION&&k!==TILES) await caches.delete(k);
    await self.clients.claim();
    notify({type:"ready"});
  })());
});
self.addEventListener("fetch",e=>{
  const req=e.request;
  if(req.method!=="GET") return;
  const u=new URL(req.url);
  if(u.hostname==="tile.opentopomap.org"){
    e.respondWith((async()=>{
      const c=await caches.open(TILES), hit=await c.match(req.url);
      if(hit) return hit;
      try{const r=await fetch(req); if(r.ok) c.put(req.url,r.clone()); return r;}
      catch(err){return new Response("",{status:504});}
    })());
    return;
  }
  if(u.origin!==location.origin) return;
  e.respondWith((async()=>{
    const hit=await caches.match(req,{ignoreSearch:true});
    if(hit) return hit;
    try{return await fetch(req);}
    catch(err){
      if(req.mode==="navigate"){const idx=await caches.match("index.html");if(idx) return idx;}
      throw err;
    }
  })());
});
