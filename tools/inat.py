import json,os,time,urllib.request,urllib.parse
from common import *
UA="MushroomDiaryBot/1.0 (personal hobby project)"
sp=species();os.makedirs("inat",exist_ok=True)
meta=json.load(open("inat/meta.json")) if os.path.exists("inat/meta.json") else {}
def get(u,t=30):
    for i in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":UA}),timeout=t).read()
        except Exception as e:
            time.sleep(2*(i+1))
    return None
for sid,ru,lat in sp:
    if sid in meta: continue
    q=urllib.parse.urlencode({"taxon_name":lat,"quality_grade":"research","photos":"true","per_page":8,"order_by":"votes","iconic_taxa":"Fungi"})
    d=get("https://api.inaturalist.org/v1/observations?"+q)
    time.sleep(1.1)
    files=[]
    if d:
        for o in json.loads(d).get("results",[]):
            if o.get("taxon",{}).get("name","").lower()!=lat.lower() and lat.lower() not in o.get("taxon",{}).get("name","").lower(): continue
            for ph in o.get("photos",[])[:1]:
                u=ph["url"].replace("square","medium"); fn=f"inat/{sid}_{len(files)}.jpg"
                b=get(u)
                if b and len(b)>3000:
                    open(fn,"wb").write(b);files.append(fn)
            if len(files)>=6: break
    meta[sid]=files;json.dump(meta,open("inat/meta.json","w"))
    print(sid,len(files),flush=True)
