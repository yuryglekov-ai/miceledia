import json,os,sys,time,urllib.request,urllib.parse
from common import *
UA="MushroomDiaryBot/1.0 (personal hobby project)"
w,nw=int(sys.argv[1]),int(sys.argv[2])
sp=species();names={l.lower() for _,_,l in sp}
def get(u,t=30):
    for i in range(5):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":UA}),timeout=t).read()
        except Exception: time.sleep(2*(i+1))
    return None
meta={}
mp=f"fresh/meta{w}.json"
if os.path.exists(mp): meta=json.load(open(mp))
def save(): json.dump(meta,open(mp,"w"))
# 1) свежие снимки видов из каталога (самые новые наблюдения, другие авторы чем «по голосам»)
for n,(sid,ru,lat) in enumerate(sp):
    if n%nw!=w or sid in meta: continue
    q=urllib.parse.urlencode({"taxon_name":lat,"quality_grade":"research","photos":"true","per_page":6,"order_by":"observed_on","order":"desc","iconic_taxa":"Fungi"})
    d=get("https://api.inaturalist.org/v1/observations?"+q);time.sleep(1.1)
    files=[]
    if d:
        for o in json.loads(d).get("results",[]):
            tn=o.get("taxon",{}).get("name","").lower()
            if lat.lower() not in tn: continue
            ph=o["photos"][0];b=get(ph["url"].replace("square","medium"))
            if b and len(b)>3000:
                fn=f"fresh/in_{sid}_{len(files)}.jpg";open(fn,"wb").write(b);files.append(fn)
            if len(files)>=2: break
    meta[sid]=files;save();print(sid,len(files),flush=True)
# 2) вне каталога: грибы (только worker 0) и не-грибы
if w==0:
    out=[]
    for page in (1,2,3):
        q=urllib.parse.urlencode({"iconic_taxa":"Fungi","quality_grade":"research","photos":"true","per_page":60,"page":page,"order_by":"random"})
        d=get("https://api.inaturalist.org/v1/observations?"+q);time.sleep(1.2)
        for o in json.loads(d or '{"results":[]}')["results"]:
            tn=o.get("taxon",{}).get("name","").lower()
            if tn in names or tn.split(" ")[0]+" " in " ".join(names) and False: continue
            if tn in names: continue
            out.append((o["photos"][0]["url"].replace("square","medium"),tn))
    k=0
    for u,tn in out[:110]:
        b=get(u)
        if b and len(b)>3000: open(f"fresh/out_fungi_{k}.jpg","wb").write(b);k+=1;open(f"fresh/out_fungi_{k-1}.txt","w").write(tn)
    for ic in ["Plantae","Aves","Insecta","Mammalia"]:
        q=urllib.parse.urlencode({"iconic_taxa":ic,"quality_grade":"research","photos":"true","per_page":15,"order_by":"random"})
        d=get("https://api.inaturalist.org/v1/observations?"+q);time.sleep(1.2)
        for j,o in enumerate(json.loads(d or '{"results":[]}')["results"]):
            b=get(o["photos"][0]["url"].replace("square","medium"))
            if b and len(b)>3000: open(f"fresh/out_other_{ic}_{j}.jpg","wb").write(b)
    print("outside set done",flush=True)
