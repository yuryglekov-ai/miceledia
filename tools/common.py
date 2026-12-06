import re,json,os
base="/tmp/claude-0/s/664533064499/scratchpad/mushrooms"
def species():
    src=open(base+"/index.html",encoding="utf-8").read()
    raw=src.split("const RAW = `")[1].split("`;")[0]
    out=[];seen=set()
    for line in raw.split("\n"):
        line=line.strip()
        if not line: continue
        p=line.split("|")
        ru=re.sub(r"^.*?\.\.\.\s*","",p[0]).strip();lat=p[1].strip()
        sid=re.sub(r"[^a-z0-9]+","-",lat.lower()).strip("-")
        if sid in seen: sid+="-"+str(len(out))
        seen.add(sid);out.append((sid,ru,lat))
    return out
