import numpy as np,json,re,collections
from common import *
meta=json.load(open("site/data/meta.json"));D=512;ids=meta["ids"];n=len(ids)
f=np.fromfile("site/data/emb.bin",dtype=np.float32);T=f[:n*D].reshape(n,D);P=f[n*D:].reshape(-1,D);PL=np.array(meta["labels"])
wz,wk,Tt=meta["mix"]["wz"],meta["mix"]["wk"],meta["mix"]["T"];minSim=meta["minSim"]
emb=json.load(open("fresh_emb.json"))
ed={}
src=open(base+"/index.html",encoding="utf-8").read();raw=src.split("const RAW = `")[1].split("`;")[0]
import re as _re
lst=[l.split("|") for l in raw.split("\n") if l.strip()]
for i,(sid,ru,lat) in enumerate(species()): ed[sid]=(lst[i][2],ru)
def classify(qs):
    q=np.mean(qs,0);q/=np.linalg.norm(q)
    zs=T@q;sim=P@q;knn=np.full(n,-1.0)
    for j in range(len(P)): knn[PL[j]]=max(knn[PL[j]],sim[j])
    kk=np.where(knn<-0.5,zs,knn);sc=(wz*zs+wk*kk)*Tt;sc-=sc.max();p=np.exp(sc);p/=p.sum()
    return np.argsort(-p),p,knn.max()
# убрать дубли обучающих фото
data=[];dup=0
for fn,e in emb.items():
    e=np.array(e);e/=np.linalg.norm(e)
    if (P@e).max()>0.995: dup+=1;continue
    data.append((fn,e))
print("test photos:",len(data),"duplicates of known photos dropped:",dup)
ins=[(fn,e) for fn,e in data if fn.startswith("in_")]
lab=lambda fn:ids.index(re.match(r"in_(.*)_\d\.jpg",fn).group(1))
r=[]
for fn,e in ins:
    o,p,mx=classify([e]);r.append((lab(fn),o,p,mx))
N=len(r)
t1=np.mean([o[0]==l for l,o,p,m in r]);t3=np.mean([l in o[:3] for l,o,p,m in r]);t5=np.mean([l in o[:5] for l,o,p,m in r])
print("\n=== A. Свежие фото видов из каталога, ОДНО фото (n=%d) ==="%N)
print("верный вид первым: %.1f%%, в топ-3: %.1f%%, в топ-5: %.1f%%"%(t1*100,t3*100,t5*100))
for th in (50,70,80,90):
    sel=[(l,o,p) for l,o,p,m in r if p[o[0]]*100>=th]
    print("уверенность >=%d%%: %.0f%% всех фото, из них верно %.1f%%"%(th,len(sel)/N*100,np.mean([o[0]==l for l,o,p in sel])*100 if sel else 0))
# по группам
bysp=collections.defaultdict(list)
for fn,e in ins: bysp[lab(fn)].append(e)
mp=[];
for l,es in bysp.items():
    if len(es)>=2:
        o,p,mx=classify(es[:2]);mp.append((l,o,p))
print("\n=== B. По 2 фото одного вида (n=%d видов) ==="%len(mp))
print("первым: %.1f%%, топ-3: %.1f%%, топ-5: %.1f%%"%(np.mean([o[0]==l for l,o,p in mp])*100,np.mean([l in o[:3] for l,o,p in mp])*100,np.mean([l in o[:5] for l,o,p in mp])*100))
for th in (80,):
    sel=[(l,o,p) for l,o,p in mp if p[o[0]]*100>=th]
    print("уверенность >=%d%%: %.0f%% случаев, верно %.1f%%"%(th,len(sel)/len(mp)*100,np.mean([o[0]==l for l,o,p in sel])*100 if sel else 0))
# безопасность: ядовитые -> съедобные
dang=[(l,o) for l,o,p,m in r if ed[ids[l]][0] in "pd"]
bad=[(l,o) for l,o in dang if ed[ids[o[0]]][0] in "ec"]
print("\n=== C. Безопасность (одно фото) ===")
print("Ядовитых/смертельных фото в тесте: %d. Приняты за съедобные/условно съедобные: %d (%.1f%%)"%(len(dang),len(bad),len(bad)/max(1,len(dang))*100))
worst=[(ids[l],ids[o[0]]) for l,o in bad]
cnt=collections.Counter(worst).most_common(8)
print("  примеры:",[f"{a} -> {b}" for (a,b),c in cnt])
d2=[(l,o) for l,o in dang if ed[ids[l]][0]=="d"]
print("Смертельно ядовитых фото: %d, принято за съедобные: %d"%(len(d2),sum(ed[ids[o[0]]][0] in "ec" for l,o in d2)))
anyp=[(l,o) for l,o in dang]
print("Ядовитый вид попал хотя бы в топ-3: %.1f%%"%(np.mean([any(ed[ids[x]][0] in "pd" for x in o[:3]) for l,o in anyp])*100))
# вне каталога
print("\n=== D. Не из каталога ===")
for pref,name in (("out_fungi_","другие грибы (нет в каталоге)"),("out_other_","не грибы (растения, птицы, насекомые)")):
    s=[(fn,e) for fn,e in data if fn.startswith(pref)]
    c=[classify([e]) for fn,e in s];m=len(s)
    hi=sum(p[o[0]]*100>=80 for o,p,mx in c);un=sum(mx<minSim for o,p,mx in c)
    auto=sum((p[o[0]]*100>=80 and mx>=minSim) for o,p,mx in c)
    print("%s: %d фото, из них уверенность>=80%% и без предупреждения (ложное авто-добавление): %d (%.1f%%); приложение сказало «не уверен/нет в каталоге»: %d (%.0f%%)"%(name,m,auto,auto/m*100,un,un/m*100))
