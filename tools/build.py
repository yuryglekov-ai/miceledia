import onnxruntime as ort,numpy as np,open_clip,json,os,sys,time
from PIL import Image
from common import *
sess=ort.InferenceSession("vis_int8pc.onnx",providers=["CPUExecutionProvider"])
_,_,pre=open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip')
sp=species();ids=[s[0] for s in sp];idx={s:i for i,s in enumerate(ids)}
T=np.load("text.npy").astype(np.float32)
cred=json.load(open(base+"/images.json"))
m=json.load(open("inat/meta.json"));
if os.path.exists("inat/meta2.json"): m.update(json.load(open("inat/meta2.json")))
cache={} if not os.path.exists("embcache.npz") else dict(np.load("embcache.npz"))
def emb(path):
    if path in cache: return cache[path]
    try: x=pre(Image.open(path).convert("RGB")).unsqueeze(0).numpy()
    except Exception as e: return None
    e=sess.run(None,{"pixel":x})[0][0];e=e/np.linalg.norm(e);cache[path]=e.astype(np.float32);return cache[path]
items=[]  # (species idx, kind, emb)
t0=time.time()
for sid in ids:
    if sid in cred:
        e=emb(base+"/"+cred[sid]["img"])
        if e is not None: items.append((idx[sid],"wiki",e))
    for f in m.get(sid,[]):
        e=emb(f)
        if e is not None: items.append((idx[sid],"inat",e))
print("embedded",len(items),"in %.0fs"%(time.time()-t0),flush=True)
np.savez("embcache.npz",**{k.replace("/","__"):v for k,v in cache.items()}) if False else None
lab=np.array([i for i,_,_ in items]);kind=np.array([k for _,k,_ in items]);E=np.stack([e for _,_,e in items])
# сплит: для каждого вида первые 3 inat + wiki -> прототипы, остальные inat -> проверка
proto=np.zeros(len(items),bool);evalm=np.zeros(len(items),bool)
cnt={}
for n,(i,k,_) in enumerate(items):
    if k=="wiki": proto[n]=True
    else:
        c=cnt.get(i,0);cnt[i]=c+1
        (proto if c<3 else evalm)[n]=True
print("proto",proto.sum(),"eval",evalm.sum())
def scores(Q,P,PL,wz,wk):
    zs=Q@T.T
    sim=Q@P.T
    knn=np.full((len(Q),len(ids)),-1.0,np.float32)
    for j in range(len(P)): knn[:,PL[j]]=np.maximum(knn[:,PL[j]],sim[:,j])
    kk=np.where(knn<-0.5,zs,knn)
    return wz*zs+wk*kk,zs,knn
Q=E[evalm];QL=lab[evalm];P=E[proto];PL=lab[proto]
def acc(sc,L):
    o=np.argsort(-sc,1);return (o[:,0]==L).mean(),(o[:,:3]==L[:,None]).any(1).mean(),(o[:,:5]==L[:,None]).any(1).mean()
res={}
for wz,wk in [(1,0),(0,1),(.5,.5),(.3,.7),(.7,.3),(.2,.8),(.4,.6)]:
    sc,_,_=scores(Q,P,PL,wz,wk);res[(wz,wk)]=acc(sc,QL)
    print("wz %.1f wk %.1f  top1 %.3f top3 %.3f top5 %.3f"%(wz,wk,*res[(wz,wk)]))
best=max(res,key=lambda k:res[k][0]+0.5*res[k][1]);wz,wk=best;print("best",best)
# температура по NLL
sc,zs,knn=scores(Q,P,PL,wz,wk)
bestT=None
for Tt in [10,15,20,30,40,50,70,100]:
    z=sc*Tt;z=z-z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
    nll=-np.log(p[np.arange(len(QL)),QL]+1e-9).mean()
    top=p.max(1);hi=top>=.8
    print("T",Tt,"nll %.3f"%nll,"share>=0.8: %.2f acc there %.2f"%(hi.mean(),(p.argmax(1)==QL)[hi].mean() if hi.any() else 0))
    if bestT is None or nll<bestT[0]: bestT=(nll,Tt)
Tt=bestT[1];print("T",Tt)
# много фото одного гриба (усреднение 2-3 фото)
rng=np.random.default_rng(0);ok1=ok3=n=0
byl={}
for q,l in zip(Q,QL): byl.setdefault(l,[]).append(q)
for l,qs in byl.items():
    if len(qs)<2: continue
    q=np.mean(qs[:3],0);q/=np.linalg.norm(q)
    s,_,_=scores(q[None],P,PL,wz,wk);o=np.argsort(-s[0]);ok1+=o[0]==l;ok3+=l in o[:3];n+=1
print("multi-photo (2-3 photos) top1 %.3f top3 %.3f (n=%d)"%(ok1/n,ok3/n,n))
# минимальная похожесть
mx=knn.max(1);print("maxsim eval percentiles",np.percentile(mx,[1,5,25,50]))
minSim=float(np.percentile(mx,1))-0.03
# итоговые данные: прототипы = все фото
out=np.concatenate([T.astype(np.float32),E.astype(np.float32)])
os.makedirs("site/data",exist_ok=True)
out.tofile("site/data/emb.bin")
meta={"ids":ids,"dim":512,"labels":[int(x) for x in lab],"mix":{"wz":wz,"wk":wk,"T":Tt},"minSim":minSim}
json.dump(meta,open("site/data/meta.json","w"))
print("saved",out.shape,os.path.getsize("site/data/emb.bin")/1e6,"MB")
