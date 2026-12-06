import torch,open_clip,numpy as np,json,os,time
from PIL import Image
from common import *
torch.set_num_threads(os.cpu_count())
sp=species()
model,_,pre=open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip')
tok=open_clip.get_tokenizer('hf-hub:imageomics/bioclip')
model.eval()
with torch.no_grad():
    t=model.encode_text(tok([f"a photo of {l}." for _,_,l in sp]))
    t=t/t.norm(dim=-1,keepdim=True)
np.save("text.npy",t.numpy())
cred=json.load(open(base+"/images.json"))
ids=[s[0] for s in sp]
embs={};t0=time.time()
for i,(sid,_,_) in enumerate(sp):
    if sid not in cred: continue
    im=pre(Image.open(base+"/"+cred[sid]["img"]).convert("RGB")).unsqueeze(0)
    with torch.no_grad(): e=model.encode_image(im); e=e/e.norm(dim=-1,keepdim=True)
    embs[sid]=e[0].numpy()
print("embedded",len(embs),time.time()-t0)
np.savez("ref.npz",**embs)
T=t.numpy(); top1=top5=0
for sid,e in embs.items():
    s=T@e; order=np.argsort(-s); k=ids.index(sid)
    top1+= order[0]==k; top5+= k in order[:5]
print("zero-shot on reference photos: top1 %.2f top5 %.2f (n=%d)"%(top1/len(embs),top5/len(embs),len(embs)))
