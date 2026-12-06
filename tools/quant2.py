import onnxruntime as ort,numpy as np,os,json,open_clip
from onnxruntime.quantization import quantize_dynamic,QuantType
from PIL import Image
from common import *
quantize_dynamic("vis_fp32.onnx","vis_int8pc.onnx",weight_type=QuantType.QInt8,op_types_to_quantize=["MatMul"],per_channel=True,extra_options={"MatMulConstBOnly":True})
print(os.path.getsize("vis_int8pc.onnx")/1e6,"MB int8 per-channel")
_,_,pre=open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip')
cred=json.load(open(base+"/images.json"));ids=list(cred)[:40]
a=ort.InferenceSession("vis_fp32.onnx");b=ort.InferenceSession("vis_int8pc.onnx")
T=np.load("text.npy");allids=[s[0] for s in species()]
cs=[];ok32=ok8=0
for sid in ids:
    x=pre(Image.open(base+"/"+cred[sid]["img"]).convert("RGB")).unsqueeze(0).numpy()
    e1=a.run(None,{"pixel":x})[0][0];e2=b.run(None,{"pixel":x})[0][0]
    e1/=np.linalg.norm(e1);e2/=np.linalg.norm(e2);cs.append(float(e1@e2))
    k=allids.index(sid);ok32+=np.argmax(T@e1)==k;ok8+=np.argmax(T@e2)==k
print("cos mean %.4f min %.4f | top1 fp32 %d int8pc %d of %d"%(np.mean(cs),min(cs),ok32,ok8,len(ids)))
