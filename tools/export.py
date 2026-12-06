import torch,open_clip,numpy as np,os
model,_,pre=open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip');model.eval()
class V(torch.nn.Module):
    def __init__(s,m): super().__init__();s.m=m
    def forward(s,x): return s.m.encode_image(x)
v=V(model);x=torch.randn(1,3,224,224)
try:
    torch.onnx.export(v,x,"vis_fp32.onnx",input_names=["pixel"],output_names=["emb"],opset_version=17,dynamo=False)
except TypeError:
    torch.onnx.export(v,x,"vis_fp32.onnx",input_names=["pixel"],output_names=["emb"],opset_version=17)
print(os.path.getsize("vis_fp32.onnx")/1e6,"MB fp32")
print(pre)
