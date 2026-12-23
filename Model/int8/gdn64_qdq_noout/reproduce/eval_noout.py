import os, math
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader, Subset
from compressai.models import FactorizedPrior
import onnx, onnxruntime as ort

OUT = Path(os.environ.get("OUT_DIR", str(Path.home()/"aidge_kd/kd_q8_gdn_q5")))
ROOT = Path(os.environ.get("DATASET_ROOT", str(Path.home()/"aidge_kd/DataSet")))
IMG=64; M=192; N=128; LMBDA=0.18
class DS(torch.utils.data.Dataset):
    def __init__(self, root, tf):
        files=sorted(p for p in Path(root).rglob("*.png"))
        self.images=[tf(Image.open(p).convert("RGB")) for p in files]
    def __len__(self): return len(self.images)
    def __getitem__(self,i): return self.images[i],0
tf=transforms.Compose([transforms.Resize((IMG,IMG)),transforms.ToTensor()])
train_full=DS(ROOT/"train",tf); test_full=DS(ROOT/"test",tf)
val_loader=DataLoader(Subset(train_full,range(min(10000,len(train_full))-500,min(10000,len(train_full)))),batch_size=32,num_workers=0)
test_loader=DataLoader(Subset(test_full,range(min(1000,len(test_full)))),batch_size=32,num_workers=0)

ck=torch.load(OUT/"kd_fp32_resume.pt",map_location="cpu",weights_only=False)
sd_src=ck["model"]
idx_map={1:0,3:1,5:2,7:3,9:4,11:5,13:6}
model=FactorizedPrior(N,M).eval(); sd_dst=model.state_dict(); sd={}
for k,v in sd_src.items():
    kk=k
    for pref in ("g_a.","g_s."):
        if k.startswith(pref):
            parts=k.split("."); ii=int(parts[1])
            if ii not in idx_map: kk=None; break
            parts[1]=str(idx_map[ii]); kk=".".join(parts)
    if kk is not None and kk in sd_dst and sd_dst[kk].shape==v.shape: sd[kk]=v
torch.nn.Module.load_state_dict(model,sd,strict=False); model.update(force=True)
print("model loaded")

def bypass_out(src,dst):
    m=onnx.load(str(src)); g=m.graph; nodes=list(g.node)
    prod={o:n for n in nodes for o in n.output}
    bypass={}; remove=set()
    for q in nodes:
        if q.op_type!="QuantizeLinear": continue
        x=q.input[0]
        if x not in prod or prod[x].op_type not in ("Conv","ConvTranspose"): continue
        for dq in nodes:
            if dq.op_type=="DequantizeLinear" and dq.input[0]==q.output[0]:
                bypass[dq.output[0]]=x
                remove.add(id(q)); remove.add(id(dq))
    kept=[]
    for n in nodes:
        if id(n) in remove: continue
        for i,name in enumerate(n.input):
            if name in bypass: n.input[i]=bypass[name]
        kept.append(n)
    for o in g.output:
        if o.name in bypass: o.name=bypass[o.name]
    del g.node[:]; g.node.extend(kept)
    onnx.checker.check_model(m); onnx.save(m,str(dst))
    print("bypass", src.name, "->", dst.name, "removed", len(remove), "bypass", len(bypass))

ga_no=OUT/"g_a_analysis_noout.onnx"; gs_no=OUT/"g_s_synthesis_noout.onnx"
bypass_out(OUT/"g_a_analysis.onnx", ga_no)
bypass_out(OUT/"g_s_synthesis.onnx", gs_no)
sa=ort.InferenceSession(str(ga_no),providers=["CPUExecutionProvider"])
ss=ort.InferenceSession(str(gs_no),providers=["CPUExecutionProvider"])

def ev(loader):
    eb=model.entropy_bottleneck.eval(); tb=tp=tm=0.0; n=0
    with torch.no_grad():
        for xb,_ in loader:
            x=xb.numpy(); ys=[sa.run(None,{"image":x[i:i+1]})[0][0] for i in range(x.shape[0])]
            y=torch.from_numpy(np.stack(ys).astype(np.float32))
            yh,lik=eb(y); Nn,_,H,W=x.shape
            bpp=torch.log(lik).sum()/(-math.log(2)*Nn*H*W)
            yhn=yh.numpy(); rec=[ss.run(None,{"latent_y":yhn[i:i+1]})[0][0] for i in range(x.shape[0])]
            xhat=torch.from_numpy(np.stack(rec).astype(np.float32))
            mse=F.mse_loss(xhat,torch.from_numpy(x))
            tb+=bpp.item(); tm+=mse.item(); tp+=-10*math.log10(max(mse.item(),1e-12)); n+=1
    return tp/n,tb/n,tm/n

res={}
for name, loader in [("val",val_loader),("test",test_loader)]:
    p,b,m=ev(loader)
    print(f"NOOUT INT8 {name}: PSNR={p:.2f} BPP={b:.4f} MSE={m:.6f} RD={LMBDA*65025*m+b:.4f}")
    res[name]={"psnr":p,"bpp":b,"mse":m}
import json
(OUT/"results_noout.json").write_text(json.dumps(res,indent=2))
print("EVAL_NOOUT_DONE")
