import os, math, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader, Subset
from compressai.models import FactorizedPrior
import onnx, onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static,
)

OUT = Path(os.environ.get("OUT_DIR", str(Path.home()/"aidge_kd/kd_q8_gdn_q5")))
ROOT = Path(os.environ.get("DATASET_ROOT", str(Path.home()/"aidge_kd/DataSet")))
IMG = 64; M = 192; N = 128; LMBDA = 0.18

class FlatImageDataset(torch.utils.data.Dataset):
    EXTS = {".png", ".jpg", ".jpeg"}
    def __init__(self, root, transform):
        self.files = sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in self.EXTS)
        self.images = [transform(Image.open(p).convert("RGB")) for p in self.files]
    def __len__(self): return len(self.images)
    def __getitem__(self, i): return self.images[i], 0

tfm = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor()])
train_full = FlatImageDataset(ROOT/"train", tfm)
eval_full = FlatImageDataset(ROOT/"test", tfm)
n_train = min(10000, len(train_full)); n_val = 500
val_loader = DataLoader(Subset(train_full, range(n_train-n_val, n_train)), batch_size=32, shuffle=False, num_workers=0)
test_loader = DataLoader(Subset(eval_full, range(min(1000, len(eval_full)))), batch_size=32, shuffle=False, num_workers=0)

# Load island checkpoint into plain GDN FactorizedPrior
ck_path = OUT / "kd_fp32_resume.pt"
if not ck_path.exists():
    ck_path = OUT / "kd_fp32_best.pt"
ck = torch.load(ck_path, map_location="cpu", weights_only=False)
sd_src = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
print("loaded checkpoint", ck_path, "epoch", ck.get("epoch") if isinstance(ck, dict) else None)
idx_map = {1: 0, 3: 1, 5: 2, 7: 3, 9: 4, 11: 5, 13: 6}
model = FactorizedPrior(N, M).eval()
sd_dst = model.state_dict(); sd = {}
for k, v in sd_src.items():
    kk = k
    for pref in ("g_a.", "g_s."):
        if k.startswith(pref):
            parts = k.split(".")
            ii = int(parts[1])
            if ii not in idx_map:
                kk = None; break
            parts[1] = str(idx_map[ii]); kk = ".".join(parts)
    if kk is not None and kk in sd_dst and sd_dst[kk].shape == v.shape:
        sd[kk] = v
miss, unexp = torch.nn.Module.load_state_dict(model, sd, strict=False)
print("plain model loaded", len(sd), "missing", len(miss), "unexpected", len(unexp))
model.update(force=True)

def evaluate_float(loader):
    model.eval(); tot_bpp=tot_psnr=tot_mse=0.0; n=0
    with torch.no_grad():
        for x,_ in loader:
            out=model(x); Nn,_,H,W=x.shape; npix=Nn*H*W
            bpp=sum(torch.log(l).sum()/( -math.log(2)*npix) for l in out["likelihoods"].values())
            mse=F.mse_loss(out["x_hat"], x)
            tot_bpp+=bpp.item(); tot_mse+=mse.item(); tot_psnr+=-10*math.log10(max(mse.item(),1e-12)); n+=1
    return tot_psnr/n, tot_bpp/n, tot_mse/n

def export_plain(mod, dummy, path, in_name, out_name):
    torch.onnx.export(mod, dummy, path, export_params=True, opset_version=13,
        do_constant_folding=True, input_names=[in_name], output_names=[out_name],
        dynamic_axes={in_name:{0:"batch"}, out_name:{0:"batch"}}, dynamo=False)
    onnx.checker.check_model(onnx.load(path))
    sess=ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out=sess.run(None,{in_name:dummy.numpy()})[0]
    print("export", path.name, os.path.getsize(path), list(out.shape))

tmp_ga = OUT/"_g_a_float.onnx"; tmp_gs = OUT/"_g_s_float.onnx"
dummy_x = torch.randn(1,3,IMG,IMG); dummy_y = torch.randn(1,M,IMG//16,IMG//16)
export_plain(model.g_a, dummy_x, tmp_ga, "image", "latent_y")
export_plain(model.g_s, dummy_y, tmp_gs, "latent_y", "recon_x")
fp_psnr, fp_bpp, fp_mse = evaluate_float(test_loader)
print(f"FP32 test: PSNR={fp_psnr:.2f} BPP={fp_bpp:.4f} MSE={fp_mse:.6f}")

class CalibReader(CalibrationDataReader):
    def __init__(self, arrays, in_name):
        self.it=iter(arrays); self.name=in_name
    def get_next(self):
        try: a=next(self.it)
        except StopIteration: return None
        return {self.name: a}

def quantize_qdq(src, dst, arrays, in_name):
    m=onnx.load(src); inits={t.name:t for t in m.graph.initializer}
    exclude=[]; spatial=[]; other=[]
    for n in m.graph.node:
        if n.op_type not in ("Conv","ConvTranspose"): continue
        w=inits.get(n.input[1]) if len(n.input)>1 else None
        dims=list(w.dims) if w is not None else []
        if len(dims)>=4 and dims[2]==5 and dims[3]==5: spatial.append(n.name)
        else: exclude.append(n.name); other.append((n.name,n.op_type,dims))
    print("QDQ", src.name, "spatial", len(spatial), "excluded", len(exclude), other[:6])
    quantize_static(str(src), str(dst), CalibReader(arrays, in_name),
        quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8, per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv","ConvTranspose"], nodes_to_exclude=exclude)
    onnx.checker.check_model(onnx.load(dst))
    print("quantized", dst.name, os.path.getsize(dst))

ga_path=OUT/"g_a_analysis.onnx"; gs_path=OUT/"g_s_synthesis.onnx"
calib_x=[train_full.images[i].unsqueeze(0).numpy() for i in range(100)]
quantize_qdq(tmp_ga, ga_path, calib_x, "image")
sess_a=ort.InferenceSession(str(ga_path), providers=["CPUExecutionProvider"])
calib_y=[sess_a.run(None, {"image": a})[0] for a in calib_x]
print("g_a out sample range", float(calib_y[0].min()), float(calib_y[0].max()), calib_y[0].shape)
quantize_qdq(tmp_gs, gs_path, calib_y, "latent_y")
sess_s=ort.InferenceSession(str(gs_path), providers=["CPUExecutionProvider"])

def evaluate_qdq(loader):
    model.eval(); eb=model.entropy_bottleneck.eval()
    tot_bpp=tot_psnr=tot_mse=0.0; n=0
    with torch.no_grad():
        for xb,_ in loader:
            x=xb.numpy()
            ys=[]
            for i in range(x.shape[0]):
                ys.append(sess_a.run(None,{"image":x[i:i+1]})[0][0])
            y=torch.from_numpy(np.stack(ys).astype(np.float32))
            yhat,lik=eb(y)
            Nn,_,H,W=x.shape; npix=Nn*H*W
            bpp=torch.log(lik).sum()/(-math.log(2)*npix)
            yh=yhat.numpy(); rec=[]
            for i in range(x.shape[0]):
                rec.append(sess_s.run(None,{"latent_y":yh[i:i+1]})[0][0])
            xhat=torch.from_numpy(np.stack(rec).astype(np.float32))
            mse=F.mse_loss(xhat, torch.from_numpy(x))
            tot_bpp+=bpp.item(); tot_mse+=mse.item(); tot_psnr+=-10*math.log10(max(mse.item(),1e-12)); n+=1
    return tot_psnr/n, tot_bpp/n, tot_mse/n

for name, loader in [("val", val_loader), ("test", test_loader)]:
    p,b,m=evaluate_qdq(loader)
    print(f"QDQ INT8 {name}: PSNR={p:.2f} BPP={b:.4f} MSE={m:.6f} RD={LMBDA*65025*m+b:.4f}")
    with open(OUT/"results.json","w") as f: pass
print("EXPORT_QDQ_DONE")
