# ==============================================================================
# Knowledge distillation: CompressAI bmshj2018_factorized(quality=8) teacher
#                        -> INT8-friendly FactorizedPrior student (N=128, M=192)
#                        at 64x64 input resolution (4x4 latent)
#
# Student keeps the exact architecture / QDQ layout of the board pipeline:
#   GDN -> ReLU, QuantStub/DeQuantStub, candidate-A QAT qconfig
#   -> g_a_analysis.onnx + g_s_synthesis.onnx (QDQ INT8)
#
# If compressai is missing, run  !pip install -q compressai  then restart the
# runtime before running this cell (avoids the numpy<2 binary mismatch).
# ==============================================================================
import os, sys, math, json, time, warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision import transforms
from PIL import Image

warnings.filterwarnings("ignore", category=DeprecationWarning)

from compressai.zoo import bmshj2018_factorized
from compressai.models import FactorizedPrior
from torch.ao.quantization import (
    QConfig, FakeQuantize, MovingAverageMinMaxObserver,
    QuantStub, DeQuantStub, get_default_qat_qconfig, prepare_qat, convert,
)

# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------
CONFIG = {
    "tensorboard": False,
    "img_size": 64,
    "dataset_root": os.environ.get("DATASET_ROOT", "/home/user/Aidge/aidge-comp-linux/DataSet"),
    "batch_size": 32,
    "train_samples": 10000,
    "val_samples": 500,
    "eval_samples": 1000,
    "N": 128,                 # student width  (same as board model A)
    "M": 192,                 # student latent channels (same as board model A)
    "lmbda": float(os.environ.get("LMBDA", 0.0130)),  # RD weight for the student
    "teacher_quality": 8,
    "kd_weight": float(os.environ.get("KD_WEIGHT", 0.005)),  # weight of 255^2 * MSE(student_xhat, teacher_xhat)
    "fp32_epochs": int(os.environ.get("FP32_EPOCHS", 90)),
    "qat_epochs": int(os.environ.get("QAT_EPOCHS", 90)),
    "fp32_lr": float(os.environ.get("FP32_LR", 3e-4)),
    "qat_lr": float(os.environ.get("QAT_LR", 3e-5)),
    "aux_lr": 1e-3,
    "seed": 42,
}

BASE_OUT = "/content/drive/MyDrive/int8_factorized_prior_results/kd_q8"
try:
    from google.colab import drive
    if not os.path.ismount("/content/drive"):
        drive.mount("/content/drive")
except ImportError:
    BASE_OUT = os.environ.get("OUT_DIR", "./kd_q8")
os.makedirs(BASE_OUT, exist_ok=True)

torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, "| output:", BASE_OUT)

# ------------------------------------------------------------------------------
# Dataset (Aidge dataset: DataSet/train + DataSet/test, resized to 64x64)
# ------------------------------------------------------------------------------
class FlatImageDataset(torch.utils.data.Dataset):
    """Flat directory of images (no class subfolders), returns (image, 0)."""
    EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

    def __init__(self, root, transform=None, preload=True):
        self.root = Path(root)
        self.transform = transform
        self.files = sorted(
            p for p in self.root.rglob("*")
            if p.is_file() and p.suffix.lower() in self.EXTS
        )
        if not self.files:
            raise FileNotFoundError(f"No images found under {self.root}")
        self.images = [self._load(p) for p in self.files] if preload else None

    def _load(self, path):
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img

    def __len__(self):
        return len(self.files) if self.images is None else len(self.images)

    def __getitem__(self, idx):
        if self.images is not None:
            return self.images[idx], 0
        return self._load(self.files[idx]), 0

tfm = transforms.Compose([
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.ToTensor(),
])
data_root = Path(CONFIG["dataset_root"])
if not (data_root / "train").is_dir():
    alt = Path(str(data_root).replace("Dataset", "DataSet"))
    if (alt / "train").is_dir():
        data_root = alt
print("Dataset root:", data_root)
train_full = FlatImageDataset(data_root / "train", transform=tfm)
eval_full = FlatImageDataset(data_root / "test", transform=tfm)
print(f"Dataset sizes: train={len(train_full)} test={len(eval_full)}")

n_train = min(CONFIG["train_samples"], len(train_full))
n_val = CONFIG["val_samples"]
train_loader = DataLoader(
    Subset(train_full, range(0, n_train - n_val)),
    batch_size=CONFIG["batch_size"], shuffle=True, num_workers=0,
    pin_memory=(device.type == "cuda"),
)
val_loader = DataLoader(
    Subset(train_full, range(n_train - n_val, n_train)),
    batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0,
    pin_memory=(device.type == "cuda"),
)
eval_loader = DataLoader(
    Subset(eval_full, range(min(CONFIG["eval_samples"], len(eval_full)))),
    batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0,
    pin_memory=(device.type == "cuda"),
)

# ------------------------------------------------------------------------------
# Teacher: pretrained CompressAI quality-8 factorized prior (frozen)
# ------------------------------------------------------------------------------
teacher = bmshj2018_factorized(quality=CONFIG["teacher_quality"], pretrained=True)
teacher.eval().to(device)
for p in teacher.parameters():
    p.requires_grad_(False)
print("Teacher loaded: bmshj2018_factorized quality=%d" % CONFIG["teacher_quality"])

# ------------------------------------------------------------------------------
# Student: same INT8-friendly architecture as the board pipeline
# ------------------------------------------------------------------------------
class Int8FactorizedPrior(FactorizedPrior):
    def __init__(self, N=128, M=192):
        super().__init__(N, M)
        self.g_a = self._prepare_seq(self.g_a)
        self.g_s = self._prepare_seq(self.g_s)

    @staticmethod
    def _prepare_seq(seq):
        replace_gdn = os.environ.get("REPLACE_GDN", "1") == "1"
        layers = [QuantStub()]
        for m in seq:
            if m.__class__.__name__ == "GDN":
                if replace_gdn:
                    layers.append(nn.ReLU(inplace=False))
                else:
                    # Keep GDN in float32 between quantized conv blocks.
                    layers.append(DeQuantStub())
                    layers.append(m)
                    layers.append(QuantStub())
            else:
                layers.append(m)
        layers.append(DeQuantStub())
        return nn.Sequential(*layers)

def build_optimizers(model, net_lr, aux_lr):
    net_params = {n for n, p in model.named_parameters()
                  if not n.endswith(".quantiles") and p.requires_grad}
    aux_params = {n for n, p in model.named_parameters()
                  if n.endswith(".quantiles") and p.requires_grad}
    pd = dict(model.named_parameters())
    net_opt = torch.optim.Adam([pd[n] for n in sorted(net_params)], lr=net_lr)
    aux_opt = torch.optim.Adam([pd[n] for n in sorted(aux_params)], lr=aux_lr)
    return net_opt, aux_opt

def compute_rd_loss(out, x, lmbda):
    N, _, H, W = x.size()
    num_pixels = N * H * W
    bpp = sum(torch.log(lik).sum() / (-math.log(2) * num_pixels)
              for lik in out["likelihoods"].values())
    mse = F.mse_loss(out["x_hat"], x)
    return lmbda * (255 ** 2) * mse + bpp, bpp, mse

def train_one_epoch(model, teacher, loader, net_opt, aux_opt, lmbda, kd_w, dev):
    model.train()
    tot_rd = tot_bpp = tot_mse = tot_kd = 0.0
    for x, _ in loader:
        x = x.to(dev)
        with torch.no_grad():
            t_xhat = teacher(x)["x_hat"].detach()

        net_opt.zero_grad()
        aux_opt.zero_grad()
        out = model(x)
        rd, bpp, mse = compute_rd_loss(out, x, lmbda)
        kd = F.mse_loss(out["x_hat"], t_xhat)
        loss = rd + kd_w * (255.0 ** 2) * kd
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        net_opt.step()

        aux_loss = model.aux_loss()
        aux_loss.backward()
        aux_opt.step()

        tot_rd += rd.item(); tot_bpp += bpp.item()
        tot_mse += mse.item(); tot_kd += kd.item()
    n = len(loader)
    return tot_rd / n, tot_bpp / n, tot_mse / n, tot_kd / n

@torch.no_grad()
def evaluate(model, loader, lmbda, dev):
    model.eval()
    tot_rd = tot_bpp = tot_mse = tot_psnr = 0.0
    for x, _ in loader:
        x = x.to(dev)
        out = model(x)
        rd, bpp, mse = compute_rd_loss(out, x, lmbda)
        m = max(mse.item(), 1e-12)
        tot_rd += rd.item(); tot_bpp += bpp.item(); tot_mse += m
        tot_psnr += -10.0 * math.log10(m)
    n = len(loader)
    return {"rd_loss": tot_rd / n, "bpp": tot_bpp / n,
            "mse": tot_mse / n, "psnr_db": tot_psnr / n}

# ------------------------------------------------------------------------------
# Phase 1: FP32 student trained with teacher reconstruction KD
# ------------------------------------------------------------------------------
student = Int8FactorizedPrior(N=CONFIG["N"], M=CONFIG["M"]).to(device)
init_q = int(os.environ.get("INIT_Q", "0"))
if init_q > 0 and not os.path.exists(os.path.join(BASE_OUT, "kd_fp32_resume.pt")):
    from compressai.zoo import bmshj2018_factorized as _bz
    _m = _bz(quality=init_q, pretrained=True).eval()
    _idx_map = {0: 1, 1: 3, 2: 5, 3: 7, 4: 9, 5: 11, 6: 13}
    _sd = {}
    for _k, _v in _m.state_dict().items():
        _kk = _k
        for _p in ("g_a.", "g_s."):
            if _k.startswith(_p):
                _parts = _k.split(".")
                _parts[1] = str(_idx_map[int(_parts[1])])
                _kk = ".".join(_parts)
        _sd[_kk] = _v
    _miss, _unexp = student.load_state_dict(_sd, strict=False)
    print(f"Loaded pretrained INIT_Q={init_q} into GDN student (missing={len(_miss)}, unexpected={len(_unexp)})")
net_opt, aux_opt = build_optimizers(student, CONFIG["fp32_lr"], CONFIG["aux_lr"])
sched_net = torch.optim.lr_scheduler.CosineAnnealingLR(net_opt, T_max=CONFIG["fp32_epochs"], eta_min=1e-6)
sched_aux = torch.optim.lr_scheduler.CosineAnnealingLR(aux_opt, T_max=CONFIG["fp32_epochs"], eta_min=1e-6)

best_path = os.path.join(BASE_OUT, "kd_fp32_best.pt")
fp32_resume_path = os.path.join(BASE_OUT, "kd_fp32_resume.pt")
best_rd = float("inf")
fp32_start_epoch = 1
if os.path.exists(fp32_resume_path):
    ck = torch.load(fp32_resume_path, map_location=device, weights_only=False)
    student.load_state_dict(ck["model"])
    net_opt.load_state_dict(ck["net_opt"])
    aux_opt.load_state_dict(ck["aux_opt"])
    sched_net.load_state_dict(ck["sched_net"])
    sched_aux.load_state_dict(ck["sched_aux"])
    best_rd = ck.get("best_rd", float("inf"))
    fp32_start_epoch = ck["epoch"] + 1
    print(f"Resuming FP32-KD from epoch {fp32_start_epoch} (best val RD={best_rd:.4f})")
for epoch in range(fp32_start_epoch, CONFIG["fp32_epochs"] + 1):
    tr_rd, tr_bpp, tr_mse, tr_kd = train_one_epoch(
        student, teacher, train_loader, net_opt, aux_opt,
        CONFIG["lmbda"], CONFIG["kd_weight"], device)
    sched_net.step(); sched_aux.step()
    val = evaluate(student, val_loader, CONFIG["lmbda"], device)
    tag = ""
    if val["rd_loss"] < best_rd:
        best_rd = val["rd_loss"]
        torch.save(student.state_dict(), best_path)
        tag = " *best*"
    torch.save({
        "epoch": epoch, "model": student.state_dict(),
        "net_opt": net_opt.state_dict(), "aux_opt": aux_opt.state_dict(),
        "sched_net": sched_net.state_dict(), "sched_aux": sched_aux.state_dict(),
        "best_rd": best_rd,
    }, fp32_resume_path)
    print(f"[FP32-KD {epoch:3d}] trRD={tr_rd:.4f} trBPP={tr_bpp:.4f} trMSE={tr_mse:.6f} "
          f"trKD={tr_kd:.6f} | val PSNR={val['psnr_db']:.2f} BPP={val['bpp']:.4f} "
          f"RD={val['rd_loss']:.4f}{tag}")

student.load_state_dict(torch.load(best_path, map_location=device, weights_only=False))

# ------------------------------------------------------------------------------
# Phase 2: QAT with the candidate-A qconfig + teacher KD
# ------------------------------------------------------------------------------
print("\n--- QAT (candidate A qconfig) + KD ---")
student.train()
student.g_a.qconfig = get_default_qat_qconfig("x86")
student.g_s.qconfig = QConfig(
    activation=FakeQuantize.with_args(
        observer=MovingAverageMinMaxObserver, quant_min=0, quant_max=255,
        dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=True),
    weight=FakeQuantize.with_args(
        observer=MovingAverageMinMaxObserver, quant_min=-128, quant_max=127,
        dtype=torch.qint8, qscheme=torch.per_tensor_symmetric, reduce_range=False),
)
prepare_qat(student.g_a, inplace=True)
prepare_qat(student.g_s, inplace=True)
student.to(device)

net_opt, aux_opt = build_optimizers(student, CONFIG["qat_lr"], CONFIG["aux_lr"])
sched_net = torch.optim.lr_scheduler.CosineAnnealingLR(net_opt, T_max=CONFIG["qat_epochs"], eta_min=1e-6)
sched_aux = torch.optim.lr_scheduler.CosineAnnealingLR(aux_opt, T_max=CONFIG["qat_epochs"], eta_min=1e-6)

qat_best_path = os.path.join(BASE_OUT, "kd_qat_best.pt")
qat_resume_path = os.path.join(BASE_OUT, "kd_qat_resume.pt")
best_qat_rd = float("inf")
qat_start_epoch = 1
if os.path.exists(qat_resume_path):
    ck = torch.load(qat_resume_path, map_location=device, weights_only=False)
    student.load_state_dict(ck["model"])
    net_opt.load_state_dict(ck["net_opt"])
    aux_opt.load_state_dict(ck["aux_opt"])
    sched_net.load_state_dict(ck["sched_net"])
    sched_aux.load_state_dict(ck["sched_aux"])
    best_qat_rd = ck.get("best_qat_rd", float("inf"))
    qat_start_epoch = ck["epoch"] + 1
    print(f"Resuming QAT-KD from epoch {qat_start_epoch} (best val RD={best_qat_rd:.4f})")
for epoch in range(qat_start_epoch, CONFIG["qat_epochs"] + 1):
    tr_rd, tr_bpp, tr_mse, tr_kd = train_one_epoch(
        student, teacher, train_loader, net_opt, aux_opt,
        CONFIG["lmbda"], CONFIG["kd_weight"], device)
    sched_net.step(); sched_aux.step()
    val = evaluate(student, val_loader, CONFIG["lmbda"], device)
    tag = ""
    if val["rd_loss"] < best_qat_rd:
        best_qat_rd = val["rd_loss"]
        torch.save(student.state_dict(), qat_best_path)
        tag = " *best*"
    torch.save({
        "epoch": epoch, "model": student.state_dict(),
        "net_opt": net_opt.state_dict(), "aux_opt": aux_opt.state_dict(),
        "sched_net": sched_net.state_dict(), "sched_aux": sched_aux.state_dict(),
        "best_qat_rd": best_qat_rd,
    }, qat_resume_path)
    print(f"[QAT-KD  {epoch:3d}] trRD={tr_rd:.4f} trBPP={tr_bpp:.4f} trMSE={tr_mse:.6f} "
          f"trKD={tr_kd:.6f} | val PSNR={val['psnr_db']:.2f} BPP={val['bpp']:.4f} "
          f"RD={val['rd_loss']:.4f}{tag}")

student.load_state_dict(torch.load(qat_best_path, map_location=device, weights_only=False))

# ------------------------------------------------------------------------------
# Convert to INT8 + export QDQ ONNX (g_a / g_s same as board pipeline)
# ------------------------------------------------------------------------------
import onnx
import onnxruntime as ort

def export_onnx(mod, dummy_in, path, in_name, out_name):
    torch.onnx.export(
        mod, dummy_in, path, export_params=True,
        opset_version=13, do_constant_folding=True,
        input_names=[in_name], output_names=[out_name],
        dynamic_axes={in_name: {0: "batch"}, out_name: {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(path))
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out = sess.run(None, {in_name: dummy_in.numpy()})[0]
    return os.path.getsize(path), list(out.shape)

dummy_x = torch.randn(1, 3, CONFIG["img_size"], CONFIG["img_size"])
dummy_y = torch.randn(1, CONFIG["M"], CONFIG["img_size"] // 16, CONFIG["img_size"] // 16)
ga_path = os.path.join(BASE_OUT, "g_a_analysis.onnx")
gs_path = os.path.join(BASE_OUT, "g_s_synthesis.onnx")
int8_ckpt = os.path.join(BASE_OUT, "factorized_prior_kd_q8_int8.pt")
replace_gdn = os.environ.get("REPLACE_GDN", "1") == "1"

if not replace_gdn:
    # GDN stays float32. Evaluate the QAT fake-quant model as the INT8 proxy,
    # then export plain float ONNX and apply ONNXRuntime QDQ static quantisation
    # to the 5x5 spatial Conv/ConvTranspose layers only (GDN 1x1 convs stay float).
    student.cpu().eval()
    student.update(force=True)
    val_int8 = evaluate(student, val_loader, CONFIG["lmbda"], torch.device("cpu"))
    test_int8 = evaluate(student, eval_loader, CONFIG["lmbda"], torch.device("cpu"))
    print(f"\nQAT/INT8-proxy val : PSNR={val_int8['psnr_db']:.2f} dB BPP={val_int8['bpp']:.4f} RD={val_int8['rd_loss']:.4f}")
    print(f"QAT/INT8-proxy test: PSNR={test_int8['psnr_db']:.2f} dB BPP={test_int8['bpp']:.4f} RD={test_int8['rd_loss']:.4f}")

    student_float = Int8FactorizedPrior(N=CONFIG["N"], M=CONFIG["M"]).cpu().eval()
    sd_src = student.state_dict()
    sd_dst = student_float.state_dict()
    sd_load = {k: v for k, v in sd_src.items()
               if k in sd_dst and sd_dst[k].shape == v.shape}
    missing, unexpected = student_float.load_state_dict(sd_load, strict=False)
    print("float clone loaded keys:", len(sd_load), "missing:", len(missing), "unexpected:", len(unexpected))
    student_float.entropy_bottleneck = student.entropy_bottleneck
    student_float.update(force=True)
    torch.save(student_float.state_dict(), int8_ckpt)

    tmp_ga = os.path.join(BASE_OUT, "_g_a_float.onnx")
    tmp_gs = os.path.join(BASE_OUT, "_g_s_float.onnx")
    print("float g_a export:", export_onnx(student_float.g_a, dummy_x, tmp_ga, "image", "latent_y"))
    print("float g_s export:", export_onnx(student_float.g_s, dummy_y, tmp_gs, "latent_y", "recon_x"))

    from onnxruntime.quantization import (
        CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
        quantize_static,
    )

    class _CalibReader(CalibrationDataReader):
        def __init__(self, arrays, input_name):
            self._it = iter(arrays)
            self._name = input_name
        def get_next(self):
            try:
                arr = next(self._it)
            except StopIteration:
                return None
            return {self._name: arr}

    def _quantize_qdq(src, dst, arrays, in_name):
        m = onnx.load(src)
        inits = {t.name: t for t in m.graph.initializer}
        exclude = []
        spatial = []
        for n in m.graph.node:
            if n.op_type not in ("Conv", "ConvTranspose"):
                continue
            w = inits.get(n.input[1]) if len(n.input) > 1 else None
            dims = list(w.dims) if w is not None else []
            is_spatial = len(dims) >= 4 and dims[2] == 5 and dims[3] == 5
            if is_spatial:
                spatial.append(n.name)
            else:
                exclude.append(n.name)
        print(f"QDQ {os.path.basename(src)}: spatial={len(spatial)} excluded={len(exclude)}")
        quantize_static(
            src, dst, _CalibReader(arrays, in_name),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
            op_types_to_quantize=["Conv", "ConvTranspose"],
            nodes_to_exclude=exclude,
        )
        onnx.checker.check_model(onnx.load(dst))
        return os.path.getsize(dst)

    n_calib = min(100, len(train_full))
    calib_x = [train_full.images[i].unsqueeze(0).numpy() for i in range(n_calib)]
    _quantize_qdq(tmp_ga, ga_path, calib_x, "image")
    sess_a = ort.InferenceSession(ga_path, providers=["CPUExecutionProvider"])
    calib_y = [sess_a.run(None, {"image": a})[0] for a in calib_x]
    _quantize_qdq(tmp_gs, gs_path, calib_y, "latent_y")
    sess_a = ort.InferenceSession(ga_path, providers=["CPUExecutionProvider"])
    out_a = sess_a.run(None, {"image": dummy_x.numpy()})[0]
    sess_s = ort.InferenceSession(gs_path, providers=["CPUExecutionProvider"])
    out_s = sess_s.run(None, {"latent_y": dummy_y.numpy()})[0]
    print("g_a ONNX:", (os.path.getsize(ga_path), list(out_a.shape)))
    print("g_s ONNX:", (os.path.getsize(gs_path), list(out_s.shape)))
else:
    student.cpu().eval()
    student.update(force=True)
    if "qnnpack" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "qnnpack"
    int8_g_a = convert(student.g_a, inplace=False)
    int8_g_s = convert(student.g_s, inplace=False)
    model_int8 = Int8FactorizedPrior(N=CONFIG["N"], M=CONFIG["M"]).cpu().eval()
    model_int8.entropy_bottleneck = student.entropy_bottleneck
    model_int8.g_a = int8_g_a
    model_int8.g_s = int8_g_s

    val_int8 = evaluate(model_int8, val_loader, CONFIG["lmbda"], torch.device("cpu"))
    test_int8 = evaluate(model_int8, eval_loader, CONFIG["lmbda"], torch.device("cpu"))
    print(f"\nINT8 val : PSNR={val_int8['psnr_db']:.2f} dB BPP={val_int8['bpp']:.4f} RD={val_int8['rd_loss']:.4f}")
    print(f"INT8 test: PSNR={test_int8['psnr_db']:.2f} dB BPP={test_int8['bpp']:.4f} RD={test_int8['rd_loss']:.4f}")
    torch.save(model_int8.state_dict(), int8_ckpt)
    print("g_a ONNX:", export_onnx(model_int8.g_a, dummy_x, ga_path, "image", "latent_y"))
    print("g_s ONNX:", export_onnx(model_int8.g_s, dummy_y, gs_path, "latent_y", "recon_x"))
print("Saved to:", BASE_OUT)
