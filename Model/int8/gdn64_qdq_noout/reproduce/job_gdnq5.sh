#!/bin/bash
set -euxo pipefail
echo "[step 0] start $(date)"
source /ENVS/h26patil-nsp/venv/bin/activate
cd "$HOME/aidge_kd"
export PYTHONUNBUFFERED=1
export TORCH_DISABLE_NATIVE_JIT=1
export DATASET_ROOT="$HOME/aidge_kd/DataSet"
export WANDB_API_KEY="${WANDB_API_KEY:-}"  # set in your environment; do not hardcode secrets
echo "[step 1] cleanup tmp"
rm -rf /tmp/aidge_extra /tmp/compressai-1.2.8
mkdir -p /tmp/aidge_extra
echo "[step 2] unzip onnx"
python -m zipfile -e "$HOME/aidge_kd/onnx-1.19.1-cp314-cp314-manylinux2014_aarch64.manylinux_2_17_aarch64.whl" /tmp/aidge_extra
python -m zipfile -e "$HOME/aidge_kd/ml_dtypes-0.7.0-cp314-cp314-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl" /tmp/aidge_extra
echo "[step 3] untar compressai"
cd /tmp
tar xzf "$HOME/aidge_kd/compressai-1.2.8.tar.gz"
python -m zipfile -e "$HOME/aidge_kd/tqdm-4.70.2-py3-none-any.whl" /tmp/aidge_extra
echo "[step 4] patch compressai"
cat > /tmp/compressai-1.2.8/compressai/_CXX.py <<'PYEOF'
import math

def pmf_to_quantized_cdf(pmf, precision):
    scale = 1 << precision
    for p in pmf:
        if p < 0 or not math.isfinite(p):
            raise ValueError(f"Invalid pmf element: {p}")
    cdf = [0] * (len(pmf) + 1)
    for i, p in enumerate(pmf):
        cdf[i + 1] = int(math.floor(float(p) * scale + 0.5))
    total = sum(cdf)
    if total == 0:
        raise ValueError("Invalid pmf: all zero")
    cdf = [(scale * c) // total for c in cdf]
    acc = 0
    for i in range(len(cdf)):
        acc += cdf[i]
        cdf[i] = acc
    cdf[-1] = scale
    for i in range(len(cdf) - 1):
        if cdf[i] == cdf[i + 1]:
            best_freq = 0xFFFFFFFF
            best_steal = -1
            for j in range(len(cdf) - 1):
                freq = cdf[j + 1] - cdf[j]
                if 1 < freq < best_freq:
                    best_freq = freq
                    best_steal = j
            if best_steal < 0:
                raise ValueError("Cannot steal frequency for pmf")
            if best_steal < i:
                for j in range(best_steal + 1, i + 1):
                    cdf[j] -= 1
            else:
                for j in range(i + 1, best_steal + 1):
                    cdf[j] += 1
    return cdf
PYEOF
cat > /tmp/compressai-1.2.8/compressai/ans.py <<'PYEOF'
class _StubCoder:
    def __init__(self, *args, **kwargs):
        pass
    def __getattr__(self, name):
        raise RuntimeError(f"compressai.ans.{name} is unavailable (pure-Python stub, not used for training/export)")

class RansEncoder(_StubCoder):
    pass
class RansDecoder(_StubCoder):
    pass
class BufferedRansEncoder(_StubCoder):
    pass
PYEOF
printf '__version__ = "1.2.8"\ngit_version = "unknown"\n' > /tmp/compressai-1.2.8/compressai/version.py
cat > /tmp/compressai-1.2.8/compressai/__init__.py <<'PYEOF'
from compressai import entropy_models, layers, models, ops, zoo
try:
    from .version import __version__
except ImportError:
    pass
_entropy_coder = "ans"
_available_entropy_coders = [_entropy_coder]
def set_entropy_coder(entropy_coder):
    global _entropy_coder
    if entropy_coder not in _available_entropy_coders:
        raise ValueError(entropy_coder)
    _entropy_coder = entropy_coder
def get_entropy_coder():
    return _entropy_coder
def available_entropy_coders():
    return _available_entropy_coders
PYEOF
cat > /tmp/compressai-1.2.8/compressai/registry/__init__.py <<'PYEOF'
from .torch import (
    CRITERIONS, DATASETS, MODELS, MODULES, OPTIMIZERS, SCHEDULERS,
    register_criterion, register_dataset, register_model, register_module,
    register_optimizer, register_scheduler,
)
PYEOF
cat > /tmp/compressai-1.2.8/compressai/models/__init__.py <<'PYEOF'
from .base import *
from .google import *
from .sensetime import *
from .waseda import *
PYEOF
cat > /tmp/compressai-1.2.8/compressai/zoo/__init__.py <<'PYEOF'
from .image import bmshj2018_factorized
PYEOF
export PYTHONPATH="/tmp/compressai-1.2.8:/tmp/aidge_extra"
cd "$HOME/aidge_kd"
echo "[step 5] imports"
python -u -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "[step 6] torchvision"
python -u -c "import torchvision; print('torchvision', torchvision.__version__)"
echo "[step 7] compressai"
python -u -c "import compressai; print('compressai', compressai.__version__)"
echo "[step 8] onnx/ort"
python -u -c "import onnx, onnxruntime; print('onnx', onnx.__version__, 'ort', onnxruntime.__version__)"
echo "[step 9] versions done"
python -c "import torch, torchvision, compressai, onnx, onnxruntime; print('versions', torch.__version__, torchvision.__version__, compressai.__version__, onnx.__version__, onnxruntime.__version__, torch.cuda.is_available())" 2>&1 | tee logs/versions.log
echo "[step 10] smoke"
python -u smoke_test.py 2>&1 | tee logs/smoke_gdnq5.log
echo "[step 11] training"
REPLACE_GDN=0 INIT_Q=5 LMBDA=0.18 KD_WEIGHT=0.1 FP32_LR=2e-4 FP32_EPOCHS=120 QAT_EPOCHS=90 OUT_DIR=./kd_q8_gdn_q5 python -u knowledge_disti_int8_64_x_64.py 2>&1 | tee logs/train_gdnq5.log
