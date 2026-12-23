# Reproducing the GDN64 INT8 model

This folder contains the minimal files needed to regenerate the final ONNX
encoder/decoder pair:

- `../g_a_analysis.onnx` (`g_a_analysis_noout.onnx` is byte-identical to
  `Model/int8/gdn64_qdq_noout/g_a_analysis.onnx`)
- `../g_s_synthesis.onnx` (`g_s_synthesis_noout.onnx` is byte-identical to
  `Model/int8/gdn64_qdq_noout/g_s_synthesis.onnx`)

## Files in this bundle

| File | Role |
|---|---|
| `knowledge_disti_int8_64_x_64.py` | FP32-KD training script: CompressAI `bmshj2018_factorized(quality=8)` teacher → `FactorizedPrior(N=128, M=192)` student with GDN kept in float32, warm-started from CompressAI `quality=5`. |
| `kd_q8_gdn_q5/kd_fp32_resume.pt` | **Actual checkpoint used for the final export**: epoch 120 of FP32-KD (36,262,358 B). |
| `export_qdq_gdn.py` | Loads `kd_fp32_resume.pt`, exports float `g_a`/`g_s`, then applies ORT static QDQ to the spatial 5×5 Conv/ConvTranspose layers only (uint8 activations, int8 per-channel weights, MinMax; 100 train calibration images) → `kd_q8_gdn_q5/g_a_analysis.onnx`, `g_s_synthesis.onnx`. |
| `eval_noout.py` | Bypasses the Conv/ConvTranspose output Q/DQ to produce the final `g_a_analysis_noout.onnx` and `g_s_synthesis_noout.onnx`, and evaluates val/test. |
| `job_gdnq5.sh`, `job_exportgdn.sh`, `job_noout.sh` | Original MINOS Slurm environment/command records (W&B key redacted). Adapt paths/venv for your machine; they document package setup and exact flags. |

## Requirements

Recorded environment (`logs/versions.log` on MINOS):
- Python 3.14
- `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`
- `compressai 1.2.8`
- `onnx 1.19.1`, `onnxruntime 1.32.0`
- `numpy`, `Pillow`

The original jobs used the unmodified `compressai-1.2.8.tar.gz` with the
pure-Python `_CXX.py`/`ans.py` stubs and package file patches embedded in the
`job_*.sh` scripts (no CompressAI C++ build needed). If you have a working
CompressAI 1.2.8 installation, that is sufficient.

**Dataset (not included here):** the Aidge 64×64 RGB dataset with
`DataSet/train` (9,632 PNG) and `DataSet/test` (1,248 PNG). File ordering matters
because scripts use sorted file lists:
- training uses the first 10,000 train images (9,500 train / last 500 val)
- QDQ calibration uses the first 100 sorted train images
- evaluation uses the first 1,000 sorted test images

Training (`INIT_Q=5` and teacher `quality=8`) downloads CompressAI pretrained
weights, so internet access is needed for the first run.

## Option A — exact regeneration from the saved checkpoint (recommended)

CPU is enough for export/evaluation. From this folder:

```bash
export DATASET_ROOT=/path/to/gdn64_int8_workspace/DataSet
export OUT_DIR="$PWD/kd_q8_gdn_q5"
python export_qdq_gdn.py
python eval_noout.py
```

Expected outputs:
- `kd_q8_gdn_q5/g_a_analysis.onnx`, `g_s_synthesis.onnx`
- `kd_q8_gdn_q5/g_a_analysis_noout.onnx`, `g_s_synthesis_noout.onnx`
- `kd_q8_gdn_q5/results_noout.json`:
  - val: PSNR **30.51 dB**, BPP **1.3761**
  - test: PSNR **30.74 dB**, BPP **1.3623**

Expected SHA-256 of the final noout files:
```text
de32a1e5af0cd6150dbd4bbea173c5d00f31fc1d482f608a7a5eb065c274ed78  g_a_analysis_noout.onnx
16ad022323c966e9ccfe5e75facb70ae414d6b77b2dd8cfaa740553e5e8c162b  g_s_synthesis_noout.onnx
```
Checkpoint SHA-256:
```text
b07e00d428f2341fa3563167113db95f48947d0a3df88883a9985021c1717085  kd_q8_gdn_q5/kd_fp32_resume.pt
```

## Option B — retrain from scratch

Exact training flags used for the intended run (`job_gdnq5.sh`):

```bash
export DATASET_ROOT=/path/to/gdn64_int8_workspace/DataSet
export OUT_DIR="$PWD/kd_q8_gdn_q5"
REPLACE_GDN=0 INIT_Q=5 LMBDA=0.18 KD_WEIGHT=0.1 \
FP32_LR=2e-4 FP32_EPOCHS=120 QAT_EPOCHS=90 \
python knowledge_disti_int8_64_x_64.py
```

**Important:** the final ONNX files were exported from `kd_fp32_resume.pt`
(FP32-KD epoch 120), **not** from the QAT checkpoint. The original training job
was cancelled during QAT epoch 14 (`slurm_gdnq5_509.out`); `export_qdq_gdn.py`
was then run on `kd_fp32_resume.pt`. For an exact match, either use the provided
checkpoint (Option A) or stop after the FP32-KD phase reaches epoch 120, then run
`export_qdq_gdn.py` and `eval_noout.py`. Running the full script through QAT and
its built-in export produces a different (QAT-based) model.

## Original MINOS execution notes

`job_gdnq5.sh` → `job_exportgdn.sh` → `job_noout.sh` were run on MINOS
(`/ENVS/h26patil-nsp/venv`, `~/aidge_kd`, `enseignement-arm` GB10 GPU). Their
paths are MINOS-specific; the scripts above with `DATASET_ROOT`/`OUT_DIR` are
portable.
