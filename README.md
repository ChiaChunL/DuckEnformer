# 🦆 DuckEnformer

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.4.1-FF6F00.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Platform](https://img.shields.io/badge/platform-Linux-lightgrey.svg)](#installation)
[![Data and model weights on Zenodo](https://img.shields.io/badge/data-Zenodo-1682D4.svg?logo=zenodo&logoColor=white)](https://zenodo.org/records/25079027)

**DuckEnformer** is a deep learning framework for modeling genome-wide regulatory activity in *duck* (*Anas platyrhynchos*), built on an Enformer-style CNN + Transformer architecture. It performs sequence-to-signal prediction for epigenomic assays such as **ATAC-seq** and **CUT&Tag**, and supports downstream variant-effect (allele-specific imbalance) analysis.

[**Download the BigWig tracks and three model checkpoints from Zenodo**](https://zenodo.org/records/25079027) · [Genomic partitions](data/splits/) · [Training configurations](configs/)

---

## ⚙️ Installation

**System requirements:** Python 3.8 (the pinned `tensorflow==2.4.1` does not provide wheels for Python 3.9+ or for Apple Silicon/arm64 macOS). GPU training/inference additionally requires a matching CUDA/cuDNN install (CUDA 11.0). Tested on: Linux x86_64, Python 3.8, CUDA 11.0.

Typical install time on a normal desktop/workstation with a stable internet connection: **a few minutes** (dominated by downloading the pinned TensorFlow/NumPy/pandas wheels).

**Using [uv](https://github.com/astral-sh/uv) (recommended):**
```bash
git clone https://github.com/ChiaChunL/DuckEnformer.git
cd DuckEnformer
uv sync --frozen --python 3.8 --extra ml
source .venv/bin/activate
```

**Using pip:**
```bash
git clone https://github.com/ChiaChunL/DuckEnformer.git
cd DuckEnformer
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[ml]"
```

---

## 🧪 Quick start / Demo

A minimal smoke test that builds the DuckEnformer model and runs one forward pass on a randomly generated one-hot DNA sequence. This does **not** require a trained checkpoint, GPU, or any downloaded data/example dataset — it only verifies that the installation is correct and the model builds and runs.

```bash
python scripts/demo_smoke_test.py
```

**Expected output:**
```
Output shape (duck head): (1, 896, 240)
Elapsed: <a few seconds to ~2 minutes on CPU, faster on GPU>
```

The Inference section below includes a checkpoint-based example for a real duck variant.

---

## 🗂️ Repository layout

```
DuckEnformer/
├── src/
│   ├── models/          # Enformer model (src/models/enformer.py) & attention modules
│   ├── datasets/        # tf.data pipeline (reads TFRecords produced by data prep)
│   ├── engine/          # Trainer, evaluator, inference helpers
│   └── utils/           # Logging, YAML loading, misc helpers
├── scripts/
│   ├── prepare_data/    # BAM -> BigWig, target/track table construction, TFRecord dataset build
│   ├── model_construct/ # SFT and CNN-only training, plus SLURM launchers
│   ├── inference_model/ # Region / variant (allele-specific) inference
│   └── evaluate_model/  # Held-out Pearson correlation evaluation
├── data/splits/         # Fixed contig and window assignments, plus track order
├── configs/
│   ├── duck.yaml         # General training defaults
│   ├── duck_scratch.yaml # DuckEnformer study run
│   ├── duck_sft.yaml     # Supervised fine-tuning
│   ├── cnn_only.yaml     # CNN-only ablation
│   └── dataset/EpigenomicsData.yaml  # Raw data source paths (edit for your setup)
├── train.py              # Single-GPU training entry point
├── train-multiGPUs.py    # Multi-GPU training entry point (tf.distribute.MirroredStrategy)
├── inference.py          # Standalone inference from a trained checkpoint
├── pyproject.toml
└── LICENSE
```

---

## 📊 Data preparation

The [study partitions](data/splits/) contain 8,900 training, 904 validation and 896 test windows from the ASM874695v1 duck assembly. All three models use these windows and the same [240-track order](data/splits/targets.txt). See [contigs.bed](data/splits/contigs.bed), [sequences.bed](data/splits/sequences.bed) and the [window-to-contig table](data/splits/windows_to_contigs.tsv).

For the study split, use the supplied coordinates when preparing TFRecords from the reference FASTA and [BigWig tracks](https://zenodo.org/records/25079027). The training scripts expect `statistics.json` and a `tfrecords/` directory containing ZLIB-compressed `train-*.tfr`, `valid-*.tfr` and `test-*.tfr` shards under `data/processed/duck_l197k_stride50-251225/`. The repository includes the split metadata only.

For a **new dataset**, the following workflow creates a new split. The split script samples genomic intervals and may produce different coordinates from the study.

1. **BAM → BigWig**: `scripts/prepare_data/DuckEpigenomics.bam2bw.py` (or the SLURM wrapper `scripts/prepare_data/runBam2Bw.slurm`).
2. **Track table construction**: `scripts/prepare_data/DuckEpigenomics.createTargets.py` builds the `targets_duck.txt` table consumed by training/inference.
3. **TFRecord dataset construction**: `scripts/prepare_data/split_dataset.sh`.

Step 3 calls [`basenji_data.py`](https://github.com/calico/basenji) from Calico's **basenji** toolkit (Apache-2.0). This tool is **not vendored in this repository**; clone it separately before running the script:

```bash
git clone https://github.com/calico/basenji.git   # pin to a specific commit if reproducing published results
export BASENJI_DIR=/path/to/basenji
```

Then configure the genome FASTA and run:
```bash
FASTA_FILE=/path/to/genome.fa \
BASENJI_DIR="$BASENJI_DIR" \
scripts/prepare_data/split_dataset.sh
```

Set the raw data paths in `configs/dataset/EpigenomicsData.yaml`. In the chosen training YAML, set `data.dataset_root` and `data.dataset_name` to match the TFRecord directory.

---

## 🚀 Training

Run the commands from the repository root. Use the study configuration that matches the model you want to train.

| Model | Training entry point | Study configuration |
| --- | --- | --- |
| DuckEnformer (from scratch) | [train.py](train.py) | [duck_scratch.yaml](configs/duck_scratch.yaml) |
| DuckEnformer-SFT | [train_pretrained_finetune.py](scripts/model_construct/train_pretrained_finetune.py) | [duck_sft.yaml](configs/duck_sft.yaml) |
| CNN-only | [train_cnn_baseline.py](scripts/model_construct/train_cnn_baseline.py) | [cnn_only.yaml](configs/cnn_only.yaml) |

**DuckEnformer and CNN-only.** Choose one of the two commands. The CNN-only ablation sets the number of Transformer layers to zero.

```bash
python train.py --config configs/duck_scratch.yaml
python scripts/model_construct/train_cnn_baseline.py
```

**DuckEnformer-SFT.** Download the [original Enformer Sonnet weights](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/enformer/enformer-training.ipynb) for initialization. The [pre-training check](scripts/model_construct/inspect_pretrained_enformer.py) compares the restored model with TensorFlow Hub and checks gradients on a real training window. Fine-tuning updates the max-pooling trunk and a newly initialized 240-track duck head together.

```bash
(
  set -e
  mkdir -p checkpoints/enformer
  for suffix in index data-00000-of-00001
  do
    file="enformer-fine-tuned-human-1.$suffix"
    curl -fL "https://storage.googleapis.com/dm-enformer/models/enformer/sonnet_weights/$file" -o "checkpoints/enformer/$file"
  done
  (cd checkpoints/enformer && sha256sum -c ../../scripts/model_construct/official_enformer/WEIGHTS.sha256)
  CUDA_VISIBLE_DEVICES="" python scripts/model_construct/inspect_pretrained_enformer.py
  python scripts/model_construct/train_pretrained_finetune.py
)
```

All three training runs select checkpoints by validation Pearson correlation and save them under `checkpoints/duck_enformer/<run_id>/`. Use a new `--run_id` for a separate run. The SFT and CNN-only training commands require a GPU.

For general from-scratch training, `python train.py` and `python train-multiGPUs.py` use [duck.yaml](configs/duck.yaml) by default. The [SLURM launcher](scripts/model_construct/DuckEnformer-train.slurm) supports cluster-specific paths.

---

## 🔮 Inference

Download the selected [Fig. 5 checkpoint from Zenodo](https://zenodo.org/records/25079027). Keep `config.yaml` one level above `best/` when extracting the ZIP. The inference script reads it to select the model architecture. The trained SFT checkpoint can be used directly for inference.

| Model | Zenodo archive | Checkpoint |
|---|---|---|
| DuckEnformer (trained from scratch) | [DuckEnformer_ckpt-37825.zip](https://zenodo.org/records/25079027) | `ckpt-37825` |
| DuckEnformer SFT (pretrained, then fine-tuned) | [DuckEnformer-SFT_ckpt-40050.zip](https://zenodo.org/records/25079027) | `ckpt-40050` |
| CNN-only (convolutional control) | [CNN-only_ckpt-15575.zip](https://zenodo.org/records/25079027) | `ckpt-15575` |

For the Fig. 5g example, extract the forward-strand window around chromosome 3, position 75,030,596 (1-based) from the duck ASM874695v1 reference. Make two FASTA files differing only at that C>T variant.

```python
from pathlib import Path
from pyfaidx import Fasta

genome = Fasta("Anas_platyrhynchos.ASM874695v1.112.dna.toplevel.fa")
ref = str(genome["3"][74932291:75128899]).upper()
assert len(ref) == 196608 and ref[98304] == "C"
Path("ref.fa").write_text(">ref\n" + ref + "\n")
Path("alt.fa").write_text(">alt\n" + ref[:98304] + "T" + ref[98305:] + "\n")
```

Run both alleles with the final duck weights.

```bash
unzip DuckEnformer-SFT_ckpt-40050.zip
python inference.py --ckpt_dir DuckEnformer-SFT/best --fasta ref.fa --out ref.npz
python inference.py --ckpt_dir DuckEnformer-SFT/best --fasta alt.fa --out alt.npz
```

Subtract the two predictions in the variant bin to obtain the thymus H3K27ac effects for PK29 and PK32.

```python
import numpy as np
delta = np.load("alt.npz")["preds"] - np.load("ref.npz")["preds"]
print(delta[0, 448, [138, 142]])  # SFT: approximately [-0.7152, -0.9029]
```

The [region and variant scripts](scripts/inference_model/) and the evaluation script use the same checkpoint loader. For these commands, extract the model directory under `checkpoints/duck_enformer/` and pass its name with `--ckpt` (for example, `--ckpt DuckEnformer-SFT`).

The optional BigWig utilities `bw_track_extract.py` and `eval_region_corrs.py` also require `pyBigWig`.

---

## 📈 Evaluation

`scripts/evaluate_model/DuckEnformer.evaluate.py` computes held-out (train/valid/test) Pearson correlation and track-wise metrics against the config used for training.

---

## 🔁 Reproducibility

Each training run saves a copy of its configuration alongside the checkpoints. SFT and CNN-only use the seeds recorded in their YAML files. The original from-scratch seed was not recorded. Use the published checkpoints to reproduce predictions from the fitted models.

---

## 📦 Data availability

[Zenodo record 25079027](https://zenodo.org/records/25079027) contains the duck ATAC-seq and CUT&Tag BigWig tracks across 24 tissues, three trained model archives and their checksum list. Cite DOI `10.5281/zenodo.25079027` for this version. The [fixed genomic partitions](data/splits/) are also available in this repository.

## 💻 Code availability

This repository provides training and inference for all three models, along with data preparation and evaluation scripts. The [upstream Enformer files](scripts/model_construct/official_enformer/) used for initialization retain their [Apache 2.0 license](scripts/model_construct/official_enformer/LICENSE).

---

## 📄 Citation

If you use DuckEnformer in your research, please cite:

```bibtex
@article{duckenformer2026,
  title   = {A multi-tissue three-dimensional atlas of regulatory elements in duck},
  author  = {Yin, Zhongtao and Li, Zhen and Ming, Shao and Wang, Yanan and Li, Jiajun and Lu, Jingsheng and Lu, Xuemei and Wang, Mingshan and Yang, Fangxi and Hao, Jinping and Zhu, Feng and Ye, Shengqiang and Qian, Yunguo and Zhang, Ziding and Yang, Ning and Pan, Zhangyuan and Fang, Lingzhao and Hou, Zhuocheng},
  journal = {Manuscript under review},
  year    = {2026}
}
```

*(This entry will be updated with the final journal, volume, and DOI upon publication.)*

---

## 🙏 Acknowledgements

DuckEnformer's model architecture is adapted from [Enformer](https://github.com/deepmind/deepmind-research/tree/master/enformer) (Avsec et al., *Nature Methods*, 2021), and data preparation builds on tools from the [Basenji](https://github.com/calico/basenji) toolkit (Kelley et al., *Genome Research*, 2018). We thank the original authors for making their code and models publicly available.

---

## 📜 License

This project (code) is released under the MIT License, free for both academic research and commercial use. See [LICENSE](LICENSE) for details.

---

## ✉️ Contact

We welcome inquiries and collaboration opportunities, including extending DuckEnformer to other avian or livestock species, integrating additional epigenomic assays, or other custom applications. Feel free to contact us at ChiaChun.Le@gmail.com.
