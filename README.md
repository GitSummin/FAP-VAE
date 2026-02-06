# FAP-VAE: Frequency-Aware Prior Variational Autoencoder under Class Imbalance

This repository provides a PyTorch implementation of **Frequency-Aware Prior VAE (FAP-VAE)**, a class-conditional VAE designed to improve latent representations under **class imbalance** by adapting the prior using **class-frequency awareness** and **EMA-updated** prior statistics.

**Publication:** Accepted for publication in *Neurocomputing* (**in press**).  
**Preprint:** An earlier version is available on SSRN (DOI: 10.2139/ssrn.5588052).

---

## Key Components

Core model: `FrequencyAwarePriorVAE`
- **Inverse-frequency prior variance initialization**
- **EMA prior updates** (mean + variance)
- **Class-weighted KL** (tunable with `--kl-class-gamma`)
- Optional **Supervised Contrastive Loss (SupCon)** on latent means

Training/evaluation utilities:
- Unbalanced sampling via `--imbalance "0=0.1,1=0.1,..."`
- Latent-space clustering metrics (NMI/ARI)
- Optional t-SNE visualization (z-space)
- Optional saving of original / reconstruction / sampled images

---

## 1. Repository Structure

```text
.
├── main.py                  # Run training + evaluation
├── run_fapvae.py             # Training loop + evaluation utilities
├── requirements.txt
└── models/
    ├── __init__.py
    ├── base.py               # BaseVAE
    ├── fap_vae.py            # FrequencyAwarePriorVAE (FAP-VAE)
    └── types_.py
````

---

## 2. Installation

### 1) Create environment

```bash
conda create -n fapvae python=3.10 -y
conda activate fapvae
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

---

## 3. Quickstart

### Example: MNIST (gray), balanced, 1 epoch

```bash
python main.py \
  --modalities gray \
  --datasets MNIST \
  --no-pretrain \
  --total-epochs-gray 1 \
  --pretrain-epochs-gray 0
```

### Example: MNIST with class imbalance (classes 0 and 1 reduced to 10%)

```bash
python main.py \
  --modalities gray \
  --datasets MNIST \
  --imbalance "0=0.1,1=0.1" \
  --no-pretrain \
  --total-epochs-gray 50 \
  --pretrain-epochs-gray 0 \
  --save-images \
  --save-tsne
```

---

## 4. Arguments

### Dataset / scope

* `--modalities`: `gray`, `color`, or `color,gray`
* `--datasets`: comma-separated subset (e.g., `MNIST,KMNIST`)
* `--imbalance`: class-fraction spec, e.g. `"0=0.1,1=0.1"` (others default to 1.0)

### Training schedule

* `--no-pretrain`: skip pretraining stage
* `--total-epochs-gray`, `--pretrain-epochs-gray`
* `--total-epochs-color`, `--pretrain-epochs-color`

### FAP-VAE hyperparameters

* `--alpha`: controls inverse-frequency variance scaling (larger → larger prior variance for minority)
* `--momentum`: EMA momentum for prior updates
* `--tau`: global scaling on prior variance (temperature-like factor)
* `--kl-class-gamma`: exponent for class-weighted KL (0 reduces weighting effect)

### SupCon

* `--lambda-supcon`: SupCon strength (0 disables)
* `--supcon-temperature`
* `--supcon-no-detach`: do not detach embeddings in SupCon

### Outputs

* `--save-images`: save original / reconstruction / sampled images
* `--save-tsne`: save z-space t-SNE plot
* `--save-pr`: save confusion + PR plots in latent space

---

## 5. Outputs

By default, outputs are written under a timestamped experiment root, grouped by modality/dataset/imbalance:

```text
results/runs/<exp_name>_<timestamp>/
  gray/MNIST/balanced/FAPVAE/
    history_epoch.csv
    cluster_metrics.json
    fid_scores.json
    result.csv
    last_ckpt.pth
    _DONE
    (optional) tsne_z.png
    (optional) Origin.png / Reconstruction.png / Sample.png / Grid_8x3.png
    (optional) PR / confusion plots
```

Notes:

* Per-epoch training logs are stored in `history_epoch.csv`.
* Clustering results (NMI/ARI etc.) are stored in `cluster_metrics.json`.
* FID scores are stored in `fid_scores.json`.
* `result.csv` stores a compact run summary.
* `last_ckpt.pth` is the final checkpoint.

---

## 6. Paper / Links

* **Journal (accepted, in press):** *Neurocomputing*
* **SSRN (preprint):** [https://ssrn.com/abstract=5588052](https://ssrn.com/abstract=5588052)
* **SSRN DOI:** 10.2139/ssrn.5588052

---

## 7. Citation

If you use this code, please cite the journal article (preferred). You may also cite the SSRN preprint if needed.

```bibtex
@article{kwon2026fapvae_neurocomputing,
  title   = {Frequency-Aware Priors for Variational Autoencoders under Class Imbalance},
  author  = {Kwon, Soomin and Jo, Seongil and Kim, Jaeoh},
  journal = {Neurocomputing},
  year    = {2026},
  note    = {Accepted for publication (in press). Preprint available on SSRN: https://ssrn.com/abstract=5588052},
}
```
---

## 8. License

**Source Code**: Apache-2.0 License
