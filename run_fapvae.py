import os
import json
import math
import random
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import inception_v3

from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from models.fap_vae import FrequencyAwarePriorVAE


# ---------------- Config ----------------
@dataclass
class ExpConfig:
    data_root: str = "./data"
    result_root: str = "results/experiments"
    batch_size: int = 128
    num_workers: int = 2

    epochs_gray: int = 200
    epochs_color: int = 300
    warmup_ratio: float = 0.3

    alpha_grid: List[float] = None
    momentum_grid: List[float] = None
    tau_grid: List[float] = None

    imbalance_fracs: List[float] = None
    imbalance_classes: Tuple[int, int] = (0, 1)

    seed: int = 42
    lr: float = 1e-3

    ce_max: float = 0.7
    recon_pretrain: int = 0
    kld_base_z: float = 0.35
    kld_base_y: float = 0.0

    fid_num_real: int = 10000
    fid_num_fake: int = 10000
    elbo_num_samples: int = 5


CFG = ExpConfig(
    alpha_grid=[5.0, 10.0, 20.0, 30.0, 40.0],
    momentum_grid=[0.985],
    tau_grid=[1.0],
    imbalance_fracs=[0.1],
)


# ---------------- Seeds ----------------
def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------- Datasets ----------------
GRAY_NAMES = {"MNIST", "FashionMNIST", "KMNIST", "USPS"}
COLOR_NAMES = {"CIFAR10", "STL10", "SVHN"}


def make_transform(dataset_name: str) -> transforms.Compose:
    if dataset_name in GRAY_NAMES:
        return transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
        ])
    if dataset_name in COLOR_NAMES:
        return transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])
    raise ValueError(f"Unknown dataset: {dataset_name}")


def build_dataset_dict() -> Dict[str, torch.utils.data.Dataset]:
    droot = CFG.data_root
    return {
        "MNIST": datasets.MNIST(root=droot, train=True, download=True, transform=make_transform("MNIST")),
        "FashionMNIST": datasets.FashionMNIST(root=droot, train=True, download=True, transform=make_transform("FashionMNIST")),
        "KMNIST": datasets.KMNIST(root=droot, train=True, download=True, transform=make_transform("KMNIST")),
        "USPS": datasets.USPS(root=droot, train=True, download=True, transform=make_transform("USPS")),
        "CIFAR10": datasets.CIFAR10(root=droot, train=True, download=True, transform=make_transform("CIFAR10")),
        "STL10": datasets.STL10(root=droot, split="train", download=True, transform=make_transform("STL10")),
        "SVHN": datasets.SVHN(root=droot, split="train", download=True, transform=make_transform("SVHN")),
    }


def create_imbalanced_dataset(dataset, class_fractions: Dict[int, float], num_classes: int = 10) -> Subset:
    class_indices = {i: [] for i in range(num_classes)}
    for idx, (_, label) in enumerate(dataset):
        class_indices[int(label)].append(idx)

    selected_indices = []
    for cls in range(num_classes):
        frac = float(class_fractions.get(cls, 1.0))
        idxs = class_indices[cls]
        n_samples = int(len(idxs) * frac)
        if n_samples <= 0:
            continue
        chosen = np.random.choice(idxs, size=n_samples, replace=False)
        selected_indices.extend(chosen.tolist())

    np.random.shuffle(selected_indices)
    return Subset(dataset, selected_indices)


def build_imbalance_specs(fracs: List[float]) -> List[Optional[Dict[int, float]]]:
    specs = []
    for f in fracs:
        if abs(f - 1.0) < 1e-12:
            specs.append(None)
        else:
            specs.append({int(c): float(f) for c in CFG.imbalance_classes})
    return specs


def create_loader(dataset, imbalance_spec: Optional[Dict[int, float]]) -> Tuple[torch.utils.data.Dataset, DataLoader, str]:
    if imbalance_spec is None:
        tag = "balanced"
        subset = dataset
    else:
        full = {i: 1.0 for i in range(10)}
        for cls, frac in imbalance_spec.items():
            full[int(cls)] = float(frac)
        subset = create_imbalanced_dataset(dataset, full, num_classes=10)
        tag = "_".join([f"{k}{v}" for k, v in imbalance_spec.items()])

    loader = DataLoader(
        subset,
        batch_size=CFG.batch_size,
        shuffle=True,
        num_workers=CFG.num_workers,
        pin_memory=True,
    )
    return subset, loader, tag


# ---------------- Model ----------------
def build_fapvae(dataset_name: str, alpha: float, momentum: float, tau: float) -> FrequencyAwarePriorVAE:
    is_gray = dataset_name in GRAY_NAMES
    in_ch = 1 if is_gray else 3
    img_size = 32 if is_gray else 64

    return FrequencyAwarePriorVAE(
        in_channels=in_ch,
        img_size=img_size,
        latent_dim=128,
        num_classes=10,
        hidden_dims=[32, 64, 128, 256, 512],
        alpha=alpha,
        momentum=momentum,
        global_tau=tau,
        recon_loss="huber",
        recon_mode="sum_per_sample",
        use_class_weighted_kl=True,
        kl_class_gamma=0.5,
        lambda_supcon=0.05,
        supcon_temperature=0.2,
        supcon_detach=True,
        norm_type="gn",
        gn_groups=8,
        use_freq_init=True,
        use_prior_ema=True,
    )


# ---------------- Result root (unique) ----------------
def make_run_root() -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = os.path.join(CFG.result_root, f"fapvae_{stamp}")
    suffix = 0
    while os.path.exists(root):
        suffix += 1
        root = os.path.join(CFG.result_root, f"fapvae_{stamp}_v{suffix:02d}")
    os.makedirs(root, exist_ok=False)
    return root


# ===================== Model-agnostic helpers =====================
def safe_encode(model, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    try:
        res = model.encode(x)
        if isinstance(res, (tuple, list)) and len(res) >= 2:
            mu, logvar = res[:2]
            return mu, logvar
    except Exception:
        pass

    out = model(x)
    if isinstance(out, (tuple, list)):
        if len(out) >= 4 and torch.is_tensor(out[2]) and torch.is_tensor(out[3]) and out[2].dim() == 2 and out[3].dim() == 2:
            return out[2], out[3]
        if len(out) >= 3 and torch.is_tensor(out[1]) and torch.is_tensor(out[2]) and out[1].dim() == 2 and out[2].dim() == 2:
            return out[1], out[2]

    raise RuntimeError("safe_encode: could not infer (mu, logvar) from model output.")


@torch.no_grad()
def safe_decode(model, z: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "decode") and callable(getattr(model, "decode")):
        try:
            return model.decode(z)
        except Exception:
            pass
    if hasattr(model, "sample") and callable(getattr(model, "sample")):
        n = z.shape[0]
        device = z.device
        try:
            return model.sample(n, device)
        except Exception:
            try:
                return model.sample(n, current_device=device)
            except Exception:
                pass
    raise RuntimeError("safe_decode: both decode() and sample() failed.")


@torch.no_grad()
def safe_forward_reconstruct(model, x: torch.Tensor) -> torch.Tensor:
    try:
        out = model(x)
        if isinstance(out, (tuple, list)) and len(out) >= 1 and torch.is_tensor(out[0]):
            return out[0]
        if torch.is_tensor(out) and out.dim() == 4:
            return out
    except Exception:
        pass
    mu, _ = safe_encode(model, x)
    return safe_decode(model, mu)


@torch.no_grad()
def safe_sample(model, n: int, device: torch.device) -> Optional[torch.Tensor]:
    if hasattr(model, "sample") and callable(getattr(model, "sample")):
        try:
            return model.sample(n, device)
        except Exception:
            try:
                return model.sample(n, current_device=device)
            except Exception:
                pass

    zdim = getattr(model, "latent_dim", None) or getattr(model, "z_dim", None) or getattr(model, "latent_size", None)
    if zdim is None:
        return None
    z = torch.randn(n, int(zdim), device=device)
    try:
        return safe_decode(model, z)
    except Exception:
        return None


def tensor_to_01(x: torch.Tensor) -> torch.Tensor:
    if x.min() < 0.0 or x.max() > 1.0:
        x = torch.sigmoid(x) if (x.max() > 3.0 or x.min() < -3.0) else (x + 1.0) / 2.0
    return x.clamp(0.0, 1.0)


def _postprocess_recon_for_bce(x_recon: torch.Tensor) -> torch.Tensor:
    if x_recon.min() < 0.0 or x_recon.max() > 1.0:
        x_recon = (x_recon + 1.0) / 2.0
    return x_recon.clamp(0.0, 1.0)


# ===================== Eval helpers =====================
@torch.no_grad()
def evaluate_clustering_epoch(model, data_loader, device, max_samples=20000, n_init=10):
    model.eval()
    mus, zs, ys = [], [], []
    seen = 0

    for x, y in data_loader:
        x = x.to(device)
        try:
            mu, _ = safe_encode(model, x)
            z = F.normalize(mu, p=2, dim=1)
        except Exception:
            return None, None, None, None
        mus.append(mu.detach().cpu().numpy())
        zs.append(z.detach().cpu().numpy())
        ys.append(y.numpy())
        seen += x.size(0)
        if seen >= max_samples:
            break

    if not mus:
        return None, None, None, None

    MU = np.concatenate(mus, axis=0)
    Z = np.concatenate(zs, axis=0)
    Y = np.concatenate(ys, axis=0)

    finite_mask = np.isfinite(MU).all(axis=1) & np.isfinite(Z).all(axis=1)
    if not finite_mask.any():
        print("[WARN] evaluate_clustering_epoch: all features are NaN/Inf, skipping KMeans.")
        return None, None, None, None

    MU = MU[finite_mask]
    Z = Z[finite_mask]
    Y = Y[finite_mask]

    if MU.shape[0] < 10:
        print(f"[WARN] evaluate_clustering_epoch: only {MU.shape[0]} finite samples, skipping KMeans.")
        return None, None, None, None

    km_mu = KMeans(n_clusters=10, n_init=n_init).fit(MU)
    pred_mu = km_mu.labels_
    nmi_mu = normalized_mutual_info_score(Y, pred_mu)
    ari_mu = adjusted_rand_score(Y, pred_mu)

    km_z = KMeans(n_clusters=10, n_init=n_init).fit(Z)
    pred_z = km_z.labels_
    nmi_z = normalized_mutual_info_score(Y, pred_z)
    ari_z = adjusted_rand_score(Y, pred_z)

    return float(nmi_mu), float(ari_mu), float(nmi_z), float(ari_z)


@torch.no_grad()
def evaluate_vae_final(model, data_loader, device, n_clusters=10, save_dir: Optional[str] = None):
    model.eval()
    mus, zs, labels = [], [], []

    for x, y in data_loader:
        x = x.to(device)
        try:
            mu, _ = safe_encode(model, x)
            z = F.normalize(mu, p=2, dim=1)
        except Exception:
            return None, None, None, None
        mus.append(mu.cpu().numpy())
        zs.append(z.cpu().numpy())
        labels.append(y.numpy())

    MU = np.concatenate(mus, axis=0)
    Z = np.concatenate(zs, axis=0)
    L = np.concatenate(labels, axis=0)

    finite_mask = np.isfinite(MU).all(axis=1) & np.isfinite(Z).all(axis=1)
    if not finite_mask.any():
        print("[WARN] evaluate_vae_final: all features are NaN/Inf, skipping KMeans.")
        return None, None, None, None

    MU = MU[finite_mask]
    Z = Z[finite_mask]
    L = L[finite_mask]

    if MU.shape[0] < n_clusters:
        print(f"[WARN] evaluate_vae_final: only {MU.shape[0]} finite samples, skipping KMeans.")
        return None, None, None, None

    km_mu = KMeans(n_clusters=n_clusters, n_init=10).fit(MU)
    pred_mu = km_mu.labels_
    nmi_mu = normalized_mutual_info_score(L, pred_mu)
    ari_mu = adjusted_rand_score(L, pred_mu)

    km_z = KMeans(n_clusters=n_clusters, n_init=10).fit(Z)
    pred_z = km_z.labels_
    nmi_z = normalized_mutual_info_score(L, pred_z)
    ari_z = adjusted_rand_score(L, pred_z)

    print(f"[FINAL]  NMI={nmi_mu:.4f}, ARI={ari_mu:.4f}")
    print(f"[FINAL]  z-space NMI={nmi_z:.4f}, ARI={ari_z:.4f}")

    cm_mu = confusion_matrix(L, pred_mu)
    prec_mu, rec_mu, f1_mu, sup_mu = precision_recall_fscore_support(L, pred_mu, average=None, zero_division=0)

    cm_z = confusion_matrix(L, pred_z)
    prec_z, rec_z, f1_z, sup_z = precision_recall_fscore_support(L, pred_z, average=None, zero_division=0)

    metrics = {
        "nmi_mu": float(nmi_mu),
        "ari_mu": float(ari_mu),
        "nmi_z": float(nmi_z),
        "ari_z": float(ari_z),
        "confusion_mu": cm_mu.tolist(),
        "precision_mu": prec_mu.tolist(),
        "recall_mu": rec_mu.tolist(),
        "f1_mu": f1_mu.tolist(),
        "support_mu": sup_mu.tolist(),
        "confusion_z": cm_z.tolist(),
        "precision_z": prec_z.tolist(),
        "recall_z": rec_z.tolist(),
        "f1_z": f1_z.tolist(),
        "support_z": sup_z.tolist(),
    }

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "cluster_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    return MU, Z, L, metrics


def visualize_tsne_final(zs: np.ndarray, labels: np.ndarray, save_path: str) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    z_tsne = TSNE(n_components=2, random_state=42).fit_transform(zs)
    plt.figure(figsize=(8, 6))
    sc = plt.scatter(z_tsne[:, 0], z_tsne[:, 1], c=labels, cmap="tab10", s=10)
    plt.colorbar(sc, ticks=range(len(np.unique(labels))))
    plt.title("t-SNE of Latent Space")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ===================== ELBO =====================
@torch.no_grad()
def compute_elbo(model, data_loader, device, num_samples=5, save_dir: Optional[str] = None) -> float:
    model.eval()
    elbo_total, recon_total, kl_total, n_data = 0.0, 0.0, 0.0, 0

    def _align_pred_to_target(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.dim() == 4 and target.dim() == 4:
            if pred.shape[2:] != target.shape[2:]:
                pred = F.interpolate(pred, size=target.shape[2:], mode="bilinear", align_corners=False)
            if pred.shape[1] != target.shape[1]:
                cp, ct = pred.shape[1], target.shape[1]
                if cp == 1 and ct == 3:
                    pred = pred.repeat(1, 3, 1, 1)
                elif cp == 3 and ct == 1:
                    pred = pred.mean(dim=1, keepdim=True)
        return pred

    for x, y in data_loader:
        x = x.to(device)
        y = y.to(device)
        bsz = x.size(0)
        n_data += bsz

        recon_sum = 0.0
        kl_sum = 0.0

        for _ in range(num_samples):
            out = model(x, labels=y)

            if isinstance(out, (tuple, list)):
                if hasattr(model, "loss_function"):
                    try:
                        ld = model.loss_function(*out, M_N=1.0)
                        if "Reconstruction_Loss" in ld:
                            re = ld["Reconstruction_Loss"]
                        elif "recon_loss" in ld:
                            re = ld["recon_loss"]
                        else:
                            re = torch.tensor(0.0, device=device)

                        if "KLD" in ld and ld["KLD"] is not None:
                            kl_val = float(ld["KLD"])
                        else:
                            kz = float(ld.get("KLD_Z", 0.0) or 0.0)
                            ky = float(ld.get("KLD_Y", 0.0) or 0.0)
                            kl_val = kz + ky

                        recon_add = float(re)
                    except Exception:
                        x_recon_raw = out[0]
                        xpp = _postprocess_recon_for_bce(x_recon_raw)
                        xpp = _align_pred_to_target(xpp, x)
                        try:
                            recon_add = F.binary_cross_entropy(xpp, x, reduction="sum").item()
                        except Exception:
                            recon_add = F.mse_loss(_align_pred_to_target(x_recon_raw, x), x, reduction="sum").item()
                        kl_val = 0.0
                else:
                    x_recon_raw = out[0]
                    xpp = _postprocess_recon_for_bce(x_recon_raw)
                    xpp = _align_pred_to_target(xpp, x)
                    try:
                        recon_add = F.binary_cross_entropy(xpp, x, reduction="sum").item()
                    except Exception:
                        recon_add = F.mse_loss(_align_pred_to_target(x_recon_raw, x), x, reduction="sum").item()
                    kl_val = 0.0

                recon_sum += float(recon_add)
                kl_sum += float(kl_val)
            else:
                x_recon_raw = out
                xpp = _postprocess_recon_for_bce(x_recon_raw)
                xpp = _align_pred_to_target(xpp, x)
                try:
                    recon_add = F.binary_cross_entropy(xpp, x, reduction="sum").item()
                except Exception:
                    recon_add = F.mse_loss(_align_pred_to_target(x_recon_raw, x), x, reduction="sum").item()
                recon_sum += recon_add
                kl_sum += 0.0

        recon_avg_batch = recon_sum / num_samples
        kl_avg_batch = kl_sum / num_samples

        elbo_total += (recon_avg_batch / bsz + kl_avg_batch) * bsz
        recon_total += (recon_avg_batch / bsz) * bsz
        kl_total += kl_avg_batch * bsz

    avg_nllkl = elbo_total / max(n_data, 1)
    avg_recon = recon_total / max(n_data, 1)
    avg_kl = kl_total / max(n_data, 1)
    true_elbo = -(avg_nllkl)

    print(f"[ELBO] true_elbo={true_elbo:.4f} (recon={avg_recon:.4f}, kl={avg_kl:.4f})")

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "eval_elbo.json"), "w", encoding="utf-8") as f:
            json.dump({"true_elbo": float(true_elbo), "recon": float(avg_recon), "kl": float(avg_kl)}, f, indent=2)

    return float(true_elbo)


# ===================== FID =====================
_INCEPTION_CACHE = None


def _get_inception(device: torch.device):
    global _INCEPTION_CACHE
    if _INCEPTION_CACHE is None:
        try:
            from torchvision.models import Inception_V3_Weights
            weights = Inception_V3_Weights.IMAGENET1K_V1
            inc = inception_v3(weights=weights)
        except Exception:
            inc = inception_v3(pretrained=True)

        inc.aux_logits = False
        inc.fc = nn.Identity()
        inc.eval()
        inc.to(device)
        _INCEPTION_CACHE = inc
    return _INCEPTION_CACHE


@torch.no_grad()
def _inception_features(imgs: torch.Tensor, device: torch.device) -> np.ndarray:
    imgs = tensor_to_01(imgs)
    if imgs.size(1) == 1:
        imgs = imgs.repeat(1, 3, 1, 1)
    imgs = F.interpolate(imgs, size=(299, 299), mode="bilinear", align_corners=False)

    inc = _get_inception(device)
    feats = inc(imgs)
    feats = feats.view(feats.size(0), -1).cpu().numpy()
    return feats


def _calculate_fid(act1: np.ndarray, act2: np.ndarray) -> float:
    mu1, mu2 = act1.mean(axis=0), act2.mean(axis=0)
    sigma1 = np.cov(act1, rowvar=False)
    sigma2 = np.cov(act2, rowvar=False)
    diff = mu1 - mu2

    eps = 1e-6
    try:
        from numpy.linalg import eigh

        w1, v1 = eigh(sigma1)
        w1 = np.maximum(w1, 0)
        sqrt1 = v1 @ np.diag(np.sqrt(w1 + eps)) @ v1.T

        prod = sqrt1 @ sigma2 @ sqrt1
        w2, v2 = eigh(prod)
        w2 = np.maximum(w2, 0)
        covmean = v2 @ np.diag(np.sqrt(w2 + eps)) @ v2.T
    except Exception:
        covmean = np.zeros_like(sigma1)

    tr_covmean = np.trace(covmean)
    fid = diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean
    return float(np.real(fid))


@torch.no_grad()
def compute_fid_for_model(
    model,
    data_loader,
    device,
    num_real: int = 10000,
    num_fake: int = 10000,
    save_dir: Optional[str] = None
):
    model.eval()
    real_acts = []
    fake_sample_acts = []
    fake_recon_acts = []

    real_seen = 0
    fake_sample_seen = 0
    fake_recon_seen = 0

    for x, _ in data_loader:
        x = x.to(device)
        bsz = x.size(0)

        if real_seen < num_real:
            n = min(bsz, num_real - real_seen)
            xr = x[:n]
            real_acts.append(_inception_features(xr, device))
            real_seen += n

        if fake_sample_seen < num_fake:
            n = min(bsz, num_fake - fake_sample_seen)
            xs = safe_sample(model, n, device)
            if xs is not None:
                fake_sample_acts.append(_inception_features(xs, device))
                fake_sample_seen += xs.size(0)

        if fake_recon_seen < num_fake:
            n = min(bsz, num_fake - fake_recon_seen)
            xr_small = x[:n]
            xrec = safe_forward_reconstruct(model, xr_small)
            fake_recon_acts.append(_inception_features(xrec, device))
            fake_recon_seen += n

        if real_seen >= num_real and fake_sample_seen >= num_fake and fake_recon_seen >= num_fake:
            break

    if not real_acts or not fake_sample_acts or not fake_recon_acts:
        print("[WARN] FID: insufficient features, returning None.")
        return None, None

    real_acts = np.concatenate(real_acts, axis=0)
    fake_sample_acts = np.concatenate(fake_sample_acts, axis=0)
    fake_recon_acts = np.concatenate(fake_recon_acts, axis=0)

    fid_sample = _calculate_fid(real_acts, fake_sample_acts)
    fid_recon = _calculate_fid(real_acts, fake_recon_acts)

    print(f"[FID] sample={fid_sample:.4f}, recon={fid_recon:.4f}")

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "fid_scores.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "fid_sample": float(fid_sample),
                    "fid_recon": float(fid_recon),
                    "num_real": int(real_seen),
                    "num_fake_sample": int(fake_sample_seen),
                    "num_fake_recon": int(fake_recon_seen),
                },
                f,
                indent=2,
            )

    return float(fid_sample), float(fid_recon)


# ===================== Visualization =====================
@torch.no_grad()
def save_images_for_eval(model, data_loader, device, save_dir: str, model_id: str) -> None:
    import torchvision.utils as vutils

    out_dir = os.path.join(save_dir, model_id)
    os.makedirs(out_dir, exist_ok=True)
    model.eval()

    grid_size = 12
    num_per_grid = grid_size * grid_size

    def _pad_to_n(x: torch.Tensor, n: int) -> torch.Tensor:
        b = x.size(0)
        if b == n:
            return x
        if b > n:
            return x[:n]
        reps = (n + b - 1) // b
        x_rep = x.repeat(reps, 1, 1, 1)
        return x_rep[:n]

    xs, recons = [], []
    collected = 0
    for x, _ in data_loader:
        x = x.to(device)
        x_rec_raw = safe_forward_reconstruct(model, x)
        xs.append(x)
        recons.append(x_rec_raw)
        collected += x.size(0)
        if collected >= num_per_grid:
            break

    if not xs:
        print("[WARN] save_images_for_eval: no data collected.")
        return

    x = torch.cat(xs, 0)
    x_recon = torch.cat(recons, 0)

    x = tensor_to_01(x)
    x_recon = tensor_to_01(x_recon)
    x = _pad_to_n(x, num_per_grid)
    x_recon = _pad_to_n(x_recon, num_per_grid)

    samples = safe_sample(model, num_per_grid, device)
    if samples is not None:
        samples = tensor_to_01(samples)
        samples = _pad_to_n(samples, num_per_grid)

    C = x.size(1)

    def _match_channels(t: Optional[torch.Tensor], c_target: int) -> Optional[torch.Tensor]:
        if t is None:
            return None
        if t.size(1) == c_target:
            return t
        if t.size(1) == 1 and c_target == 3:
            return t.repeat(1, 3, 1, 1)
        if t.size(1) == 3 and c_target == 1:
            return t.mean(dim=1, keepdim=True)
        return t

    x = _match_channels(x, C)
    x_recon = _match_channels(x_recon, C)
    samples = _match_channels(samples, C) if samples is not None else None

    vutils.save_image(x, os.path.join(out_dir, "Origin.png"), normalize=False, nrow=grid_size)
    vutils.save_image(x_recon, os.path.join(out_dir, "Reconstruction.png"), normalize=False, nrow=grid_size)
    if samples is not None:
        vutils.save_image(samples, os.path.join(out_dir, "Sample.png"), normalize=False, nrow=grid_size)

    n_per_row = 8
    if samples is not None and x.size(0) >= n_per_row and x_recon.size(0) >= n_per_row and samples.size(0) >= n_per_row:
        grid = torch.cat([x[:n_per_row], x_recon[:n_per_row], samples[:n_per_row]], dim=0)
        vutils.save_image(grid, os.path.join(out_dir, "Grid_8x3.png"), normalize=False, nrow=n_per_row)


# ===================== Training =====================
def train_vae(
    model,
    train_loader,
    optimizer,
    device,
    epochs: int,
    warmup_epochs: Optional[int] = None,
    ce_max: float = 1.0,
    recon_pretrain: int = 0,
    kld_base_z: float = 1.0,
    kld_base_y: float = 0.5,
    run_dir: Optional[str] = None
) -> pd.DataFrame:
    model.train()
    epoch_rows = []

    if warmup_epochs is None:
        warmup_epochs = max(10, int(0.4 * epochs))

    def ramp(e: int, T: int, delay: int = 5) -> float:
        if e < delay:
            return 0.0
        if T <= delay + 1:
            return 1.0
        x = min(max((e + 1 - delay) / (T - delay), 0.0), 1.0)
        return 0.5 * (1 - math.cos(math.pi * x))

    for epoch in range(epochs):
        start_t = time.time()

        warm_ratio = ramp(epoch, warmup_epochs, delay=5)
        kld_w_z = kld_base_z * warm_ratio
        _ = kld_base_y * warm_ratio
        _ = 0.0 if (epoch + 1) <= recon_pretrain else (ce_max * warm_ratio)

        total_loss = 0.0
        recon_loss_sum = 0.0
        kl_loss_sum = 0.0
        kld_beta_sum = 0.0
        kld_beta_cnt = 0
        kld_weighted_sum = 0.0
        centroid_reg_sum = 0.0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            out = model(x, labels=y)
            loss_dict = model.loss_function(*out, M_N=kld_w_z, labels=y)
            loss = loss_dict["loss"]
            loss.backward()
            optimizer.step()

            if hasattr(model, "update_prior"):
                try:
                    mu, logvar = safe_encode(model, x)
                    model.update_prior(mu.detach(), logvar.detach(), y)
                except Exception:
                    pass

            total_loss += float(loss.item())
            recon_loss_sum += float(loss_dict.get("Reconstruction_Loss", 0.0))

            if "KLD" in loss_dict and loss_dict["KLD"] is not None:
                kl_eff = float(loss_dict["KLD"])
            else:
                kz = float(loss_dict.get("KLD_Z", 0.0) or 0.0)
                ky = float(loss_dict.get("KLD_Y", 0.0) or 0.0)
                kl_eff = kz + ky
            kl_loss_sum += float(kl_eff)

            if "KLD_beta" in loss_dict and loss_dict["KLD_beta"] is not None:
                kld_beta_sum += float(loss_dict["KLD_beta"])
                kld_beta_cnt += 1
            if "KLD_weighted" in loss_dict and loss_dict["KLD_weighted"] is not None:
                kld_weighted_sum += float(loss_dict["KLD_weighted"])
            if "Centroid_Reg" in loss_dict and loss_dict["Centroid_Reg"] is not None:
                centroid_reg_sum += float(loss_dict["Centroid_Reg"])

        epoch_time = time.time() - start_t
        kld_beta_mean = (kld_beta_sum / max(kld_beta_cnt, 1)) if kld_beta_cnt > 0 else None

        nmi_mu, ari_mu, nmi_z, ari_z = evaluate_clustering_epoch(
            model, train_loader, device, max_samples=20000, n_init=10
        )

        beta_str = f"{kld_beta_mean:.2f}" if isinstance(kld_beta_mean, (int, float)) else "NA"
        use_z = (warm_ratio >= 0.6)

        if None not in (nmi_mu, ari_mu, nmi_z, ari_z):
            disp_nmi = nmi_z if use_z else nmi_mu
            disp_ari = ari_z if use_z else ari_mu
            src = "z" if use_z else "mu"
            print(
                f"[EPOCH {epoch+1}] loss={total_loss:.2f} recon={recon_loss_sum:.2f} kl_raw={kl_loss_sum:.2f} "
                f"beta={beta_str} time={epoch_time:.2f}s | "
                f"cluster({src}) nmi={disp_nmi:.4f} ari={disp_ari:.4f} "
                f"(mu={nmi_mu:.4f}/{ari_mu:.4f}, z={nmi_z:.4f}/{ari_z:.4f})"
            )
        else:
            print(
                f"[EPOCH {epoch+1}] loss={total_loss:.2f} recon={recon_loss_sum:.2f} kl_raw={kl_loss_sum:.2f} "
                f"beta={beta_str} time={epoch_time:.2f}s | cluster=skip"
            )

        epoch_rows.append({
            "epoch": epoch + 1,
            "epoch_time": float(epoch_time),
            "total_loss": float(total_loss),
            "recon_loss": float(recon_loss_sum),
            "kl_loss": float(kl_loss_sum),
            "kld_beta": kld_beta_mean,
            "kld_weighted": (float(kld_weighted_sum) if kld_weighted_sum > 0 else None),
            "centroid_reg": (float(centroid_reg_sum) if centroid_reg_sum > 0 else None),
            "nmi_mu": nmi_mu,
            "ari_mu": ari_mu,
            "nmi_z": nmi_z,
            "ari_z": ari_z,
        })

    df = pd.DataFrame(epoch_rows)
    if run_dir is not None:
        os.makedirs(run_dir, exist_ok=True)
        df.to_csv(os.path.join(run_dir, "history_epoch.csv"), index=False)
    return df


# ---------------- Main runner ----------------
def run_all_experiments() -> None:
    set_global_seed(CFG.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_root = make_run_root()
    print(f"[RUN_ROOT] {run_root}")

    dataset_dict = build_dataset_dict()
    imbalance_grid = build_imbalance_specs(CFG.imbalance_fracs)

    all_rows = []

    for dataset_name, dataset_obj in dataset_dict.items():
        epochs = CFG.epochs_gray if dataset_name in GRAY_NAMES else CFG.epochs_color
        warmup_epochs = int(CFG.warmup_ratio * epochs)

        for imbalance_spec in imbalance_grid:
            if imbalance_spec is None:
                continue

            dataset, loader, imbalance_tag = create_loader(dataset_obj, imbalance_spec)

            for alpha in CFG.alpha_grid:
                for momentum in CFG.momentum_grid:
                    for tau in CFG.tau_grid:
                        exp_id = f"{dataset_name}/{imbalance_tag}/a{alpha}_m{momentum}_t{tau}"
                        out_dir = os.path.join(run_root, exp_id)
                        os.makedirs(out_dir, exist_ok=True)

                        done_flag = os.path.join(out_dir, "_DONE")
                        if os.path.exists(done_flag):
                            print(f"[SKIP] {exp_id}")
                            continue

                        print(f"[START] {exp_id} (epochs={epochs})")

                        model = build_fapvae(dataset_name, alpha, momentum, tau).to(device)

                        if getattr(model, "use_freq_init", True) and hasattr(model, "init_prior_with_frequencies"):
                            counts = torch.zeros(10, dtype=torch.long)
                            for _, yb in loader:
                                counts += torch.bincount(yb, minlength=10)
                            model.init_prior_with_frequencies(counts.float())

                        optimizer = torch.optim.Adam(model.parameters(), lr=CFG.lr)

                        history_df = train_vae(
                            model, loader, optimizer, device,
                            epochs=epochs,
                            warmup_epochs=warmup_epochs,
                            ce_max=CFG.ce_max,
                            recon_pretrain=CFG.recon_pretrain,
                            kld_base_z=CFG.kld_base_z,
                            kld_base_y=CFG.kld_base_y,
                            run_dir=out_dir,
                        )

                        total_time = float(history_df["epoch_time"].sum())
                        avg_time = float(history_df["epoch_time"].mean())
                        print(f"[TIME] total={total_time:.2f}s avg_epoch={avg_time:.2f}s")

                        MU, Z, y_true, metrics = evaluate_vae_final(model, loader, device, n_clusters=10, save_dir=out_dir)

                        if MU is not None:
                            visualize_tsne_final(MU, y_true, os.path.join(out_dir, "tsne_mu.png"))
                            visualize_tsne_final(Z, y_true, os.path.join(out_dir, "tsne_z.png"))

                        save_images_for_eval(model, loader, device, save_dir=out_dir, model_id="images")

                        elbo = compute_elbo(model, loader, device, num_samples=CFG.elbo_num_samples, save_dir=out_dir)
                        fid_sample, fid_recon = compute_fid_for_model(
                            model, loader, device,
                            num_real=CFG.fid_num_real,
                            num_fake=CFG.fid_num_fake,
                            save_dir=out_dir,
                        )

                        summary = {
                            "dataset": dataset_name,
                            "imbalance_tag": imbalance_tag,
                            "alpha": float(alpha),
                            "momentum": float(momentum),
                            "tau": float(tau),
                            "epochs": int(epochs),
                            "total_time": float(total_time),
                            "avg_epoch_time": float(avg_time),
                            "elbo": float(elbo),
                            "fid_sample": (float(fid_sample) if fid_sample is not None else None),
                            "fid_recon": (float(fid_recon) if fid_recon is not None else None),
                        }
                        if metrics is not None:
                            summary.update({
                                "final_nmi_mu": float(metrics["nmi_mu"]),
                                "final_ari_mu": float(metrics["ari_mu"]),
                                "final_nmi_z": float(metrics["nmi_z"]),
                                "final_ari_z": float(metrics["ari_z"]),
                            })

                        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
                            json.dump(summary, f, indent=2)

                        ckpt_path = os.path.join(out_dir, "last_ckpt.pth")
                        torch.save(
                            {"epoch": epochs, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict()},
                            ckpt_path
                        )

                        for _, row in history_df.iterrows():
                            all_rows.append({
                                "exp_id": exp_id,
                                "dataset": dataset_name,
                                "imbalance_tag": imbalance_tag,
                                "alpha": float(alpha),
                                "momentum": float(momentum),
                                "tau": float(tau),
                                "epoch": int(row["epoch"]),
                                "epoch_time": float(row["epoch_time"]),
                                "total_loss": float(row["total_loss"]),
                                "recon_loss": float(row["recon_loss"]),
                                "kl_loss": float(row["kl_loss"]),
                                "nmi_mu": row["nmi_mu"],
                                "ari_mu": row["ari_mu"],
                                "nmi_z": row["nmi_z"],
                                "ari_z": row["ari_z"],
                                "elbo": float(elbo),
                                "fid_sample": (float(fid_sample) if fid_sample is not None else None),
                                "fid_recon": (float(fid_recon) if fid_recon is not None else None),
                                "total_time": float(total_time),
                                "avg_epoch_time": float(avg_time),
                            })

                        with open(done_flag, "w", encoding="utf-8") as f:
                            f.write("done\n")

                        print(f"[DONE] {exp_id}")

                        del model, optimizer
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

    df = pd.DataFrame(all_rows)
    df_path = os.path.join(run_root, "all_results.csv")
    df.to_csv(df_path, index=False)
    with open(os.path.join(run_root, "all_results.json"), "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)

    print(f"[SAVED] {df_path}")


if __name__ == "__main__":
    run_all_experiments()
