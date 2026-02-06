import os
import json
import random
import datetime
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import run_fapvae as backend


# ----------------------------
# Utils
# ----------------------------
def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_unique_experiment_root(base_root: str, exp_name: str) -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    root = os.path.join(base_root, f"{exp_name}_{ts}")
    suffix = 0
    while os.path.exists(root):
        suffix += 1
        root = os.path.join(base_root, f"{exp_name}_{ts}_v{suffix:02d}")
    os.makedirs(root, exist_ok=False)
    return root


def is_done(run_dir: str) -> bool:
    return os.path.exists(os.path.join(run_dir, "_DONE"))


def mark_done(run_dir: str) -> None:
    with open(os.path.join(run_dir, "_DONE"), "w", encoding="utf-8") as f:
        f.write("ok\n")


# ----------------------------
# Data
# ----------------------------
def make_transform(dataset_name: str, modality: str, img_size: int) -> transforms.Compose:
    ops: List = []
    ops.append(transforms.Resize((img_size, img_size)))

    if modality == "gray":
        ops.append(transforms.Grayscale(num_output_channels=1))

    ops.append(transforms.ToTensor())
    return transforms.Compose(ops)


def build_datasets(
    selected_modalities: List[str],
    selected_datasets: Optional[List[str]],
    data_root: str,
    img_size_gray: int,
    img_size_color: int
) -> Dict[str, Dict[str, torch.utils.data.Dataset]]:
    out: Dict[str, Dict[str, torch.utils.data.Dataset]] = {"color": {}, "gray": {}}

    if "color" in selected_modalities:
        color_all = {
            "CIFAR10": datasets.CIFAR10(
                root=data_root, train=True, download=True,
                transform=make_transform("CIFAR10", "color", img_size_color)
            ),
            "STL10": datasets.STL10(
                root=data_root, split="train", download=True,
                transform=make_transform("STL10", "color", img_size_color)
            ),
            "SVHN": datasets.SVHN(
                root=data_root, split="train", download=True,
                transform=make_transform("SVHN", "color", img_size_color)
            ),
        }
        if selected_datasets:
            color_all = {k: v for k, v in color_all.items() if k in selected_datasets}
        out["color"] = color_all

    if "gray" in selected_modalities:
        gray_all = {
            "MNIST": datasets.MNIST(
                root=data_root, train=True, download=True,
                transform=make_transform("MNIST", "gray", img_size_gray)
            ),
            "FashionMNIST": datasets.FashionMNIST(
                root=data_root, train=True, download=True,
                transform=make_transform("FashionMNIST", "gray", img_size_gray)
            ),
            "KMNIST": datasets.KMNIST(
                root=data_root, train=True, download=True,
                transform=make_transform("KMNIST", "gray", img_size_gray)
            ),
            "USPS": datasets.USPS(
                root=data_root, train=True, download=True,
                transform=make_transform("USPS", "gray", img_size_gray)
            ),
        }
        if selected_datasets:
            gray_all = {k: v for k, v in gray_all.items() if k in selected_datasets}
        out["gray"] = gray_all

    return out


# ----------------------------
# Loader
# ----------------------------
def _create_imbalanced_subset(dataset, class_fractions: Dict[int, float], num_classes: int = 10) -> Subset:
    class_indices = {i: [] for i in range(num_classes)}
    for idx, (_, label) in enumerate(dataset):
        class_indices[int(label)].append(idx)

    selected = []
    for cls in range(num_classes):
        frac = float(class_fractions.get(cls, 1.0))
        idxs = class_indices[cls]
        n = int(len(idxs) * frac)
        if n <= 0:
            continue
        picked = np.random.choice(idxs, size=n, replace=False)
        selected.extend(picked.tolist())

    np.random.shuffle(selected)
    return Subset(dataset, selected)


def make_loader(
    dataset_obj,
    batch_size: int,
    num_workers: int,
    imbalance_spec: Optional[Dict[int, float]] = None,
    num_classes: int = 10
) -> Tuple[torch.utils.data.Dataset, DataLoader, str]:
    """
    Use backend loader helper if available; otherwise use fallback implementation here.
    imbalance_spec: {class_id: fraction}
    """
    if hasattr(backend, "create_dataset_loader"):
        try:
            return backend.create_dataset_loader(dataset_obj, imbalance_spec)
        except Exception:
            pass

    if hasattr(backend, "create_loader"):
        try:
            return backend.create_loader(dataset_obj, imbalance_spec=imbalance_spec)
        except Exception:
            pass

    if imbalance_spec:
        full = {i: 1.0 for i in range(num_classes)}
        for k, v in imbalance_spec.items():
            full[int(k)] = float(v)
        dataset_obj = _create_imbalanced_subset(dataset_obj, full, num_classes=num_classes)
        tag = "_".join([f"{k}{v}" for k, v in imbalance_spec.items()])
    else:
        tag = "balanced"

    loader = DataLoader(
        dataset_obj,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    return dataset_obj, loader, tag


def parse_imbalance_spec(spec_str: str) -> Dict[int, float]:
    out: Dict[int, float] = {}
    if not spec_str:
        return out
    parts = [p.strip() for p in spec_str.split(",") if p.strip()]
    for p in parts:
        k, v = p.split("=")
        out[int(k)] = float(v)
    return out


# ----------------------------
# Model
# ----------------------------
def build_fapvae(
    modality: str,
    device: torch.device,
    in_ch: int,
    img_size: int,
    latent_dim: int,
    num_classes: int,
    hidden_dims: List[int],
    alpha: float,
    momentum: float,
    tau: float,
    recon_loss: str,
    recon_mode: str,
    use_class_weighted_kl: bool,
    kl_class_gamma: float,
    lambda_supcon: float,
    supcon_temperature: float,
    supcon_detach: bool,
    norm_type: str,
    gn_groups: int,
    use_freq_init: bool,
    use_prior_ema: bool
):
    ModelClass = getattr(backend, "FrequencyAwarePriorVAE", None)
    if ModelClass is None:
        raise RuntimeError("FrequencyAwarePriorVAE was not found in backend (run_fapvae.py).")

    model = ModelClass(
        in_channels=in_ch,
        img_size=img_size,
        latent_dim=latent_dim,
        num_classes=num_classes,
        hidden_dims=hidden_dims,
        alpha=alpha,
        momentum=momentum,
        global_tau=tau,
        recon_loss=recon_loss,
        recon_mode=recon_mode,
        use_class_weighted_kl=use_class_weighted_kl,
        kl_class_gamma=kl_class_gamma,
        lambda_supcon=lambda_supcon,
        supcon_temperature=supcon_temperature,
        supcon_detach=supcon_detach,
        norm_type=norm_type,
        gn_groups=gn_groups,
        use_freq_init=use_freq_init,
        use_prior_ema=use_prior_ema,
    ).to(device)

    return model


# ----------------------------
# Metrics
# ----------------------------
def save_full_pr_curves_z(Z: np.ndarray, y_true: np.ndarray, run_dir: str) -> None:
    os.makedirs(run_dir, exist_ok=True)
    Z = np.asarray(Z)
    y_true = np.asarray(y_true)
    n_classes = len(np.unique(y_true))

    km = KMeans(n_clusters=n_classes, n_init=10, random_state=0).fit(Z)
    dist_mat = km.transform(Z)
    scores = -dist_mat

    cluster_ids = km.labels_
    counts = np.zeros((n_classes, n_classes), dtype=int)
    for yt, kc in zip(y_true, cluster_ids):
        counts[int(yt), int(kc)] += 1

    class_to_cluster = counts.argmax(axis=1)
    cluster_to_class = counts.argmax(axis=0)

    pd.DataFrame({"class": np.arange(n_classes), "cluster": class_to_cluster}).to_csv(
        os.path.join(run_dir, "class_to_cluster_mapping.csv"), index=False
    )

    y_pred = cluster_to_class[cluster_ids]
    cm_kmeans = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))
    np.savetxt(os.path.join(run_dir, "confusion_z_kmeans.csv"), cm_kmeans, delimiter=",", fmt="%d")

    plt.figure(figsize=(6, 5))
    plt.imshow(cm_kmeans, interpolation="nearest", aspect="auto")
    plt.title("Confusion Matrix (z, KMeans-mapped)")
    plt.colorbar()
    ticks = np.arange(n_classes)
    plt.xticks(ticks, ticks)
    plt.yticks(ticks, ticks)
    plt.xlabel("Predicted label (from clusters)")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "confusion_z_kmeans.png"))
    plt.close()

    plt.figure(figsize=(6, 6))
    cmap = plt.cm.get_cmap("tab10", n_classes)

    scores_mapped = np.zeros_like(scores)
    for c in range(n_classes):
        kc = class_to_cluster[c]
        scores_mapped[:, c] = scores[:, kc]
        y_bin = (y_true == c).astype(int)
        precision, recall, _ = precision_recall_curve(y_bin, scores_mapped[:, c])
        ap = average_precision_score(y_bin, scores_mapped[:, c])
        plt.plot(recall, precision, color=cmap(c), label=f"{c} (AP = {ap:.2f})")

    y_onehot = (y_true[:, None] == np.arange(n_classes)[None, :]).astype(int)
    y_flat = y_onehot.ravel()
    scores_flat = scores_mapped.ravel()
    prec_micro, rec_micro, _ = precision_recall_curve(y_flat, scores_flat)
    ap_micro = average_precision_score(y_flat, scores_flat)

    plt.plot(rec_micro, prec_micro, linestyle="--", color="black", label=f"micro (AP = {ap_micro:.2f})")
    plt.plot([0.0, 1.0], [1.0, 1.0], linestyle=":", color="gray", label="Ideal")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves (z-space)")
    plt.grid(True, ls="--", alpha=0.3)
    plt.legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "pr_curves_z_full.png"))
    plt.close()


def save_confusion_and_pr_plots_z(metrics: Dict, run_dir: str) -> None:
    os.makedirs(run_dir, exist_ok=True)

    cm = np.array(metrics["confusion_z"])
    prec = np.array(metrics["precision_z"])
    rec = np.array(metrics["recall_z"])
    f1 = np.array(metrics["f1_z"])
    sup = np.array(metrics["support_z"])

    num_classes = cm.shape[0]
    classes = np.arange(num_classes)

    np.savetxt(os.path.join(run_dir, "confusion_z.csv"), cm, delimiter=",", fmt="%d")

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", aspect="auto")
    plt.title("Confusion Matrix (z)")
    plt.colorbar()
    ticks = np.arange(num_classes)
    plt.xticks(ticks, ticks)
    plt.yticks(ticks, ticks)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "confusion_z.png"))
    plt.close()

    pd.DataFrame(
        {"class": classes, "precision": prec, "recall": rec, "f1": f1, "support": sup}
    ).to_csv(os.path.join(run_dir, "per_class_pr_z.csv"), index=False)

    plt.figure(figsize=(7, 4))
    plt.plot(classes, prec, marker="o", label="Precision")
    plt.plot(classes, rec, marker="s", label="Recall")
    plt.xticks(classes)
    plt.xlabel("Class")
    plt.ylabel("Score")
    plt.title("Per-class Precision / Recall (z)")
    plt.grid(True, ls="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "per_class_pr_plot_z.png"))
    plt.close()

    order = np.argsort(rec)
    rec_sorted = rec[order]
    prec_sorted = prec[order]

    plt.figure(figsize=(5, 5))
    plt.plot(rec_sorted, prec_sorted, marker="o")
    for r, p, c in zip(rec_sorted, prec_sorted, classes[order]):
        plt.text(r, p, str(c), fontsize=8, ha="right", va="bottom")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Pseudo P-R Curve over Classes (z)")
    plt.grid(True, ls="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "pr_curve_overall_z.png"))
    plt.close()


# ----------------------------
# Runner
# ----------------------------
def run_stat_experiments(args) -> None:
    device = torch.device(args.device)

    modalities = [m.strip() for m in args.modalities.split(",") if m.strip()]
    datasets_sel = None
    if args.datasets:
        datasets_sel = [d.strip() for d in args.datasets.split(",") if d.strip()]

    datasets_by_modality = build_datasets(
        selected_modalities=modalities,
        selected_datasets=datasets_sel,
        data_root=args.data_root,
        img_size_gray=args.img_size_gray,
        img_size_color=args.img_size_color,
    )

    imbalance_spec = parse_imbalance_spec(args.imbalance) if args.imbalance else None

    result_root = make_unique_experiment_root(args.result_root, args.exp_name)
    print(f"[RESULT_ROOT] {result_root}")

    for modality in modalities:
        if modality not in ("color", "gray"):
            continue

        total_epochs = int(args.total_epochs_color if modality == "color" else args.total_epochs_gray)
        pretrain_epochs_cfg = int(args.pretrain_epochs_color if modality == "color" else args.pretrain_epochs_gray)
        last_k_epochs = int(args.last_k)

        in_ch = 3 if modality == "color" else 1
        img_size = args.img_size_color if modality == "color" else args.img_size_gray

        for dataset_name, dataset_obj in datasets_by_modality[modality].items():
            print(f"\n=== {modality.upper()} | Dataset: {dataset_name} | imbalance={args.imbalance or 'None'} ===")

            dataset, loader, imbalance_tag = make_loader(
                dataset_obj,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                imbalance_spec=imbalance_spec,
                num_classes=args.num_classes,
            )

            if args.no_pretrain:
                pretrain_epochs = 0
            else:
                pretrain_epochs = pretrain_epochs_cfg

            if pretrain_epochs > total_epochs:
                raise ValueError("pretrain_epochs must be <= total_epochs.")

            train_epochs = total_epochs - pretrain_epochs
            
            run_dir = os.path.join(result_root, modality, dataset_name, imbalance_tag, "FAPVAE")
            os.makedirs(run_dir, exist_ok=True)
            pre_ckpt_path = os.path.join(run_dir, f"pretrain_epoch{pretrain_epochs}.pth")

            if is_done(run_dir) and not args.force_rerun:
                print(f"[Skip] Already done: {run_dir}")
                continue

            pre_total_time = 0.0

            if pretrain_epochs == 0:
                print("[Pretrain] Skipped.")
            else:
                if os.path.exists(pre_ckpt_path) and not args.force_pretrain:
                    print(f"[Pretrain] Using existing checkpoint: {pre_ckpt_path}")
                else:
                    print(f"[Pretrain] Starting ({pretrain_epochs} epochs)")
                    set_global_seed(args.base_seed)

                    model = build_fapvae(
                        modality=modality,
                        device=device,
                        in_ch=in_ch,
                        img_size=img_size,
                        latent_dim=args.latent_dim,
                        num_classes=args.num_classes,
                        hidden_dims=[int(x) for x in args.hidden_dims.split(",")],
                        alpha=args.alpha,
                        momentum=args.momentum,
                        tau=args.tau,
                        recon_loss=args.recon_loss,
                        recon_mode=args.recon_mode,
                        use_class_weighted_kl=(not args.no_class_weighted_kl),
                        kl_class_gamma=args.kl_class_gamma,
                        lambda_supcon=args.lambda_supcon,
                        supcon_temperature=args.supcon_temperature,
                        supcon_detach=(not args.supcon_no_detach),
                        norm_type=args.norm_type,
                        gn_groups=args.gn_groups,
                        use_freq_init=(not args.no_freq_init),
                        use_prior_ema=(not args.no_prior_ema),
                    )

                    if getattr(model, "use_freq_init", True) and hasattr(model, "init_prior_with_frequencies"):
                        counts = torch.zeros(args.num_classes, dtype=torch.long)
                        for _, yb in loader:
                            if isinstance(yb, torch.Tensor) and yb.dim() == 2:
                                yb_idx = torch.argmax(yb, dim=1)
                            else:
                                yb_idx = yb
                            counts += torch.bincount(yb_idx, minlength=args.num_classes)
                        model.init_prior_with_frequencies(counts.float())

                    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

                    warmup_epochs = int(args.warmup_ratio * pretrain_epochs)

                    history_pre = backend.train_vae(
                        model, loader, optimizer, device,
                        epochs=pretrain_epochs,
                        warmup_epochs=warmup_epochs,
                        ce_max=args.ce_max,
                        recon_pretrain=0,
                        kld_base_z=args.kld_base_z,
                        kld_base_y=args.kld_base_y,
                        run_dir=run_dir,
                    )

                    pre_total_time = float(history_pre["epoch_time"].sum())

                    torch.save(
                        {"epoch": pretrain_epochs, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict()},
                        pre_ckpt_path
                    )
                    print(f"[Pretrain] Saved checkpoint -> {pre_ckpt_path}")

                    del model, optimizer
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            seed = args.base_seed
            set_global_seed(seed)

            run_id = f"{modality}_{dataset_name}_{imbalance_tag}_single"
            print(f"\n[Run] {run_id} | pretrain={pretrain_epochs}, train={train_epochs}, total={total_epochs}, seed={seed}")

            model = build_fapvae(
                modality=modality,
                device=device,
                in_ch=in_ch,
                img_size=img_size,
                latent_dim=args.latent_dim,
                num_classes=args.num_classes,
                hidden_dims=[int(x) for x in args.hidden_dims.split(",")],
                alpha=args.alpha,
                momentum=args.momentum,
                tau=args.tau,
                recon_loss=args.recon_loss,
                recon_mode=args.recon_mode,
                use_class_weighted_kl=(not args.no_class_weighted_kl),
                kl_class_gamma=args.kl_class_gamma,
                lambda_supcon=args.lambda_supcon,
                supcon_temperature=args.supcon_temperature,
                supcon_detach=(not args.supcon_no_detach),
                norm_type=args.norm_type,
                gn_groups=args.gn_groups,
                use_freq_init=(not args.no_freq_init),
                use_prior_ema=(not args.no_prior_ema),
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

            if pretrain_epochs > 0 and os.path.exists(pre_ckpt_path):
                ckpt = torch.load(pre_ckpt_path, map_location=device)
                model.load_state_dict(ckpt["model_state"])
                optimizer.load_state_dict(ckpt["optimizer_state"])

            if train_epochs > 0:
                history_train = backend.train_vae(
                    model, loader, optimizer, device,
                    epochs=train_epochs,
                    warmup_epochs=0,
                    ce_max=args.ce_max,
                    recon_pretrain=0,
                    kld_base_z=args.kld_base_z,
                    kld_base_y=args.kld_base_y,
                    run_dir=run_dir,
                )
            else:
                history_train = pd.DataFrame([])

            train_total_time = float(history_train["epoch_time"].sum()) if len(history_train) > 0 else 0.0
            full_total_time = float(pre_total_time) + train_total_time
            full_avg_epoch_time = full_total_time / float(max(total_epochs, 1))

            if len(history_train) > 0:
                k = min(last_k_epochs, len(history_train))
                last_k_hist = history_train.tail(k)
                lastK_nmi_z = float(last_k_hist["nmi_z"].mean())
                lastK_ari_z = float(last_k_hist["ari_z"].mean())
                lastK_loss = float(last_k_hist["total_loss"].mean())
                lastK_recon = float(last_k_hist["recon_loss"].mean())
                lastK_kl = float(last_k_hist["kl_loss"].mean())
            else:
                lastK_nmi_z = float("nan")
                lastK_ari_z = float("nan")
                lastK_loss = float("nan")
                lastK_recon = float("nan")
                lastK_kl = float("nan")

            MU, Z, y_true, metrics = backend.evaluate_vae_final(
                model, loader, device, n_clusters=args.num_classes, save_dir=run_dir
            )

            if metrics is not None and Z is not None:
                final_nmi_z = float(metrics["nmi_z"])
                final_ari_z = float(metrics["ari_z"])

                if args.save_tsne:
                    backend.visualize_tsne_final(Z, y_true, os.path.join(run_dir, "tsne_z.png"))

                if args.save_pr:
                    save_confusion_and_pr_plots_z(metrics, run_dir)
                    save_full_pr_curves_z(Z, y_true, run_dir)
            else:
                final_nmi_z = float("nan")
                final_ari_z = float("nan")

            if args.save_images:
                backend.save_images_for_eval(model, loader, device, save_dir=run_dir, model_id="")

            fid_sample, fid_recon = backend.compute_fid_for_model(
                model, loader, device,
                num_real=args.fid_num_real,
                num_fake=args.fid_num_fake,
                save_dir=run_dir
            )
            fid_sample = float("nan") if fid_sample is None else float(fid_sample)
            fid_recon = float("nan") if fid_recon is None else float(fid_recon)

            elbo_true = backend.compute_elbo(model, loader, device, num_samples=args.elbo_samples, save_dir=None)

            print(
                f"[Summary] {run_id} | "
                f"final z-NMI={final_nmi_z:.4f}, z-ARI={final_ari_z:.4f}, "
                f"ELBO={elbo_true:.2f}, FID(sample)={fid_sample:.2f}, FID(recon)={fid_recon:.2f}, "
                f"total_time={full_total_time:.2f}s, avg_epoch={full_avg_epoch_time:.2f}s"
            )

            record = {
                "modality": modality,
                "dataset": dataset_name,
                "imbalance_tag": imbalance_tag,
                "model_name": "FAPVAE",
                "seed": int(seed),
                "epochs_pretrain": int(pretrain_epochs),
                "epochs_train": int(train_epochs),
                "epochs_total": int(total_epochs),
                "alpha": float(args.alpha),
                "momentum": float(args.momentum),
                "tau": float(args.tau),
                "latent_dim": int(args.latent_dim),
                "batch_size": int(args.batch_size),
                "lr": float(args.lr),
                "lastK_nmi_z": lastK_nmi_z,
                "lastK_ari_z": lastK_ari_z,
                "lastK_loss": lastK_loss,
                "lastK_recon": lastK_recon,
                "lastK_kl": lastK_kl,
                "final_nmi_z": final_nmi_z,
                "final_ari_z": final_ari_z,
                "fid_sample": fid_sample,
                "fid_recon": fid_recon,
                "elbo": float(elbo_true),
                "total_time": float(full_total_time),
                "avg_epoch_time": float(full_avg_epoch_time),
            }

            out_csv = os.path.join(run_dir, "result.csv")
            pd.DataFrame([record]).to_csv(out_csv, index=False)

            torch.save(
                {"epoch": total_epochs, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict()},
                os.path.join(run_dir, "last_ckpt.pth")
            )

            mark_done(run_dir)

            del model, optimizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ----------------------------
# CLI
# ----------------------------
def build_parser():
    p = argparse.ArgumentParser("FAP-VAE single-run runner (optional pretrain)")

    # Basic
    p.add_argument("--exp-name", type=str, default="fapvae_run", help="Experiment folder prefix (timestamped).")
    p.add_argument("--result-root", type=str, default="results/runs", help="Root directory for saving results.")
    p.add_argument("--data-root", type=str, default="./data", help="Dataset download/cache directory.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Scope
    p.add_argument("--modalities", type=str, default="color,gray", help='e.g. "gray" or "color,gray"')
    p.add_argument("--datasets", type=str, default="", help='e.g. "USPS,KMNIST" (empty = all supported)')

    # Epochs
    p.add_argument("--total-epochs-gray", type=int, default=200)
    p.add_argument("--pretrain-epochs-gray", type=int, default=190)
    p.add_argument("--total-epochs-color", type=int, default=300)
    p.add_argument("--pretrain-epochs-color", type=int, default=290)
    p.add_argument("--last-k", type=int, default=10, help="Compute last-K epoch averages from training history.")

    # Seed
    p.add_argument("--base-seed", type=int, default=42)

    # Data / loader
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--img-size-gray", type=int, default=32)
    p.add_argument("--img-size-color", type=int, default=64)
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--imbalance", type=str, default="", help='e.g. "0=0.1,1=0.1" (empty = balanced)')

    # Model HP
    p.add_argument("--latent-dim", type=int, default=128)
    p.add_argument("--hidden-dims", type=str, default="32,64,128,256,512")
    p.add_argument("--alpha", type=float, default=0.03)
    p.add_argument("--momentum", type=float, default=0.975)
    p.add_argument("--tau", type=float, default=0.8)

    # Loss / regularization
    p.add_argument("--recon-loss", type=str, default="huber", choices=["bce_logits", "mse", "huber"])
    p.add_argument("--recon-mode", type=str, default="sum_per_sample", choices=["sum_per_sample", "mean"])
    p.add_argument("--ce-max", type=float, default=0.7)
    p.add_argument("--kld-base-z", type=float, default=0.35)
    p.add_argument("--kld-base-y", type=float, default=0.0)
    p.add_argument("--warmup-ratio", type=float, default=0.3)

    # FAP options
    p.add_argument("--no-freq-init", action="store_true", help="Disable frequency-based prior initialization.")
    p.add_argument("--no-prior-ema", action="store_true", help="Disable prior EMA updates.")
    p.add_argument("--no-class-weighted-kl", action="store_true", help="Disable class-weighted KL.")
    p.add_argument("--kl-class-gamma", type=float, default=0.5)

    # SupCon
    p.add_argument("--lambda-supcon", type=float, default=0.05)
    p.add_argument("--supcon-temperature", type=float, default=0.2)
    p.add_argument("--supcon-no-detach", action="store_true", help="Do NOT detach embeddings for SupCon.")

    # Norm
    p.add_argument("--norm-type", type=str, default="gn", choices=["bn", "gn"])
    p.add_argument("--gn-groups", type=int, default=8)

    # Optim
    p.add_argument("--lr", type=float, default=1e-3)

    # Eval
    p.add_argument("--fid-num-real", type=int, default=10000)
    p.add_argument("--fid-num-fake", type=int, default=10000)
    p.add_argument("--elbo-samples", type=int, default=5)

    # Outputs
    p.add_argument("--save-tsne", action="store_true")
    p.add_argument("--save-pr", action="store_true")
    p.add_argument("--save-images", action="store_true")

    # Pretrain/rerun control
    p.add_argument("--no-pretrain", action="store_true", help="Skip pretraining stage.")
    p.add_argument("--force-pretrain", action="store_true", help="Re-run pretraining even if checkpoint exists.")
    p.add_argument("--force-rerun", action="store_true", help="Re-run run even if _DONE exists.")

    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    run_stat_experiments(args)
