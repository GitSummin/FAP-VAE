import torch
from torch import nn
from torch.nn import functional as F
from typing import List

from models import BaseVAE
from .types_ import *


def supcon_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.2,
    detach_feats: bool = True,
) -> torch.Tensor:
    if labels.dim() == 2:
        labels = torch.argmax(labels, dim=1)

    f = features.detach() if detach_feats else features
    f = F.normalize(f, p=2, dim=1)

    sim = torch.matmul(f, f.t()) / temperature
    bsz = sim.size(0)

    labels = labels.view(-1, 1)
    mask = torch.eq(labels, labels.t()).float().to(sim.device)

    logits = sim - 1e9 * torch.eye(bsz, device=sim.device)
    exp_logits = torch.exp(logits)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)

    pos_sum = (mask * log_prob).sum(dim=1)
    pos_cnt = mask.sum(dim=1).clamp_min(1.0)
    loss = -(pos_sum / pos_cnt).mean()
    return loss


class FrequencyAwarePriorVAE(BaseVAE):
    """
    Fixed (full) FAP-VAE:
    - inv-freq prior init enabled
    - EMA prior update enabled
    - class-weighted KL enabled
    - optional SupCon enabled (lambda_supcon > 0)
    """

    def __init__(
        self,
        in_channels: int,
        latent_dim: int,
        num_classes: int,
        hidden_dims: List[int] = None,
        img_size: int = 64,
        alpha: float = 0.03,
        momentum: float = 0.975,
        global_tau: float = 0.8,
        eps: float = 1e-6,
        recon_loss: str = "huber",
        recon_mode: str = "sum_per_sample",
        kl_class_gamma: float = 0.5,
        lambda_supcon: float = 0.05,
        supcon_temperature: float = 0.2,
        supcon_detach: bool = True,
        gn_groups: int = 8,
        **kwargs,
    ) -> None:
        super().__init__()

        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.img_size = img_size

        self.alpha = alpha
        self.momentum = momentum
        self.global_tau = global_tau
        self.eps = eps

        self.recon_loss = recon_loss
        self.recon_mode = recon_mode

        self.kl_class_gamma = kl_class_gamma
        self.lambda_supcon = lambda_supcon
        self.supcon_temperature = supcon_temperature
        self.supcon_detach = supcon_detach
        self.gn_groups = gn_groups

        self.var_min = 1e-3
        self.var_max = 4.0
        self.mu_max_norm = 6.0

        self.register_buffer("prior_mus", torch.zeros(num_classes, latent_dim))
        self.register_buffer("prior_vars", torch.ones(num_classes, latent_dim))
        self.register_buffer("class_counts", torch.ones(num_classes))

        if hidden_dims is None:
            hidden_dims = [32, 64, 128, 256, 512]
        self.hidden_dims = list(hidden_dims)

        self.spatial_last = img_size // (2 ** len(self.hidden_dims))
        self.spatial_last = max(1, int(self.spatial_last))

        def Norm2d(ch: int) -> nn.Module:
            return nn.GroupNorm(self.gn_groups, ch)

        # Encoder
        enc_modules = []
        ch_in = in_channels
        for h_dim in self.hidden_dims:
            enc_modules.append(
                nn.Sequential(
                    nn.Conv2d(ch_in, h_dim, kernel_size=3, stride=2, padding=1),
                    Norm2d(h_dim),
                    nn.LeakyReLU(inplace=True),
                )
            )
            ch_in = h_dim
        self.encoder = nn.Sequential(*enc_modules)

        self.flat_dim = self.hidden_dims[-1] * self.spatial_last * self.spatial_last
        self.fc_mu = nn.Linear(self.flat_dim, latent_dim)
        self.fc_var = nn.Linear(self.flat_dim, latent_dim)

        # Decoder
        self.decoder_input = nn.Linear(latent_dim, self.flat_dim)

        dec_channels = list(reversed(self.hidden_dims))
        dec_modules = []
        for i in range(len(dec_channels) - 1):
            dec_modules.append(
                nn.Sequential(
                    nn.ConvTranspose2d(
                        dec_channels[i],
                        dec_channels[i + 1],
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        output_padding=1,
                    ),
                    Norm2d(dec_channels[i + 1]),
                    nn.LeakyReLU(inplace=True),
                )
            )
        self.decoder = nn.Sequential(*dec_modules)

        self.final_layer = nn.Sequential(
            nn.ConvTranspose2d(
                dec_channels[-1],
                dec_channels[-1],
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
            ),
            Norm2d(dec_channels[-1]),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(dec_channels[-1], out_channels=in_channels, kernel_size=3, padding=1),
            nn.Identity() if self.recon_loss == "bce_logits" else nn.Sigmoid(),
        )

    def encode(self, x: Tensor) -> List[Tensor]:
        h = self.encoder(x)
        h = torch.flatten(h, start_dim=1)
        mu = self.fc_mu(h)
        logvar = self.fc_var(h)
        return [mu, logvar]

    def decode(self, z: Tensor) -> Tensor:
        h = self.decoder_input(z)
        h = h.view(-1, self.hidden_dims[-1], self.spatial_last, self.spatial_last)
        h = self.decoder(h)
        return self.final_layer(h)

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def compute_kl_per_sample(self, mu_q: Tensor, logvar_q: Tensor, y_idx: Tensor) -> Tensor:
        if y_idx is None:
            raise ValueError("y_idx must be provided for class-conditional KL.")

        if y_idx.dim() != 1:
            y_idx = y_idx.view(-1)
        y_idx = y_idx.long()
        mu_p = self.prior_mus[y_idx] 

        var_p = (self.prior_vars[y_idx] * self.global_tau).clamp(min=self.var_min, max=self.var_max) + self.eps
        logvar_p = torch.log(var_p) 

        var_q = logvar_q.exp()    
        kl_ele = logvar_p - logvar_q + (var_q + (mu_q - mu_p) ** 2) / var_p - 1.0
        return 0.5 * kl_ele.sum(dim=1)

    def compute_kl(self, mu_q: Tensor, logvar_q: Tensor, y_idx: Tensor) -> Tensor:
        return self.compute_kl_per_sample(mu_q, logvar_q, y_idx).mean()

    @torch.no_grad()
    def init_prior_with_frequencies(self, class_freqs: torch.Tensor) -> None:
        # inv-freq init 
        device = self.prior_vars.device
        f = class_freqs.to(device).float().clamp(min=0)
        if f.sum() <= 0:
            f = torch.ones_like(f)
        f = f / f.sum()

        target = (self.alpha / (f + self.eps)).view(-1, 1).expand_as(self.prior_vars)
        target = target.clamp(min=self.var_min, max=self.var_max)

        self.prior_vars.copy_(target)
        self.prior_mus.zero_()

    def update_prior(self, mu_q: Tensor, logvar_q: Tensor, y: Tensor) -> None:
        # EMA update 
        with torch.no_grad():
            if y is not None and y.dim() == 1:
                y = F.one_hot(y, num_classes=self.num_classes).float()

            exp_logvar_q = logvar_q.exp()
            for c in range(self.num_classes):
                mask = y[:, c].bool()
                n_c = int(mask.sum().item())
                if n_c == 0:
                    continue

                mu_batch = mu_q[mask]
                mu_hat = mu_batch.mean(dim=0)

                var_intra = exp_logvar_q[mask].mean(dim=0)
                var_inter = (mu_batch - mu_hat).pow(2).mean(dim=0)
                sigma2_hat = var_intra + var_inter

                seen = float(self.class_counts[c].item())
                lam_eff = self.momentum ** max(1.0, seen / (seen + n_c))

                self.prior_mus[c] = lam_eff * self.prior_mus[c] + (1.0 - lam_eff) * mu_hat
                self.prior_vars[c] = lam_eff * self.prior_vars[c] + (1.0 - lam_eff) * sigma2_hat
                self.class_counts[c] += n_c

                self.prior_vars[c].clamp_(min=self.var_min, max=self.var_max)
                nrm = self.prior_mus[c].norm(p=2)
                if nrm > self.mu_max_norm:
                    self.prior_mus[c] *= (self.mu_max_norm / (nrm + 1e-8))

    def forward(self, x: Tensor, **kwargs) -> List[Tensor]:
        labels = kwargs.get("labels", None)
        if labels is None:
            raise ValueError("labels must be provided in forward()")

        y_idx = torch.argmax(labels, dim=1) if labels.dim() == 2 else labels

        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        kl_mean = self.compute_kl(mu, logvar, y_idx)
        return [x_recon, x, mu, logvar, kl_mean]

    def _recon_loss(self, recons: Tensor, x: Tensor) -> Tensor:
        if self.recon_loss == "bce_logits":
            b = F.binary_cross_entropy_with_logits(recons, x, reduction="mean")
            return b if self.recon_mode == "mean" else b * x[0].numel()
        if self.recon_loss == "mse":
            m = F.mse_loss(recons, x, reduction="mean")
            return m if self.recon_mode == "mean" else m * x[0].numel()
        if self.recon_loss == "huber":
            h = F.smooth_l1_loss(recons, x, reduction="mean")
            return h if self.recon_mode == "mean" else h * x[0].numel()
        raise ValueError(f"Unknown recon_loss: {self.recon_loss}")

    def loss_function(self, *args, **kwargs) -> dict:
        recons, x, mu, logvar, _kl_mean = args
        kld_weight = kwargs.get("M_N", 1.0)
        labels = kwargs.get("labels", None)

        recon = self._recon_loss(recons, x)

        y_idx = torch.argmax(labels, dim=1) if (labels is not None and labels.dim() == 2) else labels
        kl_per = self.compute_kl_per_sample(mu, logvar, y_idx)

        with torch.no_grad():
            freq = torch.bincount(y_idx, minlength=self.num_classes).float()
            freq = freq / (freq.sum() + 1e-6)
            w = (freq[y_idx] + 1e-6).pow(self.kl_class_gamma)
            w = w * (w.numel() / (w.sum() + 1e-6))

        kld = (w * kl_per).mean()
        loss = recon + kld_weight * kld

        if self.lambda_supcon > 0.0 and labels is not None:
            sc = supcon_loss(mu, labels, temperature=self.supcon_temperature, detach_feats=self.supcon_detach)
            loss = loss + self.lambda_supcon * sc
            return {"loss": loss, "Reconstruction_Loss": recon, "KLD": kld, "SupCon": sc}

        return {"loss": loss, "Reconstruction_Loss": recon, "KLD": kld}

    def sample(self, num_samples: int, current_device: int, **kwargs) -> torch.Tensor:
        device = (
            current_device
            if isinstance(current_device, torch.device)
            else torch.device(f"cuda:{current_device}") if isinstance(current_device, int) else torch.device("cpu")
        )

        class_labels = kwargs.get("class_labels", None)
        if class_labels is not None:
            cls_idx = torch.argmax(class_labels, dim=1) if class_labels.dim() == 2 else class_labels
        else:
            cls_idx = torch.randint(0, self.num_classes, (num_samples,), device=device)

        mu = self.prior_mus[cls_idx]
        var = self.prior_vars[cls_idx].clamp(min=self.var_min, max=self.var_max)
        std = torch.sqrt(var + self.eps)

        z = mu + std * torch.randn_like(std)
        x = self.decode(z)
        return torch.sigmoid(x) if self.recon_loss == "bce_logits" else x
