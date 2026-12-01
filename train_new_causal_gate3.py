import random
import os
import glob
import csv
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score

# from new.modelV1 import SpectralCausalBrainNetCNN
from new.modelV1 import SpectralCausalBrainNetCNN

# =========================================================
# Reproducibility
# =========================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================================================
# Numerically stable losses
# =========================================================

def wasserstein_1d_cdf(p, q):
    p = torch.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0)
    q = torch.nan_to_num(q, nan=0.0, posinf=1.0, neginf=0.0)
    cdf_p = torch.cumsum(p, dim=-1)
    cdf_q = torch.cumsum(q, dim=-1)
    return torch.mean(torch.abs(cdf_p - cdf_q), dim=-1)


class GCELoss(nn.Module):
    """Generalized Cross Entropy: L = (1 - p_y^q) / q."""
    def __init__(self, q=0.7, eps=1e-4):
        super().__init__()
        self.q = q
        self.eps = eps

    def forward(self, logits, targets):
        logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
        logits = torch.clamp(logits, min=-20.0, max=20.0)
        probs = F.softmax(logits, dim=-1)
        p_y = probs.gather(1, targets.view(-1, 1)).squeeze(1)
        p_y = torch.clamp(p_y, min=self.eps, max=1.0)
        loss = (1.0 - p_y.pow(self.q)) / self.q
        return torch.nan_to_num(loss.mean(), nan=0.0, posinf=1.0, neginf=0.0)


def spectral_causal_loss(p_c, p_t, low_ratio=0.3, alpha=0.1, beta=0.1, gamma=0.001, eps=1e-4):
    p_c = torch.nan_to_num(p_c, nan=0.0, posinf=1.0, neginf=0.0)
    p_t = torch.nan_to_num(p_t, nan=0.0, posinf=1.0, neginf=0.0)
    p_c = torch.clamp(p_c, min=eps)
    p_t = torch.clamp(p_t, min=eps)
    p_c = p_c / (p_c.sum(dim=-1, keepdim=True) + eps)
    p_t = p_t / (p_t.sum(dim=-1, keepdim=True) + eps)

    _, N = p_c.shape
    k = max(1, int(N * low_ratio))

    c_low = p_c[:, :k].sum(dim=-1)
    c_high = p_c[:, k:].sum(dim=-1)
    t_low = p_t[:, :k].sum(dim=-1)
    t_high = p_t[:, k:].sum(dim=-1)

    loss_causal_low =  F.softplus(torch.log(c_high + eps) - torch.log(c_low + eps))
    loss_trivial_high = F.softplus(torch.log(t_low + eps) - torch.log(t_high + eps))
    w_dist = torch.clamp(wasserstein_1d_cdf(p_c, p_t), min=0.0, max=1.0)

    loss = alpha * loss_causal_low + beta * loss_trivial_high +gamma * torch.exp(-w_dist)
    loss = torch.nan_to_num(loss.mean(), nan=0.0, posinf=1.0, neginf=-1.0)

    info = {
        "loss_causal_low": safe_item(loss_causal_low.mean()),
        "loss_trivial_high": safe_item(loss_trivial_high.mean()),
        "wasserstein": safe_item(w_dist.mean()),
    }
    return loss, info


def gate_ratio_loss(M_c, G, target_ratio=0.5, eps=1e-8):
    selected = (M_c * G).sum(dim=(1, 2))
    total = G.sum(dim=(1, 2)) + eps
    ratio = selected / total
    loss = ((ratio - target_ratio) ** 2).mean()
    return torch.nan_to_num(loss, nan=0.0, posinf=1.0, neginf=1.0)


def gate_binary_loss(M_c):
    loss = (M_c * (1.0 - M_c)).mean()
    return torch.nan_to_num(loss, nan=0.0, posinf=1.0, neginf=1.0)


def decorrelation_loss(h_c, h_t, eps=1e-4):
    h_c = torch.nan_to_num(h_c, nan=0.0, posinf=10.0, neginf=-10.0)
    h_t = torch.nan_to_num(h_t, nan=0.0, posinf=10.0, neginf=-10.0)
    h_c = torch.clamp(h_c, -10.0, 10.0)
    h_t = torch.clamp(h_t, -10.0, 10.0)

    h_c = h_c - h_c.mean(dim=0, keepdim=True)
    h_t = h_t - h_t.mean(dim=0, keepdim=True)
    h_c = h_c / torch.sqrt(h_c.var(dim=0, unbiased=False, keepdim=True) + eps)
    h_t = h_t / torch.sqrt(h_t.var(dim=0, unbiased=False, keepdim=True) + eps)

    cov = torch.mm(h_c.T, h_t) / max(h_c.size(0), 1)
    loss = (cov ** 2).mean()
    return torch.nan_to_num(loss, nan=0.0, posinf=1.0, neginf=1.0)


def safe_item(x):
    if torch.is_tensor(x):
        x = torch.nan_to_num(x.detach(), nan=0.0, posinf=1.0, neginf=-1.0)
        return x.item()
    return float(x)


def finite_tensor(x):
    return torch.is_tensor(x) and torch.isfinite(x).all().item()
def causal_lowfreq_centroid_loss(p_c, eps=1e-4):
    p_c = torch.nan_to_num(p_c, nan=0.0, posinf=1.0, neginf=0.0)
    p_c = torch.clamp(p_c, min=eps)
    p_c = p_c / (p_c.sum(dim=-1, keepdim=True) + eps)

    B, N = p_c.shape
    freq = torch.linspace(0.0, 1.0, N, device=p_c.device).view(1, N)
    centroid_c = (p_c * freq).sum(dim=-1)

    return centroid_c.mean()
def spectral_centroid_causal_loss(
    p_c, p_t,
    alpha=0.05,
    beta=0.05,
    gamma=0.001,
    margin=0.05,
    eps=1e-4
):
    """
    Spectral centroid causal loss.

    p_c: causal branch spectral energy distribution, shape [B, N]
    p_t: trivial branch spectral energy distribution, shape [B, N]

    Goal:
    - causal branch has lower spectral centroid
    - trivial branch has higher spectral centroid
    - two spectral distributions should be separated
    """

    # ---------- numerical safety ----------
    p_c = torch.nan_to_num(
        p_c, nan=0.0, posinf=1.0, neginf=0.0
    )
    p_t = torch.nan_to_num(
        p_t, nan=0.0, posinf=1.0, neginf=0.0
    )

    p_c = torch.clamp(p_c, min=eps)
    p_t = torch.clamp(p_t, min=eps)

    p_c = p_c / (
            p_c.sum(dim=-1, keepdim=True) + eps
    )
    p_t = p_t / (
            p_t.sum(dim=-1, keepdim=True) + eps
    )

    _, N = p_c.shape

    freq = torch.linspace(
        0.0,
        1.0,
        N,
        device=p_c.device,
        dtype=p_c.dtype,
    ).view(1, N)

    # Spectral centroids
    centroid_c = (p_c * freq).sum(dim=-1)
    centroid_t = (p_t * freq).sum(dim=-1)

    # Relative ordering constraint
    loss_centroid_order = F.relu(
        margin + centroid_c - centroid_t
    )

    # Quadratic penalties:
    # gradients gradually vanish near the desired boundaries
    loss_causal_low = centroid_c.pow(2)
    loss_trivial_high = (
            1.0 - centroid_t
    ).pow(2)

    # Distribution-level separation
    w_dist = torch.clamp(
        wasserstein_1d_cdf(p_c, p_t),
        min=0.0,
        max=1.0,
    )
    loss_separation = torch.exp(-w_dist)

    loss = (
            alpha * loss_centroid_order
            + beta * (
                    loss_causal_low
                    + loss_trivial_high
            )
            + gamma * loss_separation
    ).mean()

    loss = torch.nan_to_num(
        loss,
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )

    info = {
        "loss_centroid_order":
            safe_item(loss_centroid_order.mean()),
        "loss_causal_low":
            safe_item(loss_causal_low.mean()),
        "loss_trivial_high":
            safe_item(loss_trivial_high.mean()),
        "centroid_causal":
            safe_item(centroid_c.mean()),
        "centroid_trivial":
            safe_item(centroid_t.mean()),
        "centroid_gap":
            safe_item(
                (centroid_t - centroid_c).mean()
            ),
        "wasserstein":
            safe_item(w_dist.mean()),
    }

    return loss, info
def spectral_band_loss(p_c, p_t):
    # p_c、p_t 为单位和谱能量分布
    k = p_c.size(-1) // 2
    r_c = p_c[:, :k].sum(dim=-1)
    r_t = p_t[:, :k].sum(dim=-1)
    return ((1.0 - r_c) + r_t).mean()
def compute_total_loss(
    outputs,
    y,
    gce_loss_fn=None,
    lambda_causal_cls=1.0,
    lambda_fusion_cls=1.0,
    lambda_trivial_gce=0.0,
    lambda_spec=0.0,
    lambda_ratio=0.0,
    lambda_decor=0.0,
    lambda_binary=0.0,
    low_ratio=0.3,
    target_causal_ratio=0.5,
    lambda_adv = 1.0
):
    if gce_loss_fn is None:
        gce_loss_fn = GCELoss(q=0.7)

    logits_c = torch.nan_to_num(outputs["logits_c"], nan=0.0, posinf=20.0, neginf=-20.0)
    logits_f = torch.nan_to_num(outputs["logits_fusion"], nan=0.0, posinf=20.0, neginf=-20.0)
    logits_t = torch.nan_to_num(outputs["logits_t"], nan=0.0, posinf=20.0, neginf=-20.0)



    loss_causal_cls = F.cross_entropy(logits_c, y)
    loss_fusion_cls = do_fusion_supervised_consistency_loss(
    logits_fusion=logits_f,
    logits_c=logits_c,
    y=y,
    h_c=outputs['h_c'],
    h_t=outputs['h_t'],
    eta=0,
    exclude_self=True,
    temperature=1.0
)
    loss_adv_t = F.cross_entropy(outputs["logits_adv_t"], y)

    zero = torch.tensor(0.0, device=y.device)
    spec_info = {"loss_causal_low": 0.0, "loss_trivial_high": 0.0, "wasserstein": 0.0}

    if lambda_trivial_gce > 0:
        loss_trivial_gce = gce_loss_fn(logits_t, y)
    else:
        loss_trivial_gce = zero

    # if lambda_spec > 0:
    #     loss_spec= spectral_band_loss(
    #         outputs["p_c"], outputs["p_t"]
    #
    #     )
    # else:
    #     loss_spec = zero

    if lambda_spec > 0:
        loss_spec, spec_info = spectral_centroid_causal_loss(
            outputs["p_c"], outputs["p_t"],
            alpha=0.5, beta=0.5, gamma=0.005
        )
    else:
        loss_spec = zero

    if lambda_ratio > 0:
        # loss_ratio = gate_ratio_loss(outputs["M_c"], outputs["G"], target_ratio=target_causal_ratio)
        loss_ratio, ratio_info = rounded_gate_ratio_loss(
            M_prob=outputs["M_prob"],
            target_ratio=0.1,
            exact_target=True,
        )
    else:
        loss_ratio = zero

    if lambda_decor > 0:
        loss_decor = decorrelation_loss(outputs["h_c"], outputs["h_t"])
    else:
        loss_decor = zero

    if lambda_binary > 0:
        loss_binary = gate_binary_loss(outputs["M_c"])
    else:
        loss_binary = zero

    # loss_ratio = causal_ratio_loss(outputs['M_c'], target_ratio=0.1)

    total_loss = (
        lambda_causal_cls * loss_causal_cls
        + lambda_fusion_cls * loss_fusion_cls
        + lambda_trivial_gce * loss_trivial_gce
        + lambda_spec * loss_spec
        + lambda_ratio * loss_ratio
        + lambda_decor * loss_decor
    )

    info = {
        "loss_total": safe_item(total_loss),
        "loss_causal_cls": safe_item(loss_causal_cls),
        "loss_fusion_cls": safe_item(loss_fusion_cls),
        "loss_trivial_gce": safe_item(loss_trivial_gce),
        "loss_spec": safe_item(loss_spec),
        "loss_ratio": safe_item(loss_ratio),
        "loss_decor": safe_item(loss_decor),
        "loss_binary": safe_item(loss_binary),
        **spec_info,
    }
    return total_loss, info

def do_fusion_supervised_consistency_loss(
    logits_fusion,
    logits_c,
    y,
    h_c,
    h_t,
    eta=0,
    exclude_self=True,
    temperature=1.0,
    eps=1e-8,

):
    """
    logits_fusion: (B, B, C)
        logits_fusion[i, j] = f([h_c[i], h_t[j]])

    logits_c: (B, C)
        causal branch logits for h_c[i]

    y: (B,)
        ground-truth labels

    Loss:
        supervised CE + detached causal-consistency KL
    """
    B, _, num_classes = logits_fusion.shape

    logits_fusion = torch.clamp(
        torch.nan_to_num(logits_fusion, nan=0.0, posinf=20.0, neginf=-20.0),
        -20.0,
        20.0
    )
    logits_c = torch.clamp(
        torch.nan_to_num(logits_c, nan=0.0, posinf=20.0, neginf=-20.0),
        -20.0,
        20.0
    )

    # ---------- supervised intervention CE ----------
    targets = y.view(B, 1).expand(B, B).reshape(B * B)
    logits_flat = logits_fusion.reshape(B * B, num_classes)


    ce = F.cross_entropy(logits_flat, targets, reduction="none").view(B, B)


    # ---------- detached causal consistency ----------
    with torch.no_grad():
        target_prob = F.softmax(logits_c / temperature, dim=-1)
        target_prob = torch.clamp(target_prob, min=eps, max=1.0)
        target_prob = target_prob / target_prob.sum(dim=-1, keepdim=True)

    target_prob = target_prob.unsqueeze(1).expand(B, B, num_classes)

    log_prob_fusion = F.log_softmax(logits_fusion / temperature, dim=-1)

    kl = F.kl_div(
        log_prob_fusion,
        target_prob,
        reduction="none"
    ).sum(dim=-1)

    kl = kl * (temperature ** 2)

    # ---------- exclude self-intervention ----------
    if exclude_self:
        mask = 1.0 - torch.eye(B, device=logits_fusion.device)
        ce = ce * mask

        kl = kl * mask
        denom = mask.sum() + eps
        ce = ce.sum() / denom

        kl = kl.sum() / denom
    else:
        ce = ce.mean()
        kl = kl.mean()


    loss = ce + kl




    return torch.nan_to_num(loss, nan=0.0, posinf=1.0, neginf=0.0)



def batch_intervention_fusion_loss(logits_fusion, y):
    """
    logits_fusion: (B, B, C)
    y: (B,)
    """
    B, _, num_classes = logits_fusion.shape

    y_expand = y.view(B, 1).expand(B, B).reshape(B * B)
    logits = logits_fusion.reshape(B * B, num_classes)

    return F.cross_entropy(logits, y_expand)

# =========================================================
# Train / Evaluate
# =========================================================

def has_bad_tensor(outputs):
    keys = ["logits_c", "logits_t", "logits_fusion", "C", "T", "h_c", "h_t"]
    for key in keys:
        if key in outputs and torch.is_tensor(outputs[key]):
            if not torch.isfinite(outputs[key]).all().item():
                return key
    return None

def causal_ratio_loss(M_c, target_ratio=0.1, eps=1e-8):
    """
    约束因果图只保留约 10% 的边。

    M_c: [B, N, N] 或 [N, N]
         元素一般为 [0,1]，表示边被选入因果图的概率或mask
    """

    if M_c.dim() == 2:
        M_c = M_c.unsqueeze(0)  # [1, N, N]

    B, N, _ = M_c.shape
    device = M_c.device

    # 不统计对角线
    eye = torch.eye(N, device=device).unsqueeze(0)
    off_diag = 1.0 - eye

    M_off = M_c * off_diag

    # 当前因果边比例
    current_ratio = M_off.sum(dim=(1, 2)) / (off_diag.sum() + eps)

    # 约束比例接近 10%
    loss_ratio = ((current_ratio - target_ratio) ** 2).mean()

    return loss_ratio
def has_bad_grad(model):
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all().item():
            return name
    return None


def has_bad_param(model):
    for name, p in model.named_parameters():
        if not torch.isfinite(p).all().item():
            return name
    return None


def train(model, loader, optimizer, device, hr,fr, epoch=0):
    model.train()
    gce_loss_fn = GCELoss(q=0.7)
    total_loss = 0.0
    valid_samples = 0

    for batch_idx, (R, y) in enumerate(loader):
        R = R.float().to(device)
        y = y.long().to(device)

        if not torch.isfinite(R).all().item():
            print(f"[Skip] Raw R has NaN/Inf. epoch={epoch}, batch={batch_idx}")
            continue

        optimizer.zero_grad(set_to_none=True)
        outputs = model(R)

        bad_key = has_bad_tensor(outputs)
        if bad_key is not None:
            print(f"[Skip] NaN/Inf in {bad_key}. epoch={epoch}, batch={batch_idx}")
            optimizer.zero_grad(set_to_none=True)
            continue

        loss, info = compute_total_loss(
            outputs,
            y,
            gce_loss_fn=gce_loss_fn,
            lambda_causal_cls=1,
            lambda_fusion_cls=fr, #不稳定要小于gce
            lambda_trivial_gce=0,  # Phase 1: first make CE-only stable
            lambda_spec=hr,
            lambda_ratio=0,
            lambda_decor=0,
            lambda_binary=0,
            low_ratio=0.5,
            target_causal_ratio=0.5,
            lambda_adv=0
        )

        if not torch.isfinite(loss).all().item():
            print(f"[Skip] NaN/Inf loss. epoch={epoch}, batch={batch_idx}, info={info}")
            optimizer.zero_grad(set_to_none=True)
            continue

        loss.backward()

        bad_grad_name = has_bad_grad(model)
        if bad_grad_name is not None:
            print(f"[Skip] NaN/Inf grad in {bad_grad_name}. epoch={epoch}, batch={batch_idx}")
            optimizer.zero_grad(set_to_none=True)
            continue

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()

        bad_param_name = has_bad_param(model)
        if bad_param_name is not None:
            raise RuntimeError(f"Parameter became NaN/Inf after step: {bad_param_name}")

        bs = R.size(0)
        total_loss += loss.item() * bs
        valid_samples += bs

        # if batch_idx % 20 == 0:
        #     print(
        #         f"epoch={epoch} batch={batch_idx} "
        #         f"loss={info['loss_total']:.4f} "
        #         f"ce_c={info['loss_causal_cls']:.4f} "
        #         f"ce_f={info['loss_fusion_cls']:.4f}"
        #     )

    if valid_samples == 0:
        return float("nan")
    return total_loss / valid_samples


@torch.no_grad()
def evaluate(model, loader, device, use_fusion=True):
    model.eval()

    preds = []
    labels = []

    for R, y in loader:
        R = R.float().to(device)
        y = y.long().to(device)

        outputs = model(R)

        if use_fusion:
            logits = outputs["logits_fusion"]   # (B, B, C)
            logits = logits.mean(dim=1)         # (B, C)
        else:
            logits = outputs["logits_c"]        # (B, C)

        pred = torch.argmax(logits, dim=-1)     # (B,)

        preds.append(pred.cpu())
        labels.append(y.cpu())

    preds = torch.cat(preds, dim=0)
    labels = torch.cat(labels, dim=0)

    acc = (preds == labels).float().mean().item()

    return acc
def rounded_gate_ratio_loss(
    M_prob,
    target_ratio=0.4,
    threshold=0.5,
    exact_target=False,
    eps=1e-8,
):
    """
    Control the proportion of entries rounded to 1.

    Parameters
    ----------
    M_prob : Tensor
        [N, N] or [B, N, N], continuous gate probabilities.

    target_ratio : float
        Target proportion of activated undirected edges.

    exact_target : bool
        False: only constrain activated ratio <= target_ratio.
        True:  constrain activated ratio close to target_ratio.
    """

    if M_prob.dim() == 2:
        M_prob = M_prob.unsqueeze(0)

    M_prob = torch.nan_to_num(
        M_prob,
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )

    B, N, _ = M_prob.shape

    # 不建议用 torch.round，因为 torch.round(0.5) 会得到0
    M_hard = (
        M_prob >= threshold
    ).to(M_prob.dtype)

    # Forward使用0/1，backward通过M_prob传播
    M_st = (
        M_hard.detach()
        - M_prob.detach()
        + M_prob
    )

    # 只统计无向图上三角
    upper_mask = torch.triu(
        torch.ones(
            N,
            N,
            device=M_prob.device,
            dtype=M_prob.dtype,
        ),
        diagonal=1,
    ).unsqueeze(0)

    num_possible_edges = upper_mask.sum()

    hard_ratio_st = (
        M_st * upper_mask
    ).sum(dim=(1, 2)) / (
        num_possible_edges + eps
    )

    if exact_target:
        # 约束激活比例接近target_ratio
        loss = (
            hard_ratio_st - target_ratio
        ).pow(2).mean()
    else:
        # 只在超过target_ratio时惩罚
        loss = F.relu(
            hard_ratio_st - target_ratio
        ).pow(2).mean()

    # 实际0/1门比例，仅用于记录
    with torch.no_grad():
        actual_ratio = (
            M_hard * upper_mask
        ).sum(dim=(1, 2)) / (
            num_possible_edges + eps
        )

    info = {
        "actual_gate_ratio":
            actual_ratio.mean().item(),
        "actual_num_edges":
            (
                actual_ratio.mean()
                * num_possible_edges
            ).item(),
    }

    return loss, info

# =========================================================
# Dataset
# =========================================================

class FCDataset(Dataset):
    def __init__(self, X, Y):
        X = np.asarray(X, dtype=np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        if x.dim() == 2:
            x = x.unsqueeze(0)  # (1, 116, 116)
        y = self.Y[idx]
        return x, y


def name_label():
    dst = r"/home/med_bci/ltt/abide1/FCS2/*.npy"
    all_path = glob.glob(dst)
    X, labels = [], []

    csv_path = "/home/med_bci/ltt/abide1/CSV/all_phenotypic.csv"
    label_map = {}
    with open(csv_path, mode="r", encoding="gbk") as file1:
        reader = csv.reader(file1)
        for row in reader:
            if len(row) < 5:
                continue
            raw_id = row[0]
            dx = row[4]
            try:
                dx = int(dx)
            except ValueError:
                continue
            label_map[raw_id] = 0 if dx == 2 else dx
            label_map["00" + raw_id] = 0 if dx == 2 else dx

    for path in all_path:
        name = os.path.basename(path).replace(".npy", "")
        if name not in label_map:
            continue
        fc = np.load(path).astype(np.float32)
        fc = np.nan_to_num(fc, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(fc, 0.0)
        X.append(fc)
        labels.append(label_map[name])

    return np.array(X, dtype=np.float32), np.array(labels, dtype=np.int64)


# =========================================================
# Main
# =========================================================

def main(hr, fr):
        DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
        SAVE_DIR = "/home/med_bci/ltt/abide1/1113path/"
        os.makedirs(SAVE_DIR, exist_ok=True)
        print("\n" + "#" * 20+f'now spec={hr}, fusion={fr}'+"#" * 20)
        set_seed(42)
        X, Y = name_label()
        print("Data:", X.shape, Y.shape, "classes:", np.bincount(Y))

        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        test_acc_list = []



        for fold, (train_val_idx, test_idx) in enumerate(skf.split(X, Y)):

                print(f"\n>>>>>>> Fold {fold + 1} / 10 <<<<<<<")

                X_test, Y_test = X[test_idx], Y[test_idx]
                X_train_val, Y_train_val = X[train_val_idx], Y[train_val_idx]

                X_train, X_val, Y_train, Y_val = train_test_split(
                    X_train_val,
                    Y_train_val,
                    test_size=0.1,
                    stratify=Y_train_val,
                    random_state=42,
                )

                print(len(X_test), len(Y_test))
                print(len(X_train), len(Y_train))
                print(len(X_val), len(Y_val))

                train_loader = DataLoader(FCDataset(X_train, Y_train), batch_size=32, shuffle=True, drop_last=False)
                val_loader = DataLoader(FCDataset(X_val, Y_val), batch_size=32, shuffle=False)
                test_loader = DataLoader(FCDataset(X_test, Y_test), batch_size=32, shuffle=False)

                model = SpectralCausalBrainNetCNN(d=116, num_classes=2, keep_ratio=0.1).to(DEVICE)
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="max", factor=0.5, patience=10
                )

                best_val_acc = 0.0
                fold_pth = os.path.join(SAVE_DIR, f"x_all_spec={hr}_fusion={fr}_causal_spectral_best_model_fold_{fold + 1}.pth")


                for epoch in range(50):
                    train_loss = train(model, train_loader, optimizer, DEVICE, hr,fr,epoch=epoch + 1)
                    val_acc = evaluate(model, val_loader, DEVICE, use_fusion=False)
                    print(f"epoch {epoch + 1} 完成! 训练集loss: {train_loss:.4f}, 验证集 acc: {val_acc:.4f}")
                    scheduler.step(val_acc)

                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        torch.save(model.state_dict(), fold_pth)

                if os.path.exists(fold_pth):
                    model.load_state_dict(torch.load(fold_pth, map_location=DEVICE))
                fold_test_acc = evaluate(model, test_loader, DEVICE, use_fusion=False)
                test_acc_list.append(fold_test_acc)
                print(f"Fold {fold + 1} 完成！验证集最佳 acc: {best_val_acc:.4f}测试集最佳 acc: {fold_test_acc:.4f}")

        mean_acc = np.mean(test_acc_list)
        std_acc = np.std(test_acc_list)
        print("\n" + "#" * 40)
        print(f"标准十折交叉验证平均结果: {mean_acc:.4f} ± {std_acc:.4f}")
        print("#" * 40)


if __name__ == "__main__":
    # frs = [0.1,0.2,0.3,0.4,0.5] #固定hr=0.05
    # hrs = [0.1,0.2,0.3,0.4,0.5]
    # for fr in frs:
    # for hr in hrs:
                main(hr=0.3, fr=0.5)


