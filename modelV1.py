import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

import torch
import torch.nn as nn


class BinaryConcreteTopKEdgeSampler(nn.Module):
    """
    Binary Concrete Top-K edge sampler for undirected brain graphs.

    Training:
        1. Generate stochastic continuous Binary Concrete scores.
        2. Select exactly K unique undirected edges.
        3. Use a straight-through estimator for backpropagation.

    Evaluation:
        1. Use deterministic sigmoid probabilities.
        2. Select exactly K unique undirected edges.
        3. Return a deterministic binary symmetric mask.

    Notes
    -----
    - K is calculated over the upper triangle, excluding the diagonal.
    - The full symmetric matrix contains 2K nonzero elements.
    - The same population-level gate is shared across all subjects.
    """

    def __init__(
        self,
        d,
        keep_ratio=0.4,
        init_scale=0.01,
    ):
        super().__init__()

        if d < 2:
            raise ValueError(
                f"d must be at least 2, got {d}"
            )

        if not 0.0 < keep_ratio <= 1.0:
            raise ValueError(
                "keep_ratio must be in (0, 1], "
                f"got {keep_ratio}"
            )

        self.d = int(d)
        self.keep_ratio = float(keep_ratio)

        # Learnable edge logits
        self.edge_logits = nn.Parameter(
            init_scale * torch.randn(d, d)
        )

        # Unique undirected edges: i < j
        row_idx, col_idx = torch.triu_indices(
            row=d,
            col=d,
            offset=1,
        )

        self.register_buffer(
            "row_idx",
            row_idx,
        )
        self.register_buffer(
            "col_idx",
            col_idx,
        )

        # Number of possible unique undirected edges
        self.num_possible_edges = (
            d * (d - 1) // 2
        )

        # Exact number of selected unique edges
        self.num_selected_edges = int(
            round(
                self.keep_ratio
                * self.num_possible_edges
            )
        )

        self.num_selected_edges = max(
            1,
            min(
                self.num_selected_edges,
                self.num_possible_edges,
            ),
        )

    @staticmethod
    def sample_logistic(
        shape,
        device,
        dtype,
        eps=1e-8,
    ):
        """
        Sample Logistic(0, 1) noise.

        Logistic noise:
            log(U) - log(1-U),
            U ~ Uniform(0, 1)
        """
        u = torch.rand(
            shape,
            device=device,
            dtype=dtype,
        )

        u = torch.clamp(
            u,
            min=eps,
            max=1.0 - eps,
        )

        noise = (
            torch.log(u)
            - torch.log1p(-u)
        )

        return noise

    def get_symmetric_logits(self):
        """
        Return symmetric learnable logits.
        """
        return 0.5 * (
            self.edge_logits
            + self.edge_logits.T
        )

    def get_upper_edge_logits(self):
        """
        Return logits of unique undirected edges.

        Shape:
            [E], where E = N(N-1)/2
        """
        symmetric_logits = (
            self.get_symmetric_logits()
        )

        edge_logits = symmetric_logits[
            self.row_idx,
            self.col_idx,
        ]

        return edge_logits

    def build_symmetric_matrix(
        self,
        edge_values,
    ):
        """
        Convert upper-triangular edge values into a
        symmetric [N, N] matrix with a zero diagonal.

        edge_values:
            [E]
        """
        matrix = edge_values.new_zeros(
            self.d,
            self.d,
        )

        matrix[
            self.row_idx,
            self.col_idx,
        ] = edge_values

        matrix[
            self.col_idx,
            self.row_idx,
        ] = edge_values

        return matrix

    def topk_binary_edges(
        self,
        edge_scores,
    ):
        """
        Select exactly K edges from continuous scores.

        edge_scores:
            [E]

        return:
            edge_hard: [E], exactly K entries equal to 1
        """
        topk_indices = torch.topk(
            edge_scores,
            k=self.num_selected_edges,
            dim=0,
            largest=True,
            sorted=False,
        ).indices

        edge_hard = torch.zeros_like(
            edge_scores
        )

        edge_hard.scatter_(
            dim=0,
            index=topk_indices,
            value=1.0,
        )

        return edge_hard

    def forward(
        self,
        batch_size=None,
        tau=1.0,
    ):
        """
        Return the Top-K causal mask.

        Parameters
        ----------
        batch_size : int or None
            If provided, expand the population-level
            gate to [B, N, N].

        tau : float
            Binary Concrete temperature.

        Returns
        -------
        M_c : Tensor
            [N, N] or [B, N, N].

            Training forward values are binary 0/1,
            while gradients pass through continuous
            Binary Concrete scores.

            Evaluation values are deterministic 0/1.
        """
        if tau <= 0:
            raise ValueError(
                f"tau must be positive, got {tau}"
            )

        edge_logits = (
            self.get_upper_edge_logits()
        )

        if self.training:
            # One noise value for each unique
            # undirected edge
            noise = self.sample_logistic(
                shape=edge_logits.shape,
                device=edge_logits.device,
                dtype=edge_logits.dtype,
            )

            # Continuous Binary Concrete scores
            edge_soft = torch.sigmoid(
                (edge_logits + noise) / tau
            )
        else:
            # Deterministic edge probabilities
            edge_soft = torch.sigmoid(
                edge_logits
            )

        # Exact Top-K binary selection
        edge_hard = self.topk_binary_edges(
            edge_soft
        )

        if self.training:
            # Straight-through estimator:
            #
            # Forward:
            #     edge_gate = edge_hard
            #
            # Backward:
            #     d(edge_gate)/d(edge_soft) = 1
            edge_gate = (
                edge_hard.detach()
                - edge_soft.detach()
                + edge_soft
            )
        else:
            edge_gate = edge_hard

        # Restore symmetric matrix
        M_c = self.build_symmetric_matrix(
            edge_gate
        )

        if batch_size is not None:
            M_c = M_c.unsqueeze(0).expand(
                batch_size,
                -1,
                -1,
            )

        return M_c

    @torch.no_grad()
    def get_proba(
        self,
        batch_size=None,
    ):
        """
        Return the deterministic continuous gate
        probabilities without Top-K thresholding.

        This is useful for visualization and ranking.
        """
        edge_logits = (
            self.get_upper_edge_logits()
        )

        edge_prob = torch.sigmoid(
            edge_logits
        )

        M_prob = self.build_symmetric_matrix(
            edge_prob
        )

        if batch_size is not None:
            M_prob = M_prob.unsqueeze(0).expand(
                batch_size,
                -1,
                -1,
            )

        return M_prob

    @torch.no_grad()
    def get_hard_gate(
        self,
        batch_size=None,
    ):
        """
        Return the deterministic exact Top-K gate.

        This is used for evaluation, visualization,
        and causal connection extraction.
        """
        edge_logits = (
            self.get_upper_edge_logits()
        )

        edge_prob = torch.sigmoid(
            edge_logits
        )

        edge_hard = self.topk_binary_edges(
            edge_prob
        )

        M_hard = self.build_symmetric_matrix(
            edge_hard
        )

        if batch_size is not None:
            M_hard = M_hard.unsqueeze(0).expand(
                batch_size,
                -1,
                -1,
            )

        return M_hard

    @torch.no_grad()
    def count_selected_edges(self):
        """
        Count unique selected undirected edges.
        """
        M_hard = self.get_hard_gate()

        return int(
            torch.count_nonzero(
                torch.triu(
                    M_hard,
                    diagonal=1,
                )
            ).item()
        )

    def extra_repr(self):
        return (
            f"d={self.d}, "
            f"keep_ratio={self.keep_ratio}, "
            f"possible_edges={self.num_possible_edges}, "
            f"selected_edges={self.num_selected_edges}"
        )

class GradientReverseFunction(Function):
    @staticmethod
    def forward(ctx, x, lambda_grl):
        ctx.lambda_grl = lambda_grl
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_grl * grad_output, None


class GRL(nn.Module):
    def __init__(self, lambda_grl=1.0):
        super().__init__()
        self.lambda_grl = lambda_grl

    def forward(self, x):
        return GradientReverseFunction.apply(x, self.lambda_grl)

# =========================================================
# 1. BrainNetCNN Encoder
# =========================================================

class E2EBlock(nn.Module):
    def __init__(self, in_channels, out_channels, d, bias=False):
        super().__init__()
        self.d = d
        self.conv_row = nn.Conv2d(in_channels, out_channels, (1, d), bias=bias)
        self.conv_col = nn.Conv2d(in_channels, out_channels, (d, 1), bias=bias)

    def forward(self, x):
        a = self.conv_row(x)              # (B, C, N, 1)
        b = self.conv_col(x)              # (B, C, 1, N)
        a = a.repeat(1, 1, 1, self.d)     # (B, C, N, N)
        b = b.repeat(1, 1, self.d, 1)     # (B, C, N, N)
        return a + b
class BrainNetCNNEncoder(nn.Module):
    def __init__(self, d=116, hidden_dim=128):
        super().__init__()

        self.e2e1 = E2EBlock(1, 32, d)
        self.e2e2 = E2EBlock(32, 32, d)
        self.e2n = nn.Conv2d(32, hidden_dim, (1, d))

    def forward(self, x):

        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)

        x = F.leaky_relu(self.e2e1(x), 0.33)
        x = torch.clamp(x, -10.0, 10.0)

        x = F.leaky_relu(self.e2e2(x), 0.33)
        x = torch.clamp(x, -10.0, 10.0)

        node_feat = F.leaky_relu(self.e2n(x), 0.33)
        node_feat = torch.clamp(node_feat, -10.0, 10.0)

        # (B, C, N, 1)
        node_feat = node_feat.squeeze(-1)

        # GAP over nodes
        h = node_feat.mean(dim=-1)

        # node embeddings
        H = node_feat.permute(0, 2, 1)

        return h, H

# class BrainNetCNNEncoder(nn.Module):
#     def __init__(self, d=116, hidden_dim=128):
#         super().__init__()
#         self.e2e1 = E2EBlock(1, 32, d)
#         self.e2e2 = E2EBlock(32, 32, d)
#         self.e2n = nn.Conv2d(32, 64, (1, d))
#         self.n2g = nn.Conv2d(64, hidden_dim, (d, 1))
#
#     def forward(self, x):
#         """
#         x: (B, 1, N, N)
#         return:
#             h: (B, hidden_dim)
#             H: (B, N, 64)
#         """
#         x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
#
#         x = F.leaky_relu(self.e2e1(x), 0.33)
#         x = torch.clamp(torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
#
#         x = F.leaky_relu(self.e2e2(x), 0.33)
#         x = torch.clamp(torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
#
#         node_feat = F.leaky_relu(self.e2n(x), 0.33)
#         node_feat = torch.clamp(torch.nan_to_num(node_feat, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
#
#         graph_feat = F.leaky_relu(self.n2g(node_feat), 0.33)
#         graph_feat = torch.clamp(torch.nan_to_num(graph_feat, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
#
#         h = graph_feat.flatten(1)
#         H = node_feat.squeeze(-1).permute(0, 2, 1)
#         return h, H


# =========================================================
# 2. Graph Processing
# =========================================================

import torch

def preprocess_pearson_matrix(R, eps=1e-8):
    if R.dim() == 4:
        R = R.squeeze(1)

    R = torch.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)

    # Fisher-Z transformation
    R = torch.clamp(R, min=-1 + 1e-6, max=1 - 1e-6)
    Z = torch.atanh(R)

    # Absolute value
    G = torch.abs(Z)

    # Remove diagonal
    B, N, _ = G.shape
    eye = torch.eye(N, device=G.device, dtype=G.dtype).unsqueeze(0)
    G = G * (1.0 - eye)

    # Subject-wise maximum normalization
    max_val = G.amax(dim=(1, 2), keepdim=True)
    G = G / (max_val + eps)

    G = torch.clamp(G, 0.0, 1.0)

    return G


def normalized_laplacian(A, eps=1e-4):
    A = torch.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    A = torch.clamp(A, min=0.0)
    A = 0.5 * (A + A.transpose(1, 2))

    B, N, _ = A.shape
    device = A.device
    eye = torch.eye(N, device=device).unsqueeze(0)

    A = A + eps * eye
    deg = torch.clamp(A.sum(dim=-1), min=eps)
    deg_inv_sqrt = torch.pow(deg, -0.5)
    D_inv_sqrt = torch.diag_embed(deg_inv_sqrt)

    L = eye - torch.bmm(torch.bmm(D_inv_sqrt, A), D_inv_sqrt)
    L = 0.5 * (L + L.transpose(1, 2))
    L = L + eps * eye
    return L


def spectral_energy_distribution_with_U(U, H, eps=1e-6):
    """
    U: detached eigenvectors, (B, N, N)
    H: node features, (B, N, F)
    """
    U = U.detach()
    H = torch.clamp(torch.nan_to_num(H, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
    H_hat = torch.bmm(U.transpose(1, 2), H)
    energy = (H_hat ** 2).sum(dim=-1)
    energy = torch.clamp(torch.nan_to_num(energy, nan=0.0, posinf=1e6, neginf=0.0), min=eps, max=1e6)
    p = energy / (energy.sum(dim=-1, keepdim=True) + eps)
    return p


def spectral_energy_distribution(A, H):
    """
    Stable spectral energy. Eigenvectors are computed without gradient.
    """
    with torch.no_grad():
        L = normalized_laplacian(A)
        try:
            _, U = torch.linalg.eigh(L)
        except torch._C._LinAlgError:
            B, N, _ = L.shape
            eye = torch.eye(N, device=L.device).unsqueeze(0)
            L = 0.5 * (L + L.transpose(1, 2)) + 1e-3 * eye
            _, U = torch.linalg.eigh(L)
    return spectral_energy_distribution_with_U(U, H)


def wasserstein_1d_cdf(p, q):
    cdf_p = torch.cumsum(p, dim=-1)
    cdf_q = torch.cumsum(q, dim=-1)
    return torch.mean(torch.abs(cdf_p - cdf_q), dim=-1)


# =========================================================
# 3. Losses
# =========================================================

class GCELoss(nn.Module):
    def __init__(self, q=0.7, eps=1e-4):
        super().__init__()
        self.q = q
        self.eps = eps

    def forward(self, logits, targets):
        logits = torch.clamp(torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0), -20.0, 20.0)
        probs = F.softmax(logits, dim=-1)
        p_y = probs.gather(1, targets.view(-1, 1)).squeeze(1)
        p_y = torch.clamp(p_y, min=self.eps, max=1.0)
        loss = (1.0 - p_y.pow(self.q)) / self.q
        return torch.nan_to_num(loss.mean(), nan=0.0, posinf=1.0, neginf=0.0)


def spectral_causal_loss(p_c, p_t, low_ratio=0.3, alpha=1.0, beta=1.0, gamma=1.0, eps=1e-4):
    p_c = torch.clamp(torch.nan_to_num(p_c, nan=0.0, posinf=1.0, neginf=0.0), min=eps)
    p_t = torch.clamp(torch.nan_to_num(p_t, nan=0.0, posinf=1.0, neginf=0.0), min=eps)
    p_c = p_c / (p_c.sum(dim=-1, keepdim=True) + eps)
    p_t = p_t / (p_t.sum(dim=-1, keepdim=True) + eps)

    B, N = p_c.shape
    k = max(1, int(N * low_ratio))

    c_low = p_c[:, :k].sum(dim=-1)
    c_high = p_c[:, k:].sum(dim=-1)
    t_low = p_t[:, :k].sum(dim=-1)
    t_high = p_t[:, k:].sum(dim=-1)

    loss_causal_low = torch.log(c_high + eps) - torch.log(c_low + eps)
    loss_trivial_high = torch.log(t_low + eps) - torch.log(t_high + eps)
    w_dist = torch.clamp(wasserstein_1d_cdf(p_c, p_t), 0.0, 1.0)

    loss = alpha * loss_causal_low + beta * loss_trivial_high - gamma * w_dist
    loss = torch.nan_to_num(loss.mean(), nan=0.0, posinf=1.0, neginf=-1.0)
    info = {
        "loss_causal_low": float(torch.nan_to_num(loss_causal_low.mean(), nan=0.0).detach().cpu()),
        "loss_trivial_high": float(torch.nan_to_num(loss_trivial_high.mean(), nan=0.0).detach().cpu()),
        "wasserstein": float(torch.nan_to_num(w_dist.mean(), nan=0.0).detach().cpu()),
    }
    return loss, info


def gate_ratio_loss(M_c, G, target_ratio=0.5, eps=1e-8):
    selected = (M_c * G).sum(dim=(1, 2))
    total = G.sum(dim=(1, 2)) + eps
    ratio = selected / total
    return ((ratio - target_ratio) ** 2).mean()


def gate_binary_loss(M_c):
    return (M_c * (1.0 - M_c)).mean()


def decorrelation_loss(h_c, h_t, eps=1e-4):
    h_c = torch.nan_to_num(h_c, nan=0.0, posinf=10.0, neginf=-10.0)
    h_t = torch.nan_to_num(h_t, nan=0.0, posinf=10.0, neginf=-10.0)
    h_c = h_c - h_c.mean(dim=0, keepdim=True)
    h_t = h_t - h_t.mean(dim=0, keepdim=True)
    h_c = h_c / torch.sqrt(h_c.var(dim=0, unbiased=False, keepdim=True) + eps)
    h_t = h_t / torch.sqrt(h_t.var(dim=0, unbiased=False, keepdim=True) + eps)
    cov = torch.mm(h_c.T, h_t) / max(h_c.size(0), 1)
    return torch.nan_to_num((cov ** 2).mean(), nan=0.0, posinf=1.0, neginf=1.0)


def batch_intervention_fusion_loss(logits_fusion, y):
    """
    logits_fusion: (B, B, C)
    y: (B,)
    For each causal feature h_c[i], pair with every trivial feature h_t[j], target remains y[i].
    """
    B, _, num_classes = logits_fusion.shape
    targets = y.view(B, 1).expand(B, B).reshape(B * B)
    logits = logits_fusion.reshape(B * B, num_classes)
    logits = torch.clamp(torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0), -20.0, 20.0)
    return F.cross_entropy(logits, targets)


# =========================================================
# 4. Full Model
# =========================================================
class BinaryConcreteEdgeSampler(nn.Module):
    """
    Learnable symmetric soft edge gate.

    During training, the gate uses a continuous Binary Concrete sample:
        M = sigmoid((logits + Logistic_noise) / tau).
    During evaluation, get_proba() returns the deterministic gate probability
    without random noise. No hard threshold or straight-through estimator is
    used in this soft-selection version.
    """

    def __init__(self, d, init_scale=0.01):
        super().__init__()
        self.d = d
        self.edge_logits = nn.Parameter(init_scale * torch.randn(d, d))

        mask = 1.0 - torch.eye(d)
        self.register_buffer("mask", mask)

    def sample_symmetric_logistic(self, device, eps=1e-8):
        """Sample one Logistic noise value for each undirected edge."""
        u = torch.rand((self.d, self.d), device=device)
        u = torch.clamp(u, eps, 1.0 - eps)
        noise = torch.log(u) - torch.log1p(-u)

        # Only sample the upper triangle and mirror it so that
        # noise[i, j] == noise[j, i].
        noise = torch.triu(noise, diagonal=1)
        noise = noise + noise.T
        return noise

    def forward(self, batch_size=None, tau=1.0):
        """Return a stochastic continuous gate for training."""
        if tau <= 0:
            raise ValueError(f"tau must be positive, got {tau}")

        # Symmetric learnable logits for an undirected graph.
        logits = 0.5 * (self.edge_logits + self.edge_logits.T)
        noise = self.sample_symmetric_logistic(logits.device)

        # Continuous Binary Concrete gate: every off-diagonal value lies in
        # (0, 1), and gradients pass directly through the sigmoid.
        M = torch.sigmoid((logits + noise) / tau)

        M = M * self.mask

        if batch_size is not None:
            M = M.unsqueeze(0).expand(batch_size, -1, -1)

        return M

    def get_proba(self, batch_size=None):
        """Return the deterministic continuous gate used for evaluation."""
        logits = 0.5 * (self.edge_logits + self.edge_logits.T)
        M = torch.sigmoid(logits) * self.mask

        if batch_size is not None:
            M = M.unsqueeze(0).expand(batch_size, -1, -1)

        return M


class SpectralCausalBrainNetCNN(nn.Module):
    def __init__(
        self,
        d=116,
        hidden_dim=128,
        num_classes=2,
        detach_trivial_in_fusion=True,
        lambda_grl=1.0,
        train_tau=1.0,
        keep_ratio = 0.1,
    ):
        super().__init__()
        if train_tau <= 0:
            raise ValueError(f"train_tau must be positive, got {train_tau}")

        self.d = d
        self.num_classes = num_classes
        self.detach_trivial_in_fusion = detach_trivial_in_fusion
        self.train_tau = float(train_tau)
        self.keep_ratio = keep_ratio

        # Single causal gate. T is the complement: T=(1-M_c)G.
        self.causal_sampler = BinaryConcreteTopKEdgeSampler(
            d=d,
            keep_ratio=self.keep_ratio,
            init_scale=0.01,
        )
        self.encoder_c = BrainNetCNNEncoder(d=d, hidden_dim=hidden_dim)
        self.encoder_t = BrainNetCNNEncoder(d=d, hidden_dim=hidden_dim)

        # self.classifier_c = nn.Linear(hidden_dim, num_classes)
        # self.classifier_t = nn.Linear(hidden_dim, num_classes)
        self.classifier_c = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_classes)
        )

        self.classifier_t = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_classes)
        )
        self.grl = GRL(lambda_grl=lambda_grl)

        self.classifier_adv_t = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        self.classifier_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_classes),
        )

    def batch_intervention_fusion(self, h_c, h_t):
        """
        h_c: (B, D)
        h_t: (B, D)
        return: logits_fusion (B, B, num_classes)
        """
        B, D = h_c.shape
        h_c = torch.clamp(torch.nan_to_num(h_c, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        h_t = torch.clamp(torch.nan_to_num(h_t, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

        if self.detach_trivial_in_fusion:
            h_t = h_t.detach()
        # h_c = h_c.detach()
        h_c_expand = h_c.unsqueeze(1).expand(B, B, D)
        h_t_expand = h_t.unsqueeze(0).expand(B, B, D)
        h_pair = torch.cat([h_c_expand, h_t_expand], dim=-1).reshape(B * B, 2 * D)
        logits_pair = self.classifier_fusion(h_pair)
        logits_pair = torch.clamp(torch.nan_to_num(logits_pair, nan=0.0, posinf=20.0, neginf=-20.0), -20.0, 20.0)
        return logits_pair.reshape(B, B, self.num_classes)

    def forward(self, R):
        G = preprocess_pearson_matrix(R)
        B = G.size(0)

        if self.training:
            # Stochastic continuous Binary Concrete gate.
            M_c = self.causal_sampler(
                batch_size=B,
                tau=self.train_tau,
            )
        else:
            # Deterministic continuous probability gate. Evaluation therefore
            # does not depend on random Logistic noise.
            M_c = self.causal_sampler.get_proba(batch_size=B)
        M_prob = self.causal_sampler.get_proba(
            batch_size=B
        )
        M_t = 1.0 - M_c

        if G.dim() == 4:
            G_ = G.squeeze(1)  # (B, d, d)
        else:
            G_ = G

        C = G_ * (0.5+0.5*M_c)
        T = G_ * (0.5-0.5*M_c)

        # C, T for encoder: [B, 1, N, N]
        C_enc = C
        T_enc = T

        if C_enc.dim() == 3:
            C_enc = C_enc.unsqueeze(1)
        if T_enc.dim() == 3:
            T_enc = T_enc.unsqueeze(1)

        h_c, H_c = self.encoder_c(C_enc)
        h_t, H_t = self.encoder_t(T_enc)

        # C, T for spectral loss: [B, N, N]
        C_spec = C
        T_spec = T

        if C_spec.dim() == 4:
            C_spec = C_spec.squeeze(1)
        if T_spec.dim() == 4:
            T_spec = T_spec.squeeze(1)

        p_c = spectral_energy_distribution(C_spec, H_c)
        p_t = spectral_energy_distribution(T_spec, H_t)

        # h_c = torch.clamp(torch.nan_to_num(h_c, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        # h_t = torch.clamp(torch.nan_to_num(h_t, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

        logits_c = self.classifier_c(h_c)
        logits_t = self.classifier_t(h_t)
        logits_c = torch.clamp(torch.nan_to_num(logits_c, nan=0.0, posinf=20.0, neginf=-20.0), -20.0, 20.0)
        logits_t = torch.clamp(torch.nan_to_num(logits_t, nan=0.0, posinf=20.0, neginf=-20.0), -20.0, 20.0)
        h_t_adv = self.grl(h_t)
        logits_adv_t = self.classifier_adv_t(h_t_adv)

        logits_adv_t = torch.clamp(
            torch.nan_to_num(logits_adv_t, nan=0.0, posinf=20.0, neginf=-20.0),
            -20.0,
            20.0
        )

        logits_fusion = self.batch_intervention_fusion(h_c, h_t)



        return {
            "G": G,
            "C": C,
            "T": T,
            "M_c": M_c,
            "h_c": h_c,
            "h_t": h_t,
            "logits_c": logits_c,
            "logits_t": logits_t,
            "logits_fusion": logits_fusion,
            "p_c": p_c,
            "p_t": p_t,
            "logits_adv_t": logits_adv_t,
            "M_prob":M_prob
        }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpectralCausalBrainNetCNN(
        d=116,
        hidden_dim=128,
        num_classes=2,
        train_tau=1.0,
    ).to(device)
    x = torch.randn(4, 1, 116, 116).to(device)

    model.train()
    train_out = model(x)
    train_gate = train_out["M_c"]
    assert torch.all((train_gate >= 0.0) & (train_gate <= 1.0))
    assert torch.equal(train_gate, train_gate.transpose(-1, -2))

    model.eval()
    with torch.no_grad():
        test_out_1 = model(x)
        test_out_2 = model(x)

    test_gate = test_out_1["M_c"]
    assert torch.equal(test_gate, test_out_2["M_c"])
    assert torch.all((test_gate >= 0.0) & (test_gate <= 1.0))
    assert torch.equal(test_gate, test_gate.transpose(-1, -2))

    print("Training gate: stochastic, symmetric, and continuous")
    print("Test gate: deterministic, symmetric, and continuous")

    for k, v in test_out_1.items():
        if torch.is_tensor(v):
            print(k, tuple(v.shape))