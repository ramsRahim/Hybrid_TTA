"""Forward-only TTA baselines for the ProtoNEO comparison table.

T3A  (Iwasawa & Matsuo, NeurIPS 2021): test-time template adjuster — a
     prototype classifier over confident support features, initialized from
     the classifier weights. Storage per class is capped here (lowest-entropy
     entries kept), a bounded-memory variant of the official filtering.
LAME (Boudiaf et al., CVPR 2022): parameter-free Laplacian-adjusted maximum
     likelihood — per-batch label propagation over a kNN feature graph; no
     state is carried across batches.

Both are fully forward-only: the model is frozen in eval mode, no optimizer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_adapter import BaseAdapter


def _find_classifier(model):
    last_linear = None
    for _, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_linear = module
    assert last_linear is not None, "no linear classifier head found"
    return last_linear


class T3A(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        super().__init__(cfg, model, optimizer)
        self.filter_k = cfg.ADAPTER.T3A.FILTER_K
        self.cap = max(100, self.filter_k)
        self.num_class = cfg.CORRUPTION.NUM_CLASS

        self.classifier_layer = _find_classifier(self.model)
        self._holder = {}
        self.classifier_layer.register_forward_hook(
            lambda m, i, o: self._holder.__setitem__("feat", i[0].detach()))

        # Supports warm-started from the classifier weights: anchor entropy is
        # the entropy of the weight rows under the initial centroid classifier.
        w = self.classifier_layer.weight.detach()
        with torch.no_grad():
            anchor_p = torch.softmax(w @ w.t(), dim=1)
            anchor_ent = torch.sum(-anchor_p * torch.log(anchor_p + 1e-6), dim=1)
        self.supports = [[(w[c].clone(), float(anchor_ent[c]))]
                         for c in range(self.num_class)]

    def configure_model(self, model: nn.Module):
        model.requires_grad_(False)
        model.eval()
        return model

    def _centroids(self):
        # Official T3A: supports are L2-normalized before summing per class,
        # and the class template is normalized again — anchors (weight rows)
        # and features mix on the unit sphere, never by raw magnitude.
        cents = []
        for c in range(self.num_class):
            entries = sorted(self.supports[c], key=lambda e: e[1])[:self.filter_k]
            s = F.normalize(torch.stack([e[0] for e in entries]), dim=1).sum(dim=0)
            cents.append(s)
        return F.normalize(torch.stack(cents), dim=1)

    @torch.no_grad()
    def forward_and_adapt(self, batch_data, model, optimizer):
        model.eval()
        logits_src = model(batch_data)
        h = self._holder.pop("feat")

        # Pseudo-labels and entropies come from the frozen source classifier
        # (as in the official implementation), not the drifting centroids.
        p_src = torch.softmax(logits_src, dim=1)
        ent = torch.sum(-p_src * torch.log(p_src + 1e-6), dim=1)
        yhat = torch.argmax(p_src, dim=1)
        for i in range(h.size(0)):
            c = int(yhat[i])
            self.supports[c].append((h[i].clone(), float(ent[i])))
            if len(self.supports[c]) > self.cap:
                self.supports[c] = sorted(self.supports[c], key=lambda e: e[1])[:self.cap]

        return h @ self._centroids().t()


class LAME(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        super().__init__(cfg, model, optimizer)
        self.knn = cfg.ADAPTER.LAME.KNN
        self.max_iters = cfg.ADAPTER.LAME.MAX_ITERS

        self.classifier_layer = _find_classifier(self.model)
        self._holder = {}
        self.classifier_layer.register_forward_hook(
            lambda m, i, o: self._holder.__setitem__("feat", i[0].detach()))

    def configure_model(self, model: nn.Module):
        model.requires_grad_(False)
        model.eval()
        return model

    @torch.no_grad()
    def forward_and_adapt(self, batch_data, model, optimizer):
        model.eval()
        logits = model(batch_data)
        h = self._holder.pop("feat")
        B = h.size(0)
        if B <= self.knn:
            return logits

        # Symmetric kNN affinity on cosine similarity (similarity values kept
        # on the k nearest neighbors, zero elsewhere).
        f = F.normalize(h, dim=1)
        sim = f @ f.t()
        sim.fill_diagonal_(-1.0)
        vals, topk = torch.topk(sim, k=self.knn, dim=1)
        W = torch.zeros_like(sim)
        W.scatter_(1, topk, vals.clamp(min=0))
        W = (W + W.t()) / 2

        # Concave-convex fixed point of the Laplacian-adjusted objective:
        # z_i <- softmax(log p_i + sum_j W_ij z_j)
        unary = torch.log_softmax(logits, dim=1)
        z = torch.softmax(unary, dim=1)
        for _ in range(self.max_iters):
            z_new = torch.softmax(unary + W @ z, dim=1)
            if float((z_new - z).abs().max()) < 1e-6:
                z = z_new
                break
            z = z_new
        return torch.log(z + 1e-12)


class BNAdapt(BaseAdapter):
    """Test-time BatchNorm statistic recalibration (Schneider et al., 2020).

    Training-free and backprop-free, but not forward-only in the strict
    sense: it replaces the source normalization statistics with a mixture
    of source and current-batch statistics, so the model's own state
    changes with the batch. Included because on corruption benchmarks it is
    the strongest cheap baseline, and it fails structurally at small batch
    size -- exactly where a stream-statistic method should win.

    PRIOR is the source-sample-equivalent weight N of Schneider et al.:
    stats = (N*source + B*batch) / (N + B).  PRIOR=0 uses batch stats only.
    """

    def __init__(self, cfg, model, optimizer):
        super().__init__(cfg, model, optimizer)
        self.prior = cfg.ADAPTER.BNADAPT.PRIOR

    def configure_model(self, model: nn.Module):
        model.requires_grad_(False)
        model.eval()
        prior = self.cfg.ADAPTER.BNADAPT.PRIOR

        patched = 0
        for module in model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                module.register_buffer("src_mean", module.running_mean.clone())
                module.register_buffer("src_var", module.running_var.clone())
                module.forward = _bn_mixture_forward(module, prior)
                patched += 1
        # Fail loudly rather than silently reporting source accuracy under
        # this method's name on a LayerNorm backbone.
        assert patched > 0, (
            "BNAdapt found no BatchNorm layers; this backbone cannot be "
            "adapted by normalization-statistic recalibration")
        return model

    @torch.no_grad()
    def forward_and_adapt(self, batch_data, model, optimizer):
        model.eval()
        return model(batch_data)


def _bn_mixture_forward(bn, prior):
    def forward(x):
        dims = [0] + list(range(2, x.dim()))
        b_var, b_mean = torch.var_mean(x, dim=dims, unbiased=False)
        # n is the number of SAMPLES, as in Schneider et al. Counting
        # elements (B*H*W) instead would shrink the source weight by H*W and,
        # worse, make it depend on each layer's spatial resolution -- a
        # different method with a 16x spread of effective prior across the
        # depth of a WRN.
        n = x.shape[0]
        w = prior / (prior + n)
        mean = w * bn.src_mean + (1 - w) * b_mean
        var = w * bn.src_var + (1 - w) * b_var
        shape = [1, -1] + [1] * (x.dim() - 2)
        x = (x - mean.view(shape)) / torch.sqrt(var.view(shape) + bn.eps)
        if bn.weight is not None:
            x = x * bn.weight.view(shape) + bn.bias.view(shape)
        return x
    return forward


class DUA(BaseAdapter):
    """DUA (Mirza et al., CVPR 2022): dynamic unsupervised domain adaptation
    by normalization. Forward-only: BatchNorm running statistics are updated
    online with a DECAYING momentum,

        rho_t = max(rho_min, rho_{t-1} * omega),   stats <- (1-rho_t) stats + rho_t batch-stats,

    following the official schedule (rho_0=0.1, omega=0.94, rho_min=0.005).
    The official method feeds each incoming image as a small batch of
    augmented copies; under the PTTA protocol batches arrive directly, so the
    incoming batch plays that role. Predictions use the updated statistics.
    """

    def __init__(self, cfg, model, optimizer=None):
        super().__init__(cfg, model, optimizer)
        self.rho = cfg.ADAPTER.DUA.RHO0
        self.omega = cfg.ADAPTER.DUA.OMEGA
        self.rho_min = cfg.ADAPTER.DUA.RHO_MIN

    def configure_model(self, model: nn.Module):
        model.requires_grad_(False)
        self._bns = [m for m in model.modules()
                     if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
        assert self._bns, "DUA requires BatchNorm layers"
        return model

    @torch.no_grad()
    def forward_and_adapt(self, batch_data, model, optimizer):
        model.eval()
        self.rho = max(self.rho_min, self.rho * self.omega)
        # one train-mode pass updates running stats with the decayed momentum,
        # then the eval-mode pass predicts under the updated statistics.
        for bn in self._bns:
            bn.train()
            bn.momentum = self.rho
        model(batch_data)
        for bn in self._bns:
            bn.eval()
        return model(batch_data)


class TTNStyle(BaseAdapter):
    """TTN (Lim et al., ICLR 2023): per-layer interpolation between source
    (CBN) and test-batch (TBN) normalization statistics.

    TTN's insight is the same one that motivates this paper -- TBN assumes
    large i.i.d. test batches and degrades without them -- and its remedy is
    to interpolate per BN layer according to that layer's domain-shift
    sensitivity:

        mu_l = (1-a_l) mu_src_l + a_l mu_batch_l,     likewise for variance.

    The released paper learns a_l by backpropagation on augmented SOURCE data
    before deployment; no public implementation was available to us, so we
    re-implement the mechanism and set a_l from the same quantity the paper
    prescribes -- measured per-layer shift sensitivity -- read from the
    sensitivity file produced by calibrate_sites.py --criterion shiftmag,
    normalized to [0, A_MAX]. TTN_SCALE globally scales a_l so the baseline
    can be swept to its own best operating point rather than judged at one
    arbitrary setting.

    Note what this shares with, and how it differs from, StreamNorm: TTN still
    normalizes with the CURRENT TEST BATCH's statistics (weighted by a_l),
    whereas StreamNorm replaces them with stream-accumulated, domain-
    conditioned estimates and never reads a batch statistic.
    """

    def __init__(self, cfg, model, optimizer=None):
        super().__init__(cfg, model, optimizer)

    def configure_model(self, model: nn.Module):
        model.requires_grad_(False)
        path = self.cfg.ADAPTER.TTN.SENS_FILE
        sens = {}
        if path:
            blob = torch.load(path, map_location="cpu")
            sens = blob.get("scores", {})
        if sens:
            lo, hi = min(sens.values()), max(sens.values())
            rng = max(hi - lo, 1e-8)
        patched = 0
        for name, m in model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                if sens:
                    a = (sens.get(name, lo) - lo) / rng          # in [0,1]
                else:
                    a = 0.5                                       # uniform fallback
                a = min(self.cfg.ADAPTER.TTN.A_MAX,
                        a * self.cfg.ADAPTER.TTN.SCALE)
                m.register_buffer("src_mean", m.running_mean.clone())
                m.register_buffer("src_var", m.running_var.clone())
                m.ttn_alpha = float(a)
                m.forward = _ttn_forward(m)
                patched += 1
        assert patched > 0, "TTN requires BatchNorm layers"
        return model

    @torch.no_grad()
    def forward_and_adapt(self, batch_data, model, optimizer):
        model.eval()
        return model(batch_data)


def _ttn_forward(bn):
    def forward(x):
        dims = [0] + list(range(2, x.dim()))
        b_mean = x.mean(dim=dims)
        b_var = x.var(dim=dims, unbiased=False)
        a = bn.ttn_alpha
        mean = (1 - a) * bn.src_mean + a * b_mean
        var = (1 - a) * bn.src_var + a * b_var
        shape = [1, -1] + [1] * (x.dim() - 2)
        y = (x - mean.view(shape)) / torch.sqrt(var.view(shape) + bn.eps)
        if bn.weight is not None:
            y = y * bn.weight.view(shape) + bn.bias.view(shape)
        return y
    return forward
