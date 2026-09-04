"""NOTE (Gong et al., NeurIPS 2022) ported to this pipeline from the official
code (github.com/TaesikGong/NOTE): instance-aware BatchNorm (IABN, k=4) at
every BN site, a prediction-balanced reservoir (PBRS, 64 samples) filled with
pseudo-labelled test samples, and one Adam entropy-minimization step on the BN
affine parameters every 64 samples. Inference is batch-free: each sample is
normalized with the learned running statistics corrected by its own instance
statistics, so the method is batch-size independent. The only departure from
the official setup is the source model: IABN is applied post hoc to the
RobustBench source model instead of a model trained with IABN.
"""
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_adapter import BaseAdapter


class _IABN2d(nn.Module):
    def __init__(self, bn: nn.BatchNorm2d, k: float, momentum: float, skip_thres: int):
        super().__init__()
        self._bn = bn
        self._bn.momentum = momentum
        self._bn.track_running_stats = True
        self.k, self.eps, self.skip_thres = k, bn.eps, skip_thres

    @staticmethod
    def _softshrink(x, lbd):
        return F.relu(x - lbd) - F.relu(-(x + lbd))

    def forward(self, x):
        b, c, h, w = x.size()
        sigma2, mu = torch.var_mean(x, dim=[2, 3], keepdim=True, unbiased=True)
        if self.training:
            _ = self._bn(x)                       # update running stats (momentum)
            sigma2_b, mu_b = torch.var_mean(x, dim=[0, 2, 3], keepdim=True, unbiased=True)
        else:
            mu_b = self._bn.running_mean.view(1, c, 1, 1)
            sigma2_b = self._bn.running_var.view(1, c, 1, 1)
        if h * w <= self.skip_thres:
            mu_adj, sigma2_adj = mu_b, sigma2_b
        else:
            s_mu = torch.sqrt((sigma2_b + self.eps) / (h * w))
            s_sigma2 = (sigma2_b + self.eps) * math.sqrt(2.0 / (h * w - 1))
            mu_adj = mu_b + self._softshrink(mu - mu_b, self.k * s_mu)
            sigma2_adj = F.relu(sigma2_b + self._softshrink(sigma2 - sigma2_b, self.k * s_sigma2))
        x_n = (x - mu_adj) * torch.rsqrt(sigma2_adj + self.eps)
        return x_n * self._bn.weight.view(c, 1, 1) + self._bn.bias.view(c, 1, 1)


def _convert(module, k, momentum, skip_thres):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, _IABN2d(child, k, momentum, skip_thres))
        else:
            _convert(child, k, momentum, skip_thres)
    return module


class _PBRS:
    """Prediction-balanced reservoir sampling, as in the official memory.py."""
    def __init__(self, capacity, num_class):
        self.data = [[] for _ in range(num_class)]
        self.counter = [0] * num_class
        self.capacity = capacity

    def occupancy(self):
        return sum(len(d) for d in self.data)

    get_occupancy = occupancy   # progress-bar hook in ptta.py

    def add(self, x, cls):
        self.counter[cls] += 1
        if self.occupancy() >= self.capacity and not self._remove(cls):
            return
        self.data[cls].append(x)

    def _remove(self, cls):
        occ = [len(d) for d in self.data]
        largest = [i for i, o in enumerate(occ) if o == max(occ)]
        if cls not in largest:
            tgt = random.choice(largest)
            self.data[tgt].pop(random.randrange(len(self.data[tgt])))
            return True
        if random.uniform(0, 1) <= occ[cls] / self.counter[cls]:
            self.data[cls].pop(random.randrange(len(self.data[cls])))
            return True
        return False

    def batch(self):
        return torch.stack([x for d in self.data for x in d])


class NOTE(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        self._ncfg = cfg.ADAPTER.NOTE
        super().__init__(cfg, model, optimizer)
        self.update_every = self._ncfg.UPDATE_EVERY
        self.mem = _PBRS(self._ncfg.MEMORY_SIZE, cfg.CORRUPTION.NUM_CLASS)
        self.seen = 0
        self.temp = self._ncfg.TEMPERATURE

    def configure_model(self, model: nn.Module):
        model.requires_grad_(False)
        model = _convert(model, self._ncfg.IABN_K, self._ncfg.BN_MOMENTUM, self._ncfg.SKIP_THRES)
        n = 0
        for m in model.modules():
            if isinstance(m, _IABN2d):
                m._bn.weight.requires_grad_(True); m._bn.bias.requires_grad_(True); n += 1
        assert n > 0, "NOTE requires BatchNorm layers"
        return model

    def forward_and_adapt(self, batch_data, model, optimizer):
        outs = []
        i = 0
        while i < batch_data.size(0):
            # chunk ends at the next multiple of UPDATE_EVERY, matching the per-sample counter
            n = min(batch_data.size(0) - i, self.update_every - (self.seen % self.update_every))
            chunk = batch_data[i:i + n]
            model.eval()
            with torch.no_grad():
                logits = model(chunk)                  # batch-free inference (running stats + instance stats)
            outs.append(logits)
            for j in range(n):
                self.mem.add(chunk[j].detach(), int(logits[j].argmax()))
            self.seen += n
            i += n
            if self.seen % self.update_every == 0:
                model.train()
                x = self.mem.batch()
                p = F.softmax(model(x) / self.temp, dim=1)
                loss = (-(p * torch.log(p + 1e-6)).sum(1)).mean()
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                model.eval()
        return torch.cat(outs, 0)
