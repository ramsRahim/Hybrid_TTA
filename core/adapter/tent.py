"""Tent (Wang et al., ICLR 2021): entropy minimization on BatchNorm affines.

The canonical backpropagating test-time adaptation baseline. Included as a
reference point for the training-free methods, not as a peer: it takes a
gradient step per batch and updates normalization statistics, so it is one
of the methods that cannot run on a LayerNorm backbone at all.
"""

import torch
import torch.nn as nn

from .base_adapter import BaseAdapter


class Tent(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        super().__init__(cfg, model, optimizer)
        self.steps_per_batch = cfg.ADAPTER.TENT.STEPS

    def configure_model(self, model: nn.Module):
        model.requires_grad_(False)
        for module in model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                # Use test-batch statistics and train the affine parameters.
                module.requires_grad_(True)
                module.track_running_stats = False
                module.running_mean = None
                module.running_var = None
        return model

    @torch.enable_grad()
    def forward_and_adapt(self, batch_data, model, optimizer):
        model.train()
        for _ in range(self.steps_per_batch):
            out = model(batch_data)
            p = out.softmax(1)
            loss = -(p * torch.log(p + 1e-6)).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            return model(batch_data)
