import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy

from ..utils import memory
from .base_adapter import BaseAdapter, softmax_entropy
from ..utils.bn_layers import RobustBN1d, RobustBN2d
from ..utils.utils import set_named_submodule, get_named_submodule
from ..utils.custom_transforms import get_tta_transforms


class HybridStep2(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        super(HybridStep2, self).__init__(cfg, model, optimizer)
        
        # Single memory like RoTTA but with confidence filtering
        self.mem = memory.CSTU(
            capacity=cfg.ADAPTER.HYBRID.MEMORY_SIZE_POSITIVE, 
            num_class=cfg.CORRUPTION.NUM_CLASS,
            lambda_t=cfg.ADAPTER.HYBRID.LAMBDA_T,
            lambda_u=cfg.ADAPTER.HYBRID.LAMBDA_U
        )
        
        # EMA teacher model
        self.model_ema = self.build_ema(self.model)
        
        # Data augmentation
        self.transform = get_tta_transforms(cfg)
        
        # Parameters
        self.nu = cfg.ADAPTER.HYBRID.NU  # EMA update rate
        self.alpha = cfg.ADAPTER.HYBRID.ALPHA  # Restoration probability
        self.update_frequency = cfg.ADAPTER.HYBRID.UPDATE_FREQUENCY
        self.current_instance = 0
        self.confidence_threshold = cfg.ADAPTER.HYBRID.CONFIDENCE_THRESHOLD
        
        # Store initial model parameters for stochastic restoration
        self.register_source_params()

    def build_ema(self, model):
        """Build EMA model"""
        ema_model = deepcopy(model)
        return ema_model

    def register_source_params(self):
        """Store initial model parameters for stochastic restoration"""
        self.source_model = {}
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                self.source_model[n] = p.data.clone()

    def stochastic_restore(self):
        """Partially reset model parameters to initial values (CoTTA-style)"""
        for n, p in self.model.named_parameters():
            if n in self.source_model and torch.rand(1) < self.alpha:
                p.data = self.source_model[n].clone()

    @torch.enable_grad()
    def forward_and_adapt(self, batch_data, model, optimizer):
        # Get predictions from teacher model
        with torch.no_grad():
            model.eval()
            self.model_ema.eval()
            ema_out = self.model_ema(batch_data)
            predict = torch.softmax(ema_out, dim=1)
            pseudo_label = torch.argmax(predict, dim=1)
            entropy = torch.sum(- predict * torch.log(predict + 1e-6), dim=1)

        # Add to memory with confidence filtering
        for i in range(batch_data.size(0)):
            p_l = pseudo_label[i].item()
            uncertainty = entropy[i].item()
            confidence = predict[i, p_l].item()
            
            # Only add high-confidence samples to memory
            if confidence > self.confidence_threshold:
                # FIX: Store individual samples without extra dimension
                current_data = batch_data[i]  # Shape: [3, 32, 32] - no extra unsqueeze!
                current_instance = (current_data, p_l, uncertainty)
                self.mem.add_instance(current_instance)
                self.current_instance += 1

                # Update model at regular intervals
                if self.current_instance % self.update_frequency == 0:
                    self.update_model(model, optimizer)

        return ema_out

    def update_model(self, model, optimizer):
        """Update model using memory samples with stochastic restoration"""
        model.train()
        self.model_ema.train()
        
        # Get memory data
        sup_data, ages = self.mem.get_memory()
        
        if len(sup_data) > 0:
            # Stack data - this should now work correctly
            sup_data_batch = torch.stack(sup_data)  # Shape: [N, 3, 32, 32]
            
            # Apply transforms to each image individually
            strong_sup_aug_list = []
            for i in range(sup_data_batch.size(0)):
                # Transform expects individual images (3D tensors)
                single_img = sup_data_batch[i]  # Shape: [3, 32, 32]
                aug_img = self.transform(single_img)
                strong_sup_aug_list.append(aug_img)
            
            # Stack back into batch
            strong_sup_aug = torch.stack(strong_sup_aug_list)  # Shape: [N, 3, 32, 32]
            
            # Get teacher and student predictions
            ema_sup_out = self.model_ema(sup_data_batch)
            stu_sup_out = model(strong_sup_aug)
            
            # Compute instance weights based on sample age
            instance_weight = timeliness_reweighting(ages)
            
            # Compute loss (same as RoTTA)
            l_sup = (softmax_entropy(stu_sup_out, ema_sup_out) * instance_weight).mean()

            # Update student model
            optimizer.zero_grad()
            l_sup.backward()
            optimizer.step()
            
            # NEW: Add stochastic restoration after each update (CoTTA-style)
            self.stochastic_restore()

        # Update teacher model (EMA)
        self.update_ema_variables(self.model_ema, model, self.nu)

    @staticmethod
    def update_ema_variables(ema_model, model, nu):
        """Update teacher (EMA) model parameters"""
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data[:] = (1 - nu) * ema_param[:].data[:] + nu * param[:].data[:]
        return ema_model

    def configure_model(self, model: nn.Module):
        """Configure model for test-time adaptation (same as RoTTA)"""
        model.requires_grad_(False)
        normlayer_names = []

        for name, sub_module in model.named_modules():
            if isinstance(sub_module, nn.BatchNorm1d) or isinstance(sub_module, nn.BatchNorm2d):
                normlayer_names.append(name)

        for name in normlayer_names:
            bn_layer = get_named_submodule(model, name)
            if isinstance(bn_layer, nn.BatchNorm1d):
                NewBN = RobustBN1d
            elif isinstance(bn_layer, nn.BatchNorm2d):
                NewBN = RobustBN2d
            else:
                raise RuntimeError()

            momentum_bn = NewBN(bn_layer, self.cfg.ADAPTER.HYBRID.ALPHA)
            momentum_bn.requires_grad_(True)
            set_named_submodule(model, name, momentum_bn)
            
        return model


def timeliness_reweighting(ages):
    """Reweight samples based on their age"""
    if isinstance(ages, list):
        ages = torch.tensor(ages).float()
        if torch.cuda.is_available():
            ages = ages.cuda()
    return torch.exp(-ages) / (1 + torch.exp(-ages))