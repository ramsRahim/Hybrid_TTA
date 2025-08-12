import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy

from ..utils import memory
from .base_adapter import BaseAdapter, softmax_entropy
from ..utils.bn_layers import RobustBN1d, RobustBN2d
from ..utils.utils import set_named_submodule, get_named_submodule
from ..utils.custom_transforms import get_tta_transforms


class HybridSimple(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        super(HybridSimple, self).__init__(cfg, model, optimizer)
        
        # Start with single memory like RoTTA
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
        self.nu = cfg.ADAPTER.HYBRID.NU
        self.update_frequency = cfg.ADAPTER.HYBRID.UPDATE_FREQUENCY
        self.current_instance = 0
        self.confidence_threshold = cfg.ADAPTER.HYBRID.CONFIDENCE_THRESHOLD

    @torch.enable_grad()
    def forward_and_adapt(self, batch_data, model, optimizer):
        # Very similar to RoTTA but with confidence filtering
        with torch.no_grad():
            model.eval()
            self.model_ema.eval()
            ema_out = self.model_ema(batch_data)
            predict = torch.softmax(ema_out, dim=1)
            pseudo_label = torch.argmax(predict, dim=1)
            entropy = torch.sum(- predict * torch.log(predict + 1e-6), dim=1)

        # Add to memory with confidence filtering
        for i, data in enumerate(batch_data):
            p_l = pseudo_label[i].item()
            uncertainty = entropy[i].item()
            confidence = predict[i, p_l].item()
            
            # Only add high-confidence samples (this is the main difference from RoTTA)
            if confidence > self.confidence_threshold:
                current_instance = (data, p_l, uncertainty)
                self.mem.add_instance(current_instance)
                self.current_instance += 1

                if self.current_instance % self.update_frequency == 0:
                    self.update_model(model, optimizer)

        return ema_out

    def update_model(self, model, optimizer):
        # Exactly like RoTTA
        model.train()
        self.model_ema.train()
        
        sup_data, ages = self.mem.get_memory()
        l_sup = None
        if len(sup_data) > 0:
            sup_data = torch.stack(sup_data)
            strong_sup_aug = self.transform(sup_data)
            ema_sup_out = self.model_ema(sup_data)
            stu_sup_out = model(strong_sup_aug)
            instance_weight = timeliness_reweighting(ages)
            l_sup = (softmax_entropy(stu_sup_out, ema_sup_out) * instance_weight).mean()

        if l_sup is not None:
            optimizer.zero_grad()
            l_sup.backward()
            optimizer.step()

        self.update_ema_variables(self.model_ema, model, self.nu)

    @staticmethod
    def update_ema_variables(ema_model, model, nu):
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data[:] = (1 - nu) * ema_param[:].data[:] + nu * param[:].data[:]
        return ema_model

    def configure_model(self, model: nn.Module):
        # Exactly like RoTTA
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
    if isinstance(ages, list):
        ages = torch.tensor(ages).float().cuda()
    return torch.exp(-ages) / (1 + torch.exp(-ages))