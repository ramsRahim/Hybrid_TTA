import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
import math

from ..utils import memory
from .base_adapter import BaseAdapter, softmax_entropy
from ..utils.bn_layers import RobustBN1d, RobustBN2d
from ..utils.utils import set_named_submodule, get_named_submodule
from ..utils.custom_transforms import get_tta_transforms


class HybridStep3Enhanced(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        super(HybridStep3Enhanced, self).__init__(cfg, model, optimizer)
        
        # Adaptive memory sizes based on number of classes
        pos_memory_size = self.get_adaptive_memory_size(cfg, 'positive')
        neg_memory_size = self.get_adaptive_memory_size(cfg, 'negative')
        
        # Dual memory banks: positive (high confidence) and negative (low confidence)
        self.mem_positive = memory.CSTU(
            capacity=pos_memory_size, 
            num_class=cfg.CORRUPTION.NUM_CLASS,
            lambda_t=cfg.ADAPTER.HYBRID.LAMBDA_T,
            lambda_u=cfg.ADAPTER.HYBRID.LAMBDA_U
        )
        
        self.mem_negative = memory.CSTU(
            capacity=neg_memory_size,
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
        self.update_frequency = cfg.ADAPTER.HYBRID.UPDATE_FREQUENCY
        self.current_instance = 0
        self.num_classes = cfg.CORRUPTION.NUM_CLASS
        
        # Adaptive confidence threshold based on dataset complexity
        self.confidence_threshold = self.get_adaptive_threshold(cfg)
        
        # Dynamic loss weights
        self.base_lambda_ce = cfg.ADAPTER.HYBRID.LAMBDA_CE if hasattr(cfg.ADAPTER.HYBRID, 'LAMBDA_CE') else 1.0
        self.base_lambda_cont = cfg.ADAPTER.HYBRID.LAMBDA_CONT if hasattr(cfg.ADAPTER.HYBRID, 'LAMBDA_CONT') else 0.1
        
        # Contrastive learning temperature
        self.temperature = 0.07
        
        # Minimum samples for meaningful update
        self.min_update_samples = max(16, self.num_classes // 4)

    def get_adaptive_memory_size(self, cfg, memory_type):
        """Adaptive memory size based on number of classes"""
        num_classes = cfg.CORRUPTION.NUM_CLASS
        base_size = cfg.ADAPTER.HYBRID.MEMORY_SIZE_POSITIVE if memory_type == 'positive' else cfg.ADAPTER.HYBRID.MEMORY_SIZE_NEGATIVE
        
        if num_classes <= 10:
            return base_size
        elif num_classes <= 100:
            multiplier = 2.0 if memory_type == 'positive' else 1.5
            return int(base_size * multiplier)
        else:
            multiplier = 3.0 if memory_type == 'positive' else 2.0
            return int(base_size * multiplier)

    def get_adaptive_threshold(self, cfg):
        """Adaptive confidence threshold based on number of classes"""
        num_classes = cfg.CORRUPTION.NUM_CLASS
        base_threshold = cfg.ADAPTER.HYBRID.CONFIDENCE_THRESHOLD
        
        if num_classes <= 10:
            return base_threshold  # Use config value for CIFAR-10
        elif num_classes <= 100:
            return max(0.3, base_threshold - 0.15)  # Lower threshold for CIFAR-100
        else:
            return max(0.2, base_threshold - 0.25)  # Even lower for more classes

    def build_ema(self, model):
        """Build EMA model"""
        ema_model = deepcopy(model)
        return ema_model

    def get_dynamic_loss_weights(self):
        """Dynamic loss weights based on memory state and dataset complexity"""
        pos_occupancy = self.mem_positive.get_occupancy()
        neg_occupancy = self.mem_negative.get_occupancy()
        pos_capacity = self.mem_positive.capacity
        
        # Base weights
        lambda_ce = self.base_lambda_ce
        lambda_cont = self.base_lambda_cont
        
        # Adjust based on memory occupancy
        if pos_occupancy > pos_capacity * 0.8:
            # Positive memory is full, increase contrastive learning
            lambda_cont *= 1.5
        elif neg_occupancy == 0:
            # No negative samples, focus on main task
            lambda_cont = 0.0
        elif pos_occupancy < self.min_update_samples:
            # Not enough positive samples, reduce contrastive weight
            lambda_cont *= 0.5
        
        # Adjust based on dataset complexity
        if self.num_classes > 50:
            lambda_cont *= 0.8  # Reduce contrastive weight for complex datasets
        
        return lambda_ce, lambda_cont

    def should_update_model(self):
        """Adaptive decision on when to update model"""
        pos_occupancy = self.mem_positive.get_occupancy()
        
        # Update if we have enough positive samples
        if pos_occupancy >= self.min_update_samples:
            return True
        
        # Or update based on fixed frequency (fallback)
        return self.current_instance % self.update_frequency == 0

    def add_instance_with_balancing(self, instance, is_positive=True):
        """Add instance with class balancing consideration"""
        x, prediction, uncertainty = instance
        mem_bank = self.mem_positive if is_positive else self.mem_negative
        
        # Add instance to memory bank
        mem_bank.add_instance(instance)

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

        # Add to positive or negative memory based on confidence
        for i in range(batch_data.size(0)):
            p_l = pseudo_label[i].item()
            uncertainty = entropy[i].item()
            confidence = predict[i, p_l].item()
            
            # Store individual samples without extra dimension
            current_data = batch_data[i]  # Shape: [3, 32, 32]
            current_instance = (current_data, p_l, uncertainty)
            
            # Add to appropriate memory bank based on confidence
            if confidence > self.confidence_threshold:
                self.add_instance_with_balancing(current_instance, is_positive=True)
            else:
                self.add_instance_with_balancing(current_instance, is_positive=False)
            
            self.current_instance += 1

            # Adaptive model update decision
            if self.should_update_model():
                self.update_model(model, optimizer)

        return ema_out

    def compute_enhanced_contrastive_loss(self, features, pseudo_labels):
        """Enhanced contrastive loss with temperature scaling and InfoNCE-style computation"""
        neg_data, _ = self.mem_negative.get_memory()
        
        if not neg_data or len(neg_data) == 0:
            return torch.tensor(0.0).to(features.device)
        
        # Get negative features with better feature extraction
        neg_features = []
        for neg_sample in neg_data:
            if neg_sample.dim() == 3:  # [C, H, W]
                # Use adaptive average pooling for better feature representation
                neg_feat = F.adaptive_avg_pool2d(neg_sample.unsqueeze(0), (1, 1)).flatten()
            else:
                neg_feat = neg_sample.flatten()
            neg_features.append(neg_feat)
        
        if not neg_features:
            return torch.tensor(0.0).to(features.device)
            
        neg_features = torch.stack(neg_features)  # [N_neg, feature_dim]
        
        # Extract features from positive samples
        pos_features = []
        for i in range(features.size(0)):
            if features[i].dim() == 3:  # [C, H, W]
                pos_feat = F.adaptive_avg_pool2d(features[i].unsqueeze(0), (1, 1)).flatten()
            else:
                pos_feat = features[i].flatten()
            pos_features.append(pos_feat)
        
        pos_features = torch.stack(pos_features)  # [N_pos, feature_dim]
        
        # Normalize features
        pos_features_norm = F.normalize(pos_features, dim=1)
        neg_features_norm = F.normalize(neg_features, dim=1)
        
        # Compute contrastive loss
        total_loss = 0
        valid_samples = 0
        
        for i in range(pos_features_norm.size(0)):
            # Find positive pairs (same pseudo-label)
            pos_mask = pseudo_labels == pseudo_labels[i]
            pos_mask[i] = False  # Exclude self
            
            if pos_mask.sum() > 0:
                # Positive similarities
                pos_sim = torch.mm(pos_features_norm[i:i+1], pos_features_norm[pos_mask].t()) / self.temperature
                pos_exp = torch.exp(pos_sim).sum()
                
                # Negative similarities
                neg_sim = torch.mm(pos_features_norm[i:i+1], neg_features_norm.t()) / self.temperature
                neg_exp = torch.exp(neg_sim).sum()
                
                # InfoNCE loss: maximize agreement with positives, minimize with negatives
                loss = -torch.log(pos_exp / (pos_exp + neg_exp + 1e-8))
                total_loss += loss
                valid_samples += 1
        
        if valid_samples == 0:
            # Fallback: simple negative push-away loss
            total_loss = 0
            for i in range(pos_features_norm.size(0)):
                neg_sim = F.cosine_similarity(pos_features_norm[i:i+1], neg_features_norm, dim=1)
                # Push away from negative samples
                total_loss += F.relu(neg_sim + 0.1).mean()  # Margin of 0.1
            return total_loss / pos_features_norm.size(0)
        
        return total_loss / valid_samples

    def update_model(self, model, optimizer):
        """Enhanced model update with dynamic loss weighting"""
        model.train()
        self.model_ema.train()
        
        # Get positive memory data
        pos_data, pos_ages = self.mem_positive.get_memory()
        
        if len(pos_data) == 0:
            return  # No positive data to learn from
            
        # Stack positive data
        pos_data_batch = torch.stack(pos_data)  # Shape: [N, 3, 32, 32]
        
        # Apply transforms to each image individually
        strong_sup_aug_list = []
        for i in range(pos_data_batch.size(0)):
            single_img = pos_data_batch[i]  # Shape: [3, 32, 32]
            aug_img = self.transform(single_img)
            strong_sup_aug_list.append(aug_img)
        
        # Stack back into batch
        strong_sup_aug = torch.stack(strong_sup_aug_list)  # Shape: [N, 3, 32, 32]
        
        # Get teacher and student predictions
        with torch.no_grad():
            ema_sup_out = self.model_ema(pos_data_batch)
            predict = torch.softmax(ema_sup_out, dim=1)
            pseudo_label = torch.argmax(predict, dim=1)
        
        stu_sup_out = model(strong_sup_aug)
        
        # Compute instance weights based on sample age
        instance_weight = timeliness_reweighting(pos_ages)
        
        # Loss 1: Standard entropy loss with positive samples
        l_entropy = (softmax_entropy(stu_sup_out, ema_sup_out) * instance_weight).mean()
        
        # Loss 2: Enhanced contrastive loss using negative samples
        l_contrastive = self.compute_enhanced_contrastive_loss(strong_sup_aug, pseudo_label)
        
        # Get dynamic loss weights
        lambda_ce, lambda_cont = self.get_dynamic_loss_weights()
        
        # Total loss: combine entropy loss and contrastive loss
        total_loss = lambda_ce * l_entropy + lambda_cont * l_contrastive
        
        # Update student model
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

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