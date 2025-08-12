import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy

from ..utils import memory
from .base_adapter import BaseAdapter, softmax_entropy
from ..utils.bn_layers import RobustBN1d, RobustBN2d
from ..utils.utils import set_named_submodule, get_named_submodule
from ..utils.custom_transforms import get_tta_transforms


class HybridStep3(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        super(HybridStep3, self).__init__(cfg, model, optimizer)
        
        # Dual memory banks: positive (high confidence) and negative (low confidence)
        self.mem_positive = memory.CSTU(
            capacity=cfg.ADAPTER.HYBRID.MEMORY_SIZE_POSITIVE, 
            num_class=cfg.CORRUPTION.NUM_CLASS,
            lambda_t=cfg.ADAPTER.HYBRID.LAMBDA_T,
            lambda_u=cfg.ADAPTER.HYBRID.LAMBDA_U
        )
        
        self.mem_negative = memory.CSTU(
            capacity=cfg.ADAPTER.HYBRID.MEMORY_SIZE_NEGATIVE,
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
        self.confidence_threshold = cfg.ADAPTER.HYBRID.CONFIDENCE_THRESHOLD
        
        # Loss weights
        self.lambda_ce = cfg.ADAPTER.HYBRID.LAMBDA_CE if hasattr(cfg.ADAPTER.HYBRID, 'LAMBDA_CE') else 1.0
        self.lambda_cont = cfg.ADAPTER.HYBRID.LAMBDA_CONT if hasattr(cfg.ADAPTER.HYBRID, 'LAMBDA_CONT') else 0.5

    def build_ema(self, model):
        """Build EMA model"""
        ema_model = deepcopy(model)
        return ema_model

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
                self.mem_positive.add_instance(current_instance)
            else:
                self.mem_negative.add_instance(current_instance)
            
            self.current_instance += 1

            # Update model at regular intervals
            if self.current_instance % self.update_frequency == 0:
                self.update_model(model, optimizer)

        return ema_out

    def compute_contrastive_loss(self, features, pseudo_labels):
        """Compute contrastive loss using negative samples"""
        neg_data, _ = self.mem_negative.get_memory()
        
        if not neg_data or len(neg_data) == 0:
            return torch.tensor(0.0).to(features.device)
        
        # Get features from negative samples
        neg_features = []
        for neg_sample in neg_data:
            # Simple feature extraction: use average pooling if 4D, otherwise flatten
            if neg_sample.dim() == 3:  # [C, H, W]
                neg_feat = neg_sample.mean([1, 2])  # Global average pooling -> [C]
            else:
                neg_feat = neg_sample.flatten()
            neg_features.append(neg_feat)
        
        if not neg_features:
            return torch.tensor(0.0).to(features.device)
            
        neg_features = torch.stack(neg_features)  # [N_neg, feature_dim]
        
        # Simple contrastive loss: push away from negative samples
        loss = 0
        batch_size = features.size(0)
        
        for i in range(batch_size):
            # Current sample feature
            if features[i].dim() > 1:
                feat = features[i].mean([1, 2]) if features[i].dim() == 3 else features[i].flatten()
            else:
                feat = features[i]
            
            # Compute similarity with negative samples
            neg_sim = F.cosine_similarity(feat.unsqueeze(0), neg_features, dim=1)
            
            # Loss: minimize similarity with negative samples
            # We want negative similarities, so we use max(0, sim) to push them below 0
            loss += F.relu(neg_sim).mean()
            
        return loss / batch_size

    def update_model(self, model, optimizer):
        """Update model using both positive and negative memory banks"""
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
        
        # Loss 1: Standard RoTTA entropy loss with positive samples
        l_entropy = (softmax_entropy(stu_sup_out, ema_sup_out) * instance_weight).mean()
        
        # Loss 2: Contrastive loss using negative samples
        # Extract features from augmented positive samples for contrastive learning
        stu_features = strong_sup_aug  # Use the augmented images as "features"
        l_contrastive = self.compute_contrastive_loss(stu_features, pseudo_label)
        
        # Total loss: combine entropy loss and contrastive loss
        total_loss = self.lambda_ce * l_entropy + self.lambda_cont * l_contrastive
        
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