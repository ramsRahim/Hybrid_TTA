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


class HybridRoTTACoTTA(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        # Base configuration
        super(HybridRoTTACoTTA, self).__init__(cfg, model, optimizer)
        
        # Memory banks for positive and negative samples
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
        
        # Data augmentation for test-time adaptation
        self.transform = get_tta_transforms(cfg)
        
        # Configuration parameters
        self.nu = cfg.ADAPTER.HYBRID.NU  # EMA update rate
        self.alpha = cfg.ADAPTER.HYBRID.ALPHA  # Restoration probability
        self.update_frequency = cfg.ADAPTER.HYBRID.UPDATE_FREQUENCY
        self.current_instance = 0
        
        # Thresholds for adaptation and sample classification
        self.entropy_threshold = cfg.ADAPTER.HYBRID.ENTROPY_THRESHOLD
        self.confidence_threshold = cfg.ADAPTER.HYBRID.CONFIDENCE_THRESHOLD
        
        # Loss weights
        self.lambda_ce = cfg.ADAPTER.HYBRID.LAMBDA_CE  # Cross-entropy loss weight
        self.lambda_cont = cfg.ADAPTER.HYBRID.LAMBDA_CONT  # Contrastive loss weight
        self.lambda_ent = cfg.ADAPTER.HYBRID.LAMBDA_ENT  # Entropy minimization weight
        
        # Initialize source parameters (for stochastic restoration)
        self.source_model = None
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
        """Partially reset model parameters to initial values"""
        for n, p in self.model.named_parameters():
            if n in self.source_model and torch.rand(1) < self.alpha:
                p.data = self.source_model[n].clone()

    def get_features(self, x):
        """Extract features from the model before classification layer"""
        # Use the model's extract_features method that we attached during configuration
        return self.model.extract_features(x)

    @torch.enable_grad()
    def forward_and_adapt(self, batch_data, model, optimizer):
        # Check if adaptation is needed
        with torch.no_grad():
            model.eval()
            self.model_ema.eval()
            
            # Teacher model prediction
            ema_out = self.model_ema(batch_data)
            predict = torch.softmax(ema_out, dim=1)
            pseudo_label = torch.argmax(predict, dim=1)
            entropy = torch.sum(- predict * torch.log(predict + 1e-6), dim=1)
            
            # Decide whether to adapt based on entropy
            adapt_mask = entropy > self.entropy_threshold
            if not adapt_mask.any():
                return ema_out  # No adaptation needed
        
        # Update memory banks and perform adaptation if needed
        for i in range(batch_data.size(0)):
            p_l = pseudo_label[i].item()
            uncertainty = entropy[i].item()
            confidence = predict[i, p_l].item()
            
            # Add samples to memory
            current_data = batch_data[i].unsqueeze(0)  # Keep batch dimension
            
            # Add to positive or negative memory based on confidence
            if confidence > self.confidence_threshold:
                self.mem_positive.add_instance((current_data, p_l, uncertainty))
            else:
                self.mem_negative.add_instance((current_data, p_l, uncertainty))
            
            self.current_instance += 1
            
        # Perform model update at regular intervals
        if self.current_instance % self.update_frequency == 0:
            self.update_model(model, optimizer)
            self.stochastic_restore()  # CoTTA-style restoration
        
        # Final prediction
        model.eval()
        return model(batch_data)

    def refine_pseudo_labels(self, data, initial_labels, confidence):
        """Refine pseudo-labels using memory bank prototypes"""
        refined_labels = initial_labels.clone()
        
        # Get positive prototypes from memory
        pos_occupancy = self.mem_positive.get_occupancy()
        if pos_occupancy > 0:
            # Get memory data
            memory_data, _ = self.mem_positive.get_memory()
            
            # Get class prototypes using features
            class_samples = {}
            for cls in range(self.cfg.CORRUPTION.NUM_CLASS):
                class_samples[cls] = []
            
            # Get original labels from memory
            for idx, mem_data in enumerate(memory_data):
                # Run the teacher model to get pseudo-label for memory data
                with torch.no_grad():
                    self.model_ema.eval()
                    output = self.model_ema(mem_data)
                    pred = torch.argmax(output, dim=1).item()
                    class_samples[pred].append(mem_data)
            
            # Compute class prototypes
            prototypes = {}
            for cls, samples in class_samples.items():
                if samples:
                    # Extract features
                    features = []
                    for sample in samples:
                        with torch.no_grad():
                            feat = self.get_features(sample)
                            features.append(feat)
                    
                    if features:
                        prototypes[cls] = torch.mean(torch.cat(features), dim=0)
            
            # Compare low-confidence samples with prototypes
            for i in range(data.size(0)):
                if confidence[i] < self.confidence_threshold and prototypes:
                    # Get sample features
                    sample_feat = self.get_features(data[i:i+1])
                    
                    # Find closest prototype
                    best_dist = float('inf')
                    best_cls = refined_labels[i].item()
                    
                    for cls, prototype in prototypes.items():
                        if sample_feat.shape != prototype.shape:
                            # Handle different feature shapes if needed
                            continue
                            
                        dist = F.mse_loss(sample_feat.squeeze(), prototype)
                        if dist < best_dist:
                            best_dist = dist
                            best_cls = cls
                    
                    refined_labels[i] = best_cls
        
        return refined_labels

    def compute_contrastive_loss(self, features, pseudo_labels):
        """Compute contrastive loss between student and teacher, with negative samples"""
        neg_occupancy = self.mem_negative.get_occupancy()
        if neg_occupancy == 0:
            return torch.tensor(0.0).to(features.device)
        
        # Get negative features
        neg_data, _ = self.mem_negative.get_memory()
        
        if not neg_data:
            return torch.tensor(0.0).to(features.device)
        
        # Extract features from negative samples
        neg_features = []
        for neg_sample in neg_data:
            with torch.no_grad():
                neg_feat = self.get_features(neg_sample)
                neg_features.append(neg_feat)
        
        if not neg_features:
            return torch.tensor(0.0).to(features.device)
            
        neg_features = torch.cat(neg_features, dim=0)
        
        # Implement a simple contrastive loss
        loss = 0
        for i, feat in enumerate(features):
            pos_mask = pseudo_labels == pseudo_labels[i]
            pos_mask[i] = False  # Exclude self
            
            if pos_mask.sum() > 0:
                pos_sim = F.cosine_similarity(
                    feat.unsqueeze(0), 
                    features[pos_mask], 
                    dim=1
                ).mean()
            else:
                pos_sim = torch.tensor(0.0).to(features.device)
                
            neg_sim = F.cosine_similarity(
                feat.unsqueeze(0), 
                neg_features, 
                dim=1
            ).mean()
            
            # Pull positives closer, push negatives apart
            # Add small epsilon to prevent numerical issues
            numer = torch.exp(pos_sim) + 1e-6
            denom = torch.exp(pos_sim) + torch.exp(neg_sim) + 1e-6
            loss += -torch.log(numer / denom)
            
        return loss / features.shape[0]

    def update_model(self, model, optimizer):
        """Update student model using positive samples from memory"""
        # Get memory data using the proper get_memory() method
        pos_data, pos_ages = self.mem_positive.get_memory()
        
        if not pos_data:
            return  # No data in memory
            
        model.train()
        self.model_ema.eval()
        
        # Stack data
        pos_data_stacked = torch.cat(pos_data, dim=0)
        
        # Convert ages to tensor and compute weights
        instance_weight = timeliness_reweighting(pos_ages)
        
        # Apply augmentation
        strong_aug_data = self.transform(pos_data_stacked)
        
        # Get teacher predictions (pseudo-labels)
        with torch.no_grad():
            ema_out = self.model_ema(pos_data_stacked)
            predict = torch.softmax(ema_out, dim=1)
            pseudo_label = torch.argmax(predict, dim=1)
            confidence = torch.gather(predict, 1, pseudo_label.unsqueeze(1)).squeeze()
            
            # Refine pseudo-labels using prototypes
            refined_pseudo_label = self.refine_pseudo_labels(
                pos_data_stacked, pseudo_label, confidence
            )
        
        # Student forward pass with augmented data
        stu_out = model(strong_aug_data)
        stu_features = self.get_features(strong_aug_data)
        
        # Compute losses
        # 1. Cross-entropy loss with refined pseudo-labels
        l_ce = F.cross_entropy(stu_out, refined_pseudo_label, reduction='none')
        l_ce = (l_ce * instance_weight).mean()
        
        # 2. Entropy minimization loss - Fix: provide both required arguments
        # Get teacher model output for the augmented data
        with torch.no_grad():
            ema_aug_out = self.model_ema(strong_aug_data)
        
        # Use both student and teacher outputs for entropy calculation
        l_ent = softmax_entropy(stu_out, ema_aug_out).mean()
        
        # 3. Contrastive loss
        l_cont = self.compute_contrastive_loss(stu_features, refined_pseudo_label)
        
        # Total loss
        loss = self.lambda_ce * l_ce + self.lambda_ent * l_ent + self.lambda_cont * l_cont
        
        # Update student model
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update teacher model (EMA)
        self.update_ema_variables(self.model_ema, model, self.nu)
        
    
    def timeliness_reweighting(self, ages):
        """Reweight samples based on their age"""
        if isinstance(ages, list):
            ages = torch.tensor(ages).float()
            if torch.cuda.is_available() and next(self.model.parameters()).is_cuda:
                ages = ages.cuda()
        return torch.exp(-ages) / (1 + torch.exp(-ages))
    
    @staticmethod
    def update_ema_variables(ema_model, model, nu):
        """Update teacher (EMA) model parameters"""
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data[:] = (1 - nu) * ema_param[:].data[:] + nu * param[:].data[:]
        return ema_model
    
    def configure_model(self, model: nn.Module):
        """Configure model for test-time adaptation"""
        # Similar to RoTTA implementation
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
            
        # Add feature extraction capability to the model
        self._add_feature_extraction(model)
        
        return model
    
    def _add_feature_extraction(self, model):
        """Add feature extraction capability to model"""
        # For ResNet-like models
        def extract_features(x):
            # Generic implementation that works for most architectures
            
            # For ResNet models
            if hasattr(model, 'fc'):
                # Get all layers except the final classification layer
                # Store the original model
                original_fc = model.fc
                
                # Temporarily replace the fc layer with identity
                class Identity(nn.Module):
                    def __init__(self):
                        super(Identity, self).__init__()
                    def forward(self, x):
                        return x
                
                model.fc = Identity()
                
                # Forward pass to get features
                with torch.no_grad():
                    features = model(x)
                
                # Restore the original fc layer
                model.fc = original_fc
                
                return features
            
            # For other architectures, use a more generic approach with hooks
            features = {}
            
            def hook_fn(name):
                def hook(module, input, output):
                    features[name] = output.detach()
                return hook
            
            # Register hooks for common feature extractors
            hooks = []
            feature_extractors = []
            
            # Try to find the feature extractor before the classifier
            if hasattr(model, 'classifier'):
                feature_extractors.append(('pre_classifier', lambda m: m.classifier))
            
            # Try common layer names
            for name, layer in model.named_children():
                if name in ['avgpool', 'global_pool', 'head', 'fc']:
                    feature_extractors.append((f'pre_{name}', lambda m, n=name: getattr(m, n)))
            
            # If no specific layers found, use the second to last layer
            if not feature_extractors:
                modules = list(model.modules())
                for i, m in reversed(list(enumerate(modules))):
                    if isinstance(m, nn.Linear) and i > 0:
                        feature_extractors.append(('penultimate', lambda m, idx=i: modules[idx-1]))
                        break
            
            # Register hooks for the found layers
            for name, get_layer in feature_extractors:
                try:
                    layer = get_layer(model)
                    hook = layer.register_forward_hook(hook_fn(name))
                    hooks.append(hook)
                except (AttributeError, IndexError):
                    continue
            
            # If no hooks were registered, use a fallback approach
            if not hooks:
                # Simple fallback: use the input as features
                return x.flatten(1) if x.dim() > 2 else x
            
            # Forward pass to trigger hooks
            with torch.no_grad():
                _ = model(x)
            
            # Remove hooks
            for hook in hooks:
                hook.remove()
            
            # Return the first found feature
            if features:
                feature = next(iter(features.values()))
                # Flatten if needed
                if feature.dim() > 2:
                    feature = feature.mean([2, 3]) if feature.dim() == 4 else feature.flatten(1)
                return feature
            
            # Last resort fallback
            return x.flatten(1) if x.dim() > 2 else x
            
        # Set the extract_features method on the model
        model.extract_features = extract_features

# Outside the class (at the end of the file)
def timeliness_reweighting(ages):
    """Reweight samples based on their age"""
    if isinstance(ages, list):
        ages = torch.tensor(ages).float()
        if torch.cuda.is_available():
            ages = ages.cuda()
    return torch.exp(-ages) / (1 + torch.exp(-ages))