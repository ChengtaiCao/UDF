import torch
import torch.nn as nn
import torch.nn.functional as F
from lstn.surprise import SurpriseBasedLongTermMemory


class UncertaintyAwareFusion(nn.Module):
    """
    Fusion module based on Evidential Learning and Reduced Dempster-Shafer theory.
    This module fuses detections from different temporal horizons while
    accounting for their uncertainties.
    """
    def __init__(self, num_classes=2):
        super(UncertaintyAwareFusion, self).__init__()
        self.num_classes = num_classes
        
        # Initialize calibration vectors (optimized during validation)
        # For class imbalance in lane detection
        self.register_buffer('calib_vectors', torch.ones(3, num_classes))  # 3 detections: current, short-term, long-term
        
    def collect_evidence(self, logits):
        """
        Convert logits to evidence using Softplus activation.
        
        Args:
            logits (Tensor): Raw logits from decoder [B, N, num_classes]
        
        Returns:
            evidence (Tensor): Evidence values [B, N, num_classes]
        """
        return F.softplus(logits)
    
    def apply_calibration(self, evidence, detection_idx):
        """
        Apply post-hoc calibration to address class imbalance.
        
        Args:
            evidence (Tensor): Evidence values [B, N, num_classes]
            detection_idx (int): Index of detection branch (0: current, 1: short-term, 2: long-term)
        
        Returns:
            calibrated_evidence (Tensor): Calibrated evidence [B, N, num_classes]
        """
        # Apply calibration vector via element-wise multiplication
        calib_vector = self.calib_vectors[detection_idx].view(1, 1, -1)
        return evidence * calib_vector
    
    def evidence_to_opinion(self, evidence):
        """
        Convert evidence to opinion parameters (belief masses and uncertainty).
        
        Args:
            evidence (Tensor): Evidence values [B, N, num_classes]
        
        Returns:
            belief (Tensor): Belief masses [B, N, num_classes]
            uncertainty (Tensor): Uncertainty [B, N, 1]
        """
        # Calculate Dirichlet parameters alpha = evidence + 1
        alpha = evidence + 1.0
        
        # Calculate sum of evidence across classes (S)
        S = torch.sum(evidence, dim=-1, keepdim=True)
        
        # Calculate belief masses and uncertainty
        belief = evidence / (S + self.num_classes)
        uncertainty = self.num_classes / (S + self.num_classes)
        
        return belief, uncertainty
    
    def rds_fusion(self, beliefs, uncertainties):
        """
        Fuse opinions using Reduced Dempster-Shafer theory.
        
        Args:
            beliefs (list of Tensor): Belief masses from each detection [B, N, num_classes]
            uncertainties (list of Tensor): Uncertainties from each detection [B, N, 1]
        
        Returns:
            fused_probs (Tensor): Fused probabilities [B, N, num_classes]
        """
        B, N, C = beliefs[0].shape
        
        # Initialize fused opinion
        fused_belief = torch.zeros_like(beliefs[0])
        fused_uncertainty = torch.ones((B, N, 1), device=beliefs[0].device)
        
        # Iteratively fuse opinions
        for belief, uncertainty in zip(beliefs, uncertainties):
            # Calculate conflict between current fusion and new opinion
            conflict = 0
            for c1 in range(C):
                for c2 in range(C):
                    if c1 != c2:
                        conflict += fused_belief[..., c1:c1+1] * belief[..., c2:c2+1]
            
            # Normalization factor (1 - conflict)
            norm_factor = 1.0 - conflict
            
            # Update fused belief and uncertainty using RDS theory
            # Combining formula from the paper (Equations 14-16)
            new_fused_belief = torch.zeros_like(fused_belief)
            for c in range(C):
                new_fused_belief[..., c:c+1] = (
                    (fused_belief[..., c:c+1] * belief[..., c:c+1] + 
                     fused_belief[..., c:c+1] * uncertainty + 
                     belief[..., c:c+1] * fused_uncertainty) / norm_factor
                )
            
            new_fused_uncertainty = (fused_uncertainty * uncertainty) / norm_factor
            
            fused_belief = new_fused_belief
            fused_uncertainty = new_fused_uncertainty
        
        # Calculate final probabilities (Equation 12)
        fused_probs = fused_belief + (fused_uncertainty / C)
        
        return fused_probs
    
    def forward(self, current_logits, short_term_logits, long_term_logits):
        """
        Fuse logits from different temporal horizons.
        
        Args:
            current_logits (Tensor): Logits from current frame [B, N, num_classes]
            short_term_logits (Tensor): Logits from short-term memory [B, N, num_classes]
            long_term_logits (Tensor): Logits from long-term memory [B, N, num_classes]
        
        Returns:
            fused_probs (Tensor): Fused probabilities [B, N, num_classes]
        """
        # Collect evidence
        current_evidence = self.collect_evidence(current_logits)
        short_term_evidence = self.collect_evidence(short_term_logits)
        long_term_evidence = self.collect_evidence(long_term_logits)
        
        # Apply calibration
        current_evidence = self.apply_calibration(current_evidence, 0)
        short_term_evidence = self.apply_calibration(short_term_evidence, 1)
        long_term_evidence = self.apply_calibration(long_term_evidence, 2)
        
        # Convert to opinions
        current_belief, current_uncertainty = self.evidence_to_opinion(current_evidence)
        short_term_belief, short_term_uncertainty = self.evidence_to_opinion(short_term_evidence)
        long_term_belief, long_term_uncertainty = self.evidence_to_opinion(long_term_evidence)
        
        # Fuse opinions using RDS
        beliefs = [current_belief, short_term_belief, long_term_belief]
        uncertainties = [current_uncertainty, short_term_uncertainty, long_term_uncertainty]
        fused_probs = self.rds_fusion(beliefs, uncertainties)
        
        return fused_probs


# Example usage in a complete UDF model
class UDF(nn.Module):
    def __init__(self, feature_dim=256):
        super(UDF, self).__init__()
        self.feature_dim = feature_dim
        
        # Long-term memory module with surprise-based updating
        self.long_term_memory = SurpriseBasedLongTermMemory(feature_dim)
        
        # Uncertainty-aware fusion
        self.fusion_module = UncertaintyAwareFusion(num_classes=2)
        
        # Additional components would be implemented here (encoder, decoder, attention, etc.)
        
    def forward(self, current_frame):
        # This is a simplified implementation
        # In practice, you would need to handle the full processing pipeline
        
        # Extract features from current frame (encoder would go here)
        features = torch.randn(2, 100, self.feature_dim)  # Example features [B, N, C]
        
        # Get long-term memory features and associative loss
        long_term_features, assoc_loss = self.long_term_memory(features)
        
        # Decode features to logits (decoders would go here)
        current_logits = torch.randn(2, 100, 2)  # Example logits
        short_term_logits = torch.randn(2, 100, 2)  # Example logits
        long_term_logits = torch.randn(2, 100, 2)  # Example logits
        
        # Fuse logits using uncertainty-aware fusion
        fused_probs = self.fusion_module(current_logits, short_term_logits, long_term_logits)
        
        # Update long-term memory based on surprise (associative loss)
        self.long_term_memory.update_memory(assoc_loss)
        
        return fused_probs, assoc_loss