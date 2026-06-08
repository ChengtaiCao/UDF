import torch
import torch.nn as nn
import torch.nn.functional as F


class SurpriseBasedLongTermMemory(nn.Module):
    """
    Long-term memory module with surprise-based updating mechanism.
    The memory is implemented as a neural memory module with parameters encoding historical information.
    """
    def __init__(self, feature_dim, memory_size=16):
        super(SurpriseBasedLongTermMemory, self).__init__()
        self.feature_dim = feature_dim
        self.memory_size = memory_size
        
        self.key_proj = nn.Linear(feature_dim, memory_size)
        self.value_proj = nn.Linear(feature_dim, memory_size)
        self.query_proj = nn.Linear(feature_dim, memory_size)
        
        self.memory_module = nn.Sequential(
            nn.Linear(memory_size, 8),
            nn.ReLU(),
            nn.Linear(8, memory_size)
        )
        
        # Learning rate for memory update
        self.lambda_lr = 0.01
        
    def forward(self, features):
        """
        Process features through the long-term memory module.
        
        Args:
            features (Tensor): Flattened feature tensor of shape [B, N, C]
                B: batch size, N: spatial dimensions, C: feature channels
        
        Returns:
            memory_enhanced_features (Tensor): Memory-enhanced features
            loss (Tensor): Associative learning loss for surprise calculation
        """
        # Generate key, value, and query tensors
        keys = self.key_proj(features)      
        values = self.value_proj(features)  
        queries = self.query_proj(features) 
        
        # Process queries through memory module to get enhanced features
        memory_enhanced = self.memory_module(queries)
        
        # For associative learning (surprise calculation)
        # We predict values from keys and compute L2 loss
        predicted_values = self.memory_module(keys)
        assoc_loss = F.mse_loss(predicted_values, values)
        
        return memory_enhanced, assoc_loss
    
    def update_memory(self, loss):
        """
        Update memory parameters based on surprise (associative loss gradient).
        Higher loss (more surprise) leads to more significant updates.
        
        Args:
            loss (Tensor): Associative learning loss
        """
        # We need to manually compute gradients for memory module parameters
        # and update them based on the surprise (associative loss)
        for param in self.memory_module.parameters():
            if param.grad is not None:
                # Scale update by lambda (learning rate for memory)
                param.data -= self.lambda_lr * param.grad
                