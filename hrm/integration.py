"""
Integration layer for connecting high-level and low-level modules.
"""

import torch
import torch.nn as nn


class IntegrationLayer(nn.Module):
    """
    Integration layer that facilitates communication between
    high-level and low-level modules.
    """
    
    def __init__(self, hidden_dim, dropout=0.1):
        """
        Args:
            hidden_dim: Hidden dimension of both modules
            dropout: Dropout rate
        """
        super(IntegrationLayer, self).__init__()
        
        self.hidden_dim = hidden_dim
        
        # Cross-attention: high-level attends to low-level
        self.high_to_low_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # Cross-attention: low-level attends to high-level
        self.low_to_high_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # Fusion layers
        self.high_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.low_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
    def forward(self, high_output, low_output):
        """
        Integrate outputs from high-level and low-level modules.
        
        Args:
            high_output: Output from high-level module [batch_size, seq_len, hidden_dim]
            low_output: Output from low-level module [batch_size, seq_len, hidden_dim]
            
        Returns:
            integrated_high: Integrated high-level output
            integrated_low: Integrated low-level output
        """
        # High-level attends to low-level
        high_attended, _ = self.high_to_low_attn(
            high_output, low_output, low_output
        )
        
        # Low-level attends to high-level
        low_attended, _ = self.low_to_high_attn(
            low_output, high_output, high_output
        )
        
        # Fuse attended information
        integrated_high = self.high_fusion(
            torch.cat([high_output, high_attended], dim=-1)
        )
        
        integrated_low = self.low_fusion(
            torch.cat([low_output, low_attended], dim=-1)
        )
        
        return integrated_high, integrated_low

