"""
High-Level Module for HRM
Handles slow, abstract planning and decision-making.
"""

import torch
import torch.nn as nn


class HighLevelModule(nn.Module):
    """
    High-level recurrent module responsible for abstract planning.
    Operates at a slower timescale with abstract representations.
    """
    
    def __init__(self, input_dim, hidden_dim, num_layers=2, dropout=0.1):
        """
        Args:
            input_dim: Dimension of input features
            hidden_dim: Hidden state dimension
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super(HighLevelModule, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM for abstract planning
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # Attention mechanism for focusing on important information
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # Output projection for planning decisions
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # Projection for low-level context (initialized lazily)
        self.context_proj = None
        
    def forward(self, x, low_level_context=None, hidden=None):
        """
        Forward pass of high-level module.
        
        Args:
            x: Input tensor [batch_size, seq_len, input_dim]
            low_level_context: Optional context from low-level module [batch_size, seq_len, hidden_dim]
            hidden: Optional hidden state tuple (h, c)
            
        Returns:
            output: High-level output [batch_size, seq_len, hidden_dim]
            hidden: Updated hidden state tuple
        """
        batch_size = x.size(0)
        
        # Initialize hidden state if not provided
        if hidden is None:
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=x.device)
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=x.device)
            hidden = (h0, c0)
        
        # Combine input with low-level context if provided
        if low_level_context is not None:
            # Project low-level context to match input_dim, then combine
            if self.context_proj is None:
                self.context_proj = nn.Linear(low_level_context.size(-1), x.size(-1)).to(x.device)
            context_proj = self.context_proj(low_level_context)
            x = x + context_proj  # Additive combination
        
        # LSTM forward pass
        lstm_out, hidden = self.lstm(x, hidden)
        
        # Self-attention for abstract reasoning
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Residual connection and layer norm
        output = self.layer_norm(attn_out + lstm_out)
        output = self.output_proj(output)
        
        return output, hidden

