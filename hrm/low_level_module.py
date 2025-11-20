"""
Low-Level Module for HRM
Handles rapid, detailed computations and execution.
"""

import torch
import torch.nn as nn


class LowLevelModule(nn.Module):
    """
    Low-level recurrent module responsible for detailed computations.
    Operates at a faster timescale with concrete representations.
    """
    
    def __init__(self, input_dim, hidden_dim, num_layers=2, dropout=0.1):
        """
        Args:
            input_dim: Dimension of input features
            hidden_dim: Hidden state dimension
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super(LowLevelModule, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM for detailed computations
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # Gated mechanism for selective information processing
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # Projection for high-level plan (initialized lazily)
        self.plan_proj = None
        
    def forward(self, x, high_level_plan=None, hidden=None):
        """
        Forward pass of low-level module.
        
        Args:
            x: Input tensor [batch_size, seq_len, input_dim]
            high_level_plan: Optional plan from high-level module [batch_size, seq_len, hidden_dim]
            hidden: Optional hidden state tuple (h, c)
            
        Returns:
            output: Low-level output [batch_size, seq_len, hidden_dim]
            hidden: Updated hidden state tuple
        """
        batch_size = x.size(0)
        
        # Initialize hidden state if not provided
        if hidden is None:
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=x.device)
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=x.device)
            hidden = (h0, c0)
        
        # Incorporate high-level plan if provided
        if high_level_plan is not None:
            # Project high-level plan to match input_dim, then combine
            if self.plan_proj is None:
                self.plan_proj = nn.Linear(high_level_plan.size(-1), x.size(-1)).to(x.device)
            plan_proj = self.plan_proj(high_level_plan)
            x = x + plan_proj  # Additive combination
        
        # LSTM forward pass
        lstm_out, hidden = self.lstm(x, hidden)
        
        # Gated processing with high-level plan
        if high_level_plan is not None:
            gate_input = torch.cat([lstm_out, high_level_plan], dim=-1)
            gate_weights = self.gate(gate_input)
            lstm_out = gate_weights * lstm_out + (1 - gate_weights) * high_level_plan
        
        # Residual connection and layer norm
        output = self.layer_norm(lstm_out)
        output = self.output_proj(output)
        
        return output, hidden

