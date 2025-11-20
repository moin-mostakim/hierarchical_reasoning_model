"""
Main HRM Model
Hierarchical Reasoning Model with high-level and low-level modules.
"""

import torch
import torch.nn as nn
from .high_level_module import HighLevelModule
from .low_level_module import LowLevelModule
from .integration import IntegrationLayer


class HRM(nn.Module):
    """
    Hierarchical Reasoning Model (HRM)
    
    A recurrent architecture with two interdependent modules:
    - High-level: Slow, abstract planning
    - Low-level: Rapid, detailed computations
    """
    
    def __init__(
        self,
        input_dim,
        hidden_dim=512,
        num_high_layers=2,
        num_low_layers=2,
        output_dim=None,
        dropout=0.1,
        task_type='classification'
    ):
        """
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden state dimension (default: 512)
            num_high_layers: Number of layers in high-level module
            num_low_layers: Number of layers in low-level module
            output_dim: Output dimension (defaults to hidden_dim if None)
            dropout: Dropout rate
            task_type: Type of task ('classification', 'regression', 'sequence')
        """
        super(HRM, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim or hidden_dim
        self.task_type = task_type
        
        # Input embedding
        self.input_embedding = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # High-level module (abstract planning)
        self.high_level = HighLevelModule(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=num_high_layers,
            dropout=dropout
        )
        
        # Low-level module (detailed computations)
        self.low_level = LowLevelModule(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=num_low_layers,
            dropout=dropout
        )
        
        # Integration layer
        self.integration = IntegrationLayer(
            hidden_dim=hidden_dim,
            dropout=dropout
        )
        
        # Output layers
        if task_type == 'classification':
            self.output_layer = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, self.output_dim)
            )
        elif task_type == 'regression':
            self.output_layer = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, self.output_dim)
            )
        else:  # sequence
            self.output_layer = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, self.output_dim)
            )
        
    def forward(self, x, return_intermediate=False):
        """
        Forward pass through HRM.
        
        Args:
            x: Input tensor [batch_size, seq_len, input_dim]
            return_intermediate: If True, return intermediate outputs
            
        Returns:
            output: Model output [batch_size, seq_len, output_dim] or [batch_size, output_dim]
            intermediate: (optional) Dictionary with intermediate outputs
        """
        batch_size, seq_len, _ = x.size()
        
        # Embed input
        embedded = self.input_embedding(x)
        
        # Initialize hidden states
        high_hidden = None
        low_hidden = None
        
        # Lists to store outputs at each timestep
        high_outputs = []
        low_outputs = []
        integrated_high_outputs = []
        integrated_low_outputs = []
        
        # Process sequence step by step for hierarchical reasoning
        for t in range(seq_len):
            # Current input
            x_t = embedded[:, t:t+1, :]  # [batch_size, 1, hidden_dim]
            
            # High-level module forward
            if t == 0:
                high_out, high_hidden = self.high_level(x_t, hidden=high_hidden)
            else:
                # Use previous low-level context
                low_context = low_outputs[-1] if low_outputs else None
                high_out, high_hidden = self.high_level(
                    x_t, low_level_context=low_context, hidden=high_hidden
                )
            
            # Low-level module forward
            # Use high-level plan (can be from current or previous step)
            high_plan = high_outputs[-1] if high_outputs else high_out
            low_out, low_hidden = self.low_level(
                x_t, high_level_plan=high_plan, hidden=low_hidden
            )
            
            # Integration
            integrated_high, integrated_low = self.integration(high_out, low_out)
            
            high_outputs.append(integrated_high)
            low_outputs.append(integrated_low)
            integrated_high_outputs.append(integrated_high)
            integrated_low_outputs.append(integrated_low)
        
        # Concatenate all timesteps
        high_final = torch.cat(high_outputs, dim=1)  # [batch_size, seq_len, hidden_dim]
        low_final = torch.cat(low_outputs, dim=1)    # [batch_size, seq_len, hidden_dim]
        
        # Combine high and low level outputs
        combined = torch.cat([high_final, low_final], dim=-1)  # [batch_size, seq_len, hidden_dim*2]
        
        # Generate output
        output = self.output_layer(combined)
        
        if return_intermediate:
            intermediate = {
                'high_outputs': high_final,
                'low_outputs': low_final,
                'integrated_high': torch.cat(integrated_high_outputs, dim=1),
                'integrated_low': torch.cat(integrated_low_outputs, dim=1)
            }
            return output, intermediate
        
        return output
    
    def count_parameters(self):
        """Count the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

