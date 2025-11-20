"""
Loss functions for different tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SudokuLoss(nn.Module):
    """Loss function for Sudoku task."""
    
    def __init__(self):
        super(SudokuLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(self, predictions, targets):
        """
        Args:
            predictions: [batch_size, seq_len, 3] (row, col, value predictions)
            targets: [batch_size, seq_len, 3] (row, col, value targets)
        """
        # MSE loss on all dimensions
        mse = self.mse_loss(predictions, targets)
        
        # Additional constraint: values should be integers in [1, 9]
        value_preds = predictions[:, :, 2]  # Extract value predictions
        value_targets = targets[:, :, 2]
        
        # Round predictions for discrete constraint
        rounded_preds = torch.round(value_preds * 9)  # Scale back from [0, 1]
        rounded_targets = torch.round(value_targets * 9)
        
        # Additional MSE on rounded values for discrete constraint
        rounded_mse = self.mse_loss(rounded_preds / 9.0, rounded_targets / 9.0)
        
        return mse + 0.1 * rounded_mse


class PathFindingLoss(nn.Module):
    """Loss function for path finding task."""
    
    def __init__(self):
        super(PathFindingLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
    
    def forward(self, predictions, targets):
        """
        Args:
            predictions: [batch_size, seq_len, 3] (predictions)
            targets: [batch_size, seq_len, 3] (targets)
        """
        # MSE loss
        mse = self.mse_loss(predictions, targets)
        
        # Binary classification: is this cell on the path?
        path_preds = predictions[:, :, 2]  # Value dimension
        path_targets = (targets[:, :, 2] > 1.5).float()  # Path cells are > 1.5
        
        bce = self.bce_loss(path_preds, path_targets)
        
        return mse + 0.5 * bce


class ARCLoss(nn.Module):
    """Loss function for ARC task."""
    
    def __init__(self):
        super(ARCLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(self, predictions, targets):
        """
        Args:
            predictions: [batch_size, seq_len, 3] (predictions)
            targets: [batch_size, seq_len, 3] (targets)
        """
        # MSE loss
        mse = self.mse_loss(predictions, targets)
        
        # Additional MSE on rounded values for discrete constraint
        value_preds = predictions[:, :, 2]
        value_targets = targets[:, :, 2]
        
        rounded_preds = torch.round(value_preds * 10).clamp(0, 10)
        rounded_targets = torch.round(value_targets * 10).clamp(0, 10)
        
        rounded_mse = self.mse_loss(rounded_preds / 10.0, rounded_targets / 10.0)
        
        return mse + 0.1 * rounded_mse


def get_loss_function(task_type: str):
    """
    Get appropriate loss function for task type.
    
    Args:
        task_type: 'sudoku', 'pathfinding', or 'arc'
        
    Returns:
        loss_fn: Loss function module
    """
    loss_functions = {
        'sudoku': SudokuLoss,
        'pathfinding': PathFindingLoss,
        'arc': ARCLoss
    }
    
    if task_type not in loss_functions:
        raise ValueError(f"Unknown task type: {task_type}")
    
    return loss_functions[task_type]()

