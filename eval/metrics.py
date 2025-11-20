"""
Evaluation metrics for different tasks.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple


def sudoku_accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """
    Compute accuracy metrics for Sudoku task.
    
    Args:
        predictions: [batch_size, seq_len, 3] predictions
        targets: [batch_size, seq_len, 3] targets
        
    Returns:
        metrics: Dictionary of metrics
    """
    # Extract value predictions and targets
    pred_values = predictions[:, :, 2].cpu().numpy()
    target_values = targets[:, :, 2].cpu().numpy()
    
    # Scale back from [0, 1] to [0, 9]
    pred_values = np.round(pred_values * 9).astype(int).clip(0, 9)
    target_values = np.round(target_values * 9).astype(int).clip(0, 9)
    
    # Element-wise accuracy
    element_accuracy = (pred_values == target_values).mean()
    
    # Grid accuracy (all cells correct)
    batch_size = predictions.size(0)
    grid_correct = 0
    for i in range(batch_size):
        if np.all(pred_values[i] == target_values[i]):
            grid_correct += 1
    grid_accuracy = grid_correct / batch_size
    
    return {
        'element_accuracy': element_accuracy,
        'grid_accuracy': grid_accuracy
    }


def pathfinding_metrics(predictions: torch.Tensor, targets: torch.Tensor, 
                       paths: List[List[Tuple[int, int]]]) -> Dict[str, float]:
    """
    Compute metrics for path finding task.
    
    Args:
        predictions: [batch_size, seq_len, 3] predictions
        targets: [batch_size, seq_len, 3] targets
        paths: List of optimal paths
        
    Returns:
        metrics: Dictionary of metrics
    """
    # Extract path predictions
    pred_values = predictions[:, :, 2].cpu().numpy()
    target_values = targets[:, :, 2].cpu().numpy()
    
    # Path cells are > 1.5
    pred_path = (pred_values > 1.5).astype(int)
    target_path = (target_values > 1.5).astype(int)
    
    # Element-wise accuracy
    element_accuracy = (pred_path == target_path).mean()
    
    # Path completeness (percentage of optimal path found)
    batch_size = predictions.size(0)
    path_completeness = []
    for i in range(min(batch_size, len(paths))):
        if i < len(paths) and len(paths[i]) > 0:
            # Count how many path cells were correctly predicted
            # This is simplified - in practice, need to map back to grid coordinates
            completeness = (pred_path[i] * target_path[i]).sum() / max(target_path[i].sum(), 1)
            path_completeness.append(completeness)
    
    avg_completeness = np.mean(path_completeness) if path_completeness else 0.0
    
    return {
        'element_accuracy': element_accuracy,
        'path_completeness': avg_completeness
    }


def arc_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """
    Compute metrics for ARC task.
    
    Args:
        predictions: [batch_size, seq_len, 3] predictions
        targets: [batch_size, seq_len, 3] targets
        
    Returns:
        metrics: Dictionary of metrics
    """
    # Extract value predictions
    pred_values = predictions[:, :, 2].cpu().numpy()
    target_values = targets[:, :, 2].cpu().numpy()
    
    # Scale back from [0, 1] to [0, 10]
    pred_values = np.round(pred_values * 10).astype(int).clip(0, 10)
    target_values = np.round(target_values * 10).astype(int).clip(0, 10)
    
    # Element-wise accuracy
    element_accuracy = (pred_values == target_values).mean()
    
    # Grid accuracy (all cells correct)
    batch_size = predictions.size(0)
    grid_correct = 0
    for i in range(batch_size):
        if np.all(pred_values[i] == target_values[i]):
            grid_correct += 1
    grid_accuracy = grid_correct / batch_size
    
    return {
        'element_accuracy': element_accuracy,
        'grid_accuracy': grid_accuracy
    }


def get_metrics(task_type: str):
    """Get appropriate metrics function for task type."""
    metrics_functions = {
        'sudoku': sudoku_accuracy,
        'pathfinding': pathfinding_metrics,
        'arc': arc_metrics
    }
    
    if task_type not in metrics_functions:
        raise ValueError(f"Unknown task type: {task_type}")
    
    return metrics_functions[task_type]

