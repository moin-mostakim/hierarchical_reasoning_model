"""
Visualization utilities for evaluation results.
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import torch
from typing import List, Dict, Optional

from utils.visualization import plot_sudoku_grid, plot_pathfinding, plot_arc_grid


def visualize_sudoku_results(predictions: torch.Tensor, targets: torch.Tensor,
                            puzzles: List[np.ndarray], solutions: List[np.ndarray],
                            num_examples: int = 5, save_path: Optional[str] = None):
    """Visualize Sudoku results."""
    actual_examples = min(num_examples, len(puzzles), predictions.size(0))
    if actual_examples == 0:
        print("No examples to visualize")
        return
    
    fig, axes = plt.subplots(actual_examples, 3, figsize=(12, 4 * actual_examples))
    
    if actual_examples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(actual_examples):
        # Puzzle
        plot_sudoku_grid(puzzles[i], f"Puzzle {i+1}", axes[i, 0])
        
        # Prediction
        pred_seq = predictions[i].cpu().numpy()
        pred_grid = sequence_to_sudoku_grid(pred_seq)
        plot_sudoku_grid(pred_grid, f"Prediction {i+1}", axes[i, 1])
        
        # Solution
        plot_sudoku_grid(solutions[i], f"Solution {i+1}", axes[i, 2])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_pathfinding_results(predictions: torch.Tensor, targets: torch.Tensor,
                                 mazes: List[np.ndarray], paths: List[List],
                                 num_examples: int = 5, save_path: Optional[str] = None):
    """Visualize path finding results."""
    actual_examples = min(num_examples, len(mazes), predictions.size(0))
    if actual_examples == 0:
        print("No examples to visualize")
        return
    
    fig, axes = plt.subplots(actual_examples, 3, figsize=(15, 5 * actual_examples))
    
    if actual_examples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(actual_examples):
        # Maze
        plot_pathfinding(mazes[i], [], f"Maze {i+1}", axes[i, 0])
        
        # Prediction
        pred_seq = predictions[i].cpu().numpy()
        pred_path = extract_path_from_sequence(pred_seq)
        plot_pathfinding(mazes[i], pred_path, f"Prediction {i+1}", axes[i, 1])
        
        # Target
        plot_pathfinding(mazes[i], paths[i], f"Target {i+1}", axes[i, 2])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_arc_results(predictions: torch.Tensor, targets: torch.Tensor,
                         num_examples: int = 5, save_path: Optional[str] = None):
    """Visualize ARC results."""
    actual_examples = min(num_examples, predictions.size(0))
    if actual_examples == 0:
        print("No examples to visualize")
        return
    
    fig, axes = plt.subplots(actual_examples, 2, figsize=(10, 5 * actual_examples))
    
    if actual_examples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(actual_examples):
        # Prediction
        pred_seq = predictions[i].cpu().numpy()
        pred_grid = sequence_to_arc_grid(pred_seq)
        plot_arc_grid(pred_grid, f"Prediction {i+1}", axes[i, 0])
        
        # Target
        target_seq = targets[i].cpu().numpy()
        target_grid = sequence_to_arc_grid(target_seq)
        plot_arc_grid(target_grid, f"Target {i+1}", axes[i, 1])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def sequence_to_sudoku_grid(sequence: np.ndarray, grid_size: int = 9) -> np.ndarray:
    """Convert sequence to Sudoku grid."""
    grid = np.zeros((grid_size, grid_size), dtype=int)
    for item in sequence:
        row, col, value = int(item[0]), int(item[1]), int(round(item[2] * grid_size))
        if 0 <= row < grid_size and 0 <= col < grid_size:
            grid[row, col] = max(0, min(grid_size, value))
    return grid


def sequence_to_arc_grid(sequence: np.ndarray, grid_size: int = 30) -> np.ndarray:
    """Convert sequence to ARC grid."""
    grid = np.zeros((grid_size, grid_size), dtype=int)
    for item in sequence:
        row, col, value = int(item[0]), int(item[1]), int(round(item[2] * 10))
        if 0 <= row < grid_size and 0 <= col < grid_size:
            grid[row, col] = max(0, min(10, value))
    return grid


def extract_path_from_sequence(sequence: np.ndarray) -> List[tuple]:
    """Extract path from sequence (cells with value > 1.5)."""
    path = []
    for item in sequence:
        row, col, value = int(item[0]), int(item[1]), item[2]
        if value > 1.5:  # Path cell
            path.append((col, row))
    return path

