"""
Visualization utilities.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Optional


def plot_sudoku_grid(grid: np.ndarray, title: str = "Sudoku", ax: Optional[plt.Axes] = None):
    """Plot a Sudoku grid."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    
    # Ensure grid is numpy array
    if not isinstance(grid, np.ndarray):
        grid = np.array(grid)
    
    h, w = grid.shape
    max_val = float(np.max(grid)) if grid.size > 0 else 9
    
    ax.imshow(grid, cmap='viridis', vmin=0, vmax=max(9, max_val))
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Add numbers
    for i in range(min(h, 20)):  # Limit to reasonable size for display
        for j in range(min(w, 20)):
            if grid[i, j] > 0:
                ax.text(j, i, int(grid[i, j]), ha='center', va='center', 
                       color='white' if grid[i, j] < max_val / 2 else 'black', 
                       fontsize=max(8, 12 - max(h, w) // 10))
    
    return ax


def plot_pathfinding(maze: np.ndarray, path: list, title: str = "Path Finding", 
                     ax: Optional[plt.Axes] = None):
    """Plot a path finding maze with path."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 10))
    
    # Create visualization grid
    vis_grid = maze.copy().astype(float)
    
    # Mark path
    for x, y in path:
        vis_grid[y, x] = 2.0
    
    ax.imshow(vis_grid, cmap='RdYlGn', vmin=0, vmax=2)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    
    return ax


def plot_arc_grid(grid: np.ndarray, title: str = "ARC Task", ax: Optional[plt.Axes] = None):
    """Plot an ARC grid."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    
    ax.imshow(grid, cmap='tab20', vmin=0, vmax=10)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    
    return ax

