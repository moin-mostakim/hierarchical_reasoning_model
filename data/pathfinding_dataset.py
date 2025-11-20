"""
PyTorch Dataset for path finding tasks.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from .pathfinding_generator import PathFindingGenerator


class PathFindingDataset(Dataset):
    """Dataset for path finding tasks."""
    
    def __init__(self, num_samples=1000, grid_size=20, complexity=0.75, density=0.75):
        """
        Args:
            num_samples: Number of puzzles to generate
            grid_size: Size of the grid
            complexity: Maze complexity (0-1)
            density: Wall density (0-1)
        """
        self.num_samples = num_samples
        self.grid_size = grid_size
        self.generator = PathFindingGenerator(grid_size=grid_size)
        
        # Generate puzzles
        self.mazes = []
        self.paths = []
        self.starts = []
        self.ends = []
        
        print(f"Generating {num_samples} path finding puzzles...")
        for i in range(num_samples):
            maze, path, start, end = self.generator.generate_puzzle(complexity, density)
            self.mazes.append(maze)
            self.paths.append(path)
            self.starts.append(start)
            self.ends.append(end)
            if (i + 1) % 100 == 0:
                print(f"Generated {i + 1}/{num_samples} puzzles")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        maze = self.mazes[idx]
        path = self.paths[idx]
        start = self.starts[idx]
        end = self.ends[idx]
        
        # Create input (maze with start/end markers)
        input_grid = maze.copy().astype(float)
        input_grid[start[1], start[0]] = 3.0  # Start
        input_grid[end[1], end[0]] = 4.0     # End
        
        # Create target (path grid)
        path_grid = self.generator.create_path_grid(maze, path)
        
        # Convert to sequence format
        input_seq = self.generator.grid_to_sequence(input_grid, start, end)
        target_seq = self.generator.grid_to_sequence(path_grid)
        
        # Normalize
        input_seq = input_seq / 4.0  # Max value is 4 (end marker)
        target_seq = target_seq / 4.0
        
        # Convert to tensors
        input_tensor = torch.FloatTensor(input_seq)
        target_tensor = torch.FloatTensor(target_seq)
        
        return {
            'input': input_tensor,
            'target': target_tensor,
            'maze': maze,
            'path': path,
            'start': start,
            'end': end
        }

