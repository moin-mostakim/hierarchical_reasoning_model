"""
PyTorch Dataset for Sudoku puzzles.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from .sudoku_generator import SudokuGenerator


class SudokuDataset(Dataset):
    """Dataset for Sudoku puzzles."""
    
    def __init__(self, num_samples=1000, difficulty='medium', grid_size=9):
        """
        Args:
            num_samples: Number of puzzles to generate
            difficulty: 'easy', 'medium', 'hard'
            grid_size: Size of Sudoku grid
        """
        self.num_samples = num_samples
        self.difficulty = difficulty
        self.grid_size = grid_size
        self.generator = SudokuGenerator(grid_size=grid_size)
        
        # Generate puzzles
        self.puzzles = []
        self.solutions = []
        
        print(f"Generating {num_samples} Sudoku puzzles...")
        for i in range(num_samples):
            puzzle, solution = self.generator.generate_puzzle(difficulty=difficulty)
            self.puzzles.append(puzzle)
            self.solutions.append(solution)
            if (i + 1) % 100 == 0:
                print(f"Generated {i + 1}/{num_samples} puzzles")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        puzzle = self.puzzles[idx]
        solution = self.solutions[idx]
        
        # Convert to sequence format
        puzzle_seq = self.generator.grid_to_sequence(puzzle)
        solution_seq = self.generator.grid_to_sequence(solution)
        
        # Normalize to [0, 1] range
        puzzle_seq = puzzle_seq / self.grid_size
        solution_seq = solution_seq / self.grid_size
        
        # Convert to tensors
        puzzle_tensor = torch.FloatTensor(puzzle_seq)
        solution_tensor = torch.FloatTensor(solution_seq)
        
        return {
            'input': puzzle_tensor,
            'target': solution_tensor,
            'puzzle': puzzle,
            'solution': solution
        }

