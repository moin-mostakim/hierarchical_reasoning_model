"""
Sudoku puzzle generator for HRM training.
"""

import numpy as np
import random


class SudokuGenerator:
    """Generate Sudoku puzzles of varying difficulty."""
    
    def __init__(self, grid_size=9):
        """
        Args:
            grid_size: Size of Sudoku grid (default: 9 for 9x9)
        """
        self.grid_size = grid_size
        self.box_size = int(np.sqrt(grid_size))
        
    def is_valid(self, grid, row, col, num):
        """Check if placing num at (row, col) is valid."""
        # Check row
        if num in grid[row, :]:
            return False
        
        # Check column
        if num in grid[:, col]:
            return False
        
        # Check box
        box_row = (row // self.box_size) * self.box_size
        box_col = (col // self.box_size) * self.box_size
        if num in grid[box_row:box_row+self.box_size, box_col:box_col+self.box_size]:
            return False
        
        return True
    
    def solve(self, grid):
        """Solve Sudoku using backtracking."""
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                if grid[row, col] == 0:
                    for num in range(1, self.grid_size + 1):
                        if self.is_valid(grid, row, col, num):
                            grid[row, col] = num
                            if self.solve(grid):
                                return True
                            grid[row, col] = 0
                    return False
        return True
    
    def generate_complete(self):
        """Generate a complete valid Sudoku grid."""
        grid = np.zeros((self.grid_size, self.grid_size), dtype=int)
        
        # Fill diagonal boxes (they are independent)
        for box in range(0, self.grid_size, self.box_size):
            nums = list(range(1, self.grid_size + 1))
            random.shuffle(nums)
            idx = 0
            for i in range(self.box_size):
                for j in range(self.box_size):
                    grid[box + i, box + j] = nums[idx]
                    idx += 1
        
        # Solve the rest
        self.solve(grid)
        return grid
    
    def remove_numbers(self, grid, num_to_remove):
        """Remove numbers from a complete grid to create a puzzle."""
        puzzle = grid.copy()
        positions = [(i, j) for i in range(self.grid_size) for j in range(self.grid_size)]
        random.shuffle(positions)
        
        removed = 0
        for row, col in positions:
            if removed >= num_to_remove:
                break
            puzzle[row, col] = 0
            removed += 1
        
        return puzzle
    
    def generate_puzzle(self, difficulty='medium'):
        """
        Generate a Sudoku puzzle.
        
        Args:
            difficulty: 'easy', 'medium', 'hard'
            
        Returns:
            puzzle: Puzzle grid with zeros for empty cells
            solution: Complete solution grid
        """
        # Difficulty levels (number of clues)
        difficulty_clues = {
            'easy': 40,
            'medium': 30,
            'hard': 20
        }
        
        num_clues = difficulty_clues.get(difficulty, 30)
        solution = self.generate_complete()
        num_to_remove = self.grid_size * self.grid_size - num_clues
        puzzle = self.remove_numbers(solution, num_to_remove)
        
        return puzzle, solution
    
    def grid_to_sequence(self, grid):
        """
        Convert Sudoku grid to sequence format for HRM.
        
        Args:
            grid: 2D numpy array
            
        Returns:
            sequence: Flattened sequence [row, col, value] for each cell
        """
        sequence = []
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                # Encode as [row, col, value]
                sequence.append([i, j, grid[i, j]])
        return np.array(sequence, dtype=np.float32)
    
    def sequence_to_grid(self, sequence):
        """Convert sequence back to grid format."""
        grid = np.zeros((self.grid_size, self.grid_size), dtype=int)
        for item in sequence:
            row, col, value = int(item[0]), int(item[1]), int(round(item[2]))
            if 0 <= row < self.grid_size and 0 <= col < self.grid_size:
                grid[row, col] = max(0, min(self.grid_size, value))
        return grid

