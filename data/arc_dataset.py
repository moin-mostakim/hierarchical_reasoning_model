"""
PyTorch Dataset for ARC tasks.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from .arc_loader import ARCLoader


class ARCDataset(Dataset):
    """Dataset for ARC tasks."""
    
    def __init__(self, data_dir=None, split='train', max_size=30, use_synthetic=False):
        """
        Args:
            data_dir: Directory containing ARC data
            split: 'train' or 'eval'
            max_size: Maximum grid size
            use_synthetic: If True, generate synthetic ARC-like tasks
        """
        self.split = split
        self.max_size = max_size
        self.use_synthetic = use_synthetic
        
        if use_synthetic or data_dir is None:
            # Generate synthetic ARC-like tasks
            self.tasks = self._generate_synthetic_tasks()
        else:
            loader = ARCLoader(data_dir)
            if split == 'train':
                raw_tasks = loader.load_training_tasks()
            else:
                raw_tasks = loader.load_evaluation_tasks()
            
            self.tasks = []
            for task in raw_tasks:
                processed = loader.process_task(task, max_size)
                self.tasks.append(processed)
    
    def _generate_synthetic_tasks(self):
        """Generate synthetic ARC-like tasks for testing."""
        tasks = []
        # Simple pattern tasks: copy, flip, rotate, etc.
        for _ in range(100):  # Generate 100 synthetic tasks
            task = {
                'train': [],
                'test': []
            }
            
            # Generate a few training examples
            for _ in range(3):
                size = np.random.randint(5, 15)
                input_grid = np.random.randint(0, 10, (size, size))
                # Simple transformation: add 1 to all values
                output_grid = (input_grid + 1) % 10
                
                input_padded = self._pad_grid(input_grid)
                output_padded = self._pad_grid(output_grid)
                
                task['train'].append({
                    'input': input_padded,
                    'output': output_padded,
                    'input_shape': input_grid.shape,
                    'output_shape': output_grid.shape
                })
            
            # Generate test example
            size = np.random.randint(5, 15)
            input_grid = np.random.randint(0, 10, (size, size))
            output_grid = (input_grid + 1) % 10
            
            input_padded = self._pad_grid(input_grid)
            output_padded = self._pad_grid(output_grid)
            
            task['test'].append({
                'input': input_padded,
                'output': output_padded,
                'input_shape': input_grid.shape,
                'output_shape': output_grid.shape
            })
            
            tasks.append(task)
        
        return tasks
    
    def _pad_grid(self, grid):
        """Pad grid to max_size."""
        h, w = grid.shape
        padded = np.zeros((self.max_size, self.max_size), dtype=grid.dtype)
        padded[:h, :w] = grid
        return padded
    
    def _grid_to_sequence(self, grid):
        """Convert grid to sequence format."""
        sequence = []
        for i in range(self.max_size):
            for j in range(self.max_size):
                sequence.append([i, j, grid[i, j]])
        return np.array(sequence, dtype=np.float32)
    
    def __len__(self):
        return len(self.tasks)
    
    def __getitem__(self, idx):
        task = self.tasks[idx]
        
        # Use first training example for input
        train_example = task['train'][0]
        input_grid = train_example['input']
        output_grid = train_example['output']
        
        # Convert to sequence
        input_seq = self._grid_to_sequence(input_grid)
        target_seq = self._grid_to_sequence(output_grid)
        
        # Normalize
        input_seq = input_seq / 10.0  # Max value is 10
        target_seq = target_seq / 10.0
        
        # Convert to tensors
        input_tensor = torch.FloatTensor(input_seq)
        target_tensor = torch.FloatTensor(target_seq)
        
        return {
            'input': input_tensor,
            'target': target_tensor,
            'task_id': idx,
            'input_shape': train_example['input_shape'],
            'output_shape': train_example['output_shape'],
            'all_examples': task  # Include all examples for evaluation
        }

