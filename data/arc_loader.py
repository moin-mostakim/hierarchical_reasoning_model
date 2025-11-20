"""
ARC (Abstraction and Reasoning Corpus) dataset loader.
"""

import json
import os
import numpy as np
from typing import List, Dict, Tuple, Optional


class ARCLoader:
    """Loader for ARC dataset."""
    
    def __init__(self, data_dir: Optional[str] = None):
        """
        Args:
            data_dir: Directory containing ARC data files
                     If None, will look for standard ARC dataset structure
        """
        self.data_dir = data_dir or 'data/arc'
        self.training_tasks = []
        self.evaluation_tasks = []
    
    def load_task_file(self, filepath: str) -> Dict:
        """
        Load a single ARC task file.
        
        Args:
            filepath: Path to JSON task file
            
        Returns:
            task: Dictionary containing task data
        """
        with open(filepath, 'r') as f:
            task = json.load(f)
        return task
    
    def load_training_tasks(self) -> List[Dict]:
        """Load all training tasks."""
        training_dir = os.path.join(self.data_dir, 'training')
        if not os.path.exists(training_dir):
            print(f"Warning: Training directory not found at {training_dir}")
            print("ARC dataset not found. Using synthetic data generator instead.")
            return []
        
        tasks = []
        for filename in os.listdir(training_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(training_dir, filename)
                task = self.load_task_file(filepath)
                tasks.append(task)
        
        self.training_tasks = tasks
        return tasks
    
    def load_evaluation_tasks(self) -> List[Dict]:
        """Load all evaluation tasks."""
        eval_dir = os.path.join(self.data_dir, 'evaluation')
        if not os.path.exists(eval_dir):
            print(f"Warning: Evaluation directory not found at {eval_dir}")
            return []
        
        tasks = []
        for filename in os.listdir(eval_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(eval_dir, filename)
                task = self.load_task_file(filepath)
                tasks.append(task)
        
        self.evaluation_tasks = tasks
        return tasks
    
    def grid_to_array(self, grid: List[List[int]]) -> np.ndarray:
        """Convert ARC grid format to numpy array."""
        return np.array(grid, dtype=np.float32)
    
    def array_to_grid(self, array: np.ndarray) -> List[List[int]]:
        """Convert numpy array to ARC grid format."""
        return array.astype(int).tolist()
    
    def pad_grid(self, grid: np.ndarray, max_size: int = 30) -> np.ndarray:
        """Pad grid to fixed size."""
        h, w = grid.shape
        padded = np.zeros((max_size, max_size), dtype=grid.dtype)
        padded[:h, :w] = grid
        return padded
    
    def process_task(self, task: Dict, max_size: int = 30) -> Dict:
        """
        Process an ARC task for HRM input.
        
        Args:
            task: ARC task dictionary
            max_size: Maximum grid size for padding
            
        Returns:
            processed: Processed task with numpy arrays
        """
        processed = {
            'train': [],
            'test': []
        }
        
        # Process training examples
        for example in task.get('train', []):
            input_grid = self.grid_to_array(example['input'])
            output_grid = self.grid_to_array(example['output'])
            
            input_padded = self.pad_grid(input_grid, max_size)
            output_padded = self.pad_grid(output_grid, max_size)
            
            processed['train'].append({
                'input': input_padded,
                'output': output_padded,
                'input_shape': input_grid.shape,
                'output_shape': output_grid.shape
            })
        
        # Process test examples
        for example in task.get('test', []):
            input_grid = self.grid_to_array(example['input'])
            output_grid = self.grid_to_array(example.get('output', np.zeros_like(input_grid)))
            
            input_padded = self.pad_grid(input_grid, max_size)
            output_padded = self.pad_grid(output_grid, max_size)
            
            processed['test'].append({
                'input': input_padded,
                'output': output_padded,
                'input_shape': input_grid.shape,
                'output_shape': output_grid.shape
            })
        
        return processed

