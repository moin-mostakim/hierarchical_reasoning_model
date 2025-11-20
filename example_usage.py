"""
Comprehensive example usage script for HRM.
This demonstrates training, evaluation, logging, and visualization.
"""

import os
import sys
# Workaround for PyTorch circular import issue - set before any torch imports
os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['PYTORCH_DISABLE_COMPILE'] = '1'

# Try to disable dynamo compilation
try:
    import torch
    if hasattr(torch, '_dynamo'):
        torch._dynamo.config.disable = True
except:
    pass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

from hrm.model import HRM
from data.sudoku_dataset import SudokuDataset
from data.pathfinding_dataset import PathFindingDataset
from data.arc_dataset import ARCDataset
from train.trainer import Trainer
from train.losses import get_loss_function
from eval.metrics import get_metrics
from eval.visualize import (
    visualize_sudoku_results,
    visualize_pathfinding_results,
    visualize_arc_results,
    sequence_to_sudoku_grid,
    sequence_to_arc_grid,
    extract_path_from_sequence
)
from utils.helpers import get_device, count_parameters, set_seed, save_checkpoint
from utils.logger import setup_logger
from utils.simple_optimizer import SimpleAdam, SimpleSGD


def train_and_evaluate(task_type='sudoku', num_samples=100, num_epochs=5, visualize=True):
    """
    Train and evaluate HRM on a specific task.
    
    Args:
        task_type: 'sudoku', 'pathfinding', or 'arc'
        num_samples: Number of training samples
        num_epochs: Number of training epochs
        visualize: Whether to generate visualizations
    """
    # Set seed for reproducibility
    set_seed(42)
    
    # Setup logger
    logger = setup_logger(f'example_{task_type}', 'logs')
    logger.info(f"Starting example training and evaluation for {task_type}")
    
    # Get device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Create dataset
    logger.info(f"Creating {task_type} dataset with {num_samples} samples...")
    if task_type == 'sudoku':
        dataset = SudokuDataset(num_samples=num_samples, difficulty='easy', grid_size=9)
        grid_size = 9
    elif task_type == 'pathfinding':
        dataset = PathFindingDataset(num_samples=num_samples, grid_size=15, complexity=0.6, density=0.6)
        grid_size = 15
    elif task_type == 'arc':
        dataset = ARCDataset(split='train', max_size=20, use_synthetic=True)
        grid_size = 20
    else:
        raise ValueError(f"Unknown task type: {task_type}")
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    
    # Create model (smaller for quick demo)
    logger.info("Creating HRM model...")
    model = HRM(
        input_dim=3,
        hidden_dim=256,  # Smaller for faster training
        num_high_layers=1,
        num_low_layers=1,
        output_dim=3,
        dropout=0.1,
        task_type='sequence'
    )
    
    num_params = count_parameters(model)
    logger.info(f"Model parameters: {num_params:,}")
    
    model.to(device)
    
    # Create optimizer (using manual implementation to avoid PyTorch circular import issue)
    logger.info("Creating optimizer (using workaround for PyTorch issues)...")
    try:
        # Try PyTorch optimizer first
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        logger.info("Using PyTorch Adam optimizer")
    except (AttributeError, ImportError, RuntimeError) as e:
        # Fallback to manual optimizer implementation
        logger.warning(f"PyTorch optimizer failed ({type(e).__name__}), using manual SimpleAdam")
        optimizer = SimpleAdam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        task_type=task_type,
        device=device,
        log_dir='logs',
        checkpoint_dir='checkpoints'
    )
    
    # Train
    logger.info(f"Training for {num_epochs} epochs...")
    trainer.train(num_epochs=num_epochs, save_every=num_epochs, save_best=True)
    
    # Evaluate
    logger.info("Evaluating model...")
    model.eval()
    all_predictions = []
    all_targets = []
    all_batch_data = []
    
    metrics_fn = get_metrics(task_type)
    
    with torch.no_grad():
        for batch in val_loader:
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            
            outputs = model(inputs)
            
            all_predictions.append(outputs.cpu())
            all_targets.append(targets.cpu())
            all_batch_data.append(batch)
    
    # Concatenate results
    predictions = torch.cat(all_predictions, dim=0)
    targets = torch.cat(all_targets, dim=0)
    
    # Compute metrics
    if task_type == 'pathfinding':
        paths = []
        for batch in all_batch_data:
            batch_paths = batch['path']
            if isinstance(batch_paths, list):
                paths.extend(batch_paths)
            else:
                paths.append(batch_paths)
        metrics = metrics_fn(predictions, targets, paths)
    else:
        metrics = metrics_fn(predictions, targets)
    
    # Log metrics
    logger.info("Evaluation Results:")
    for key, value in metrics.items():
        logger.info(f"  {key}: {value:.4f}")
    
    # Visualize results
    if visualize:
        logger.info("Generating visualizations...")
        visualize_dir = Path('visualizations')
        visualize_dir.mkdir(exist_ok=True)
        
        num_examples = min(5, len(predictions))
        
        if task_type == 'sudoku':
            puzzles = []
            solutions = []
            idx = 0
            for batch in all_batch_data:
                if idx >= num_examples:
                    break
                batch_size = len(batch['puzzle'])
                for i in range(batch_size):
                    if idx >= num_examples:
                        break
                    puzzles.append(batch['puzzle'][i])
                    solutions.append(batch['solution'][i])
                    idx += 1
            
            visualize_sudoku_results(
                predictions[:num_examples],
                targets[:num_examples],
                puzzles[:num_examples],
                solutions[:num_examples],
                num_examples=min(num_examples, len(puzzles)),
                save_path=str(visualize_dir / f'{task_type}_results.png')
            )
            logger.info(f"Saved visualization to {visualize_dir / f'{task_type}_results.png'}")
            
        elif task_type == 'pathfinding':
            mazes = []
            paths_list = []
            idx = 0
            for batch in all_batch_data:
                if idx >= num_examples:
                    break
                batch_size = len(batch['maze'])
                for i in range(batch_size):
                    if idx >= num_examples:
                        break
                    mazes.append(batch['maze'][i])
                    paths_list.append(batch['path'][i])
                    idx += 1
            
            visualize_pathfinding_results(
                predictions[:num_examples],
                targets[:num_examples],
                mazes[:num_examples],
                paths_list[:num_examples],
                num_examples=min(num_examples, len(mazes)),
                save_path=str(visualize_dir / f'{task_type}_results.png')
            )
            logger.info(f"Saved visualization to {visualize_dir / f'{task_type}_results.png'}")
            
        elif task_type == 'arc':
            visualize_arc_results(
                predictions[:num_examples],
                targets[:num_examples],
                num_examples=num_examples,
                save_path=str(visualize_dir / f'{task_type}_results.png')
            )
            logger.info(f"Saved visualization to {visualize_dir / f'{task_type}_results.png'}")
    
    logger.info(f"Example completed for {task_type}!")
    return metrics


def quick_inference_example():
    """Quick inference example without training."""
    logger = setup_logger('inference_example', 'logs')
    logger.info("Running quick inference example...")
    
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Create model
    model = HRM(
        input_dim=3,
        hidden_dim=256,
        num_high_layers=1,
        num_low_layers=1,
        output_dim=3,
        dropout=0.1,
        task_type='sequence'
    )
    
    logger.info(f"Model parameters: {count_parameters(model):,}")
    model.to(device)
    model.eval()
    
    # Create dummy input (batch_size=2, seq_len=81 for 9x9 grid)
    batch_size = 2
    seq_len = 81  # 9x9 = 81 cells
    input_dim = 3
    
    dummy_input = torch.randn(batch_size, seq_len, input_dim).to(device)
    
    logger.info(f"Input shape: {dummy_input.shape}")
    
    # Forward pass
    with torch.no_grad():
        output = model(dummy_input)
        logger.info(f"Output shape: {output.shape}")
    
    logger.info("Inference example completed!")


def main():
    parser = argparse.ArgumentParser(description='HRM Example Usage')
    parser.add_argument('--task', type=str, choices=['sudoku', 'pathfinding', 'arc', 'all', 'inference'],
                       default='sudoku', help='Task to run')
    parser.add_argument('--samples', type=int, default=100, help='Number of training samples')
    parser.add_argument('--epochs', type=int, default=5, help='Number of training epochs')
    parser.add_argument('--no-viz', action='store_true', help='Disable visualization')
    
    args = parser.parse_args()
    
    if args.task == 'inference':
        quick_inference_example()
    elif args.task == 'all':
        print("Running examples for all tasks...")
        for task in ['sudoku', 'pathfinding', 'arc']:
            print(f"\n{'='*60}")
            print(f"Running {task} example...")
            print(f"{'='*60}\n")
            train_and_evaluate(
                task_type=task,
                num_samples=args.samples,
                num_epochs=args.epochs,
                visualize=not args.no_viz
            )
    else:
        train_and_evaluate(
            task_type=args.task,
            num_samples=args.samples,
            num_epochs=args.epochs,
            visualize=not args.no_viz
        )


if __name__ == '__main__':
    main()
