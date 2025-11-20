"""
Main training script for HRM.
"""

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

from hrm.model import HRM
from data.sudoku_dataset import SudokuDataset
from data.pathfinding_dataset import PathFindingDataset
from data.arc_dataset import ARCDataset
from train.trainer import Trainer
from utils.config import load_config
from utils.helpers import set_seed, get_device, count_parameters
from utils.logger import setup_logger


def get_dataset(task_type: str, config: dict):
    """Get dataset for specified task."""
    if task_type == 'sudoku':
        return SudokuDataset(
            num_samples=config.get('num_samples', 1000),
            difficulty=config.get('difficulty', 'medium'),
            grid_size=config.get('grid_size', 9)
        )
    elif task_type == 'pathfinding':
        return PathFindingDataset(
            num_samples=config.get('num_samples', 1000),
            grid_size=config.get('grid_size', 20),
            complexity=config.get('complexity', 0.75),
            density=config.get('density', 0.75)
        )
    elif task_type == 'arc':
        return ARCDataset(
            data_dir=config.get('data_dir'),
            split='train',
            max_size=config.get('max_size', 30),
            use_synthetic=config.get('use_synthetic', True)
        )
    else:
        raise ValueError(f"Unknown task type: {task_type}")


def main():
    parser = argparse.ArgumentParser(description='Train HRM model')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to configuration file')
    parser.add_argument('--task', type=str, choices=['sudoku', 'pathfinding', 'arc'],
                       required=True, help='Task type')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Load configuration
    config = load_config(args.config)
    task_config = config.get('tasks', {}).get(args.task, {})
    model_config = config.get('model', {})
    train_config = config.get('training', {})
    
    # Setup logger
    logger = setup_logger('train', config.get('log_dir', 'logs'))
    logger.info(f"Training HRM on {args.task} task")
    logger.info(f"Configuration: {config}")
    
    # Get device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Create dataset
    logger.info("Loading dataset...")
    dataset = get_dataset(args.task, task_config)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config.get('batch_size', 32),
        shuffle=True,
        num_workers=train_config.get('num_workers', 4),
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config.get('batch_size', 32),
        shuffle=False,
        num_workers=train_config.get('num_workers', 4),
        pin_memory=True
    )
    
    # Create model
    logger.info("Creating model...")
    input_dim = 3  # [row, col, value] for all tasks
    output_dim = 3  # Same format for output
    
    model = HRM(
        input_dim=input_dim,
        hidden_dim=model_config.get('hidden_dim', 512),
        num_high_layers=model_config.get('num_high_layers', 2),
        num_low_layers=model_config.get('num_low_layers', 2),
        output_dim=output_dim,
        dropout=model_config.get('dropout', 0.1),
        task_type='sequence'
    )
    
    logger.info(f"Model parameters: {count_parameters(model):,}")
    
    # Create optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_config.get('learning_rate', 1e-4),
        weight_decay=train_config.get('weight_decay', 1e-5)
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint.get('epoch', 0) + 1
    else:
        start_epoch = 0
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        task_type=args.task,
        device=device,
        log_dir=config.get('log_dir', 'logs'),
        checkpoint_dir=config.get('checkpoint_dir', 'checkpoints')
    )
    
    # Train
    trainer.train(
        num_epochs=train_config.get('num_epochs', 100),
        save_every=train_config.get('save_every', 10),
        save_best=train_config.get('save_best', True)
    )
    
    logger.info("Training completed successfully")


if __name__ == '__main__':
    main()

