"""
Main evaluation script for HRM.
"""

import argparse
import torch
from torch.utils.data import DataLoader
import json
from pathlib import Path

from hrm.model import HRM
from data.sudoku_dataset import SudokuDataset
from data.pathfinding_dataset import PathFindingDataset
from data.arc_dataset import ARCDataset
from eval.metrics import get_metrics
from utils.config import load_config
from utils.helpers import load_checkpoint, get_device, set_seed
from utils.logger import setup_logger
from tqdm import tqdm


def get_dataset(task_type: str, config: dict, split='test'):
    """Get dataset for specified task."""
    if task_type == 'sudoku':
        return SudokuDataset(
            num_samples=config.get('num_samples', 100),
            difficulty=config.get('difficulty', 'medium'),
            grid_size=config.get('grid_size', 9)
        )
    elif task_type == 'pathfinding':
        return PathFindingDataset(
            num_samples=config.get('num_samples', 100),
            grid_size=config.get('grid_size', 20),
            complexity=config.get('complexity', 0.75),
            density=config.get('density', 0.75)
        )
    elif task_type == 'arc':
        return ARCDataset(
            data_dir=config.get('data_dir'),
            split=split,
            max_size=config.get('max_size', 30),
            use_synthetic=config.get('use_synthetic', True)
        )
    else:
        raise ValueError(f"Unknown task type: {task_type}")


def evaluate_model(model, data_loader, task_type, device):
    """Evaluate model on dataset."""
    model.eval()
    all_predictions = []
    all_targets = []
    all_batch_data = []
    
    metrics_fn = get_metrics(task_type)
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            
            outputs = model(inputs)
            
            all_predictions.append(outputs.cpu())
            all_targets.append(targets.cpu())
            all_batch_data.append(batch)
    
    # Concatenate all predictions and targets
    predictions = torch.cat(all_predictions, dim=0)
    targets = torch.cat(all_targets, dim=0)
    
    # Compute metrics
    if task_type == 'pathfinding':
        paths = [batch['path'] for batch in all_batch_data]
        metrics = metrics_fn(predictions, targets, paths)
    else:
        metrics = metrics_fn(predictions, targets)
    
    return metrics, predictions, targets, all_batch_data


def main():
    parser = argparse.ArgumentParser(description='Evaluate HRM model')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to configuration file')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--task', type=str, choices=['sudoku', 'pathfinding', 'arc'],
                       required=True, help='Task type')
    parser.add_argument('--output', type=str, default='results.json',
                       help='Output file for results')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Load configuration
    config = load_config(args.config)
    task_config = config.get('tasks', {}).get(args.task, {})
    model_config = config.get('model', {})
    
    # Setup logger
    logger = setup_logger('evaluate', config.get('log_dir', 'logs'))
    logger.info(f"Evaluating HRM on {args.task} task")
    
    # Get device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Create dataset
    logger.info("Loading test dataset...")
    test_dataset = get_dataset(args.task, task_config, split='test')
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.get('evaluation', {}).get('batch_size', 32),
        shuffle=False,
        num_workers=config.get('evaluation', {}).get('num_workers', 4)
    )
    
    # Create model
    logger.info("Creating model...")
    input_dim = 3
    output_dim = 3
    
    model = HRM(
        input_dim=input_dim,
        hidden_dim=model_config.get('hidden_dim', 512),
        num_high_layers=model_config.get('num_high_layers', 2),
        num_low_layers=model_config.get('num_low_layers', 2),
        output_dim=output_dim,
        dropout=model_config.get('dropout', 0.1),
        task_type='sequence'
    )
    
    # Load checkpoint
    logger.info(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = load_checkpoint(args.checkpoint, model, device=device)
    logger.info(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Evaluate
    logger.info("Starting evaluation...")
    metrics, predictions, targets, batch_data = evaluate_model(
        model, test_loader, args.task, device
    )
    
    # Print results
    logger.info("Evaluation Results:")
    for key, value in metrics.items():
        logger.info(f"  {key}: {value:.4f}")
    
    # Save results
    results = {
        'task': args.task,
        'checkpoint': args.checkpoint,
        'metrics': metrics,
        'config': config
    }
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Results saved to {output_path}")


if __name__ == '__main__':
    main()

