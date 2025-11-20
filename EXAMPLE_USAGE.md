# Example Usage Guide

This guide explains how to use the comprehensive example script that demonstrates training, evaluation, logging, and visualization for the Hierarchical Reasoning Model (HRM).

## Quick Start

Run the example script with default settings:

```bash
python example_usage.py --task sudoku
```

This will:
1. Train a small HRM model on 100 Sudoku puzzles for 5 epochs
2. Evaluate the model and compute metrics
3. Generate detailed logs in `logs/` directory
4. Create visualizations in `visualizations/` directory
5. Save model checkpoints in `checkpoints/` directory

## Command Line Options

```bash
python example_usage.py [OPTIONS]
```

### Options:

- `--task`: Task to run
  - `sudoku`: Sudoku puzzle solving
  - `pathfinding`: Path finding in mazes
  - `arc`: ARC (Abstraction and Reasoning Corpus) tasks
  - `all`: Run all three tasks sequentially
  - `inference`: Quick inference example (no training)

- `--samples`: Number of training samples (default: 100)
  - Smaller numbers = faster training (good for testing)
  - Larger numbers = better results (use 1000+ for real training)

- `--epochs`: Number of training epochs (default: 5)
  - More epochs = better results but longer training time

- `--no-viz`: Disable visualization generation

## Examples

### Quick Test (Fast)
```bash
# Quick test with minimal data
python example_usage.py --task sudoku --samples 50 --epochs 3
```

### Full Demo
```bash
# Full demo with all tasks
python example_usage.py --task all --samples 100 --epochs 10
```

### Inference Only
```bash
# Just test model inference without training
python example_usage.py --task inference
```

### Path Finding with Visualization
```bash
# Train and visualize path finding results
python example_usage.py --task pathfinding --samples 100 --epochs 5
```

## Output Files

After running the example, you'll find:

### Logs (`logs/` directory)
- `example_<task>_YYYYMMDD_HHMMSS.log`: Detailed training and evaluation logs
- Contains:
  - Model architecture information
  - Training progress
  - Loss values
  - Evaluation metrics

### Visualizations (`visualizations/` directory)
- `<task>_results.png`: Visualization of model predictions vs targets
  - **Sudoku**: Shows puzzle, prediction, and solution side-by-side
  - **Path Finding**: Shows maze, predicted path, and optimal path
  - **ARC**: Shows predicted grid and target grid

### Checkpoints (`checkpoints/` directory)
- `best_model_<task>.pth`: Best model checkpoint (lowest validation loss)
- `checkpoint_epoch_<N>_<task>.pth`: Periodic checkpoints

## Understanding the Output

### Logs
The log files contain:
- **Model Info**: Number of parameters, architecture details
- **Training Progress**: Loss values for each epoch
- **Evaluation Metrics**:
  - **Sudoku**: Element accuracy, Grid accuracy
  - **Path Finding**: Element accuracy, Path completeness
  - **ARC**: Element accuracy, Grid accuracy

### Visualizations
The visualization images show:
- **Left column**: Input (puzzle/maze/input grid)
- **Middle column**: Model prediction
- **Right column**: Target/ground truth

Compare predictions with targets to see how well the model is performing.

## Tips

1. **Start Small**: Use `--samples 50 --epochs 3` for quick testing
2. **Check Logs**: Review log files to understand training progress
3. **Inspect Visualizations**: Look at the generated images to see model performance
4. **Adjust Parameters**: Modify `configs/train_config.yaml` for different model sizes

## Troubleshooting

### Out of Memory
- Reduce `--samples` or `--epochs`
- Reduce batch size in the code (change `batch_size=8` to `batch_size=4`)

### Slow Training
- Reduce `--samples` for testing
- Use `--task inference` to skip training
- Reduce model size (change `hidden_dim=256` to `hidden_dim=128` in example_usage.py)

### No Visualizations
- Check that matplotlib is installed: `pip install matplotlib`
- Ensure `visualizations/` directory is writable
- Try running with `--no-viz` to skip visualization if there are display issues

## Next Steps

After running the example:
1. Review the logs to understand model performance
2. Check visualizations to see prediction quality
3. Try training with more samples: `--samples 1000 --epochs 50`
4. Use the full training script for production training:
   ```bash
   python train/train.py --config configs/train_config.yaml --task sudoku
   ```

