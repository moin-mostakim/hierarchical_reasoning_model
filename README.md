# Hierarchical Reasoning Model (HRM)

A PyTorch implementation of the Hierarchical Reasoning Model (HRM) as described in the paper "Hierarchical Reasoning Model" (arXiv:2506.21734).

## Overview

The Hierarchical Reasoning Model (HRM) is a novel recurrent architecture inspired by hierarchical and multi-timescale processing in the human brain. It consists of two interdependent recurrent modules:

- **High-level module**: Handles slow, abstract planning and decision-making
- **Low-level module**: Manages rapid, detailed computations and execution

HRM executes sequential reasoning tasks in a single forward pass without explicit supervision of intermediate processes, achieving exceptional performance on complex reasoning tasks with only 27 million parameters and minimal training data.

## Features

- Full implementation of HRM architecture with high-level and low-level modules
- Support for three reasoning tasks:
  - **Sudoku**: Complex Sudoku puzzle solving
  - **Path Finding**: Optimal path finding in large mazes
  - **ARC**: Abstraction and Reasoning Corpus tasks
- Training and evaluation scripts
- Configuration-driven training
- Comprehensive logging and checkpointing

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd "Hierarchical Reasoning"
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
Hierarchical Reasoning/
├── hrm/                    # Core HRM model
│   ├── model.py           # Main HRM model
│   ├── high_level_module.py
│   ├── low_level_module.py
│   └── integration.py
├── data/                   # Data modules
│   ├── sudoku_dataset.py
│   ├── pathfinding_dataset.py
│   └── arc_dataset.py
├── train/                  # Training scripts
│   ├── train.py
│   ├── trainer.py
│   └── losses.py
├── eval/                   # Evaluation scripts
│   ├── evaluate.py
│   ├── metrics.py
│   └── visualize.py
├── utils/                  # Utilities
│   ├── config.py
│   ├── logger.py
│   └── helpers.py
├── configs/                # Configuration files
│   ├── train_config.yaml
│   └── model_config.yaml
└── requirements.txt
```

## Usage

### Quick Start Example

Run the comprehensive example script that demonstrates training, evaluation, logging, and visualization:

```bash
# Run example for Sudoku (quick demo with 100 samples, 5 epochs)
python example_usage.py --task sudoku --samples 100 --epochs 5

# Run example for Path Finding
python example_usage.py --task pathfinding --samples 100 --epochs 5

# Run example for ARC
python example_usage.py --task arc --samples 100 --epochs 5

# Run all tasks
python example_usage.py --task all --samples 100 --epochs 5

# Quick inference example (no training)
python example_usage.py --task inference
```

This will:
- Train a small model on a subset of data
- Evaluate the model and compute metrics
- Generate detailed logs in the `logs/` directory
- Create visualizations in the `visualizations/` directory
- Save model checkpoints in the `checkpoints/` directory

### Training

Train the model on a specific task:

```bash
python train/train.py --config configs/train_config.yaml --task sudoku
python train/train.py --config configs/train_config.yaml --task pathfinding
python train/train.py --config configs/train_config.yaml --task arc
```

Options:
- `--config`: Path to configuration file
- `--task`: Task type (`sudoku`, `pathfinding`, or `arc`)
- `--seed`: Random seed (default: 42)
- `--resume`: Path to checkpoint to resume from (optional)

### Evaluation

Evaluate a trained model:

```bash
python eval/evaluate.py --config configs/train_config.yaml --checkpoint checkpoints/best_model_sudoku.pth --task sudoku --output results.json
```

Options:
- `--config`: Path to configuration file
- `--checkpoint`: Path to model checkpoint
- `--task`: Task type
- `--output`: Output file for results (default: results.json)
- `--seed`: Random seed (default: 42)

## Configuration

Edit `configs/train_config.yaml` to customize:

- Model architecture (hidden dimensions, number of layers, dropout)
- Training parameters (batch size, learning rate, number of epochs)
- Task-specific settings (grid sizes, difficulty levels, etc.)

## Model Architecture

The HRM consists of:

1. **Input Embedding**: Projects input features to hidden dimension
2. **High-Level Module**: LSTM-based module with attention for abstract planning
3. **Low-Level Module**: LSTM-based module with gating for detailed computations
4. **Integration Layer**: Cross-attention mechanism connecting both modules
5. **Output Layer**: Generates final predictions

The model processes sequences step-by-step, with the high-level module providing abstract plans that guide the low-level module's detailed computations.

## Tasks

### Sudoku
- Generates Sudoku puzzles of varying difficulty
- Trains model to solve puzzles from partial grids
- Evaluates accuracy at both element and grid levels

### Path Finding
- Generates random mazes with optimal paths
- Trains model to find optimal paths from start to end
- Evaluates path completeness and accuracy

### ARC (Abstraction and Reasoning Corpus)
- Loads ARC dataset or generates synthetic ARC-like tasks
- Trains model on pattern recognition and transformation tasks
- Evaluates grid accuracy and element-level performance

## Results

According to the paper, HRM achieves:
- Nearly perfect performance on complex Sudoku puzzles
- Optimal path finding in large mazes
- Competitive performance on ARC benchmark compared to much larger models

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{wang2025hierarchical,
  title={Hierarchical Reasoning Model},
  author={Wang, Guan and Li, Jin and Sun, Yuhao and others},
  journal={arXiv preprint arXiv:2506.21734},
  year={2025}
}
```

## License

This implementation is provided for research purposes. Please refer to the original paper for details on the model architecture and training procedures.

## Notes

- The implementation includes synthetic data generators for all tasks, so you can start training immediately without external datasets
- For ARC, set `use_synthetic: false` in the config and provide the ARC dataset directory to use the real dataset
- Model parameters can be adjusted in the configuration to target ~27M parameters as in the paper
- Training is optimized for GPU but will fall back to CPU if CUDA is not available

