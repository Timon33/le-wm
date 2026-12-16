# Agent Guidelines for LeWorldModel (LeWM)

This document provides essential information for AI agents working on the LeWorldModel codebase.

## Project Overview
LeWorldModel (LeWM) is a Joint-Embedding Predictive Architecture (JEPA) for learning world models from pixels. It focuses on stability and simplicity, using only next-embedding prediction loss and Gaussian latent regularization.

## Tech Stack
- **Language:** Python >= 3.10
- **Package Manager:** `uv`
- **Deep Learning:** PyTorch, PyTorch Lightning
- **Configuration:** Hydra (OmegaConf)
- **Monitoring:** Weights & Biases (WandB)
- **Environment/Planning:** `stable-worldmodel`, `stable-pretraining`
- **Type Checking:** `basedpyright`

## Setup and Commands
### Environment Setup
```bash
uv venv --python=3.10
source .venv/bin/activate
uv pip install -e .
uv pip install stable-worldmodel[train,env]
```

### Running Tasks
The project uses a unified entry point `main.py` which leverages Hydra.
- **Training:** `python main.py +task=train`
- **Evaluation:** `python main.py +task=eval`

### Linting
The project uses `basedpyright` for type checking and linting.
```bash
# Run type checking
basedpyright
```

### Testing
Unit tests live in `tests/` and run with `pytest` (`uv pip install -e '.[test]'`, then `pytest tests`).

## Code Style Guidelines

### Naming Conventions
- **Classes:** `PascalCase` (e.g., `JEPA`, `ModelSaveCheckpointCallBack`)
- **Functions & Variables:** `snake_case` (e.g., `initialize_world_model`, `ctx_len`)
- **Private Methods:** Prefix with underscore (e.g., `_dump_model`)
- **Config Keys:** Typically `snake_case` in YAML files.

### Imports
Follow this order, separated by a blank line:
1. Standard library imports.
2. Third-party library imports (e.g., `torch`, `lightning`, `hydra`).
3. Local `src` imports (e.g., `from src.jepa import JEPA`).

### Typing
- Use Python type hints for all function signatures.
- Prefer `list[T]` and `dict[K, V]` over `List[T]` and `Dict[K, V]`.
- Basedpyright is used to enforce standard type checking.

### Configuration (Hydra)
- All hyperparameters should be managed via Hydra configs in `config/`.
- Access configs via `cfg.key` or `cfg['key']`.
- Use `omegaconf.open_dict(cfg)` when you need to modify the config at runtime.

### Error Handling
- Use `try...except` blocks for operations that might fail (e.g., file I/O, model saving).
- Provide informative error messages.

### Documentation
- Use docstrings for classes and complex functions.
- Comments should explain *why* something is done, not *what*.

## Data and Checkpoints
- **Data Location:** Datasets (`.h5` files) are stored in `$STABLEWM_HOME`.
- **Checkpoints:** Model checkpoints are saved as `<name>_object.ckpt` (serialized object) and `<name>_weight.ckpt` (state dict).
- **Programmatic launch:** `main.compose_config(overrides)` + `main.dispatch(cfg)` run exactly the same code path as the CLI, for use from custom launchers.

## Implementation Details
- **JEPA Architecture:** Located in `src/jepa.py`. It includes `encode`, `predict`, and `rollout` methods.
- **Modules:** Common building blocks (MLP, Predictor, etc.) are in `src/module.py`.
- **Training Logic:** Handled by PyTorch Lightning in `src/train.py`.
- **Compatibility:** `main.py` includes a hack to support loading checkpoints saved with an older codebase structure by mapping `sys.modules`.

## Useful Agent Tools
- Use `grep` and `glob` to find relevant code patterns.
- Always check the corresponding Hydra config in `config/` when modifying model or training logic.
- If working with the stable world model library, consult the documentation: https://galilai-group.github.io/stable-worldmodel/
