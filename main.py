import os
import sys

import hydra
import torch

import src.jepa as jepa
import src.module as module

torch.set_float32_matmul_precision("high")

# Compatibility for loading checkpoints saved with older codebase structure
sys.modules["jepa"] = jepa
sys.modules["module"] = module


def dispatch(cfg):
    """Run the task selected by ``cfg.task``.

    Shared entry point used by both the Hydra CLI (`run`) and programmatic
    launchers, so those runs execute the exact same code path
    as local ones.
    """
    if not getattr(cfg, "task", None):
        print("Please specify a task using +task=<task>")
        print("Available tasks are:")
        print(" - train")
        print(" - eval")
        exit(0)

    if cfg.task == "train":
        import src.train as train

        train.run(cfg)

    elif cfg.task == "train_decoder":
        import src.train_decoder as train_decoder

        train_decoder.run(cfg)

    elif cfg.task == "eval":
        import src.eval as eval

        eval.run(cfg)

    else:
        print("Task no found")


def compose_config(overrides: list[str] | None = None):
    """Build the Hydra config from a list of overrides without the CLI.

    Mirrors the `@hydra.main` decorator on `run` so callers outside the CLI
    (e.g. a custom launcher) get an identically-composed config. Accepts the
    same override strings as the CLI, e.g. ``["+task=train", "run_name=foo"]``.

    Uses an absolute config dir (resolved next to this file) so it works
    regardless of the caller's working directory.
    """
    config_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config")
    with hydra.initialize_config_dir(version_base=None, config_dir=config_dir):
        return hydra.compose(config_name="lewm", overrides=list(overrides or []))


@hydra.main(version_base=None, config_path="./config", config_name="lewm")
def run(cfg):
    dispatch(cfg)


if __name__ == "__main__":
    run()
