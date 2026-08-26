import argparse

import hydra
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from pipe_material.evaluating.evaluator import evaluate
from pipe_material.training.trainer import train


def _compose_config(config_name: str) -> DictConfig:
    """Compose a Hydra configuration."""
    with initialize_config_dir(
        version_base=None,
        config_dir="/nfs/home/catalano/core-pipe-material-classification/conf",
    ):
        return compose(config_name=config_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="pipe-material CLI")

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("train")
    subparsers.add_parser("evaluate")

    args = parser.parse_args()

    if args.command == "train":
        cfg = _compose_config("train")
        train(cfg)

    elif args.command == "evaluate":
        cfg = _compose_config("evaluate")
        evaluate(cfg)


if __name__ == "__main__":
    main()
