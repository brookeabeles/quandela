"""Compatibility entrypoint for LR scaling training CLI."""

from __future__ import annotations

from phasecraft.experiments.lr_scaling.train_lr_notebook_protocol import main

__all__ = ["main"]


if __name__ == "__main__":
    main()
