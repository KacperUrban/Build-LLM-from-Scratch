from fastapi import logger
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import torch

import logging
import sys

def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(
    epochs_seen, val_losses, linestyle="-.", label="Validation loss"
    )
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")
    fig.tight_layout()
    plt.show()

def softmax_with_temperature(logits, temperature):
    scaled_probas = logits / temperature
    return torch.softmax(scaled_probas, dim=-1)

def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, "
        "Right: {right.shape}"
        )
    return torch.nn.Parameter(torch.tensor(right))


def setup_logging(rank=0, log_file=None, level=logging.INFO):
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level if rank == 0 else logging.WARNING,  # pozostałe rank'i tylko ostrzeżenia
        format=f"%(asctime)s [rank {rank}] %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,  # w Jupyterze/Kaggle root logger ma już handler i bez tego basicConfig nic nie zrobi
    )


def safe_call(label, fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception:
        logger.exception("cleanup step failed: %s", label)
        return None