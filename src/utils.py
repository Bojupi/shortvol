import random

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def random_seed(seed: int = 42):
    """
    Set environment random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def plot_record(record: dict):
    """
    Plot the cumulative value and drawdown of a short straddle strategy.
    """
    ret = pd.DataFrame.from_dict({k: v["ret"] for k, v in record.items()}, orient="index", columns=["ret"])["ret"]
    value = (1 + ret).cumprod()
    drawdown = (value / value.cummax() - 1) * 100
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 4.5), sharex=True, gridspec_kw={'height_ratios': [3, 1]})

    cagr = value.iloc[-1] ** (252 / len(value)) - 1
    sharpe = ret.mean() / ret.std() * np.sqrt(252)

    ax1.plot(value.index, value, color="black", linewidth=1.5, label=f"CAGR: {(cagr * 100).round(2)}% | Sharpe: {sharpe.round(2)}")
    ax1.fill_between(value.index, value, 1, color="gray", alpha=0.0618)
    ax1.axhline(y=1, color="black", linestyle="--", linewidth=1)
    ax1.set_ylabel("Cumulative Value")
    ax1.set_title(f"Short Straddle Strategy (From {value.index[0].strftime('%Y-%m-%d')} to {value.index[-1].strftime('%Y-%m-%d')})")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.318)

    ax2.fill_between(value.index, drawdown, 0, facecolor="none", edgecolor="black", hatch="//////////")
    ax2.axhline(y=-10, color="tab:red", linestyle="--", linewidth=1)
    ax2.set_ylabel("Drawdown (%) ")
    ax2.set_xlabel("Date")
    ax2.set_ylim(None, 0)
    ax2.grid(alpha=0.318)

    plt.tight_layout()
    plt.show()
