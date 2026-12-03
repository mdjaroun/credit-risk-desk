"""Single source of truth for colours, shared by the Streamlit app and every figure.

Keep in sync with ``.streamlit/config.toml`` (Streamlit reads its own copy of the base colours).
"""

from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap

PRIMARY = "#1A56DB"   # bank blue
NAVY = "#0A2342"
SKY = "#8FB4FF"
BG = "#F4F7FB"
CARD = "#FFFFFF"
TEXT = "#0B1F3A"
MUTED = "#5B6B82"
GRID = "#DCE4F0"

GOOD = "#157A52"
WARN = "#B7790A"
BAD = "#C23B3B"

ACTION_COLORS = {"approve": GOOD, "review": WARN, "decline": BAD}
MODEL_PALETTE = [PRIMARY, NAVY, SKY, "#5B6B82", "#7AA2F7"]
SEQUENTIAL = LinearSegmentedColormap.from_list("credit_seq", ["#FFFFFF", "#CFE0FF", PRIMARY])


def apply_matplotlib_style(background: str = "#FFFFFF") -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": background, "axes.facecolor": background, "savefig.facecolor": background,
        "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
        "axes.titleweight": "bold", "axes.titlesize": 11,
    })
