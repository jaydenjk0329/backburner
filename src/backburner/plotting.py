"""One plotting style for every notebook.

Colors are bound to *meaning*, not to the order series happen to be drawn in,
so "random forest" or "test set" is the same color in every figure of every
notebook. The hues come from the Okabe-Ito palette, which stays
distinguishable under the common forms of color-vision deficiency.

Usage
-----
>>> from backburner.plotting import use_style, model_color, ROLE_COLORS
>>> use_style()
>>> model_color("Random forest")
'#56B4E9'
"""

from __future__ import annotations

import matplotlib as mpl

__all__ = [
    "CATEGORICAL",
    "MODEL_COLORS",
    "ROLE_COLORS",
    "model_color",
    "role_color",
    "use_style",
]

#: Okabe-Ito hues, for categories that have no fixed meaning across figures.
CATEGORICAL: list[str] = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#333333",  # near black
]

#: One color per model family, shared by all notebooks.
MODEL_COLORS: dict[str, str] = {
    "Baseline": "#8C8C8C",
    "Linear regression": "#0072B2",
    "Logistic regression": "#0072B2",
    "KNN": "#E69F00",
    "Decision tree": "#009E73",
    "Random forest": "#56B4E9",
    "AdaBoost": "#D55E00",
    "Gradient boosting": "#CC79A7",
    "Neural network": "#333333",
}

#: One color per recurring role, shared by all notebooks.
ROLE_COLORS: dict[str, str] = {
    "train": "#8C8C8C",
    "valid": "#E69F00",
    "test": "#0072B2",
    "actual": "#333333",
    "predicted": "#0072B2",
    "reference": "#D55E00",  # trusted-library result or ideal line
    "rises": "#D55E00",  # fare went up: waiting cost money
    "not_rises": "#56B4E9",  # fare flat or down: waiting was free
    "noise": "#BBBBBB",  # DBSCAN noise points
    "neutral": "#8C8C8C",
}


def model_color(name: str) -> str:
    """Return the fixed color of a model family.

    Parameters
    ----------
    name : str
        A key of :data:`MODEL_COLORS`, for example ``"Random forest"``.

    Returns
    -------
    str
        Hex color.

    Raises
    ------
    KeyError
        If the name is unknown, listing the valid names.
    """
    try:
        return MODEL_COLORS[name]
    except KeyError:
        raise KeyError(
            f"Unknown model {name!r}. Known models: {sorted(MODEL_COLORS)}."
        ) from None


def role_color(name: str) -> str:
    """Return the fixed color of a recurring role such as ``"test"``.

    Parameters
    ----------
    name : str
        A key of :data:`ROLE_COLORS`.

    Returns
    -------
    str
        Hex color.

    Raises
    ------
    KeyError
        If the name is unknown, listing the valid names.
    """
    try:
        return ROLE_COLORS[name]
    except KeyError:
        raise KeyError(
            f"Unknown role {name!r}. Known roles: {sorted(ROLE_COLORS)}."
        ) from None


def use_style() -> None:
    """Apply the shared Matplotlib defaults.

    Modest figure size so text stays legible when the notebook is rendered on
    GitHub, constrained layout so labels are never clipped, a light grid, and
    the categorical cycle above for series without a fixed role.
    """
    mpl.rcParams.update(
        {
            "figure.figsize": (7.0, 4.2),
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "figure.constrained_layout.use": True,
            "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.6,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "lines.linewidth": 1.8,
            "font.size": 10,
        }
    )
