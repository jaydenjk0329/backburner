"""Loaders for the two public text tables (web pages and news headlines)."""

from __future__ import annotations

import pandas as pd

from backburner.datasets._paths import processed_path

__all__ = ["load_news_headlines", "load_website_pages"]


def load_website_pages() -> pd.DataFrame:
    """Load the labeled website table.

    Returns
    -------
    pandas.DataFrame
        Columns ``url``, ``text`` (cleaned page text, first 600 words),
        ``category`` (one of 15 site types such as "Travel" or
        "E-Commerce") and ``n_words_original``. The categories describe what
        kind of site a page belongs to. They say nothing about how urgent a
        page is for a particular person.

    Raises
    ------
    FileNotFoundError
        If the processed file is missing (see ``data/README.md``).
    """
    return pd.read_parquet(processed_path("website_pages.parquet"))


def load_news_headlines() -> pd.DataFrame:
    """Load the sampled news-headline table.

    Returns
    -------
    pandas.DataFrame
        Columns ``article_id``, ``title``, ``publisher``, ``hostname``,
        ``topic`` (business, science and technology, entertainment, health),
        ``story_id`` (shared by articles about the same event; an outside
        reference for judging clusters, never a model input) and
        ``published_at``.

    Raises
    ------
    FileNotFoundError
        If the processed file is missing (see ``data/README.md``).
    """
    return pd.read_parquet(processed_path("news_headlines.parquet"))
