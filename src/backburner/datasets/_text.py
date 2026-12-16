"""Loaders for the two public text tables (web pages and news headlines)."""

from __future__ import annotations

from urllib.parse import urlsplit

import pandas as pd

from backburner.datasets._flights import DatasetSplits
from backburner.datasets._paths import processed_path
from backburner.model_selection import train_test_split

__all__ = [
    "load_news_headlines",
    "load_website_pages",
    "split_website_pages",
    "website_hosts",
]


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


def website_hosts(pages: pd.DataFrame) -> pd.Series:
    """Construct grouping keys for pages from the same host.

    Parameters
    ----------
    pages : pandas.DataFrame
        Page records with a ``url`` column.

    Returns
    -------
    pandas.Series
        Lowercase hostnames without a leading ``www.``. Other subdomains
        remain distinct. The page index is preserved.

    Raises
    ------
    ValueError
        If a URL is missing or has no hostname.
    """
    if "url" not in pages or pages["url"].isna().any():
        raise ValueError("Each page needs a url.")
    hosts = pages["url"].map(lambda url: urlsplit(str(url)).hostname)
    if hosts.isna().any():
        raise ValueError("Each page url must include a hostname.")
    return hosts.str.lower().str.removeprefix("www.").str.rstrip(".").rename("host")


def split_website_pages(
    pages: pd.DataFrame, *, test_seed: int = 0, validation_seed: int = 0
) -> DatasetSplits:
    """Hold out complete website hosts for validation and testing.

    Parameters
    ----------
    pages : pandas.DataFrame
        Labeled pages with ``url`` and ``category`` columns.
    test_seed : int, default=0
        Random seed for the 20% test sample of hosts.
    validation_seed : int, default=0
        Seed for the 25% validation sample of the remaining hosts. Vary
        this seed to study split sensitivity with a fixed test set.

    Returns
    -------
    DatasetSplits
        Approximately 60%, 20%, 20% of hosts. Each host is stratified by
        its most frequent category (alphabetically first on a tie).
        Pages keep their original labels, order and indices.

    Raises
    ------
    ValueError
        If labels or hostnames are missing, or stratification is infeasible.
    """
    if pages.empty or "category" not in pages or pages["category"].isna().any():
        raise ValueError("Each page needs a category.")
    hosts = website_hosts(pages)
    counts = pd.crosstab(hosts, pages["category"])
    strata = counts.sort_index(axis=1).idxmax(axis=1)
    development, test = train_test_split(
        strata.index.to_numpy(),
        test_size=0.20,
        stratify=strata.to_numpy(),
        random_state=test_seed,
    )
    train, valid = train_test_split(
        development,
        test_size=0.25,
        stratify=strata.loc[development].to_numpy(),
        random_state=validation_seed,
    )
    return DatasetSplits(
        train=pages.loc[hosts.isin(train)].copy(),
        valid=pages.loc[hosts.isin(valid)].copy(),
        test=pages.loc[hosts.isin(test)].copy(),
        description="Host split (60/20/20), stratified by modal category.",
    )
