"""Reduce the two public text datasets to small tables committed with the repo.

Sources
-------
* "Website Classification" by Hetul Mehta (CC0),
  https://www.kaggle.com/datasets/hetulmehta/website-classification
  (1,408 scraped sites: URL, cleaned page text, one of 16 categories).
* Fabio Gasparetti (2017), News Aggregator, UCI Machine Learning Repository,
  CC BY 4.0, https://doi.org/10.24432/C5F61C. Downloaded from the mirror
  https://www.kaggle.com/datasets/uciml/news-aggregator-dataset (listed CC0)
  (422,419 headlines from March to August 2014 with publisher, one of four
  topics, and a STORY id shared by articles covering the same event).

Outputs (written to ``--out``, default ``data/processed``)
----------------------------------------------------------
``website_pages.parquet``
    Every site except (a) rows whose cleaned text duplicates an earlier row
    and (b) the 16 sites in the "Adult" category, which are left out of a
    course repository on purpose. Text is truncated to the first
    ``--max-words`` words to bound file size; the cut is recorded in
    ``n_words_original``.
``news_headlines.parquet``
    All headlines from a deterministic subset of stories: a story is kept when
    ``md5(STORY) mod --story-modulus == 0``. Sampling whole stories (not
    rows) keeps every article about a kept event, which is what the
    clustering notebook needs. Exact duplicate headlines within a story are
    dropped.

Usage
-----
    uv run --locked python scripts/build_text_tables.py \
        --websites data/raw/website_classification.csv \
        --news data/raw/uci-news-aggregator.csv --out data/processed
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

NEWS_TOPICS = {
    "b": "business",
    "t": "science and technology",
    "e": "entertainment",
    "m": "health",
}


def build_website_pages(path: Path, max_words: int) -> pd.DataFrame:
    """Clean the website table (see module docstring for the rules)."""
    raw = pd.read_csv(path)
    pages = raw.rename(
        columns={
            "website_url": "url",
            "cleaned_website_text": "text",
            "Category": "category",
        }
    )[["url", "text", "category"]]
    pages = pages[pages["category"] != "Adult"]
    pages = pages.drop_duplicates(subset="text", keep="first")
    words = pages["text"].str.split()
    pages = pages.assign(
        n_words_original=words.str.len().astype("int32"),
        text=words.str[:max_words].str.join(" "),
    )
    return pages.sort_values("url", kind="stable").reset_index(drop=True)


def story_is_kept(story: str, modulus: int) -> bool:
    """Deterministic, platform-independent story sampling rule."""
    digest = hashlib.md5(story.encode("utf-8")).hexdigest()  # noqa: S324
    return int(digest, 16) % modulus == 0


def build_news_headlines(path: Path, modulus: int) -> pd.DataFrame:
    """Keep all headlines of a hash-selected subset of stories."""
    raw = pd.read_csv(path)
    stories = pd.Series(raw["STORY"].unique())
    kept = set(stories[stories.map(lambda s: story_is_kept(s, modulus))])
    news = raw[raw["STORY"].isin(kept)].copy()
    news = news.drop_duplicates(subset=["STORY", "TITLE"], keep="first")
    news = pd.DataFrame(
        {
            "article_id": news["ID"].astype("int64"),
            "title": news["TITLE"].str.strip(),
            "publisher": news["PUBLISHER"].fillna("unknown"),
            "hostname": news["HOSTNAME"],
            "topic": news["CATEGORY"].map(NEWS_TOPICS),
            "story_id": news["STORY"],
            "published_at": pd.to_datetime(news["TIMESTAMP"], unit="ms"),
        }
    )
    return news.sort_values("article_id", kind="stable").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--websites", type=Path, default=Path("data/raw/website_classification.csv")
    )
    parser.add_argument(
        "--news", type=Path, default=Path("data/raw/uci-news-aggregator.csv")
    )
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-words", type=int, default=600)
    parser.add_argument("--story-modulus", type=int, default=24)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pages = build_website_pages(args.websites, args.max_words)
    pages.to_parquet(args.out / "website_pages.parquet", compression="zstd")
    print(f"website pages: {len(pages):,} rows")
    print(pages["category"].value_counts().to_string())

    news = build_news_headlines(args.news, args.story_modulus)
    news.to_parquet(args.out / "news_headlines.parquet", compression="zstd")
    print(f"news headlines: {len(news):,} rows, {news['story_id'].nunique()} stories")
    print(news["topic"].value_counts().to_string())


if __name__ == "__main__":
    main()
