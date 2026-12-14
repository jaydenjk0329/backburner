"""Tests for backburner.preprocessing.TfidfVectorizer."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer as SkTfidfVectorizer

from backburner import NotFittedError
from backburner.preprocessing import ENGLISH_STOP_WORDS, TfidfVectorizer

CORPUS = [
    "The flight was delayed by weather, and the crew was late.",
    "Late aircraft arrival delayed the departure of the next flight!",
    "Weather delays: thunderstorms over Houston closed the airport.",
    "The crew timed out; a new crew had to be called in.",
    "On-time departure and on-time arrival, a smooth flight.",
    "Maintenance found a fault; the aircraft was swapped.",
    "Security line was long but the flight left on time.",
    "Air traffic control held the flight on the ground for weather.",
]
NEW_DOCS = [
    "The crew was delayed by a late aircraft and weather",
    "completely unseen words zzz qqq",
    "",
]


def test_by_hand() -> None:
    # n = 2 documents. df(flight) = 2, df(late) = df(on) = df(time) = 1.
    # idf = ln((1 + n) / (1 + df)) + 1 -> flight: 1, others: ln(1.5) + 1.
    docs = ["late flight", "flight on time"]
    vec = TfidfVectorizer()
    X = vec.fit_transform(docs)
    assert vec.vocabulary_ == {"flight": 0, "late": 1, "on": 2, "time": 3}
    rare = np.log(1.5) + 1.0
    np.testing.assert_allclose(vec.idf_, [1.0, rare, rare, rare])
    row0 = np.array([1.0, rare, 0.0, 0.0])
    row1 = np.array([1.0, 0.0, rare, rare])
    expected = np.vstack([row0 / np.linalg.norm(row0), row1 / np.linalg.norm(row1)])
    np.testing.assert_allclose(X, expected, atol=1e-6)
    # Term counts scale tf: "late late flight" has weights (1, 2 * rare).
    row = np.array([1.0, 2 * rare, 0.0, 0.0])
    np.testing.assert_allclose(
        vec.transform(["late late flight"])[0], row / np.linalg.norm(row), atol=1e-6
    )


def test_sublinear_tf_by_hand() -> None:
    vec = TfidfVectorizer(sublinear_tf=True).fit(["aa bb", "aa"])
    # "bb" three times -> tf = 1 + ln 3; idf(aa) = 1, idf(bb) = ln(1.5) + 1.
    row = np.array([1.0, (1 + np.log(3)) * (np.log(1.5) + 1)])
    np.testing.assert_allclose(
        vec.transform(["aa bb bb bb"])[0], row / np.linalg.norm(row), atol=1e-6
    )


def test_tokenizer_lowercases_and_drops_single_characters() -> None:
    vec = TfidfVectorizer().fit(["A big-BIG plane, I saw it at 5pm (gate B12)."])
    # "A" and "I" are single characters; "big-BIG" splits at the hyphen.
    assert sorted(vec.vocabulary_) == [
        "5pm",
        "at",
        "b12",
        "big",
        "gate",
        "it",
        "plane",
        "saw",
    ]
    cased = TfidfVectorizer(lowercase=False).fit(["Big big BIG"])
    assert sorted(cased.vocabulary_) == ["BIG", "Big", "big"]


def test_bigrams_are_built_after_stop_word_removal() -> None:
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words=["the", "was"])
    vec.fit(["the flight was late"])
    assert sorted(vec.vocabulary_) == ["flight", "flight late", "late"]
    only_bigrams = TfidfVectorizer(ngram_range=(2, 2)).fit(["aa bb cc"])
    assert sorted(only_bigrams.vocabulary_) == ["aa bb", "bb cc"]


def test_english_stop_words() -> None:
    vec = TfidfVectorizer(stop_words="english").fit(CORPUS)
    assert not ENGLISH_STOP_WORDS & set(vec.vocabulary_)
    assert {"flight", "weather", "crew"} <= set(vec.vocabulary_)
    assert {"the", "and", "was"} <= ENGLISH_STOP_WORDS


def test_rows_have_unit_norm_or_are_zero() -> None:
    vec = TfidfVectorizer().fit(CORPUS)
    X = vec.transform(NEW_DOCS)
    assert X.dtype == np.float32 and X.shape == (3, len(vec.vocabulary_))
    assert np.linalg.norm(X[0]) == pytest.approx(1.0, abs=1e-6)
    # No known terms (or an empty string) gives a zero row, never NaN.
    np.testing.assert_array_equal(X[1:], 0.0)
    assert np.all(X >= 0)


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"sublinear_tf": True},
        {"ngram_range": (1, 2)},
        {"ngram_range": (2, 2)},
        {"min_df": 2},
        {"min_df": 2, "max_df": 0.5},
        {"min_df": 0.2, "max_df": 5},
        {"lowercase": False},
        {"stop_words": ["the", "was", "and", "on"], "ngram_range": (1, 2)},
        # Corpus counts are the 10, flight 5, on 4, was 4, then a three-way
        # tie at 3 (crew, time, weather). max_features=4 cuts above the tie.
        # At a tie scikit-learn keeps whichever term its unstable argsort
        # returns ("time" for max_features=5), while this package documents an
        # alphabetical tie-break ("crew"); that rule is tested separately.
        {"max_features": 4},
    ],
)
def test_matches_sklearn(params) -> None:
    ours = TfidfVectorizer(**params)
    ref = SkTfidfVectorizer(**params)
    X_ours = ours.fit_transform(CORPUS)
    X_ref = ref.fit_transform(CORPUS).toarray()
    assert ours.vocabulary_ == ref.vocabulary_
    np.testing.assert_allclose(ours.idf_, ref.idf_)
    np.testing.assert_allclose(X_ours, X_ref, atol=1e-6)
    np.testing.assert_allclose(
        ours.transform(NEW_DOCS), ref.transform(NEW_DOCS).toarray(), atol=1e-6
    )


def test_max_features_keeps_most_frequent_terms_ties_alphabetical() -> None:
    # Total counts: cc = 3, aa = 2, bb = 2, dd = 1. The top two are cc and,
    # by the alphabetical tie-break, aa.
    docs = ["cc cc cc aa", "aa bb bb dd"]
    vec = TfidfVectorizer(max_features=2).fit(docs)
    assert vec.vocabulary_ == {"aa": 0, "cc": 1}


def test_min_and_max_df_by_hand() -> None:
    docs = ["aa bb", "aa cc", "aa bb dd", "aa"]
    # Document frequencies: aa 4, bb 2, cc 1, dd 1.
    assert sorted(TfidfVectorizer(min_df=2).fit(docs).vocabulary_) == ["aa", "bb"]
    assert sorted(TfidfVectorizer(max_df=2).fit(docs).vocabulary_) == [
        "bb",
        "cc",
        "dd",
    ]
    assert sorted(TfidfVectorizer(min_df=0.5, max_df=0.75).fit(docs).vocabulary_) == [
        "bb"
    ]


def test_learns_only_from_fit_documents() -> None:
    vec = TfidfVectorizer().fit(["aa bb", "aa cc"])
    vocabulary, idf = dict(vec.vocabulary_), vec.idf_.copy()
    X = vec.transform(["aa zz zz zz", "zz"])
    assert vec.vocabulary_ == vocabulary
    np.testing.assert_array_equal(vec.idf_, idf)
    # The unseen term has no column and does not affect the row norm.
    np.testing.assert_allclose(X[0], [1.0, 0.0, 0.0], atol=1e-7)
    np.testing.assert_array_equal(X[1], 0.0)


def test_fit_transform_equals_fit_then_transform() -> None:
    params = {"ngram_range": (1, 2), "min_df": 2, "sublinear_tf": True}
    together = TfidfVectorizer(**params).fit_transform(CORPUS)
    separate = TfidfVectorizer(**params).fit(CORPUS).transform(CORPUS)
    np.testing.assert_array_equal(together, separate)


def test_accepts_any_iterable_and_does_not_mutate() -> None:
    docs = list(CORPUS)
    from_list = TfidfVectorizer().fit_transform(docs)
    from_generator = TfidfVectorizer().fit_transform(doc for doc in CORPUS)
    from_array = TfidfVectorizer().fit_transform(np.array(CORPUS, dtype=object))
    np.testing.assert_array_equal(from_list, from_generator)
    np.testing.assert_array_equal(from_list, from_array)
    assert docs == CORPUS


def test_use_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        TfidfVectorizer().transform(["aa bb"])


@pytest.mark.parametrize(
    ("documents", "match"),
    [
        ("a single string", "single string"),
        ([], "At least one document"),
        (["fine", None], "not a string"),
        (["fine", 3.5], "not a string"),
        (["a b c", "? !"], "Empty vocabulary"),
    ],
)
def test_invalid_documents(documents, match) -> None:
    with pytest.raises(ValueError, match=match):
        TfidfVectorizer().fit(documents)


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"ngram_range": (1, 3)}, ValueError),
        ({"ngram_range": (2, 1)}, ValueError),
        ({"min_df": 0}, ValueError),
        ({"min_df": 1.5}, ValueError),
        ({"max_df": -0.1}, ValueError),
        ({"min_df": "few"}, TypeError),
        ({"max_features": 0}, ValueError),
        ({"max_features": 2.0}, TypeError),
        ({"stop_words": "german"}, ValueError),
        ({"stop_words": [1, 2]}, TypeError),
        ({"lowercase": "yes"}, TypeError),
        ({"min_df": 0.9, "max_df": 0.1}, ValueError),
        ({"min_df": 9}, ValueError),
    ],
)
def test_invalid_hyperparameters(params, error) -> None:
    with pytest.raises(error):
        TfidfVectorizer(**params).fit(CORPUS)
