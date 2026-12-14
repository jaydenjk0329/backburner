"""Bag-of-words text features weighted by TF-IDF."""

from __future__ import annotations

import numbers
import re
from collections import Counter
from collections.abc import Iterable
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from backburner.base import BaseEstimator, TransformerMixin
from backburner.validation import check_is_fitted, check_scalar

__all__ = ["ENGLISH_STOP_WORDS", "TfidfVectorizer"]

# A compact list of English function words. It is intentionally shorter than
# scikit-learn's list, so results with stop_words="english" differ from
# scikit-learn's; pass an explicit list to both to compare them.
ENGLISH_STOP_WORDS: frozenset[str] = frozenset(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "aren",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "cannot",
        "could",
        "couldn",
        "did",
        "didn",
        "do",
        "does",
        "doesn",
        "doing",
        "don",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "hadn",
        "has",
        "hasn",
        "have",
        "haven",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "isn",
        "it",
        "its",
        "itself",
        "just",
        "ll",
        "me",
        "more",
        "most",
        "mustn",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "re",
        "same",
        "shan",
        "she",
        "should",
        "shouldn",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "ve",
        "very",
        "was",
        "wasn",
        "we",
        "were",
        "weren",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "won",
        "would",
        "wouldn",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    ]
)

_TOKEN_PATTERN = re.compile(r"\b\w\w+\b")


class TfidfVectorizer(BaseEstimator, TransformerMixin):
    r"""Convert raw text documents to a matrix of TF-IDF features.

    Each document is tokenized with the regular expression ``\b\w\w+\b``
    (runs of two or more word characters), optionally lower-cased and
    stripped of stop words; n-grams are then built from the remaining
    tokens, joined by a single space. For term :math:`t` in document
    :math:`d`:

    .. math::

        \text{tf}(t, d) &= \text{count of } t \text{ in } d
            \quad (\text{or } 1 + \ln \text{count when sublinear\_tf}), \\
        \text{idf}(t) &= \ln \frac{1 + n}{1 + \text{df}(t)} + 1, \\
        w(t, d) &= \text{tf}(t, d) \cdot \text{idf}(t),

    where :math:`n` is the number of training documents and
    :math:`\text{df}(t)` the number of them that contain :math:`t`. The
    "+1" terms smooth the idf (as if one extra document contained every
    term), so it is never zero and never divides by zero. Finally every row
    is divided by its Euclidean norm, so documents of different lengths are
    comparable and the dot product of two rows is their cosine similarity.
    A document with no known terms stays all zero.

    The vocabulary and idf weights are learned **only from the documents
    passed to fit**; terms first seen in ``transform`` are ignored.

    .. warning::

        The output is a **dense** ``float32`` array of shape
        ``(n_documents, n_terms)``, which needs ``4 * n_documents * n_terms``
        bytes: 100,000 documents with 20,000 terms take 8 GB. Always bound
        the vocabulary with ``max_features`` (and ``min_df``) on real
        corpora. A sparse matrix would avoid this, but this package is
        NumPy-only by design.

    Parameters
    ----------
    lowercase : bool, default=True
        Lower-case documents before tokenizing.
    stop_words : {"english"}, iterable of str or None, default=None
        Tokens to remove before building n-grams. ``"english"`` uses
        :data:`ENGLISH_STOP_WORDS`.
    ngram_range : tuple of (int, int), default=(1, 1)
        Smallest and largest n-gram length; one of ``(1, 1)``, ``(1, 2)`` or
        ``(2, 2)``.
    min_df : int or float, default=1
        Ignore terms that appear in fewer documents than this. An int is a
        document count; a float in ``[0, 1]`` is a fraction of documents.
    max_df : int or float, default=1.0
        Ignore terms that appear in more documents than this (same
        convention), which removes corpus-specific stop words.
    max_features : int, optional
        Keep only this many terms, chosen by highest total count over the
        corpus after the ``min_df`` / ``max_df`` filters; ties go to the
        alphabetically earlier term.
    sublinear_tf : bool, default=False
        Replace the raw count by ``1 + ln(count)``.

    Attributes
    ----------
    vocabulary_ : dict of str to int
        Column index of every kept term; columns are in alphabetical order.
    idf_ : ndarray of shape (n_terms,)
        Inverse document frequency of every column (``float64``).
    n_documents_ : int
        Number of documents seen during ``fit``.

    Notes
    -----
    The input is a sequence of strings, not a feature matrix, so this
    transformer has no ``n_features_in_``.

    Examples
    --------
    >>> from backburner.preprocessing import TfidfVectorizer
    >>> vec = TfidfVectorizer().fit(["late flight", "flight on time"])
    >>> sorted(vec.vocabulary_)
    ['flight', 'late', 'on', 'time']
    >>> vec.transform(["late late"]).round(3).tolist()
    [[0.0, 1.0, 0.0, 0.0]]
    """

    def __init__(
        self,
        lowercase: bool = True,
        stop_words: str | Iterable[str] | None = None,
        ngram_range: tuple[int, int] = (1, 1),
        min_df: int | float = 1,
        max_df: int | float = 1.0,
        max_features: int | None = None,
        sublinear_tf: bool = False,
    ) -> None:
        self.lowercase = lowercase
        self.stop_words = stop_words
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf

    @staticmethod
    def _check_df(value: Any, name: str) -> None:
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            check_scalar(value, name, target_type=int, min_val=1)
        else:
            check_scalar(value, name, target_type=float, min_val=0.0, max_val=1.0)

    def _validate_params(self) -> frozenset[str]:
        check_scalar(self.lowercase, "lowercase", target_type=bool)
        check_scalar(self.sublinear_tf, "sublinear_tf", target_type=bool)
        self._check_df(self.min_df, "min_df")
        self._check_df(self.max_df, "max_df")
        if self.max_features is not None:
            check_scalar(self.max_features, "max_features", target_type=int, min_val=1)
        if tuple(self.ngram_range) not in {(1, 1), (1, 2), (2, 2)}:
            raise ValueError(
                "ngram_range must be (1, 1), (1, 2) or (2, 2); got "
                f"{self.ngram_range!r}."
            )
        return self._stop_word_set()

    def _stop_word_set(self) -> frozenset[str]:
        if self.stop_words is None:
            return frozenset()
        if isinstance(self.stop_words, str):
            if self.stop_words != "english":
                raise ValueError(
                    "stop_words must be None, 'english', or an iterable of "
                    f"strings; got {self.stop_words!r}."
                )
            return ENGLISH_STOP_WORDS
        words = frozenset(self.stop_words)
        if not all(isinstance(word, str) for word in words):
            raise TypeError("stop_words must contain only strings.")
        return words

    @staticmethod
    def _check_documents(documents: Any) -> list[str]:
        if isinstance(documents, str | bytes):
            raise ValueError(
                "Expected an iterable of documents (strings); got a single "
                "string. Wrap it in a list."
            )
        docs = list(documents)
        if not docs:
            raise ValueError("At least one document is required.")
        for index, doc in enumerate(docs):
            if not isinstance(doc, str):
                raise ValueError(
                    f"Document {index} is not a string (got "
                    f"{type(doc).__name__}). Replace missing text with ''."
                )
        return docs

    def _analyze(self, document: str, stop_words: frozenset[str]) -> list[str]:
        """Split one document into the terms (n-grams) it contains."""
        if self.lowercase:
            document = document.lower()
        tokens = _TOKEN_PATTERN.findall(document)
        if stop_words:
            tokens = [token for token in tokens if token not in stop_words]
        low, high = self.ngram_range
        terms = list(tokens) if low == 1 else []
        if high == 2:
            terms.extend(
                f"{first} {second}"
                for first, second in zip(tokens[:-1], tokens[1:], strict=True)
            )
        return terms

    def _count(self, documents: list[str], stop_words: frozenset[str]) -> list[Counter]:
        return [Counter(self._analyze(doc, stop_words)) for doc in documents]

    def _fit_counts(self, counts: list[Counter]) -> None:
        n_documents = len(counts)
        document_frequency: Counter = Counter()
        total_count: Counter = Counter()
        for counter in counts:
            document_frequency.update(counter.keys())
            total_count.update(counter)

        def as_count(value: int | float) -> float:
            is_int = isinstance(value, numbers.Integral)
            return float(value) if is_int else float(value) * n_documents

        min_count, max_count = as_count(self.min_df), as_count(self.max_df)
        if max_count < min_count:
            raise ValueError(
                f"max_df={self.max_df!r} corresponds to fewer documents than "
                f"min_df={self.min_df!r}."
            )
        terms = sorted(
            term
            for term, frequency in document_frequency.items()
            if min_count <= frequency <= max_count
        )
        if self.max_features is not None and len(terms) > self.max_features:
            # Sorting alphabetical terms stably by descending count breaks
            # ties toward the alphabetically earlier term.
            ranked = sorted(terms, key=lambda term: -total_count[term])
            terms = sorted(ranked[: self.max_features])
        if not terms:
            raise ValueError(
                "Empty vocabulary: no term survived tokenization, stop-word "
                "removal and the min_df / max_df filters."
            )
        frequencies = np.array(
            [document_frequency[term] for term in terms], dtype=np.float64
        )
        self.vocabulary_ = {term: index for index, term in enumerate(terms)}
        self.idf_ = np.log((1.0 + n_documents) / (1.0 + frequencies)) + 1.0
        self.n_documents_ = n_documents

    def _weigh(self, counts: list[Counter]) -> NDArray[np.float32]:
        matrix = np.zeros((len(counts), len(self.vocabulary_)), dtype=np.float32)
        vocabulary = self.vocabulary_
        for row, counter in enumerate(counts):
            columns = []
            values = []
            for term, count in counter.items():
                column = vocabulary.get(term)
                if column is not None:
                    columns.append(column)
                    values.append(count)
            if columns:
                matrix[row, columns] = values
        nonzero = matrix > 0
        if self.sublinear_tf:
            np.log(matrix, out=matrix, where=nonzero)
            matrix[nonzero] += 1.0
        matrix *= self.idf_.astype(np.float32)
        norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix, dtype=np.float64))
        norms[norms == 0] = 1.0
        matrix /= norms[:, None].astype(np.float32)
        return matrix

    def fit(self, raw_documents: Iterable[str], y: Any = None) -> Self:
        """Learn the vocabulary and idf weights.

        Parameters
        ----------
        raw_documents : iterable of str
            Training documents.
        y : object, optional
            Ignored; present for API consistency.

        Returns
        -------
        Self
            The fitted vectorizer.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter is invalid, the input is not an iterable of
            strings, or the vocabulary ends up empty.
        """
        stop_words = self._validate_params()
        documents = self._check_documents(raw_documents)
        self._fit_counts(self._count(documents, stop_words))
        return self

    def fit_transform(
        self, raw_documents: Iterable[str], y: Any = None
    ) -> NDArray[np.float32]:
        """Learn the vocabulary and return the TF-IDF matrix in one pass.

        Equivalent to ``fit(raw_documents).transform(raw_documents)`` but
        tokenizes the documents only once.

        Parameters
        ----------
        raw_documents : iterable of str
            Training documents.
        y : object, optional
            Ignored; present for API consistency.

        Returns
        -------
        ndarray of shape (n_documents, n_terms)
            L2-normalized TF-IDF features, dtype ``float32``.

        Raises
        ------
        TypeError, ValueError
            As for :meth:`fit`.
        """
        stop_words = self._validate_params()
        documents = self._check_documents(raw_documents)
        counts = self._count(documents, stop_words)
        self._fit_counts(counts)
        return self._weigh(counts)

    def transform(self, raw_documents: Iterable[str]) -> NDArray[np.float32]:
        """Convert documents to TF-IDF features with the fitted vocabulary.

        Parameters
        ----------
        raw_documents : iterable of str
            Documents to convert. Terms outside ``vocabulary_`` are ignored.

        Returns
        -------
        ndarray of shape (n_documents, n_terms)
            L2-normalized TF-IDF features, dtype ``float32``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If the input is not an iterable of strings.
        """
        check_is_fitted(self, ["vocabulary_", "idf_"])
        documents = self._check_documents(raw_documents)
        return self._weigh(self._count(documents, self._stop_word_set()))
