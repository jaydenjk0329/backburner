"""Feature preparation: scaling, categorical encoding, and text features."""

from backburner.preprocessing._encoders import OneHotEncoder
from backburner.preprocessing._scalers import MinMaxScaler, StandardScaler
from backburner.preprocessing._tabular import TabularPreprocessor
from backburner.preprocessing._text import ENGLISH_STOP_WORDS, TfidfVectorizer

__all__ = [
    "ENGLISH_STOP_WORDS",
    "MinMaxScaler",
    "OneHotEncoder",
    "StandardScaler",
    "TabularPreprocessor",
    "TfidfVectorizer",
]
