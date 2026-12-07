"""Shared feature extractor (importing this has no side effects)."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_union


def features():
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2),
    )
