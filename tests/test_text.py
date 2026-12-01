from hypothesis import given
from hypothesis import strategies as st

from retrieval_lab.text import STOPWORDS, fold, split_sentences, squash, stem, tokenize


def test_fold_strips_accents_and_case() -> None:
    assert fold("Óxido en Algodón, Ñandú") == "oxido en algodon, nandu"


def test_tokenize_drops_stopwords_and_stems() -> None:
    tokens = tokenize("Las prendas delicadas de seda")
    assert "las" not in tokens
    assert "de" not in tokens
    assert "prend" in tokens


def test_numbers_survive_tokenization() -> None:
    assert "1.500" in tokenize("compras mayores a 1.500 pesos")


def test_split_sentences_drops_empty_pieces() -> None:
    assert split_sentences("Uno. Dos!  Tres?") == ["Uno.", "Dos!", "Tres?"]


@given(st.text())
def test_fold_is_idempotent(text: str) -> None:
    assert fold(fold(text)) == fold(text)


@given(st.text())
def test_tokenize_sees_through_folding(text: str) -> None:
    assert tokenize(text) == tokenize(fold(text))


@given(st.from_regex(r"[a-záéíóúñ ]{1,40}", fullmatch=True))
def test_tokenize_ignores_case_and_accents_in_spanish(text: str) -> None:
    assert tokenize(text) == tokenize(text.upper()) == tokenize(fold(text))


def test_compatibility_characters_fold_to_ascii() -> None:
    """Found by Hypothesis: NFKD has to run before lowercasing."""
    assert fold("𝔍ABÓN") == "jabon"


@given(st.from_regex(r"[a-z]{1,20}", fullmatch=True))
def test_stem_keeps_at_least_four_characters(word: str) -> None:
    stemmed = stem(word)
    assert word.startswith(stemmed)
    assert len(stemmed) >= min(len(word), 4)


@given(st.text())
def test_tokens_are_never_stopwords(text: str) -> None:
    raw = tokenize(text, stemmed=False)
    assert not STOPWORDS.intersection(raw)


@given(st.text())
def test_squash_has_no_double_spaces(text: str) -> None:
    assert "  " not in squash(text)
