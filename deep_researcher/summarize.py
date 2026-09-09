"""A small, deterministic extractive summariser (stdlib only).

The offline specialists cannot call an LLM, so they pick the sentences of a page or
post that best match the research query.  Scoring is intentionally simple and
transparent:

* ``overlap``    - how many distinct query terms the sentence contains (main signal)
* ``centrality`` - how "typical" the sentence's vocabulary is for the document
* ``position``   - a slight preference for earlier sentences (lead bias)
* ``length``     - a penalty for very long sentences

Selected sentences are returned in their original order so the summary still reads
as prose.  The same tokenizer feeds :func:`extract_keywords`, which the report
builder uses to find themes shared across sources.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence

STOPWORDS = frozenset(
    """
    a an the and or but if of to in on for with as by at from is are was were be been being
    it its this that these those there their they them we you your our he she his her i me my
    not no so than then too very can will just do does did done have has had into over under
    about after before between while which who whom whose what when where why how also more
    most such only own same all any each few other some both either neither via per vs up down
    out off again further once here now new one two three first second last like get got make
    made much many may might must should would could shall let us because through during without
    within around every still already yet even ever never always often sometimes across
    """.split()
)

#: Words that are too generic to be reported as a "theme" (still used for scoring).
GENERIC_TERMS = frozenset(
    """
    percent percentage number numbers thing things way ways lot lots said say says use used using
    make made get got take took went going come came keep kept put see seen saw look looked know
    knew think thought want wanted need needed stay stayed fall fell rise rose year years month
    months week weeks day days hour hours minute minutes today ago last next well good bad big
    small high low long short real really actually mostly roughly almost nearly every everyone
    everything something someone anything nothing another whole part parts kind sort help helps
    show shows showed give gave given tell told read reads written write start started end ended
    """.split()
)

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9'\-]*")
_MIN_WORDS = 4


def stem(word: str) -> str:
    """Very light stemming: fold simple English plurals only."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> List[str]:
    """Lower-case content words (stop words and single characters removed), stemmed."""
    tokens = []
    for word in _WORD_RE.findall(text.lower()):
        word = word.strip("'-")
        if len(word) < 2 or word in STOPWORDS:
            continue
        tokens.append(stem(word))
    return tokens


def clean_markdown(text: str) -> str:
    """Strip markdown / HTML syntax so sentence splitting sees plain prose."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    # Line-anchored patterns use [ \t] rather than \s so they never swallow newlines.
    text = re.sub(r"^[ \t]{0,3}#{1,6}[ \t]*(.*)$", r"\n\1\n", text, flags=re.M)  # headings become paragraphs
    text = re.sub(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+", "", text, flags=re.M)
    text = re.sub(r"^[ \t]*>[ \t]?", "", text, flags=re.M)
    text = re.sub(r"^[ \t]*\|.*\|[ \t]*$", " ", text, flags=re.M)
    text = re.sub(r"[*_`~]{1,3}", "", text)
    text = re.sub(r"(?:^|(?<=\s))\d{1,2}/\s+", "", text)  # "1/ ", "2/ " thread markers
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _looks_like_sentence(sentence: str) -> bool:
    """Reject headings, bylines and fragments: too short, or no terminal punctuation."""
    words = _WORD_RE.findall(sentence.lower())
    if len(words) < _MIN_WORDS:
        return False
    if sentence[-1] in ".!?\"')" or len(words) >= 12:
        return True
    return False


def split_sentences(text: str) -> List[str]:
    """Split cleaned text into sentences of at least a few words.

    Blank lines separate paragraphs; single newlines inside a paragraph are treated
    as hard-wrapped prose and joined with spaces.
    """
    sentences: List[str] = []
    for paragraph in re.split(r"\n\s*\n", clean_markdown(text or "")):
        paragraph = re.sub(r"\s*\n\s*", " ", paragraph).strip()
        if not paragraph:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            sentence = sentence.strip()
            if _looks_like_sentence(sentence):
                sentences.append(sentence)
    return sentences


def score_sentences(sentences: Sequence[str], query: str = "") -> List[float]:
    """Score sentences by query overlap, vocabulary centrality and position."""
    query_terms = set(tokenize(query))
    token_sets = [set(tokenize(s)) for s in sentences]
    doc_freq: Counter = Counter(token for tokens in token_sets for token in tokens)
    n = max(len(sentences), 1)
    scores: List[float] = []
    for index, tokens in enumerate(token_sets):
        if not tokens:
            scores.append(0.0)
            continue
        overlap = len(tokens & query_terms)
        centrality = sum(doc_freq[t] for t in tokens) / len(tokens) / n
        position = 1.0 - index / n
        length_penalty = 0.5 if len(tokens) > 45 else 0.0
        scores.append(2.0 * overlap + centrality + 0.25 * position - length_penalty)
    return scores


def select_sentences(text: str, query: str = "", max_sentences: int = 5, max_chars: int = 700) -> List[str]:
    """Return the best-scoring sentences (in document order) within the given budget."""
    sentences = split_sentences(text)
    if not sentences or max_sentences <= 0:
        return []
    scores = score_sentences(sentences, query)
    ranked = sorted(range(len(sentences)), key=lambda i: (-scores[i], i))
    chosen: List[int] = []
    used = 0
    for index in ranked:
        if len(chosen) >= max_sentences:
            break
        length = len(sentences[index])
        if chosen and used + length > max_chars:
            continue
        chosen.append(index)
        used += length + 1
    chosen.sort()
    return [sentences[i] for i in chosen]


def summarize(text: str, query: str = "", max_sentences: int = 5, max_chars: int = 700) -> str:
    """Extractive summary as a single paragraph (empty string for empty input)."""
    return " ".join(select_sentences(text, query, max_sentences=max_sentences, max_chars=max_chars))


def extract_keywords(texts: Iterable[str], top_n: int = 8, exclude: Iterable[str] = ()) -> List[str]:
    """Most common content terms across ``texts`` (by document frequency, then count).

    ``exclude`` usually carries the query so that its own words are not reported
    back as "themes".
    """
    exclude_text = " ".join(exclude)
    excluded = set(tokenize(exclude_text)) | set(tokenize(exclude_text.replace("-", " ")))
    counts: Counter = Counter()
    doc_freq: Counter = Counter()
    for text in texts:
        tokens = tokenize(text)
        counts.update(tokens)
        doc_freq.update(set(tokens))
    candidates = [
        term
        for term in counts
        if term not in excluded and term not in GENERIC_TERMS and len(term) > 2 and not term.isdigit()
    ]
    candidates.sort(key=lambda term: (-doc_freq[term], -counts[term], term))
    return candidates[:top_n]


def term_document_index(texts: Sequence[str]) -> Dict[str, List[int]]:
    """Map each term to the indexes of the texts that mention it."""
    index: Dict[str, List[int]] = {}
    for position, text in enumerate(texts):
        for term in set(tokenize(text)):
            index.setdefault(term, []).append(position)
    return index
