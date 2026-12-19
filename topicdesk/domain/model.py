from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import re
from uuid import uuid4

import numpy as np
from scipy.optimize import nnls
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from ..errors import UserError
from .text import prepare, terms

MIN_TOPICS, MAX_TOPICS = 2, 12
MIN_TERMS = 3
MAX_FEATURES = 6000
TOKEN_PATTERN = r"(?u)\b\w+\b"


@dataclass(frozen=True)
class Topic:
    id: str
    label: str
    keywords: tuple[str, ...]
    folder: str


UNKNOWN = Topic("unknown", "Без темы", (), "00-без-темы")


@dataclass(frozen=True)
class TrainingData:
    texts: tuple[str, ...]
    surface: dict[str, str]
    excluded: int

    @property
    def max_topics(self) -> int:
        return min(MAX_TOPICS, len(self.texts), len(self.surface))


@dataclass(frozen=True)
class TopicModel:
    version: str
    source: str
    trained_at: str
    document_count: int
    vocabulary: tuple[str, ...]
    idf: np.ndarray
    components: np.ndarray
    topics: tuple[Topic, ...]

    def info(self) -> dict:
        return {"version": self.version, "source": self.source, "trained_at": self.trained_at,
                "document_count": self.document_count, "feature_count": len(self.vocabulary),
                "topics": [asdict(topic) for topic in self.topics]}

    def predict(self, texts: list[str]) -> list[tuple[Topic, float | None]]:
        vectorizer = _vectorizer(self.vocabulary)
        vectorizer.idf_ = self.idf
        matrix = vectorizer.transform(prepare(text) for text in texts)
        basis = np.ascontiguousarray(self.components.T)
        result = []
        for row in matrix:
            if row.nnz < 2:
                result.append((UNKNOWN, None))
                continue
            sample = row.toarray().ravel()
            weights, residual = nnls(basis, sample, maxiter=100 * len(self.topics))
            if not np.any(weights) or 1 - residual**2 < 0.045:
                result.append((UNKNOWN, None))
                continue
            winner = int(weights.argmax())
            result.append((self.topics[winner], round(float(weights[winner] / weights.sum()), 4)))
        return result


def _vectorizer(vocabulary=None):
    return TfidfVectorizer(token_pattern=TOKEN_PATTERN, lowercase=False, sublinear_tf=True,
                           max_features=MAX_FEATURES, vocabulary=vocabulary)


def prepare_training(texts: list[str]) -> TrainingData:
    documents: dict[tuple[tuple[str, int], ...], str] = {}
    variants: dict[str, Counter] = defaultdict(Counter)
    for text in texts:
        tokens = terms(text)
        fingerprint = tuple(sorted(Counter(stem for stem, _ in tokens).items()))
        if len(fingerprint) < MIN_TERMS or fingerprint in documents:
            continue
        documents[fingerprint] = " ".join(stem for stem, _ in tokens)
        for stem, word in tokens:
            variants[stem][word] += 1
    surface = {stem: min(counts, key=lambda word: (-counts[word], word)) for stem, counts in variants.items()}
    return TrainingData(tuple(documents.values()), surface, len(texts) - len(documents))


def train(data: TrainingData, n_topics: int, source: str = "custom") -> TopicModel:
    if not MIN_TOPICS <= n_topics <= data.max_topics:
        raise UserError("Для такого числа тем нужно больше разных информативных текстов.")
    vectorizer = _vectorizer()
    matrix = vectorizer.fit_transform(data.texts)
    vocabulary = tuple(vectorizer.get_feature_names_out().tolist())
    algo = NMF(n_components=n_topics, init="nndsvda", solver="mu", random_state=42, max_iter=500, tol=1e-3)
    algo.fit(matrix)
    rows = algo.components_
    if any(np.linalg.norm(row) < 1e-9 for row in rows):
        raise UserError("Не удалось выделить все темы. Уменьшите их число или добавьте более разные тексты.")
    ranked = [tuple(data.surface[vocabulary[i]] for i in np.argsort(-row, kind="stable")[:6]
                    if row[i] > 1e-9) for row in rows]
    order = sorted(range(n_topics), key=ranked.__getitem__)
    topics = []
    for index, row_index in enumerate(order, 1):
        words = ranked[row_index]
        label = " · ".join(words[:2]).capitalize()
        slug = "-".join(re.sub(r"[^a-zа-я0-9]+", "", word)[:20] for word in words[:2])
        topics.append(Topic(f"t{index:02}", label, words, f"{index:02}-{slug}"))
    rows = rows[order]
    rows = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    rows.setflags(write=False)
    idf = vectorizer.idf_.copy()
    idf.setflags(write=False)
    return TopicModel(uuid4().hex[:12], source, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      len(data.texts), vocabulary, idf, rows, tuple(topics))