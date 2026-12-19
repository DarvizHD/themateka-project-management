from collections import Counter, OrderedDict
from dataclasses import asdict
import json
from math import isfinite
from threading import Lock
from time import monotonic
from uuid import uuid4

from .archives import Corpus, write_archive
from .demo import BUILTIN_TEXTS, EXAMPLE_DOCUMENTS
from .domain.model import MIN_TOPICS, UNKNOWN, TopicModel, prepare_training, train
from .errors import UserError
from .storage import ModelStore

DEMO_COUNT = 4
EXPORT_TTL = 20 * 60
EXPORT_MAX_BYTES = 32 * 1024**2
EXPORT_MAX_ITEMS = 6


class Workspace:
    def __init__(self, store: ModelStore):
        self.store = store
        self._training = Lock()
        try:
            self.model = store.load()
        except FileNotFoundError:
            self.model = self._builtin()
            store.save(self.model)

    @staticmethod
    def _builtin():
        return train(prepare_training(BUILTIN_TEXTS), DEMO_COUNT, "builtin")

    @staticmethod
    def inspect(corpus: Corpus) -> dict:
        data = prepare_training([doc.text for doc in corpus.documents])
        return {**corpus.summary(), "usable": len(data.texts), "excluded": data.excluded,
                "max_topics": data.max_topics,
                "suggested_topics": min(DEMO_COUNT, data.max_topics) if data.max_topics >= MIN_TOPICS else None}

    def train(self, corpus: Corpus, count: int) -> TopicModel:
        return self._replace(lambda: train(prepare_training([doc.text for doc in corpus.documents]), count))

    def reset(self) -> TopicModel:
        return self._replace(self._builtin)

    def _replace(self, fit) -> TopicModel:
        if not self._training.acquire(blocking=False):
            raise UserError("Обучение уже выполняется. Дождитесь его окончания.", 409)
        try:
            model = fit()
            self.store.save(model)
            self.model = model
            return model
        finally:
            self._training.release()

    def classify(self, corpus: Corpus) -> tuple[dict, bytes]:
        model = self.model  # one snapshot, even if training finishes during this request
        predictions = model.predict([doc.text for doc in corpus.documents])
        files, rows = [], []
        counts = Counter()
        for doc, (topic, score) in zip(corpus.documents, predictions, strict=True):
            path = f"{topic.folder}/{doc.name}"
            files.append((path, doc.raw))
            rows.append({"name": doc.name, "path": path, "topic_id": topic.id, "score": score,
                         "size": len(doc.raw), "encoding": doc.encoding})
            counts[topic.id] += 1
        report = {**corpus.summary(), "model_version": model.version,
                  "model_source": model.source,
                  "assigned": len(rows) - counts[UNKNOWN.id],
                  "topics": [{**asdict(topic), "count": counts[topic.id]} for topic in (*model.topics, UNKNOWN)
                             if counts[topic.id]],
                  "files": rows}
        files.append(("report.json", (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")))
        return report, write_archive(files)


class ExportCache:
    """Short-lived downloads for the browser; direct API downloads are stateless."""

    def __init__(self, ttl=EXPORT_TTL, max_bytes=EXPORT_MAX_BYTES, max_items=EXPORT_MAX_ITEMS, clock=monotonic):
        if isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or not isfinite(ttl) or ttl <= 0:
            raise ValueError("ttl must be a positive finite number")
        for name, value in (("max_bytes", max_bytes), ("max_items", max_items)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.ttl, self.max_bytes, self.max_items, self.clock = ttl, max_bytes, max_items, clock
        self._entries: OrderedDict[str, tuple[float, bytes]] = OrderedDict()
        self._size = 0
        self._lock = Lock()

    def _discard_oldest(self):
        _, (_, archive) = self._entries.popitem(last=False)
        self._size -= len(archive)

    def _expire(self, now):
        while self._entries and next(iter(self._entries.values()))[0] <= now:
            self._discard_oldest()

    def put(self, archive: bytes) -> str:
        if len(archive) > self.max_bytes:
            raise UserError("Архив слишком большой для временного скачивания.", 413)
        with self._lock:
            now = self.clock()
            self._expire(now)
            while len(self._entries) >= self.max_items or self._size + len(archive) > self.max_bytes:
                self._discard_oldest()
            token = uuid4().hex
            self._entries[token] = (now + self.ttl, archive)
            self._size += len(archive)
            return token

    def get(self, token: str) -> bytes:
        with self._lock:
            self._expire(self.clock())
            if token not in self._entries:
                raise UserError("Архив больше недоступен. Распределите документы ещё раз.", 404)
            return self._entries[token][1]


def example_archive(training=False) -> bytes:
    entries = ({f"документ-{index:02}.txt": text for index, text in enumerate(BUILTIN_TEXTS, 1)}
               if training else EXAMPLE_DOCUMENTS)
    return write_archive([(path, text.encode("utf-8")) for path, text in entries.items()])