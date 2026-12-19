from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from .domain.model import MAX_FEATURES, MAX_TOPICS, MIN_TOPICS, Topic, TopicModel


class ModelStore:
    """One versioned artifact. A failed write never replaces the previous model."""

    def __init__(self, path: Path):
        self.path = path

    def save(self, model: TopicModel) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"schema": 1, **model.info(), "vocabulary": model.vocabulary,
                    "topics": [asdict(topic) for topic in model.topics]}
        tmp = None
        try:
            with NamedTemporaryFile(dir=self.path.parent, suffix=".npz", delete=False) as handle:
                tmp = Path(handle.name)
                np.savez_compressed(handle, metadata=json.dumps(metadata, ensure_ascii=False),
                                    idf=model.idf, components=model.components)
                handle.flush()
                os.fsync(handle.fileno())
            tmp.replace(self.path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def load(self) -> TopicModel:
        try:
            with np.load(self.path, allow_pickle=False) as file:
                metadata = json.loads(file["metadata"].item())
                vocabulary = tuple(metadata["vocabulary"])
                topics = tuple(Topic(item["id"], item["label"], tuple(item["keywords"]), item["folder"])
                               for item in metadata["topics"])
                idf, components = file["idf"], file["components"]
            if (metadata["schema"] != 1 or not 1 <= len(vocabulary) <= MAX_FEATURES
                    or not MIN_TOPICS <= len(topics) <= MAX_TOPICS
                    or idf.shape != (len(vocabulary),) or components.shape != (len(topics), len(vocabulary))
                    or not np.isfinite(idf).all() or not np.isfinite(components).all()
                    or np.any(idf <= 0) or np.any(components < 0)):
                raise ValueError("Invalid model dimensions or values")
            for array in (idf, components):
                array.setflags(write=False)
            return TopicModel(metadata["version"], metadata["source"], metadata["trained_at"],
                              metadata["document_count"], vocabulary, idf, components, topics)
        except (BadZipFile, EOFError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Не удалось загрузить модель {self.path}. Восстановите файл из копии или переименуйте его для создания стартовой модели.") from exc