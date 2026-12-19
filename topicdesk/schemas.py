from typing import Literal

from pydantic import BaseModel, Field

ModelSource = Literal["builtin", "custom"]


class HealthInfo(BaseModel):
    status: Literal["ok"]
    model_version: str
    model_source: ModelSource


class ServiceLimits(BaseModel):
    max_upload_bytes: int
    max_document_bytes: int
    max_total_bytes: int
    max_documents: int
    max_entries: int
    min_topics: int
    max_topics: int
    extensions: list[str]


class TopicInfo(BaseModel):
    id: str
    label: str
    keywords: list[str]
    folder: str


class UsedTopic(TopicInfo):
    count: int


class ModelInfo(BaseModel):
    version: str
    source: ModelSource
    trained_at: str
    document_count: int
    feature_count: int
    topics: list[TopicInfo]


class CorpusSummary(BaseModel):
    documents: int = Field(description="Число непустых читаемых документов.")
    size: int = Field(description="Сумма размеров этих документов в байтах.")
    skipped: dict[str, int]
    encodings: dict[str, int]


class CorpusInspection(CorpusSummary):
    usable: int
    excluded: int
    max_topics: int
    suggested_topics: int | None


class FileAssignment(BaseModel):
    name: str
    path: str
    topic_id: str
    score: float | None = Field(description="Доля веса выбранной темы, не вероятность.")
    size: int
    encoding: str


class SortResponse(CorpusSummary):
    model_version: str
    model_source: ModelSource
    assigned: int
    topics: list[UsedTopic]
    files: list[FileAssignment]
    download_url: str = Field(description="Временная ссылка на результат.")