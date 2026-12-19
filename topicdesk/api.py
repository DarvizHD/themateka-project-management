from collections import deque
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from .archives import EXTENSIONS, MAX_DOCS, MAX_ENTRIES, MAX_TEXT, MAX_TOTAL, MAX_UPLOAD, read_archive
from .domain.model import MAX_TOPICS, MIN_TOPICS
from .errors import UserError
from .schemas import CorpusInspection, HealthInfo, ModelInfo, ServiceLimits, SortResponse
from .service import ExportCache, Workspace, example_archive
from .storage import ModelStore

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
UPLOAD_PATHS = {"/api/sort", "/api/sort/archive", "/api/corpus/inspect", "/api/model/train"}
MAX_BODY = MAX_UPLOAD + 64 * 1024  # allowance for the multipart envelope
ZIP_RESPONSE = {200: {"content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}},
                      "description": "ZIP-архив"}}


class LimitUploadBody:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"].rstrip("/") not in UPLOAD_PATHS:
            await self.app(scope, receive, send)
            return
        size = 0
        chunks = deque()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            size += len(message.get("body", b""))
            if size > MAX_BODY:
                await JSONResponse({"detail": "ZIP должен весить не больше 10 МиБ."}, 413)(scope, receive, send)
                return
            chunks.append(message)
            if not message.get("more_body"):
                break

        async def replay():
            return chunks.popleft() if chunks else await receive()

        await self.app(scope, replay, send)


def _read(file: UploadFile):
    if not (file.filename or "").casefold().endswith(".zip"):
        raise UserError("Выберите архив с расширением .zip.")
    return read_archive(file.file.read(MAX_UPLOAD + 1))


def _zip(data: bytes, filename: str) -> Response:
    return Response(data, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{filename}"',
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
    })


def create_app(model_path: Path | None = None, exports: ExportCache | None = None) -> FastAPI:
    path = model_path if model_path is not None else Path(os.environ.get("TOPICDESK_MODEL", ROOT / "runtime" / "model.npz"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.workspace = Workspace(ModelStore(path))
        app.state.exports = exports if exports is not None else ExportCache()
        yield

    app = FastAPI(title="Тематека API", version="1.0.0", lifespan=lifespan,
                  description="Тематическое моделирование коллекций текстовых документов в ZIP.")
    app.add_middleware(LimitUploadBody)
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")

    @app.exception_handler(UserError)
    async def user_error(_: Request, error: UserError):
        return JSONResponse({"detail": str(error)}, status_code=error.status)

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(WEB / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/model", summary="Состояние активной модели", response_model=ModelInfo)
    def model(request: Request):
        return request.app.state.workspace.model.info()

    @app.get("/api/health", summary="Готовность приложения", response_model=HealthInfo)
    def health(request: Request, response: Response):
        active = request.app.state.workspace.model
        response.headers["Cache-Control"] = "no-store"
        return {"status": "ok", "model_version": active.version, "model_source": active.source}

    @app.get("/api/limits", summary="Ограничения входных данных", response_model=ServiceLimits)
    def limits(response: Response):
        response.headers["Cache-Control"] = "no-store"
        return {"max_upload_bytes": MAX_UPLOAD, "max_document_bytes": MAX_TEXT,
                "max_total_bytes": MAX_TOTAL, "max_documents": MAX_DOCS, "max_entries": MAX_ENTRIES,
                "min_topics": MIN_TOPICS, "max_topics": MAX_TOPICS, "extensions": sorted(EXTENSIONS)}

    @app.get("/api/examples/sort.zip", summary="Пример для сортировки", response_class=Response, responses=ZIP_RESPONSE)
    def demo_archive():
        return _zip(example_archive(), "themateka-example.zip")

    @app.get("/api/examples/training.zip", summary="Пример обучающего корпуса", response_class=Response, responses=ZIP_RESPONSE)
    def demo_training():
        return _zip(example_archive(training=True), "themateka-training.zip")

    @app.post("/api/corpus/inspect", summary="Проверить и структурировать корпус", response_model=CorpusInspection)
    def inspect(request: Request, file: Annotated[UploadFile, File()]):
        return request.app.state.workspace.inspect(_read(file))

    @app.post("/api/model/train", summary="Обучить и сохранить модель", response_model=ModelInfo)
    def train(request: Request, file: Annotated[UploadFile, File()],
              topics: Annotated[int, Form(ge=MIN_TOPICS, le=MAX_TOPICS)]):
        return request.app.state.workspace.train(_read(file), topics).info()

    @app.post("/api/model/reset", summary="Восстановить стартовую модель", response_model=ModelInfo)
    def reset(request: Request):
        return request.app.state.workspace.reset().info()

    @app.post("/api/sort", summary="Распределить документы: отчёт и ссылка на ZIP", response_model=SortResponse)
    def sort(request: Request, file: Annotated[UploadFile, File()]):
        report, archive = request.app.state.workspace.classify(_read(file))
        token = request.app.state.exports.put(archive)
        return {**report, "download_url": f"/api/exports/{token}.zip"}

    @app.post("/api/sort/archive", summary="Распределить документы и сразу получить ZIP",
              response_class=Response, responses=ZIP_RESPONSE)
    def sort_archive(request: Request, file: Annotated[UploadFile, File()]):
        _, archive = request.app.state.workspace.classify(_read(file))
        return _zip(archive, "themateka-result.zip")

    @app.get("/api/exports/{token}.zip", summary="Скачать временный ZIP с результатом",
             response_class=Response, responses=ZIP_RESPONSE)
    def download(request: Request, token: str):
        return _zip(request.app.state.exports.get(token), "themateka-result.zip")

    return app


app = create_app()