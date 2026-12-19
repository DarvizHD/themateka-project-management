from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
import re
import stat
import unicodedata
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, is_zipfile
import zlib

from .errors import UserError

MAX_UPLOAD = 10 * 1024**2
MAX_TOTAL = 20 * 1024**2
MAX_TEXT = 512 * 1024
MAX_DOCS = 200
MAX_ENTRIES = 2 * MAX_DOCS
EXTENSIONS = {".txt", ".md"}
INVALID_SEGMENT = re.compile(r'[\x00-\x1f<>:"|?*]|[. ]$')
RESERVED_NAMES = {"con", "prn", "aux", "nul", "conin$", "conout$"} | {
    f"{prefix}{index}" for prefix in ("com", "lpt") for index in "123456789¹²³"
}


@dataclass(frozen=True)
class Document:
    name: str
    raw: bytes
    text: str
    encoding: str


@dataclass(frozen=True)
class Corpus:
    documents: tuple[Document, ...]
    skipped: dict[str, int]

    def summary(self) -> dict:
        return {"documents": len(self.documents), "size": sum(len(doc.raw) for doc in self.documents),
                "skipped": self.skipped, "encodings": dict(Counter(doc.encoding for doc in self.documents))}


def _name(original: str) -> str:
    name = unicodedata.normalize("NFC", original.replace("\\", "/")).removesuffix("/")
    segments = name.split("/")
    if len(name) > 200 or len(segments) > 12 or any(
        not part or INVALID_SEGMENT.search(part) or part.split(".", 1)[0].casefold() in RESERVED_NAMES
        for part in segments
    ):
        raise UserError("ZIP содержит неподдерживаемый путь к файлу.")
    return name


def _decode(raw: bytes) -> tuple[str, str] | None:
    try:
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            text, encoding = raw.decode("utf-16"), "UTF-16"
        else:
            try:
                text, encoding = raw.decode("utf-8-sig"), "UTF-8"
            except UnicodeDecodeError:
                text, encoding = raw.decode("cp1251"), "Windows-1251"
                if sum("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in text) < 3:
                    return None
    except UnicodeDecodeError:
        return None
    if any(unicodedata.category(ch) == "Cc" and ch not in "\r\n\t\f" for ch in text):
        return None
    return text, encoding


def read_archive(raw_zip: bytes) -> Corpus:
    if len(raw_zip) > MAX_UPLOAD:
        raise UserError("ZIP должен весить не больше 10 МиБ.", 413)
    if not is_zipfile(BytesIO(raw_zip)):
        raise UserError("Не удалось открыть ZIP. Проверьте формат и целостность архива.")
    docs, skipped, seen = [], Counter(), set()
    count = total = 0
    try:
        with ZipFile(BytesIO(raw_zip)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_ENTRIES:
                raise UserError("В ZIP допускается не более 400 записей, включая папки.", 413)
            for entry in entries:
                name = _name(entry.orig_filename)
                path = PurePosixPath(name)
                if stat.S_ISLNK(entry.external_attr >> 16):
                    raise UserError("ZIP не должен содержать символические ссылки.")
                if entry.is_dir() or entry.orig_filename.endswith("\\"):
                    continue
                if path.suffix.casefold() not in EXTENSIONS or any(part.startswith(".") or part == "__MACOSX" for part in path.parts):
                    skipped["unsupported"] += 1
                    continue
                key = name.casefold()
                if key in seen:
                    raise UserError("В ZIP есть повторяющиеся пути к текстовым файлам.")
                seen.add(key)
                count += 1
                if count > MAX_DOCS:
                    raise UserError("В ZIP допускается не более 200 текстовых файлов.", 413)
                total += entry.file_size
                if entry.file_size > MAX_TEXT or total > MAX_TOTAL:
                    raise UserError("Лимит распаковки: 512 КиБ на документ и 20 МиБ на все тексты.", 413)
                if entry.flag_bits & 1:
                    raise UserError("ZIP с паролем не поддерживается.")
                if entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
                    raise UserError("Используйте обычный ZIP со сжатием Deflate или без сжатия.")
                with archive.open(entry) as stream:
                    raw = stream.read(MAX_TEXT + 1)
                if len(raw) != entry.file_size:
                    raise UserError("Размер файла внутри ZIP не соответствует его содержимому.")
                decoded = _decode(raw)
                if not decoded:
                    skipped["encoding"] += 1
                elif not decoded[0].strip():
                    skipped["empty"] += 1
                else:
                    docs.append(Document(name, raw, *decoded))
    except (BadZipFile, zlib.error, NotImplementedError, RuntimeError, EOFError, UnicodeError) as exc:
        raise UserError("Не удалось прочитать ZIP. Попробуйте заново упаковать файлы.") from exc
    if not docs:
        raise UserError("В ZIP нет непустых читаемых документов .txt или .md.")
    if any("/".join(name.split("/")[:i]) in seen for name in seen for i in range(1, name.count("/") + 1)):
        raise UserError("Путь одного текстового файла совпадает с папкой другого.")
    return Corpus(tuple(sorted(docs, key=lambda doc: (doc.name.casefold(), doc.name))), dict(skipped))


def write_archive(files: list[tuple[str, bytes]]) -> bytes:
    stream = BytesIO()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for name, raw in files:
            archive.writestr(name, raw)
    return stream.getvalue()