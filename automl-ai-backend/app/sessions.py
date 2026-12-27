"""Creating, opening and changing sessions, and the access check every session endpoint goes through."""
import gzip
import hashlib
import hmac
import secrets
import threading
import uuid
import zipfile
from contextlib import contextmanager
from io import BytesIO

import pandas as pd
from fastapi import Header, Query

from app import config, store
from app.ml import inspect as recipe_inspect
from app.ml.errors import PipelineError
from app.ml.recipe import Recipe, recipe_hash
from app.ml.values import BOOLEAN, NUMERIC, kind_of, to_json
from app.utils import mongodb_client as db
from app.utils.error_responses import APIError
from app.utils.logger import log

SCHEMA_KINDS = {NUMERIC: "numerical", BOOLEAN: "boolean", "text": "categorical"}
_compute = threading.BoundedSemaphore(config.MAX_CONCURRENT_PREDICTIONS)
_parsing = threading.BoundedSemaphore(config.MAX_CONCURRENT_PARSES)


def error(status: int, code: str, message: str, action: str | None = None, **details) -> APIError:
    return APIError(status, code, message, action, details or None)


def session_missing() -> APIError:
    # One answer for "unknown", "expired" and "wrong token", so ids cannot be probed.
    return error(404, "SESSION_NOT_FOUND", "Session not found. It may have expired.", "Upload the file again")


@contextmanager
def compute_slot(wait: float = 15):
    """Previews and predictions share a small number of slots so they cannot pile up in memory."""
    if not _compute.acquire(timeout=wait):
        raise error(429, "BUSY", "The server is busy with other requests. Try again in a moment.")
    try:
        yield
    finally:
        _compute.release()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


@contextmanager
def parse_slot(wait: float = 20):
    """
    Uploads and restores take turns: reading, describing, compressing and saving a table all use memory on top of
    it. Waiting is within the request time limit.
    """
    if not _parsing.acquire(timeout=wait):
        raise error(429, "BUSY", "The server is busy reading other files. Try again in a moment.")
    try:
        yield
    finally:
        _parsing.release()


def _check_unpacked_size(contents: bytes) -> None:
    """Refuse a workbook before it is expanded. zipfile never reads past the size an entry declares."""
    try:
        with zipfile.ZipFile(BytesIO(contents)) as archive:
            unpacked = sum(entry.file_size for entry in archive.infolist())
    except zipfile.BadZipFile:
        return  # the reader reports it as unreadable
    if unpacked > config.MAX_XLSX_UNPACKED_BYTES:
        raise error(413, "FILE_TOO_LARGE",
                    f"The workbook is over {config.MAX_XLSX_UNPACKED_BYTES // (1024 * 1024)} MB once unpacked. "
                    "Save it as CSV or use a smaller table.")


def parse_file(contents: bytes, filename: str) -> pd.DataFrame:
    """The one way an uploaded file is read, both at upload and when it is restored."""
    name = filename.lower()
    if not name.endswith((".csv", ".xlsx")):
        raise error(415, "INVALID_FILE_FORMAT", "Only CSV and XLSX files are supported.")
    if not contents.strip():
        raise error(422, "EMPTY_FILE", "The file is empty.")
    if name.endswith(".xlsx"):
        _check_unpacked_size(contents)
    try:
        if name.endswith(".xlsx"):
            df = pd.read_excel(BytesIO(contents), engine="openpyxl")
        else:
            if b"\x00" in contents[:4096]:
                raise ValueError("the file is not text")
            try:
                df = pd.read_csv(BytesIO(contents))
            except UnicodeDecodeError:
                df = pd.read_csv(BytesIO(contents), encoding="latin-1")
    except Exception as exc:
        reason = (str(exc).splitlines() or ["unreadable"])[0][:200]
        raise error(422, "UNREADABLE_FILE", f"The file could not be read: {reason}") from exc
    if df.empty or not len(df.columns):
        raise error(422, "EMPTY_FILE", "The file has no rows of data.")
    if len(df.columns) > config.MAX_COLUMNS:
        raise error(413, "TOO_MANY_COLUMNS", f"The file has more than {config.MAX_COLUMNS} columns.")
    if len(df) > config.MAX_ROWS or len(df) * len(df.columns) > config.MAX_CELLS:
        raise error(413, "TOO_MANY_ROWS",
                    f"The table has {len(df):,} rows and {len(df.columns)} columns. This server takes up to "
                    f"{config.MAX_ROWS:,} rows and {config.MAX_CELLS:,} cells.")
    names = [str(c) for c in df.columns]
    if len(set(names)) != len(names):
        raise error(422, "DUPLICATE_COLUMNS", "Two columns have the same name.")
    df.columns = names
    df.index = pd.RangeIndex(len(df))  # the row id: position in the uploaded file
    return df


def schema_of(df: pd.DataFrame) -> list[dict]:
    out = []
    for column in df.columns:
        series = df[column]
        out.append({
            "column": column,
            "dtype": str(series.dtype),
            "inferred_type": "datetime" if pd.api.types.is_datetime64_any_dtype(series)
            else SCHEMA_KINDS[kind_of(series)],
            "null_count": int(series.isna().sum()),
            "unique_count": int(series.nunique()),
            "sample_values": [to_json(v) for v in series.dropna().head(3)],
        })
    return out


def suggest_target(df: pd.DataFrame) -> str:
    for column in df.columns:
        lower = column.lower()
        if "target" in lower or "label" in lower or lower == "y":
            return column
    return df.columns[-1]


def create(contents: bytes, filename: str) -> tuple[store.Session, str]:
    df = parse_file(contents, filename)
    token = secrets.token_urlsafe(32)
    session = store.Session(
        session_id=str(uuid.uuid4()), token_hash=_hash_token(token), filename=filename, df=df,
        schema=schema_of(df), recipe=Recipe(target=suggest_target(df)), revision=1, expires_at=db.new_expiry())
    try:
        db.create_session({
            "session_id": session.session_id, "token_hash": session.token_hash, "filename": filename,
            "file_size": len(contents), "row_count": len(df), "column_count": len(df.columns),
            "recipe": session.recipe.model_dump(mode="json"), "recipe_revision": session.revision,
            "expires_at": session.expires_at})
    except Exception as exc:
        log.error("Could not record a session", error=type(exc).__name__)
        raise error(503, "STORAGE_UNAVAILABLE", "The server cannot save sessions right now. Try again later.") from exc
    try:
        session.recoverable = db.save_file(session.session_id, gzip.compress(contents, 6), session.expires_at)
    except Exception as exc:
        log.warning("Could not store an uploaded file", error=type(exc).__name__)
        session.recoverable = False
    store.sessions.put(session)
    return session, token


def require_session(
    session_id: str = Query(..., max_length=64),
    x_session_token: str | None = Header(None, max_length=200),
) -> store.Session:
    """The session id alone opens nothing: the token handed out at upload is needed too."""
    document = db.find_session(session_id)
    stored = (document or {}).get("token_hash")
    if not stored or not x_session_token or not hmac.compare_digest(stored, _hash_token(x_session_token)):
        raise session_missing()
    cached = store.sessions.get(session_id)
    if cached and cached.token_hash == stored:
        return cached
    compressed = db.load_file(session_id)
    if compressed is None:
        raise error(409, "RAW_DATA_UNAVAILABLE",
                    "The server no longer has the uploaded file for this session, so it cannot evaluate correctly.",
                    "Upload the file again")
    with parse_slot():
        cached = store.sessions.get(session_id)  # another request may have restored it while this one waited
        if cached and cached.token_hash == stored:
            return cached
        df = parse_file(gzip.decompress(compressed), document["filename"])
        session = store.Session(
            session_id=session_id, token_hash=stored, filename=document["filename"], df=df, schema=schema_of(df),
            recipe=Recipe.model_validate(document["recipe"]), revision=document["recipe_revision"],
            expires_at=document["expires_at"])
        store.sessions.put(session)
    return session


def check_recipe(session: store.Session, recipe: Recipe) -> dict:
    with compute_slot():
        return recipe_inspect.report(session.df, recipe)


def save_recipe(session: store.Session, recipe: Recipe) -> int:
    """Store a recipe that has already been checked. Returns how many fitted models it made useless."""
    with session.lock:
        if recipe == session.recipe:
            return 0
        db.update_session(session.session_id, {
            "recipe": recipe.model_dump(mode="json"), "recipe_revision": session.revision + 1})
        session.recipe = recipe
        session.revision += 1
        session.last_prediction = None
        return store.models.invalidate(session.session_id, recipe_hash(recipe))


def require_valid(session: store.Session, recipe: Recipe) -> dict:
    found = check_recipe(session, recipe)
    if not found["ok"]:
        first = found["errors"][0]
        raise PipelineError(first["message"], first.get("code", "INVALID_RECIPE"), first.get("step_id"))
    return found
