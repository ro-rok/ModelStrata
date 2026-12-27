"""
What survives a restart: the session record, the uploaded file exactly as received, and the last scores.
Fitted models are never written here.
"""
from datetime import datetime, timedelta, timezone
from typing import Any

from bson.binary import Binary
from pymongo import MongoClient, errors

from app.config import MONGODB_COLLECTION, MONGODB_DB, MONGODB_URI, SESSION_DAYS

if not MONGODB_URI:
    raise RuntimeError("MONGODB_URI is not set. Set it in the environment and start again.")
_client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
try:
    _client.admin.command("ping")
except errors.PyMongoError as exc:
    # The connection string can hold a password, so neither it nor the driver's message is repeated.
    raise RuntimeError(f"Unable to connect to MongoDB ({type(exc).__name__}). Check MONGODB_URI.") from None

_db = _client[MONGODB_DB]
_sessions = _db["sessions"]
_datasets = _db["datasets"]
_results = _db["training_results"]
_legacy_jobs = _db[MONGODB_COLLECTION]   # written by earlier versions; only ever deleted from now

# A session's file and scores carry the same expires_at, so everything about an upload goes together.
for _collection in (_sessions, _datasets, _results):
    try:
        _collection.create_index("expires_at", expireAfterSeconds=0)
    except errors.PyMongoError as exc:
        print(f"Warning: {_collection.name} will not expire on its own: {type(exc).__name__}")

# A MongoDB document holds 16 MB.
MAX_STORED_BYTES = 15 * 1024 * 1024


def now() -> datetime:
    """Naive UTC, which is what the driver returns."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def new_expiry() -> datetime:
    return now() + timedelta(days=SESSION_DAYS)


def create_session(document: dict[str, Any]) -> None:
    _sessions.insert_one({**document, "created_at": now(), "updated_at": now()})


def find_session(session_id: str) -> dict[str, Any] | None:
    document = _sessions.find_one({"session_id": session_id})
    if not document or document.get("expires_at") is None or document["expires_at"] <= now():
        return None
    document.pop("_id", None)
    return document


def update_session(session_id: str, fields: dict[str, Any]) -> None:
    _sessions.update_one({"session_id": session_id}, {"$set": {**fields, "updated_at": now()}})


def extend_session(session_id: str, expires_at: datetime) -> None:
    for collection in (_sessions, _datasets, _results):
        collection.update_one({"session_id": session_id}, {"$set": {"expires_at": expires_at}})


def delete_session(session_id: str) -> None:
    """Every record this session ever wrote."""
    for collection in (_sessions, _datasets, _results):
        collection.delete_many({"session_id": session_id})
    _legacy_jobs.delete_many({"id": session_id})


def save_file(session_id: str, compressed: bytes, expires_at: datetime) -> bool:
    if len(compressed) > MAX_STORED_BYTES:
        return False
    _datasets.update_one(
        {"session_id": session_id},
        {"$set": {"session_id": session_id, "file_gzip": Binary(compressed), "expires_at": expires_at}},
        upsert=True)
    return True


def load_file(session_id: str) -> bytes | None:
    document = _datasets.find_one({"session_id": session_id}, {"file_gzip": 1})
    stored = (document or {}).get("file_gzip")
    return bytes(stored) if stored is not None else None


def save_results(session_id: str, payload: dict[str, Any], expires_at: datetime) -> None:
    _results.update_one(
        {"session_id": session_id},
        {"$set": {"session_id": session_id, "payload": payload, "expires_at": expires_at}},
        upsert=True)


def load_results(session_id: str) -> dict[str, Any] | None:
    document = _results.find_one({"session_id": session_id})
    return (document or {}).get("payload")
