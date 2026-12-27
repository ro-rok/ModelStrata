from fastapi import APIRouter, File, UploadFile

from app import config, sessions
from app.ml import libraries

router = APIRouter()


@router.post("/file")
def upload_dataset(file: UploadFile = File(...)):
    """Read a CSV or XLSX file and open a session. The returned token is needed for every later request."""
    with sessions.parse_slot():  # held from the first copy of the file in memory until it is saved
        contents = file.file.read(config.MAX_UPLOAD_BYTES + 1)
        if len(contents) > config.MAX_UPLOAD_BYTES:
            raise sessions.error(413, "FILE_TOO_LARGE",
                                 f"The file is larger than {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        session, token = sessions.create(contents, (file.filename or "upload.csv")[:200])
    libraries.load_in_background()
    return {
        "session_id": session.session_id,
        "session_token": token,
        "filename": session.filename,
        "file_size": len(contents),
        "row_count": len(session.df),
        "column_count": len(session.df.columns),
        "schema": session.schema,
        "suggested_target": session.recipe.target,
        "recoverable": session.recoverable,
        "expires_at": session.expires_at.isoformat() + "Z",
    }
