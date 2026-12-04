from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from aroe.intake.models import AcceptedRun
from aroe.intake.validation import InputLimitExceeded, InvalidInput, UnsupportedFormat

router = APIRouter()


@router.post(
    "/runs",
    status_code=201,
    responses={
        413: {"description": "Upload limit exceeded"},
        415: {"description": "Unsupported upload format"},
    },
)
def create_run(
    request: Request,
    question: Annotated[str, Form()],
    files: Annotated[list[UploadFile] | None, File()] = None,
) -> AcceptedRun:
    uploads = [(upload.filename or "unnamed.pdf", upload.file) for upload in files or ()]
    try:
        return request.app.state.run_store.accept(question, uploads)
    except InvalidInput as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except UnsupportedFormat as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except InputLimitExceeded as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
