from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.schemas import ChatRequest, ChatResponse, DocumentUploadResponse, HealthResponse
from app.services.rag_service import (
    ConfigurationError,
    DocumentNotFoundError,
    DocumentProcessingError,
    PDFChatService,
)


logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)

service = PDFChatService(settings)
app = FastAPI(
    title=settings.project_name,
    description="Aplicación web RAG para conversar con un PDF.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=settings.static_dir), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(settings.static_dir / "index.html")


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(**service.health())


@app.post("/api/documents", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    filename = file.filename or ""
    if not filename:
        raise HTTPException(status_code=400, detail="Debe seleccionar un archivo PDF.")
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Solo se aceptan archivos PDF.")

    payload = await file.read()
    try:
        bundle = service.process_pdf(filename=filename, pdf_bytes=payload)
    except ConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except DocumentProcessingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensa general
        LOGGER.exception("Error inesperado procesando el PDF")
        raise HTTPException(
            status_code=500,
            detail="Ocurrió un error inesperado mientras se procesaba el PDF.",
        ) from exc

    return DocumentUploadResponse(
        document_id=bundle.document_id,
        filename=bundle.filename,
        pages=bundle.page_count,
        chunks=len(bundle.chunks),
        message="PDF procesado correctamente. Ya puede hacer preguntas.",
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat_with_document(request: ChatRequest) -> ChatResponse:
    try:
        result = service.answer_question(
            document_id=request.document_id,
            question=request.question,
            top_k=request.top_k,
        )
    except ConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensa general
        LOGGER.exception("Error inesperado respondiendo pregunta")
        raise HTTPException(
            status_code=500,
            detail="Ocurrió un error inesperado al responder la pregunta.",
        ) from exc
    return ChatResponse(**result)
