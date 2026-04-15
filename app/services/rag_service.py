from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pypdf import PdfReader

from app.config import Settings


LOGGER = logging.getLogger(__name__)


class ConfigurationError(RuntimeError):
    """Raised when required environment configuration is missing."""


class DocumentProcessingError(RuntimeError):
    """Raised when a PDF cannot be processed into searchable chunks."""


class DocumentNotFoundError(RuntimeError):
    """Raised when the requested document is not available."""


@dataclass(slots=True)
class ChunkRecord:
    chunk_id: int
    page_number: int
    text: str


@dataclass(slots=True)
class DocumentBundle:
    document_id: str
    filename: str
    page_count: int
    chunks: list[ChunkRecord]
    index: faiss.Index


class PDFChatService:
    """End-to-end RAG pipeline for PDF question answering."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.index_dir.mkdir(parents=True, exist_ok=True)
        self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, DocumentBundle] = {}
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.client = OpenAI(api_key=settings.openai_api_key) if settings.openai_api_key else None

    def health(self) -> dict[str, bool | str]:
        return {
            "status": "ok",
            "openai_configured": bool(self.settings.openai_api_key),
        }

    def process_pdf(self, filename: str, pdf_bytes: bytes) -> DocumentBundle:
        self._require_client()

        if not pdf_bytes:
            raise DocumentProcessingError("El archivo PDF está vacío.")
        if len(pdf_bytes) > self.settings.max_file_size_bytes:
            raise DocumentProcessingError(
                f"El archivo supera el límite de {self.settings.max_file_size_mb} MB."
            )

        safe_filename = Path(filename).name
        try:
            reader = PdfReader(BytesIO(pdf_bytes))
        except Exception as exc:  # pragma: no cover - depende del archivo recibido
            raise DocumentProcessingError("No fue posible leer el PDF cargado.") from exc

        page_count = len(reader.pages)
        if page_count == 0:
            raise DocumentProcessingError("El PDF no contiene páginas procesables.")

        chunks: list[ChunkRecord] = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                extracted_text = page.extract_text() or ""
            except Exception as exc:  # pragma: no cover - depende del archivo recibido
                LOGGER.warning("No se pudo extraer la página %s: %s", page_number, exc)
                continue

            cleaned_text = self._clean_text(extracted_text)
            if not cleaned_text:
                continue

            for piece in self.splitter.split_text(cleaned_text):
                normalized_piece = piece.strip()
                if not normalized_piece:
                    continue
                chunks.append(
                    ChunkRecord(
                        chunk_id=len(chunks),
                        page_number=page_number,
                        text=normalized_piece,
                    )
                )

        if not chunks:
            raise DocumentProcessingError(
                "No se pudo extraer texto legible del PDF. "
                "Si el documento es escaneado, requeriría OCR antes del pipeline RAG."
            )

        embeddings = self._embed_texts([chunk.text for chunk in chunks])
        vectors = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        document_id = uuid.uuid4().hex
        bundle = DocumentBundle(
            document_id=document_id,
            filename=safe_filename,
            page_count=page_count,
            chunks=chunks,
            index=index,
        )

        self._persist_bundle(bundle, pdf_bytes)
        self.cache[document_id] = bundle
        return bundle

    def answer_question(
        self,
        document_id: str,
        question: str,
        top_k: int | None = None,
    ) -> dict[str, object]:
        self._require_client()

        clean_question = question.strip()
        if not clean_question:
            raise ValueError("La pregunta no puede estar vacía.")

        bundle = self._load_bundle(document_id)
        k = max(1, min(top_k or self.settings.retrieval_k, len(bundle.chunks)))

        query_vector = np.array(
            [self._embed_texts([clean_question])[0]],
            dtype=np.float32,
        )
        faiss.normalize_L2(query_vector)

        scores, indices = bundle.index.search(query_vector, k)

        retrieved_chunks: list[dict[str, object]] = []
        context_chunks: list[dict[str, object]] = []
        for score, index in zip(scores[0].tolist(), indices[0].tolist()):
            if index < 0:
                continue
            chunk = bundle.chunks[index]
            payload = {
                "chunk_id": chunk.chunk_id,
                "page_number": chunk.page_number,
                "score": round(float(score), 4),
                "text": chunk.text,
            }
            retrieved_chunks.append(payload)
            if score >= self.settings.min_similarity_score:
                context_chunks.append(payload)

        if not context_chunks:
            return {
                "answer": (
                    "No encontré suficiente contexto en el PDF para responder con seguridad."
                ),
                "used_context": False,
                "warning": (
                    "Los fragmentos recuperados tuvieron baja similitud; "
                    "por eso la respuesta se mantuvo conservadora."
                ),
                "retrieved_chunks": retrieved_chunks,
            }

        answer = self._generate_answer(clean_question, context_chunks)
        return {
            "answer": answer,
            "used_context": True,
            "warning": None,
            "retrieved_chunks": retrieved_chunks,
        }

    def _require_client(self) -> OpenAI:
        if self.client is None:
            raise ConfigurationError(
                "Falta configurar OPENAI_API_KEY en el archivo .env para generar embeddings y respuestas."
            )
        return self.client

    def _embed_texts(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        client = self._require_client()
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = client.embeddings.create(
                model=self.settings.openai_embedding_model,
                input=batch,
            )
            embeddings.extend(item.embedding for item in response.data)
        return embeddings

    def _generate_answer(
        self,
        question: str,
        context_chunks: list[dict[str, object]],
    ) -> str:
        client = self._require_client()
        context = "\n\n".join(
            (
                f"[Fragmento {position} | Página {chunk['page_number']} | "
                f"Similitud {chunk['score']}]"
                f"\n{chunk['text']}"
            )
            for position, chunk in enumerate(context_chunks, start=1)
        )
        instructions = (
            "Eres un asistente de preguntas y respuestas sobre un documento PDF. "
            "Responde solo con base en el contexto recuperado. "
            "Si la respuesta no está respaldada por el contexto, indica de forma explícita "
            "que no encontraste suficiente información en el PDF. "
            "No inventes hechos. Responde en el mismo idioma de la pregunta. "
            "Cuando sea útil, menciona las páginas relevantes."
        )
        prompt = (
            f"Pregunta del usuario:\n{question}\n\n"
            f"Contexto recuperado del PDF:\n{context}\n\n"
            "Redacta una respuesta clara, precisa y apoyada en ese contexto."
        )

        response = client.responses.create(
            model=self.settings.openai_chat_model,
            instructions=instructions,
            input=prompt,
            temperature=0.2,
        )
        answer = response.output_text.strip()
        if not answer:
            raise RuntimeError("El LLM no devolvió una respuesta utilizable.")
        return answer

    def _load_bundle(self, document_id: str) -> DocumentBundle:
        cached = self.cache.get(document_id)
        if cached is not None:
            return cached

        metadata_path = self._metadata_path(document_id)
        index_path = self._index_path(document_id)
        if not metadata_path.exists() or not index_path.exists():
            raise DocumentNotFoundError("No se encontró el documento procesado solicitado.")

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        chunks = [ChunkRecord(**item) for item in metadata["chunks"]]
        bundle = DocumentBundle(
            document_id=metadata["document_id"],
            filename=metadata["filename"],
            page_count=metadata["page_count"],
            chunks=chunks,
            index=faiss.read_index(str(index_path)),
        )
        self.cache[document_id] = bundle
        return bundle

    def _persist_bundle(self, bundle: DocumentBundle, pdf_bytes: bytes) -> None:
        payload = {
            "document_id": bundle.document_id,
            "filename": bundle.filename,
            "page_count": bundle.page_count,
            "chunks": [asdict(chunk) for chunk in bundle.chunks],
        }
        self._metadata_path(bundle.document_id).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._pdf_path(bundle.document_id).write_bytes(pdf_bytes)
        faiss.write_index(bundle.index, str(self._index_path(bundle.document_id)))

    def _metadata_path(self, document_id: str) -> Path:
        return self.settings.index_dir / f"{document_id}.json"

    def _index_path(self, document_id: str) -> Path:
        return self.settings.index_dir / f"{document_id}.faiss"

    def _pdf_path(self, document_id: str) -> Path:
        return self.settings.upload_dir / f"{document_id}.pdf"

    @staticmethod
    def _clean_text(text: str) -> str:
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        normalized = re.sub(r"[ \t]+", " ", normalized)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip()
