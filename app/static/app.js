const state = {
  documentId: null,
  history: [],
};

const backendStatus = document.getElementById("backend-status");
const documentStatus = document.getElementById("document-status");
const uploadForm = document.getElementById("upload-form");
const uploadButton = document.getElementById("upload-button");
const uploadFeedback = document.getElementById("upload-feedback");
const pdfFileInput = document.getElementById("pdf-file");
const summary = document.getElementById("document-summary");
const summaryFilename = document.getElementById("summary-filename");
const summaryPages = document.getElementById("summary-pages");
const summaryChunks = document.getElementById("summary-chunks");
const chatForm = document.getElementById("chat-form");
const askButton = document.getElementById("ask-button");
const questionInput = document.getElementById("question");
const topKInput = document.getElementById("top-k");
const conversation = document.getElementById("conversation");
const retrievedChunks = document.getElementById("retrieved-chunks");

document.addEventListener("DOMContentLoaded", () => {
  void loadHealth();
});

pdfFileInput.addEventListener("change", () => {
  const file = pdfFileInput.files?.[0];
  if (file) {
    setFeedback(`Archivo listo para procesar: ${file.name}`, "warning");
  }
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const file = pdfFileInput.files?.[0];
  if (!file) {
    setFeedback("Seleccione un archivo PDF antes de procesar.", "warning");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  setFeedback("Procesando PDF: extrayendo texto, creando chunks y generando embeddings...", "warning");
  uploadButton.disabled = true;

  try {
    const response = await fetch("/api/documents", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "No se pudo procesar el PDF.");
    }

    state.documentId = data.document_id;
    state.history = [];
    enableQuestionFlow(true);
    documentStatus.textContent = data.filename;
    summary.classList.remove("hidden");
    summaryFilename.textContent = data.filename;
    summaryPages.textContent = String(data.pages);
    summaryChunks.textContent = String(data.chunks);
    setFeedback(data.message, "success");
    renderConversation();
    renderChunks([]);
  } catch (error) {
    setFeedback(error.message, "error");
    enableQuestionFlow(Boolean(state.documentId));
  } finally {
    uploadButton.disabled = false;
  }
});

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const question = questionInput.value.trim();
  const topK = Number(topKInput.value || 4);

  if (!state.documentId) {
    setFeedback("Primero debe procesar un PDF.", "warning");
    return;
  }
  if (!question) {
    setFeedback("Escriba una pregunta antes de consultar el documento.", "warning");
    return;
  }

  askButton.disabled = true;
  questionInput.disabled = true;
  setFeedback("Buscando chunks relevantes y generando respuesta con el LLM...", "warning");

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        document_id: state.documentId,
        question,
        top_k: topK,
      }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "No se pudo generar la respuesta.");
    }

    state.history.unshift({
      question,
      answer: data.answer,
      warning: data.warning,
      usedContext: data.used_context,
      chunks: data.retrieved_chunks,
    });
    renderConversation();
    renderChunks(data.retrieved_chunks);
    questionInput.value = "";
    setFeedback(
      data.used_context
        ? "Respuesta generada correctamente a partir del contexto recuperado."
        : "La respuesta fue conservadora porque el contexto recuperado no fue suficiente.",
      data.used_context ? "success" : "warning",
    );
  } catch (error) {
    setFeedback(error.message, "error");
  } finally {
    askButton.disabled = false;
    questionInput.disabled = false;
    questionInput.focus();
  }
});

async function loadHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    if (!response.ok) {
      throw new Error("No fue posible consultar el backend.");
    }

    backendStatus.textContent = data.openai_configured
      ? "Listo para procesar PDFs"
      : "Falta OPENAI_API_KEY";

    if (!data.openai_configured) {
      setFeedback(
        "Configure OPENAI_API_KEY en .env antes de procesar documentos.",
        "warning",
      );
    }
  } catch (error) {
    backendStatus.textContent = "Backend no disponible";
    setFeedback(error.message, "error");
  }
}

function enableQuestionFlow(enabled) {
  askButton.disabled = !enabled;
  questionInput.disabled = !enabled;
  if (!enabled) {
    questionInput.value = "";
  }
}

function setFeedback(message, tone) {
  uploadFeedback.textContent = message;
  uploadFeedback.className = `feedback ${tone}`;
}

function renderConversation() {
  if (state.history.length === 0) {
    conversation.innerHTML = `
      <article class="message placeholder">
        <h3>Documento listo</h3>
        <p>Haga una pregunta para ejecutar la búsqueda semántica y la respuesta con contexto recuperado.</p>
      </article>
    `;
    return;
  }

  conversation.innerHTML = state.history
    .map(
      (item) => `
        <article class="message">
          <div class="question-label">Pregunta</div>
          <p class="question-text">${escapeHtml(item.question)}</p>
          <div class="answer-label">Respuesta</div>
          <p>${formatMultilineText(item.answer)}</p>
          ${
            item.warning
              ? `<div class="warning-badge">${escapeHtml(item.warning)}</div>`
              : ""
          }
        </article>
      `,
    )
    .join("");
}

function renderChunks(chunks) {
  if (!chunks || chunks.length === 0) {
    retrievedChunks.innerHTML = `
      <article class="chunk-card placeholder">
        <h3>Sin resultados todavía</h3>
        <p>Aquí aparecerán los top-k fragmentos recuperados con sus páginas y similitud.</p>
      </article>
    `;
    return;
  }

  retrievedChunks.innerHTML = chunks
    .map(
      (chunk) => `
        <article class="chunk-card ${chunk.score < 0.35 ? "low" : ""}">
          <div class="meta">
            <strong>Página ${chunk.page_number}</strong>
            <span>Chunk #${chunk.chunk_id}</span>
          </div>
          <h3>Fragmento recuperado</h3>
          <p>${formatMultilineText(chunk.text)}</p>
          <div class="score-badge">Similitud: ${Number(chunk.score).toFixed(4)}</div>
        </article>
      `,
    )
    .join("");
}

function formatMultilineText(value) {
  return escapeHtml(value).replace(/\n/g, "<br>");
}

function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}
