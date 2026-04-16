
# PDF Atlas RAG

Aplicación web tipo **Chat with your PDF** construida con `FastAPI + HTML/CSS/JS`, orientada a demostrar de forma práctica un pipeline completo de retrieval:

`PDF -> extracción de texto -> chunks -> embeddings -> vector store -> semantic search -> contexto -> respuesta final`

## Objetivo

El sistema permite:

- subir un archivo PDF desde una interfaz web;
- extraer su texto con `pypdf`;
- dividirlo en fragmentos con una estrategia tipo `RecursiveCharacterTextSplitter`;
- generar embeddings para cada chunk;
- almacenarlos en un vector store real usando `FAISS`;
- recuperar los fragmentos más relevantes ante una pregunta;
- generar una respuesta final con un LLM usando solo el contexto recuperado;
- visualizar los `top-k` chunks recuperados con página y puntaje de similitud.

## Arquitectura

```mermaid
flowchart LR
    A["Usuario sube PDF"] --> B["FastAPI recibe archivo"]
    B --> C["pypdf extrae texto por página"]
    C --> D["Chunking con RecursiveCharacterTextSplitter"]
    D --> E["Embeddings de OpenAI"]
    E --> F["FAISS IndexFlatIP"]
    G["Pregunta del usuario"] --> H["Embedding de la pregunta"]
    H --> I["Semantic search top-k en FAISS"]
    F --> I
    I --> J["Contexto recuperado"]
    J --> K["LLM genera respuesta"]
    K --> L["UI muestra respuesta + chunks"]
```

## Tecnologías usadas

- **Backend:** Python, FastAPI
- **Frontend:** HTML, CSS, JavaScript
- **Lectura de PDF:** pypdf
- **Chunking:** langchain-text-splitters
- **Embeddings:** OpenAI Embeddings API
- **Vector Store:** FAISS local
- **LLM:** OpenAI Responses API

## Estructura del proyecto

```text
app/
  main.py
  config.py
  schemas.py
  services/
    rag_service.py
  static/
    index.html
    styles.css
    app.js
data/
  indexes/
  uploads/
requirements.txt
.env.example
README.md
```

## Flujo del sistema

1. El usuario sube un PDF desde la UI.
2. El backend extrae el texto de cada página usando `pypdf`.
3. El texto se limpia y se divide en chunks.
4. Cada chunk se convierte en embedding.
5. Los embeddings se almacenan en un índice `FAISS`.
6. El usuario escribe una pregunta.
7. La pregunta también se convierte en embedding.
8. Se ejecuta una búsqueda semántica `top-k` en el vector store.
9. Los chunks más relevantes se envían como contexto al LLM.
10. El LLM responde apoyándose únicamente en ese contexto.
11. La UI muestra la respuesta y los chunks recuperados.

## Requisitos

- Python 3.11 o superior
- Una clave válida en `OPENAI_API_KEY`

## Instalación

1. Crear y activar un entorno virtual:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Instalar dependencias:

```powershell
pip install -r requirements.txt
```

3. Crear el archivo `.env` a partir del ejemplo:

```powershell
Copy-Item .env.example .env
```

4. Editar `.env` y completar al menos:

```env
OPENAI_API_KEY=su_clave_aqui
```

## Ejecución

Iniciar el servidor:

```powershell
uvicorn app.main:app --reload
```

Luego abrir en el navegador:

`http://127.0.0.1:8000`

## Cómo usar la aplicación

1. Seleccione un archivo PDF en la sección **Cargar PDF**.
2. Presione **Procesar documento**.
3. Espere a que termine la extracción, el chunking y la indexación.
4. Escriba una pregunta en la caja de texto.
5. Ajuste `top-k` si quiere recuperar más o menos fragmentos.
6. Presione **Preguntar al PDF**.
7. Revise la respuesta generada y los chunks recuperados.

## Comportamiento esperado

### Caso 1: pregunta respondible

Si el PDF contiene la información y los chunks relevantes son recuperados:

- la respuesta se genera con base en el contexto recuperado;
- la UI muestra los fragmentos utilizados;
- los chunks incluyen página y puntaje de similitud.

### Caso 2: pregunta no respondible

Si la similitud recuperada es baja o el contenido no respalda la respuesta:

- el sistema responde de forma conservadora;
- evita inventar información;
- muestra una advertencia indicando falta de contexto suficiente.

### Caso 3: archivo inválido

Si el archivo está vacío, dañado o sin texto extraíble:

- el backend responde con error controlado;
- la interfaz informa el problema sin romper la aplicación completa.

## Endpoints principales

- `GET /api/health`: estado del backend y validación básica de configuración.
- `POST /api/documents`: recibe y procesa un PDF.
- `POST /api/chat`: ejecuta retrieval semántico y genera la respuesta.

## Variables configurables

Puede ajustar el comportamiento del pipeline desde `.env`:

- `OPENAI_CHAT_MODEL`
- `OPENAI_EMBEDDING_MODEL`
- `CHUNK_SIZE`
- `CHUNK_OVERLAP`
- `RETRIEVAL_K`
- `MIN_SIMILARITY_SCORE`
- `MAX_FILE_SIZE_MB`

## Notas de diseño

- El texto se chunkifica explícitamente antes de generar embeddings.
- El vector store es real y local, usando `FAISS`.
- La recuperación usa similitud semántica sobre embeddings densos.
- La respuesta final del LLM se restringe al contexto recuperado.
- El sistema persiste el índice y la metadata del documento en `data/`.

## Mejoras posibles

- agregar OCR opcional para PDFs escaneados;
- soportar múltiples documentos en una misma sesión de chat;
- agregar citas por página dentro de la respuesta;
- persistir historial de conversaciones;
- permitir reemplazar OpenAI por otros proveedores de embeddings o LLM.


