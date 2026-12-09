
## Enterprise ERP RAG & LLM Reliability Engineering Platform

The Relay is a multi-tenant, production-grade **Enterprise ERP Retrieval-Augmented Generation (RAG)** and **LLM Reliability Engineering Platform** powered by FastAPI, SQLite/SQLAlchemy, ChromaDB, and Google Gemini.

Built for real-world enterprise operations, The Relay unifies document intelligence across **all 7 core corporate ERP domains** with strict tenant isolation, per-user file sizing and storage quotas, prompt-injection defense, PII redaction, hybrid RRF retrieval, real-time evaluation, and fault-tolerant LLM reliability engineering.

### Enterprise ERP Business Domains Supported

| Code | ERP Domain | Document Types Covered | Domain RAG Guardrails |
|---|---|---|---|
| `FIN` | **Finance & Accounting** | Invoices, Purchase Orders, Tax Returns, Balance Sheets, Expense Reports, Budget Audits | Exact numerical attribution, currency & line-item precision |
| `HRM` | **Human Resources & Talent** | Employee Handbooks, Leave/Payroll Policies, Benefits Guides, Onboarding SOPs | Tenure/eligibility precision, policy section citations |
| `SCM` | **Supply Chain & Procurement** | Vendor Agreements, RFP/RFQ Bids, Bill of Materials (BOM), Inventory & Freight SOPs | Part numbers, lead times, Incoterms & SLA penalties |
| `OPS` | **Operations & Manufacturing** | Standard Operating Procedures (SOPs), QA Manuals, ISO Standards, Maintenance Guides | Strict chronological steps, OSHA/ISO tolerance limits |
| `CRM` | **Sales, CRM & Contracts** | Master Services Agreements (MSA), Statements of Work (SOW), Pricing Rate Cards, SLAs | Deliverables, milestone schedules, liability caps & renewals |
| `GRC` | **Legal, Risk & Compliance** | SOC 2, ISO 27001, GDPR, HIPAA Compliance, NDAs, Audit Reports, Risk Assessments | Statutory clauses, governing law & audit obligations |
| `CORP` | **Corporate & General** | Executive Briefings, Board Minutes, Cross-Departmental Strategy | Grounded executive synthesis with source citations |

Traditional RAG systems primarily focus on retrieving relevant document chunks and generating responses using large language models. However, operating reliable AI applications in real-world environments introduces additional engineering challenges:

- **Retrieval quality:** Relevant information may be incomplete, irrelevant, or missing from retrieved context.
- **LLM provider limitations:** API providers enforce request, token, concurrency, and daily usage limits.
- **Traffic management:** Sudden workload spikes can increase response latency and cause request failures.
- **Retry amplification:** Uncontrolled retries can increase traffic and worsen service instability.
- **Data freshness:** Document updates can leave previously generated embeddings outdated.
- **Answer reliability:** Unsupported responses and inaccurate citations can undermine trust.
- **Performance visibility:** Without systematic evaluation, retrieval quality and system reliability are difficult to measure.

The Relay extends a document-based RAG application with an engineering framework for retrieval optimization, grounded generation, LLM provider reliability, controlled load testing, and performance benchmarking.

It brings together document intelligence, semantic and hybrid retrieval, LLM orchestration, quota-aware request management, evaluation, and observability within a unified architecture.

**Core Objective:** Build a measurable and resilient RAG system that retrieves relevant evidence, generates grounded responses, manages provider constraints, and demonstrates its performance under different workload conditions.

---

## Architecture

### 1. Document Ingestion Pipeline

Documents are transformed into searchable knowledge through an ingestion pipeline.

```text
Document Upload
      |
Document Loading and Extraction
      |
Text Cleaning and Preprocessing
      |
Recursive Character Chunking
      |
Embedding Generation
      |
Vector Storage (ChromaDB)
      |
Document Metadata and Indexing
```

### 2. RAG Retrieval and Generation Pipeline

```text
User Question
      |
Query Embedding
      |
Semantic Similarity Search
      |
Top-K Document Chunks
      |
Context Construction
      |
Grounded Prompt + Source Metadata
      |
Google Gemini API
      |
Answer Generation
      |
Citation Validation
      |
Answer + Source Citations
```

### 3. LLM Reliability Engineering Pipeline

The extended architecture introduces a reliability layer between application requests and the LLM provider.

```text
Incoming Request
       |
Request Validation
       |
Rate and Token Limiting
       |
Concurrency Management
       |
Bounded Request Queue
       |
LLM Provider / Stand-in Provider
       |
Error Classification
       |
Retry and Backoff Management
       |
Response and Structured Logging
       |
Performance Metrics
```

The reliability pipeline is the target extension of the existing RAG application. Its individual components should be identified as implemented only after integration and testing.

---

## Retrieval Pipeline

The retrieval and generation workflow consists of the following stages:

1. **Query Submission:** The user submits a question through the document chat interface.
2. **Query Embedding:** The question is converted into a vector representation using `sentence-transformers/all-MiniLM-L6-v2`.
3. **Semantic Retrieval:** ChromaDB performs similarity search using cosine distance to retrieve relevant document chunks.
4. **Hybrid Retrieval:** An optional retrieval enhancement combines semantic similarity with keyword-based matching to improve candidate relevance.
5. **Context Construction:** Retrieved chunks are assembled with their associated source metadata.
6. **Grounded Prompt Generation:** LangChain's `ChatPromptTemplate` constructs a context-aware prompt and instructs Gemini to answer using the supplied evidence.
7. **Answer Generation:** Google Gemini generates the response based on the retrieved context.
8. **Citation Association:** Source information, including document name, page number, and chunk ID, is associated with the response.
9. **Conversation Update:** The answer and relevant source information are returned to the user while updating conversation history.

---

## Embeddings & ChromaDB

The application uses Hugging Face's `sentence-transformers/all-MiniLM-L6-v2` model to generate semantic embeddings.

**Embedding configuration:**

| Property | Configuration |
|---|---|
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding Dimensions | 384 |
| Vector Database | ChromaDB |
| Similarity Metric | Cosine similarity |
| Vector Normalization | L2 normalization |
| Storage | Persistent local ChromaDB collection |
| Database Location | `database/chroma_db/` |

All embeddings are normalized before storage to support consistent cosine similarity calculations.

Document chunks and associated metadata are stored in ChromaDB, including:

- Document ID
- Document name
- Page number
- Chunk ID
- Chunk index

This metadata enables source tracking and citation association during retrieval and response generation.

---

## LangChain & Gemini Integration

The application uses LangChain to coordinate document processing, retrieval, prompt construction, and LLM interaction.

- **Document Loading:** LangChain's `PyPDFLoader`, `TextLoader`, and supported document loaders extract text from uploaded files.
- **Text Splitting:** `RecursiveCharacterTextSplitter` divides documents into manageable chunks while preserving contextual continuity.
- **Embeddings:** Sentence Transformers generates vector representations for document chunks and user queries.
- **Vector Storage:** ChromaDB stores embeddings, document chunks, and metadata.
- **LLM Integration:** Google Gemini is integrated through `langchain-google-genai` using `ChatGoogleGenerativeAI`.
- **Prompt Engineering:** `ChatPromptTemplate` constructs grounded prompts to constrain responses to the supplied context.
- **Conversation Management:** Conversation history maintains context across user interactions.

The generation pipeline is designed to reduce unsupported responses by explicitly instructing the model to rely on retrieved evidence.

---

## LLM Reliability Engineering

Beyond conventional RAG functionality, The Relay is designed to investigate the operational reliability of LLM-powered applications.

### Reliability Components

| Component | Engineering Responsibility |
|---|---|
| Rate Limiter | Controls application-level request throughput |
| Token Limiter | Tracks and manages token consumption |
| Concurrency Controller | Limits simultaneous provider requests |
| Bounded Queue | Controls pending workload |
| Backpressure | Handles excess incoming requests |
| Retry Manager | Implements bounded retries for transient failures |
| Exponential Backoff | Reduces repeated request pressure |
| Circuit Breaker | Prevents repeated calls to an unhealthy provider |
| Request Logger | Records latency, retries, token usage, and status |


### Stand-in Provider

A configurable stand-in provider can be used to simulate:

- Rate-limit responses.
- Token consumption limits.
- Request latency.
- Concurrency restrictions.
- Temporary service failures.
- Daily quota exhaustion.

This enables repeatable reliability experiments without deliberately exhausting real provider quotas.

Real and simulated benchmark measurements must remain clearly separated.

---

## Retrieval Evaluation & Benchmarking

The Relay introduces a structured evaluation framework to measure retrieval quality, answer reliability, and system performance.

### Retrieval Configurations

Initial experimental configurations:

| Configuration | Chunk Size | Top-K | Reranking |
|---|---:|---:|---|
| Baseline | 500 | 3 | No |
| Balanced | 800 | 5 | Yes |
| Advanced | 1200 | 8 | Yes |

These values are starting points for experimentation rather than proven optimal configurations.

### Evaluation Metrics

**Retrieval and answer quality**
- Correct and cited answer percentage.
- Incorrect answer percentage.
- Correct refusal percentage.
- Incorrect refusal percentage.
- Citation accuracy.
- Retrieval relevance.

**Performance and reliability**
- First-token latency: p50, p95, p99.
- Total response latency: p50, p95, p99.
- Requests per minute.
- Success rate.
- Rate-limited request percentage.
- Timeout percentage.
- Average retries per request.
- Peak queue length.
- Tokens per answer.
- Estimated cost per 1,000 answers.

### Required Benchmark Scenarios

| Scenario | Purpose |
|---|---|
| Steady Load | Establish baseline system performance |
| Burst Load | Evaluate sudden increases in request volume |
| Sustained Overload | Measure behavior under sustained excess demand |
| Reduced RPM | Evaluate application behavior with a reduced request limit |
| Daily Budget Exhaustion | Validate quota-exhaustion handling using simulation |

### Benchmark Data

Raw measurements are recorded in `results.csv`, with one row per logical request.

```csv
request_id,scenario,source,start_time,first_token_ms,total_ms,status,retries,tokens_in,tokens_out,retrieval_setting,answer_grade
```

## Setup

### Prerequisites

- Python 3.11 or compatible version
- Git
- Google Gemini API key
- Internet connectivity

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd THE-RELAY
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Linux / macOS**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

**Vercel / Serverless & Core Mode (Zero-Torch, <90 MB bundle):**

```bash
pip install -r requirements.txt
```

**Full Local ML Mode (ChromaDB + SentenceTransformers + LangChain):**

```bash
pip install -r requirements-local.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root and add your OpenRouter (recommended) or Google Gemini API key:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_MODEL=openrouter/auto
OPENROUTER_FALLBACK_MODELS=google/gemini-4-hydrogen,nvidia/nemotron-3.5-lightning:free,google/gemini-4-carbon,google/gemma-4-31b-it:free
SECRET_KEY=your_random_secret_key
```

**Security:** Never commit your `.env` file or expose API credentials in source code.

### 5. Run the Application

```bash
python app.py
```

Open your browser and visit:

```text
http://localhost:5000
```

### 6. Run Tests

```bash
# Run with standard Python unittest:
python -m unittest discover tests/

# Or run with pytest:
pytest tests/ -v
```

### 7. Deploy to Vercel (Serverless FastAPI)

The repository is pre-configured for **Vercel Serverless Deployment** (`framework: "fastapi"`) with [`app.py`](app.py), [`vercel.json`](vercel.json), [`.vercelignore`](.vercelignore), and lean [`requirements.txt`](requirements.txt) (<250 MB lambda limit):

- Automatic `/tmp/the_relay` writable path routing for SQLite, uploads, vector store fallback, and CSV telemetry.
- Automatic lightweight embeddings (`GOOGLE_API_KEY` Gemini Embeddings REST / deterministic L2 feature-hashing) + direct Gemini REST fallback when `torch`/`chromadb` are omitted.
- Optional external PostgreSQL persistence (`DATABASE_URL=postgresql://...` from Vercel Postgres / Neon / Supabase).

**Deploy steps:**
1. Import `adinarayana02/Enterprise-RAG-LLM-Reliability-Engineering-Platform` in the [Vercel Dashboard](https://vercel.com/new) (or run `npx vercel --prod`).
2. Add Environment Variables in Vercel Project Settings:
   - `OPENROUTER_API_KEY`: Your OpenRouter API key (`sk-or-v1-...`) for real-time routing & automatic multi-model fallback
   - `GOOGLE_API_KEY` *(optional)*: Secondary Gemini API key
   - `SECRET_KEY`: Random session secret string
   - `DATABASE_URL` *(optional)*: External PostgreSQL connection URI for persistent storage across serverless cold starts
3. Click **Deploy** — Vercel builds `app.py` natively with FastAPI and routes all paths & `/static` assets automatically.

---

## API Reference

### ERP & Document Management Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/erp/domains` | `GET` | Retrieve the 7-module ERP domain metadata registry |
| `/api/stats` | `GET` | Tenant-scoped dashboard metrics & ERP domain distribution |
| `/api/upload` | `POST` | Multi-file ingestion (PDF, DOCX, XLSX, CSV, TXT, MD) with auto/explicit ERP classification |
| `/api/documents` | `GET` | List tenant-isolated documents with optional `?erp_domain=` filter |
| `/api/documents/quota` | `GET` | Check personal storage quota & per-file upload limits |
| `/api/documents/settings` | `POST` | Update per-user max upload size limit (10–100 MB) |
| `/api/chat/ask` | `POST` | Multi-tenant ERP RAG or Agentic RAG query (`agent_mode`) with guardrails & evaluation |

### Agentic GenAI, Multi-Layer Guardrails & Agent Evals Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/agent/run` | `POST` | Execute multi-step Plan -> Rewrite -> Tool -> Observe -> Reflect Agent turn |
| `/api/agent/stream` | `POST` | Server-Sent Events (SSE) stream of reasoning trajectory & final evaluation |
| `/api/agent/tools` | `GET` | List registered RBAC-protected Enterprise Tools (`financial_calculator`, `erp_knowledge_search`, etc.) |
| `/api/agent/cache/clear` | `POST` | Clear tenant-scoped Semantic Response Cache |
| `/api/guardrails/status` | `GET` | Live Guardrails policy settings, counters & recent violation audit stream |
| `/api/guardrails/config` | `POST` | Toggle Input, Context, Tool & Output Guardrail layers at runtime |
| `/api/guardrails/check` | `POST` | Interactive Guardrails Sandbox Inspector for input/output moderation |
| `/api/agent/evals/summary` | `GET` | Aggregated Agent Eval KPIs (Tool F1, Task Completion, Pass Rate, Cache Hit Rate) |
| `/api/agent/evals/run` | `POST` | Execute `golden_agent`, `red_team` (8 adversarial vectors), or `full` suite |

### Evaluation & Benchmarking Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/eval/stats` | `GET` | Aggregated evaluation metrics (Faithfulness %, Relevance %, Citations %, Grade distribution) |
| `/api/eval/recent` | `GET` | List of recent production query evaluations with claim-level analysis |
| `/api/eval/configs` | `GET` | Active retrieval preset and available configurations |
| `/api/eval/configs` | `POST` | Switch active retrieval preset (`baseline`, `balanced`, `advanced`) |
| `/api/eval/benchmark/run` | `POST` | Execute controlled benchmark scenario (Steady Load, Burst Load, Sustained Overload, etc.) |
| `/api/eval/benchmark/status` | `GET` | Live progress, status, and summary of running/latest benchmark |
| `/api/eval/benchmark/export` | `GET` | Download raw `results.csv` dataset |

### Reliability Engineering Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/reliability/stats` | `GET` | Live telemetry (Circuit Breaker status, active concurrency, queue depth, RPM, TPM, p50/p95/p99 latencies) |
| `/api/reliability/circuit-breaker/reset` | `POST` | Manually reset Circuit Breaker to `CLOSED` |
| `/api/reliability/config` | `POST` | Update reliability tunables (max RPM, max TPM, concurrency, queue depth, provider choice) |
| `/api/reliability/standin/config` | `POST` | Configure Stand-in Provider simulator (base latency, failure rate, simulate rate limits) |

---

## Features

### Core ERP RAG & Security Features

- **7-Module Enterprise ERP Classification:** Auto-classifies uploaded documents into `finance`, `hr`, `supply_chain`, `operations`, `sales`, `legal`, or `general` and extracts fiscal periods (e.g., `Q3-2025`, `FY2026`).
- **Multi-Tenant SQLite/SQLAlchemy Storage & Privacy:** Stores salted PBKDF2/scrypt credentials, company tenants (`CompanyModel`), document metadata, permissions, and audit logs (`database/enterprise_rag.db`).
- **Per-User File Sizing & Quotas:** Users can configure personal max file sizes (10–100 MB) while enforcing tenant storage quotas.
- **Prompt Injection Defense & PII Redaction:** Detects adversarial jailbreak patterns and redacts emails, phones, SSNs, credit cards, API keys, and IPs prior to external LLM transmission.
- **Multi-Format Enterprise Ingestion:** PDF, DOCX (paragraphs + tables), Excel XLSX (multi-sheet), CSV ledgers, TXT, and Markdown.
- **Hybrid RRF Retrieval & Metadata Scoping:** Combines semantic cosine search in ChromaDB with keyword scoring and metadata filtering by `owner_username` and `erp_domain`.
- **Source Citations & Conversation Memory:** Verifies inline `[1]`, `[2]` citations with document, page, chunk, and ERP domain tags.
- **FastAPI ASGI Server:** High-performance FastAPI + Uvicorn ASGI backend with background model warm-up (`http://localhost:5000`).

### Advanced Reliability and Real-Time Production Evaluation (Implemented)

- **Real-Time Production RAG Evaluation:**
  - Automated Context Relevance evaluation for every query turn.
  - Sentence-level Groundedness / Faithfulness analysis (detects unsupported claims and hallucinations).
  - Granular Citation Validation (verifies `[1]`, `[2]` mapping directly against source chunks).
  - Industrial Answer Quality Classification (`CORRECT_AND_CITED`, `CORRECT_REFUSAL`, `INCORRECT_REFUSAL`, `INCORRECT`).
  - Real-time audit log stream and in-memory telemetry dashboard.
- **Configurable Retrieval Configurations:**
  - `Baseline`: Chunk size 500, Top-K 3, Reranking No.
  - `Balanced`: Chunk size 800, Top-K 5, Hybrid semantic + keyword reranking.
  - `Advanced`: Chunk size 1200, Top-K 8, Deep hybrid fusion.
- **LLM Reliability Engineering Layer:**
  - Sliding window Rate Limiting (RPM controls).
  - Token Limiting (TPM tracking & Daily Budget enforcement).
  - Concurrency Controller with thread-safe semaphore.
  - Bounded Request Queue with backpressure rejection (`429` / `503`).
  - Circuit Breaker with `CLOSED`, `OPEN`, and `HALF_OPEN` states, recovery probe, and manual reset.
  - Error classification (retryable vs non-retryable) with exponential backoff and randomized full jitter.
- **Provider Abstraction & Stand-in Simulation:**
  - Primary Google Gemini integration (`gemini-1.5-flash`, `gemini-1.5-pro`).
  - High-fidelity Stand-in Provider for repeatable zero-cost benchmarks (simulating latency, 429 rate limits, 503 outages, and daily quota exhaustion).
  - Optional Hugging Face inference endpoint fallback.
- **Automated Scenario Benchmarking Suite:**
  - `Steady Load`: Baseline system performance.
  - `Burst Load`: Concurrent request surges.
  - `Sustained Overload`: Bounded queue and backpressure handling.
  - `Reduced RPM`: Throttled rate limits & retry backoff.
  - `Daily Budget Exhaustion`: Quota exhaustion simulation.
  - Raw per-request measurements automatically exported to `results.csv`.
  - Latency percentiles (p50, p95, p99), success rate %, average retries, tokens per answer, and estimated cost per 1,000 answers.
- **Interactive UI Views:**
  - **Agent Studio & Evals Workspace:** Multi-step Agent Reasoning Trajectory viewer, RBAC Tool Registry, Golden Agent Benchmark Runner & 8-Vector Red-Team Suite.
  - **AI Guardrails Center:** 6-layer interactive policy controls (Injection/Base64 Shield, PII DLP, Toxicity/Harm, Topic Scope Rails, Tool AST RBAC, Hallucination Gate) & Sandbox Tester.
  - Dedicated RAG Evaluation Dashboard with real-time scorecards, quality distribution, and audit log.
  - Dedicated Reliability & Load Testing Dashboard with live circuit breaker controls, stand-in simulator tunables, and benchmark runner.
  - Live per-message evaluation badge in Document Chat with expandable claim-by-claim grounding inspection and Agent Trajectory drawer.

---

## Project Engineering Principles

The Relay follows a set of engineering principles for building reliable LLM-powered applications:

1. **Evidence over assumptions:** Responses should be grounded in retrieved source material.
2. **Measurable retrieval:** Retrieval configurations should be evaluated against a consistent question set.
3. **Controlled resource usage:** Requests, tokens, and concurrency should be managed explicitly.
4. **Bounded failure handling:** Retries and queues should have well-defined limits.
5. **Data freshness:** Updated documents should be reindexed and validated safely.
6. **Reproducible experiments:** Benchmark results should be traceable to raw request-level data.
7. **Responsible provider usage:** Real API tests should respect account quotas and provider policies.
8. **Observability:** Latency, failures, token usage, and answer quality should be measurable.

---


