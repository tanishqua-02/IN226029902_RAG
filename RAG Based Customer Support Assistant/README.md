# RAG-Based Customer Support Assistant
### LangGraph + ChromaDB + Human-in-the-Loop (HITL)
**Internship Project — Version 1.0 | April 2026**

---

## Project Structure

```
rag_assistant.py     # Complete working implementation (all modules)
requirements.txt     # Python dependencies
README.md            # This file

Deliverables/
  HLD_RAG_CustomerSupport.pdf     # High-Level Design Document
  LLD_RAG_CustomerSupport.pdf     # Low-Level Design Document
  TechDoc_RAG_CustomerSupport.pdf # Technical Documentation
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure LLM (optional — works in mock mode without API keys)
```bash
# Create a .env file
OPENAI_API_KEY=sk-...          # For GPT-4o
ANTHROPIC_API_KEY=sk-ant-...   # For Claude
```

Then edit `CONFIG` in `rag_assistant.py`:
```python
CONFIG["llm_provider"] = "openai"    # or "anthropic" or "mock"
```

### 3. Ingest Your PDF Knowledge Base
```bash
python rag_assistant.py ingest --path ./your_document.pdf
```

### 4. Start the Chat Interface
```bash
python rag_assistant.py chat
```

### 5. Run the HITL Agent Dashboard (in a separate terminal)
```bash
python rag_assistant.py agent
```

### 6. Run the Built-in Demo
```bash
python rag_assistant.py demo
```

---

## System Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────┐
│           LangGraph Workflow             │
│                                         │
│  retrieve_node → route_node             │
│                      │                  │
│           ┌──────────┼──────────┐       │
│         ANSWER    CLARIFY    ESCALATE   │
│           │          │          │       │
│     generate_node clarify_node escalate │
└─────────────────────────────────────────┘
    │                          │
    ▼                          ▼
  Response               HITL Queue
                         Human Agent
                         Resolution
```

---

## Core Modules

| Module | File Location | Responsibility |
|--------|--------------|----------------|
| DocumentProcessor | `rag_assistant.py` | Load & clean PDF pages |
| Chunker | `rag_assistant.py` | Split text into overlapping chunks |
| Embedder | `rag_assistant.py` | Generate vector embeddings |
| VectorStore | `rag_assistant.py` | ChromaDB persistence & retrieval |
| LLMClient | `rag_assistant.py` | LLM API abstraction layer |
| HITLQueue | `rag_assistant.py` | Escalation queue management |
| LangGraph nodes | `rag_assistant.py` | Workflow orchestration |

---

## Routing Logic

| Condition | Route |
|-----------|-------|
| max_score < 0.45 | ESCALATE (no context) |
| Legal/billing/account keywords | ESCALATE (sensitive) |
| avg_score < 0.55 | CLARIFY (partial context) |
| avg_score >= 0.55 | ANSWER (confident) |

---

## Configuration

Edit the `CONFIG` dict in `rag_assistant.py`:

```python
CONFIG = {
    "chunk_size": 600,           # Tokens per chunk
    "chunk_overlap": 100,        # Overlap between chunks
    "top_k": 5,                  # Chunks retrieved per query
    "answer_threshold": 0.55,    # Avg score to route ANSWER
    "weak_threshold": 0.45,      # Min score before ESCALATE
    "llm_provider": "mock",      # "openai" | "anthropic" | "mock"
    "chroma_path": "./chroma_db" # Where ChromaDB persists data
}
```

---

## HITL Flow

1. Query is escalated → `Ticket` created with priority (URGENT/HIGH/MEDIUM/LOW)
2. Agent opens dashboard (`python rag_assistant.py agent`)
3. Agent views query + retrieved context chunks
4. Agent provides answer and optionally adds it to knowledge base
5. Response delivered to user; KB continuously improves

---

## Testing

Run the demo to verify all components:
```bash
python rag_assistant.py demo
```

Expected output: Table showing query → route mapping with latency.

> **Note:** Mock embeddings (when sentence-transformers is not installed)  
> use deterministic random vectors. Keyword-based escalation still works correctly.  
> Install `sentence-transformers` for semantic retrieval.

---

## Evaluation Criteria Coverage

| Criterion | Coverage |
|-----------|----------|
| RAG pipeline (PDF → embed → retrieve) | ✅ Complete |
| LangGraph graph-based workflow | ✅ Complete |
| Conditional routing (3 branches) | ✅ Complete |
| HITL escalation & resolution | ✅ Complete |
| Customer support use case | ✅ Complete |
| HLD Document | ✅ Delivered |
| LLD Document | ✅ Delivered |
| Technical Documentation | ✅ Delivered |

---

*RAG Customer Support Assistant — Internship Project*
