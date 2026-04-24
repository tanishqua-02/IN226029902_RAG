"""
RAG-Based Customer Support Assistant
=====================================
Full implementation with LangGraph + HITL
Author: RAG Internship Project
Version: 1.0 | April 2026

Usage:
  pip install -r requirements.txt

  # Ingest a PDF
  python rag_assistant.py ingest --path your_document.pdf

  # Start interactive chat
  python rag_assistant.py chat

  # Open HITL agent dashboard
  python rag_assistant.py agent
"""

# ═══════════════════════════════════════════════════════════════════
# IMPORTS
# ═══════════════════════════════════════════════════════════════════
import os
import sys
import uuid
import json
import hashlib
import datetime
import argparse
import textwrap
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any, TypedDict
from collections import deque

# ─── Optional heavy imports (graceful degradation) ────────────────
try:
    import chromadb
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    print("[WARN] chromadb not installed. Using in-memory mock store.")

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False
    print("[WARN] sentence-transformers not installed. Using random mock embeddings.")

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False
    print("[WARN] PyMuPDF (fitz) not installed. PDF loading disabled.")

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from anthropic import Anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════
CONFIG = {
    "chunk_size": 600,                    # Target tokens per chunk (approx chars / 4)
    "chunk_overlap": 100,                 # Overlap between adjacent chunks
    "embedding_model": "all-MiniLM-L6-v2",
    "top_k": 5,                           # Chunks to retrieve per query
    "answer_threshold": 0.55,             # avg_score >= this → ANSWER route
    "weak_threshold": 0.45,               # max_score >= this → might answer
    "chroma_path": "./chroma_db",         # ChromaDB persistence directory
    "collection_name": "support_kb",
    "llm_provider": "mock",               # "openai" | "anthropic" | "mock"
    "openai_model": "gpt-4o",
    "anthropic_model": "claude-sonnet-4-6",
    "max_retries": 2,
    "hitl_queue_max": 100,
}

# High-stakes keywords → always escalate
ESCALATION_KEYWORDS = {
    "sue", "lawyer", "court", "legal action", "lawsuit", "legal",
    "password", "login", "account", "billing", "credit card",
    "refund", "chargeback", "dispute", "fraud", "hacked", "breach",
    "cancel subscription", "data leak", "speak to human", "human agent",
    "agent please", "real person",
}

# ═══════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════
@dataclass
class Document:
    text: str
    source: str
    page_number: int
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Chunk:
    text: str
    chunk_id: str
    source: str
    page_number: int
    chunk_index: int
    char_start: int
    char_end: int
    relevance_score: float = 0.0

@dataclass
class Ticket:
    ticket_id: str
    session_id: str
    query: str
    chunks: List[Chunk]
    escalation_reason: str
    priority: str           # LOW | MEDIUM | HIGH | URGENT
    status: str             # OPEN | IN_REVIEW | RESOLVED | CLOSED
    created_at: str
    resolved_at: Optional[str] = None
    agent_id: Optional[str] = None
    human_answer: Optional[str] = None
    add_to_kb: bool = False

class GraphState(TypedDict):
    # Input
    query: str
    session_id: str
    # After retrieve_node
    chunks: List[Chunk]
    max_score: float
    avg_score: float
    # After route_node
    route: str
    intent: str
    escalation_reason: Optional[str]
    # After generate / escalate
    response: Optional[str]
    sources: List[str]
    is_escalated: bool
    ticket_id: Optional[str]
    # Meta
    latency_ms: float
    timestamp: str

def empty_state(query: str, session_id: str = None) -> GraphState:
    return GraphState(
        query=query,
        session_id=session_id or str(uuid.uuid4()),
        chunks=[],
        max_score=0.0,
        avg_score=0.0,
        route="",
        intent="UNKNOWN",
        escalation_reason=None,
        response=None,
        sources=[],
        is_escalated=False,
        ticket_id=None,
        latency_ms=0.0,
        timestamp=datetime.datetime.now().isoformat(),
    )

# ═══════════════════════════════════════════════════════════════════
# MODULE 1: DOCUMENT PROCESSOR
# ═══════════════════════════════════════════════════════════════════
class DocumentProcessor:
    def load_pdf(self, path: str) -> List[Document]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"PDF not found: {path}")
        if not PYMUPDF_AVAILABLE:
            print(f"[MOCK] Simulating PDF load for: {path}")
            return [Document(
                text="This is a mock document. PyMuPDF is not installed. "
                     "The warranty period is 12 months from date of purchase. "
                     "Returns are accepted within 30 days for unused items. "
                     "For billing issues, contact support@company.com. "
                     "Technical support is available 24/7 via live chat.",
                source=os.path.basename(path),
                page_number=1,
            )]
        docs = []
        with fitz.open(path) as pdf:
            for page_num, page in enumerate(pdf, start=1):
                text = page.get_text("text")
                text = self._clean_text(text)
                if text.strip():
                    docs.append(Document(
                        text=text,
                        source=os.path.basename(path),
                        page_number=page_num,
                    ))
        print(f"[INFO] Loaded {len(docs)} pages from {os.path.basename(path)}")
        return docs

    def _clean_text(self, text: str) -> str:
        import re
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
        return text.strip()

# ═══════════════════════════════════════════════════════════════════
# MODULE 2: CHUNKER
# ═══════════════════════════════════════════════════════════════════
class Chunker:
    def __init__(self, chunk_size: int = 600, overlap: int = 100):
        # chunk_size in approximate chars (tokens * 4)
        self.chunk_size = chunk_size * 4
        self.overlap = overlap * 4

    def chunk_documents(self, docs: List[Document]) -> List[Chunk]:
        all_chunks = []
        for doc in docs:
            chunks = self._split_text(doc.text)
            for idx, (text, start, end) in enumerate(chunks):
                chunk_id = hashlib.sha256(text.encode()).hexdigest()[:16]
                all_chunks.append(Chunk(
                    text=text,
                    chunk_id=chunk_id,
                    source=doc.source,
                    page_number=doc.page_number,
                    chunk_index=idx,
                    char_start=start,
                    char_end=end,
                ))
        print(f"[INFO] Created {len(all_chunks)} chunks from {len(docs)} pages")
        return all_chunks

    def _split_text(self, text: str):
        results = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            # Try to break at sentence boundary
            if end < len(text):
                for sep in ['. ', '.\n', '\n\n', '\n']:
                    boundary = text.rfind(sep, start, end)
                    if boundary > start + self.overlap:
                        end = boundary + len(sep)
                        break
            chunk_text = text[start:end].strip()
            if len(chunk_text) > 50:
                results.append((chunk_text, start, end))
            start = end - self.overlap
        return results

# ═══════════════════════════════════════════════════════════════════
# MODULE 3: EMBEDDING ENGINE
# ═══════════════════════════════════════════════════════════════════
class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        if ST_AVAILABLE:
            try:
                print(f"[INFO] Loading embedding model: {model_name}")
                self.model = SentenceTransformer(model_name)
                print("[INFO] Embedding model loaded.")
            except Exception as e:
                print(f"[WARN] Failed to load model: {e}. Using mock embeddings.")

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if self.model:
            return self.model.encode(texts, batch_size=32, show_progress_bar=False).tolist()
        return [self._mock_embed(t) for t in texts]

    def embed_query(self, query: str) -> List[float]:
        if self.model:
            return self.model.encode([query])[0].tolist()
        return self._mock_embed(query)

    def _mock_embed(self, text: str) -> List[float]:
        """Deterministic mock embedding based on text hash."""
        import math
        h = hashlib.md5(text.encode()).digest()
        vec = [(b / 255.0) * 2 - 1 for b in h] * 24  # 384 dims
        norm = math.sqrt(sum(x*x for x in vec))
        return [x / norm for x in vec]

# ═══════════════════════════════════════════════════════════════════
# MODULE 4: VECTOR STORE (ChromaDB wrapper)
# ═══════════════════════════════════════════════════════════════════
class VectorStore:
    def __init__(self, persist_path: str, collection_name: str):
        self.collection_name = collection_name
        self._in_memory: Dict[str, dict] = {}  # fallback mock store
        self.client = None
        self.collection = None
        if CHROMA_AVAILABLE:
            try:
                self.client = chromadb.PersistentClient(path=persist_path)
                self.collection = self.client.get_or_create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                print(f"[INFO] ChromaDB collection '{collection_name}' ready.")
            except Exception as e:
                print(f"[WARN] ChromaDB init failed: {e}. Using in-memory store.")

    def upsert(self, chunks: List[Chunk], embeddings: List[List[float]]):
        if self.collection:
            self.collection.upsert(
                ids=[c.chunk_id for c in chunks],
                embeddings=embeddings,
                documents=[c.text for c in chunks],
                metadatas=[{
                    "source": c.source,
                    "page": c.page_number,
                    "chunk_index": c.chunk_index,
                } for c in chunks],
            )
        else:
            for chunk, emb in zip(chunks, embeddings):
                self._in_memory[chunk.chunk_id] = {
                    "chunk": chunk, "embedding": emb
                }
        print(f"[INFO] Upserted {len(chunks)} chunks into vector store.")

    def query(self, query_embedding: List[float], top_k: int = 5) -> List[Chunk]:
        if self.collection:
            try:
                results = self.collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(top_k, self.collection.count()),
                    include=["documents", "metadatas", "distances"],
                )
                chunks = []
                for i, doc in enumerate(results["documents"][0]):
                    meta = results["metadatas"][0][i]
                    dist = results["distances"][0][i]
                    score = max(0.0, 1.0 - dist)  # cosine: distance → similarity
                    chunk = Chunk(
                        text=doc,
                        chunk_id=results["ids"][0][i],
                        source=meta.get("source", ""),
                        page_number=meta.get("page", 0),
                        chunk_index=meta.get("chunk_index", 0),
                        char_start=0, char_end=len(doc),
                        relevance_score=score,
                    )
                    chunks.append(chunk)
                return chunks
            except Exception as e:
                print(f"[WARN] ChromaDB query failed: {e}")
        # In-memory cosine similarity
        import math
        def cosine(a, b):
            dot = sum(x*y for x,y in zip(a,b))
            na = math.sqrt(sum(x*x for x in a))
            nb = math.sqrt(sum(x*x for x in b))
            return dot / (na * nb + 1e-9)
        scored = []
        for cid, entry in self._in_memory.items():
            score = cosine(query_embedding, entry["embedding"])
            c = entry["chunk"]
            c.relevance_score = score
            scored.append(c)
        scored.sort(key=lambda x: x.relevance_score, reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        if self.collection:
            return self.collection.count()
        return len(self._in_memory)

# ═══════════════════════════════════════════════════════════════════
# MODULE 5: LLM CLIENT
# ═══════════════════════════════════════════════════════════════════
SYSTEM_PROMPT = """You are a professional customer support assistant.
Answer the user's question ONLY using the provided context below.
If the context does not contain enough information, respond with exactly:
'INSUFFICIENT_CONTEXT'
Always be concise, accurate, and professional.
At the end of your answer, cite sources in this format: [Source: filename, page X]"""

class LLMClient:
    def __init__(self, provider: str = "mock"):
        self.provider = provider

    def generate(self, query: str, chunks: List[Chunk], retries: int = 2) -> tuple:
        context = "\n\n".join([
            f"[Source: {c.source}, p.{c.page_number}]\n{c.text}"
            for c in chunks
        ])
        prompt = f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuestion: {query}"
        sources = list({f"{c.source} (p.{c.page_number})" for c in chunks})

        for attempt in range(retries + 1):
            try:
                if self.provider == "openai" and OPENAI_AVAILABLE:
                    return self._call_openai(prompt), sources
                elif self.provider == "anthropic" and ANTHROPIC_AVAILABLE:
                    return self._call_anthropic(prompt), sources
                else:
                    return self._mock_response(query, chunks), sources
            except Exception as e:
                if attempt == retries:
                    raise
                print(f"[WARN] LLM attempt {attempt+1} failed: {e}. Retrying...")
        return "I was unable to process your request at this time.", sources

    def _call_openai(self, prompt: str) -> str:
        client = openai.OpenAI()
        resp = client.chat.completions.create(
            model=CONFIG["openai_model"],
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2, max_tokens=500,
        )
        return resp.choices[0].message.content

    def _call_anthropic(self, prompt: str) -> str:
        client = Anthropic()
        resp = client.messages.create(
            model=CONFIG["anthropic_model"],
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text

    def _mock_response(self, query: str, chunks: List[Chunk]) -> str:
        """Deterministic mock response for demo / testing without an API key."""
        if not chunks:
            return "INSUFFICIENT_CONTEXT"
        best = max(chunks, key=lambda c: c.relevance_score)
        snippet = best.text[:200].strip()
        return (
            f"Based on the available documentation:\n\n"
            f"{snippet}...\n\n"
            f"[Note: This is a mock response. Connect an LLM for real answers.]\n"
            f"[Source: {best.source}, p.{best.page_number}]"
        )

# ═══════════════════════════════════════════════════════════════════
# MODULE 6: HITL QUEUE
# ═══════════════════════════════════════════════════════════════════
class HITLQueue:
    def __init__(self):
        self._queue: deque[Ticket] = deque(maxlen=CONFIG["hitl_queue_max"])
        self._resolved: Dict[str, Ticket] = {}

    def _assign_priority(self, reason: str, query: str) -> str:
        q = query.lower()
        if any(k in q for k in ["sue", "lawyer", "legal", "hacked", "breach", "fraud"]):
            return "URGENT"
        if any(k in q for k in ["billing", "refund", "chargeback", "account", "password"]):
            return "HIGH"
        if reason == "no_relevant_context":
            return "MEDIUM"
        return "LOW"

    def create_ticket(self, state: GraphState) -> Ticket:
        reason = state.get("escalation_reason") or "unspecified"
        ticket = Ticket(
            ticket_id=f"TKT-{str(uuid.uuid4())[:8].upper()}",
            session_id=state["session_id"],
            query=state["query"],
            chunks=state["chunks"],
            escalation_reason=reason,
            priority=self._assign_priority(reason, state["query"]),
            status="OPEN",
            created_at=datetime.datetime.now().isoformat(),
        )
        self._queue.append(ticket)
        return ticket

    def get_pending(self) -> List[Ticket]:
        return [t for t in self._queue if t.status == "OPEN"]

    def resolve(self, ticket_id: str, answer: str, add_to_kb: bool = False) -> Optional[Ticket]:
        for ticket in self._queue:
            if ticket.ticket_id == ticket_id:
                ticket.status = "RESOLVED"
                ticket.human_answer = answer
                ticket.resolved_at = datetime.datetime.now().isoformat()
                ticket.add_to_kb = add_to_kb
                self._resolved[ticket_id] = ticket
                return ticket
        return None

# Global HITL queue (singleton for session)
_HITL = HITLQueue()

# ═══════════════════════════════════════════════════════════════════
# MODULE 7: LANGGRAPH NODES
# ═══════════════════════════════════════════════════════════════════

# Singletons (initialised once)
_embedder: Optional[Embedder] = None
_vector_store: Optional[VectorStore] = None
_llm: Optional[LLMClient] = None

def _get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder(CONFIG["embedding_model"])
    return _embedder

def _get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore(CONFIG["chroma_path"], CONFIG["collection_name"])
    return _vector_store

def _get_llm() -> LLMClient:
    global _llm
    if _llm is None:
        _llm = LLMClient(CONFIG["llm_provider"])
    return _llm

# ─── Node: retrieve ───────────────────────────────────────────────
def retrieve_node(state: GraphState) -> GraphState:
    try:
        embedder = _get_embedder()
        store = _get_vector_store()
        query_vec = embedder.embed_query(state["query"])
        chunks = store.query(query_vec, top_k=CONFIG["top_k"])
        scores = [c.relevance_score for c in chunks]
        state["chunks"] = chunks
        state["max_score"] = max(scores) if scores else 0.0
        state["avg_score"] = sum(scores) / len(scores) if scores else 0.0
    except Exception as e:
        print(f"[ERROR] retrieve_node: {e}")
        state["chunks"] = []
        state["max_score"] = 0.0
        state["avg_score"] = 0.0
    return state

# ─── Node: route ──────────────────────────────────────────────────
def route_node(state: GraphState) -> GraphState:
    query_l = state["query"].lower()
    score = state["max_score"]
    avg = state["avg_score"]

    # Rule 1: no chunks or too low score
    if not state["chunks"] or score < CONFIG["weak_threshold"]:
        state["route"] = "ESCALATE"
        state["escalation_reason"] = "no_relevant_context"
        return state

    # Rule 2: high-stakes keywords
    if any(kw in query_l for kw in ESCALATION_KEYWORDS):
        state["route"] = "ESCALATE"
        state["escalation_reason"] = "sensitive_topic"
        return state

    # Rule 3: partial context
    if avg < CONFIG["answer_threshold"]:
        state["route"] = "CLARIFY"
        return state

    # Rule 4: strong context → answer
    state["route"] = "ANSWER"
    return state

# ─── Node: generate ───────────────────────────────────────────────
def generate_node(state: GraphState) -> GraphState:
    try:
        llm = _get_llm()
        answer, sources = llm.generate(state["query"], state["chunks"])
        if "INSUFFICIENT_CONTEXT" in answer:
            state["route"] = "ESCALATE"
            state["escalation_reason"] = "llm_insufficient_context"
            return escalate_node(state)
        state["response"] = answer
        state["sources"] = sources
    except Exception as e:
        print(f"[ERROR] generate_node: {e}")
        state["route"] = "ESCALATE"
        state["escalation_reason"] = "llm_failure"
        return escalate_node(state)
    return state

# ─── Node: clarify ────────────────────────────────────────────────
def clarify_node(state: GraphState) -> GraphState:
    templates = [
        "Could you please provide more details? Which specific product or service are you referring to?",
        "I'd like to help! Could you clarify which order, product, or account you're asking about?",
        "To give you the most accurate answer, could you share more context about your question?",
    ]
    # Pick template based on query hash for determinism
    idx = int(hashlib.md5(state["query"].encode()).hexdigest(), 16) % len(templates)
    state["response"] = templates[idx]
    state["sources"] = []
    return state

# ─── Node: escalate ───────────────────────────────────────────────
def escalate_node(state: GraphState) -> GraphState:
    ticket = _HITL.create_ticket(state)
    state["is_escalated"] = True
    state["ticket_id"] = ticket.ticket_id
    state["response"] = (
        f"Your query has been escalated to a human support agent.\n"
        f"Ticket ID: {ticket.ticket_id} | Priority: {ticket.priority}\n"
        f"Estimated response time: "
        + {"URGENT": "15 minutes", "HIGH": "1 hour",
           "MEDIUM": "4 hours", "LOW": "24 hours"}.get(ticket.priority, "4 hours")
    )
    state["sources"] = []
    return state

# ─── Conditional router function ──────────────────────────────────
def router_fn(state: GraphState) -> str:
    return state.get("route", "ESCALATE")

# ═══════════════════════════════════════════════════════════════════
# MODULE 8: LANGGRAPH WORKFLOW ENGINE
# ═══════════════════════════════════════════════════════════════════
def build_graph():
    """
    Build LangGraph StateGraph.
    Falls back to a simple dict-based runner if langgraph is not installed.
    """
    try:
        from langgraph.graph import StateGraph, END
        graph = StateGraph(GraphState)
        graph.add_node("retrieve", retrieve_node)
        graph.add_node("route",    route_node)
        graph.add_node("generate", generate_node)
        graph.add_node("clarify",  clarify_node)
        graph.add_node("escalate", escalate_node)
        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "route")
        graph.add_conditional_edges("route", router_fn, {
            "ANSWER":   "generate",
            "CLARIFY":  "clarify",
            "ESCALATE": "escalate",
        })
        graph.add_edge("generate",  END)
        graph.add_edge("clarify",   END)
        graph.add_edge("escalate",  END)
        print("[INFO] LangGraph StateGraph compiled.")
        return graph.compile()
    except ImportError:
        print("[WARN] langgraph not installed. Using manual sequential runner.")
        return None

def run_query(query: str, graph=None, session_id: str = None) -> GraphState:
    """Execute the full RAG pipeline for a user query."""
    import time
    t0 = time.time()
    state = empty_state(query, session_id)
    if graph:
        # LangGraph execution
        result = graph.invoke(state)
        result["latency_ms"] = (time.time() - t0) * 1000
        return result
    else:
        # Manual fallback
        state = retrieve_node(state)
        state = route_node(state)
        if state["route"] == "ANSWER":
            state = generate_node(state)
        elif state["route"] == "CLARIFY":
            state = clarify_node(state)
        else:
            state = escalate_node(state)
        state["latency_ms"] = (time.time() - t0) * 1000
        return state

# ═══════════════════════════════════════════════════════════════════
# INGESTION PIPELINE
# ═══════════════════════════════════════════════════════════════════
def ingest_pdf(path: str):
    """Full ingestion pipeline: PDF → Chunks → Embeddings → ChromaDB"""
    processor = DocumentProcessor()
    chunker = Chunker(
        chunk_size=CONFIG["chunk_size"],
        overlap=CONFIG["chunk_overlap"]
    )
    embedder = _get_embedder()
    store = _get_vector_store()

    print(f"\n{'='*50}")
    print(f"INGESTING: {path}")
    print(f"{'='*50}")

    docs = processor.load_pdf(path)
    chunks = chunker.chunk_documents(docs)

    print(f"[INFO] Embedding {len(chunks)} chunks (this may take a moment)...")
    texts = [c.text for c in chunks]
    embeddings = embedder.embed_texts(texts)
    store.upsert(chunks, embeddings)

    print(f"\n✅ Ingestion complete!")
    print(f"   Documents: {len(docs)} pages")
    print(f"   Chunks:    {len(chunks)}")
    print(f"   Total KB:  {store.count()} chunks indexed")

# ═══════════════════════════════════════════════════════════════════
# CLI INTERFACES
# ═══════════════════════════════════════════════════════════════════
BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║           RAG Customer Support Assistant v1.0                    ║
║           LangGraph + ChromaDB + HITL                            ║
╚══════════════════════════════════════════════════════════════════╝
"""

def format_response(state: GraphState) -> str:
    lines = []
    lines.append("\n" + "─" * 60)
    route_emoji = {"ANSWER": "✅", "CLARIFY": "❓", "ESCALATE": "🔺"}.get(state["route"], "")
    lines.append(f"{route_emoji}  Route: {state['route']}  |  "
                 f"Confidence: {state['avg_score']:.2f}  |  "
                 f"Latency: {state['latency_ms']:.0f}ms")
    lines.append("─" * 60)
    lines.append(f"\n{state.get('response', 'No response generated.')}\n")
    if state.get("sources"):
        lines.append(f"📎 Sources: {', '.join(state['sources'])}")
    if state.get("ticket_id"):
        lines.append(f"🎫 Ticket: {state['ticket_id']}")
    lines.append("─" * 60)
    return "\n".join(lines)

def chat_interface():
    print(BANNER)
    print("Type your question below. Commands: 'quit' to exit, 'stats' for info.\n")

    if _get_vector_store().count() == 0:
        print("⚠️  Knowledge base is empty! Run: python rag_assistant.py ingest --path <PDF>")
        print("   (Continuing with empty KB — queries will be escalated)\n")

    graph = build_graph()
    session_id = str(uuid.uuid4())

    while True:
        try:
            query = input("You > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Goodbye!")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("👋 Goodbye!")
            break
        if query.lower() == "stats":
            print(f"   KB chunks: {_get_vector_store().count()}")
            print(f"   Pending tickets: {len(_HITL.get_pending())}")
            continue

        state = run_query(query, graph, session_id)
        print(format_response(state))

def agent_dashboard():
    print(BANNER)
    print("═══ HITL AGENT DASHBOARD ═══\n")

    while True:
        pending = _HITL.get_pending()
        if not pending:
            print("✅ No pending tickets.")
            cmd = input("Press Enter to refresh, or 'q' to quit: ").strip()
            if cmd == 'q':
                break
            continue

        print(f"\n📋 Pending Tickets: {len(pending)}\n")
        for i, t in enumerate(pending):
            print(f"[{i+1}] {t.ticket_id} | {t.priority} | {t.created_at[:19]}")
            print(f"    Query: {t.query}")
            print(f"    Reason: {t.escalation_reason}")
            print()

        choice = input("Select ticket number (or 'q' to quit): ").strip()
        if choice == 'q':
            break
        try:
            idx = int(choice) - 1
            ticket = pending[idx]
        except (ValueError, IndexError):
            print("Invalid selection.")
            continue

        print(f"\n══ Ticket: {ticket.ticket_id} ══")
        print(f"Query: {ticket.query}")
        if ticket.chunks:
            print("\nRetrieved Context (top 2 chunks):")
            for c in ticket.chunks[:2]:
                snippet = c.text[:200].replace('\n', ' ')
                print(f"  [{c.source} p.{c.page_number}] {snippet}...")

        answer = input("\nYour answer (or 'skip'): ").strip()
        if answer.lower() == 'skip':
            continue

        add_kb = input("Add to knowledge base? (y/n): ").strip().lower() == 'y'
        resolved = _HITL.resolve(ticket.ticket_id, answer, add_kb)
        if resolved:
            print(f"✅ Ticket {ticket.ticket_id} resolved.")
            if add_kb:
                # Re-ingest as a Q&A pair
                store = _get_vector_store()
                embedder = _get_embedder()
                qa_text = f"Q: {ticket.query}\nA: {answer}"
                chunk = Chunk(
                    text=qa_text,
                    chunk_id=hashlib.sha256(qa_text.encode()).hexdigest()[:16],
                    source="HITL_resolved_tickets",
                    page_number=0,
                    chunk_index=0,
                    char_start=0, char_end=len(qa_text),
                )
                emb = embedder.embed_texts([qa_text])
                store.upsert([chunk], emb)
                print("   📥 Added to knowledge base.")

# ═══════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="RAG Customer Support Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          python rag_assistant.py ingest --path ./docs/manual.pdf
          python rag_assistant.py chat
          python rag_assistant.py agent
          python rag_assistant.py demo
        """)
    )
    subparsers = parser.add_subparsers(dest="command")

    # ingest
    ingest_p = subparsers.add_parser("ingest", help="Ingest a PDF into the knowledge base")
    ingest_p.add_argument("--path", required=True, help="Path to PDF file")

    # chat
    subparsers.add_parser("chat", help="Interactive query chat")

    # agent
    subparsers.add_parser("agent", help="HITL agent dashboard")

    # demo
    subparsers.add_parser("demo", help="Run a built-in demo with sample queries")

    args = parser.parse_args()

    if args.command == "ingest":
        ingest_pdf(args.path)
    elif args.command == "chat":
        chat_interface()
    elif args.command == "agent":
        agent_dashboard()
    elif args.command == "demo":
        run_demo()
    else:
        parser.print_help()

def run_demo():
    """Run a self-contained demo with a mock knowledge base."""
    print(BANNER)
    print("Running DEMO with built-in mock knowledge base...\n")

    # Seed the knowledge base with mock data
    store = _get_vector_store()
    embedder = _get_embedder()

    demo_docs = [
        ("The warranty period for all electronics is 12 months from the date of purchase. "
         "Extended warranty up to 3 years is available for purchase.", "policy.pdf", 1),
        ("Returns are accepted within 30 days for unused, unopened items in original packaging. "
         "Electronics must be returned within 15 days. Proof of purchase required.", "policy.pdf", 2),
        ("To reset your password, visit our website and click 'Forgot Password'. "
         "Enter your email address and you will receive a reset link within 5 minutes.", "faq.pdf", 1),
        ("Shipping typically takes 3-5 business days for standard delivery and 1-2 days for express. "
         "Free shipping applies to all orders over $50.", "faq.pdf", 2),
        ("Our customer support is available Monday to Friday, 9 AM to 6 PM EST. "
         "Live chat is available 24/7 on our website.", "faq.pdf", 3),
    ]

    chunks = []
    for text, source, page in demo_docs:
        c = Chunk(text=text, chunk_id=hashlib.sha256(text.encode()).hexdigest()[:16],
                  source=source, page_number=page, chunk_index=0, char_start=0, char_end=len(text))
        chunks.append(c)

    embeddings = embedder.embed_texts([c.text for c in chunks])
    store.upsert(chunks, embeddings)
    print(f"✅ Demo KB seeded with {len(chunks)} chunks.\n")

    graph = build_graph()
    demo_queries = [
        ("What is the warranty period?",           "ANSWER"),
        ("How do I reset my password?",            "ANSWER"),
        ("What are your shipping options?",        "ANSWER"),
        ("I want to sue your company",             "ESCALATE"),
        ("My account was hacked",                  "ESCALATE"),
        ("Can I return a product?",                "ANSWER"),
        ("Tell me about quantum entanglement",     "ESCALATE"),
    ]

    print("=" * 65)
    print(f"{'QUERY':<40} {'ROUTE':<10} {'SCORE':>7}  {'ms':>6}")
    print("=" * 65)
    for query, expected in demo_queries:
        state = run_query(query, graph)
        route = state.get("route", "?")
        score = state.get("avg_score", 0)
        ms = state.get("latency_ms", 0)
        match = "✅" if route == expected else "❌"
        print(f"{match} {query:<38} {route:<10} {score:>7.3f}  {ms:>5.0f}ms")

    print("=" * 65)
    print("\n✅ Demo complete! Run 'python rag_assistant.py chat' for interactive mode.")

if __name__ == "__main__":
    main()
