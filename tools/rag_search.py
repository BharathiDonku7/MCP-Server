"""
Tool: search_financial_docs
----------------------------
RAG pipeline using:
- sentence-transformers (free, local embeddings)
- FAISS (free vector store)
- Ollama + Mistral/LLaMA3 (free local LLM)
"""

import os
import json
import logging
import numpy as np
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Lazy-loaded globals (loaded once on first call)
_embedder = None
_index = None
_chunks = []
_INDEX_PATH = Path("data/faiss_index")
_CHUNKS_PATH = Path("data/chunks.json")
_DOCS_PATH = Path("data/sample_docs")


def _load_embedder():
    """Load sentence-transformers embedder (free, runs locally)."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        # all-MiniLM-L6-v2: small, fast, free — 80MB download once
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Embedder loaded: all-MiniLM-L6-v2")
    return _embedder


def _load_or_build_index():
    """Load existing FAISS index or build from documents."""
    global _index, _chunks
    import faiss

    if _index is not None:
        return _index, _chunks

    if _INDEX_PATH.exists() and _CHUNKS_PATH.exists():
        # Load pre-built index
        _index = faiss.read_index(str(_INDEX_PATH))
        with open(_CHUNKS_PATH, "r") as f:
            _chunks = json.load(f)
        logger.info(f"Loaded FAISS index with {len(_chunks)} chunks")
        return _index, _chunks

    # Build index from documents in data/sample_docs/
    logger.info("Building FAISS index from documents...")
    _chunks = _ingest_documents()

    if not _chunks:
        logger.warning("No documents found. Using empty index.")
        embedder = _load_embedder()
        dim = embedder.get_sentence_embedding_dimension()
        _index = faiss.IndexFlatL2(dim)
        return _index, _chunks

    embedder = _load_embedder()
    texts = [c["text"] for c in _chunks]
    embeddings = embedder.encode(texts, show_progress_bar=True, batch_size=32)
    embeddings = np.array(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    _index = faiss.IndexFlatL2(dim)
    _index.add(embeddings)

    # Persist index
    _INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(_index, str(_INDEX_PATH))
    with open(_CHUNKS_PATH, "w") as f:
        json.dump(_chunks, f)

    logger.info(f"Built and saved FAISS index with {len(_chunks)} chunks")
    return _index, _chunks


def _ingest_documents() -> list[dict]:
    """Chunk documents from data/sample_docs/."""
    chunks = []
    supported = [".txt", ".md", ".pdf"]

    if not _DOCS_PATH.exists():
        _DOCS_PATH.mkdir(parents=True, exist_ok=True)
        _create_sample_docs()  # Create demo docs if none exist

    for filepath in _DOCS_PATH.rglob("*"):
        if filepath.suffix.lower() not in supported:
            continue
        try:
            if filepath.suffix.lower() == ".pdf":
                text = _extract_pdf_text(filepath)
            else:
                text = filepath.read_text(encoding="utf-8", errors="ignore")

            # Simple fixed-size chunking with overlap
            chunk_size = 400
            overlap = 50
            words = text.split()
            for i in range(0, len(words), chunk_size - overlap):
                chunk_words = words[i: i + chunk_size]
                chunk_text = " ".join(chunk_words)
                if len(chunk_text.strip()) > 50:
                    chunks.append({
                        "text": chunk_text,
                        "source": filepath.name,
                        "chunk_id": len(chunks)
                    })
        except Exception as e:
            logger.error(f"Failed to ingest {filepath}: {e}")

    return chunks


def _extract_pdf_text(filepath: Path) -> str:
    """Extract text from PDF using PyMuPDF (free)."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(filepath))
        return "\n".join(page.get_text() for page in doc)
    except ImportError:
        logger.warning("PyMuPDF not installed. Skipping PDF.")
        return ""


def _create_sample_docs():
    """Create sample financial documents for demo purposes."""
    sample_docs = {
        "sec_filing_sample.txt": """
ANNUAL REPORT - ACME FINANCIAL CORP - FISCAL YEAR 2024

EXECUTIVE SUMMARY
ACME Financial Corp reported total revenue of $4.2 billion for fiscal year 2024,
representing a 12% increase over the prior year. Net income was $680 million.

RISK FACTORS
The company faces exposure to credit risk, market risk, and operational risk.
Regulatory compliance costs increased by 8% due to PCI DSS v4.0 requirements.
The company maintains strict adherence to GDPR and HIPAA data privacy standards.

EXPENSE MANAGEMENT
Total operating expenses were $3.1 billion. Commercial card expenses accounted
for $450 million. Vendor payments processed exceeded $2 billion across 15,000
unique vendors. Anomaly detection systems flagged 0.3% of transactions for review.

COMPLIANCE AND REGULATORY
The company is subject to oversight by the OCC under guideline OCC 2011-12.
All AI/ML models used in credit decisioning comply with SR 11-7 model risk guidelines.
Anti-money laundering (AML) controls are compliant with PMLA regulations.
        """,
        "vendor_policy.txt": """
VENDOR MANAGEMENT POLICY - SECTION 4: EXPENSE CATEGORIZATION

4.1 APPROVED VENDOR CATEGORIES
- Technology Services: Software licenses, cloud infrastructure, IT consulting
- Professional Services: Legal, audit, consulting, advisory
- Facilities: Office rent, utilities, maintenance, security
- Travel and Entertainment: Business travel, client entertainment (requires VP approval)
- Marketing: Advertising, events, sponsorships

4.2 PAYMENT TERMS
Standard payment terms are Net-30 from invoice date.
Vendors with contracts over $1M are eligible for Net-45 terms.
Early payment discounts of 2% are available for payments within 10 days (2/10 Net-30).

4.3 ANOMALY THRESHOLDS
Transactions exceeding $50,000 require dual authorization.
Transactions to new vendors in the first 90 days are subject to enhanced review.
Split transactions (multiple invoices from same vendor, same day) trigger automatic flagging.

4.4 RESTRICTED VENDORS
Vendors under active legal dispute are placed on hold status.
Shell companies with no verifiable physical address are blocked automatically.
        """,
        "contract_template.txt": """
MASTER SERVICE AGREEMENT

PARTIES
This Agreement is entered into between ACME Financial Corp ("Client")
and TechVendor Solutions Inc ("Vendor") effective January 1, 2025.

TERM AND RENEWAL
Initial term: 2 years from effective date.
Auto-renewal: 1-year increments unless 90-day written notice of termination is given.
Early termination fee: 25% of remaining contract value.

PAYMENT TERMS
Monthly invoicing. Payment due Net-30 from invoice receipt.
Late payment penalty: 1.5% per month on outstanding balance.
Disputed invoices must be raised within 15 days of receipt.

OBLIGATIONS
Vendor shall maintain 99.9% uptime SLA for all production systems.
Vendor shall provide SOC 2 Type II audit report annually.
Client shall provide accurate usage data for billing reconciliation.

CONFIDENTIALITY
Both parties agree to maintain strict confidentiality of proprietary information.
Data sharing governed by separate DPA compliant with GDPR and CCPA.

LIMITATION OF LIABILITY
Maximum liability capped at 12 months of fees paid under this agreement.
Excludes gross negligence, willful misconduct, and data breach penalties.
        """
    }

    for filename, content in sample_docs.items():
        filepath = _DOCS_PATH / filename
        filepath.write_text(content.strip())
    logger.info("Created sample financial documents for demo")


def _query_ollama(prompt: str, model: str = "mistral") -> str:
    """Query local Ollama LLM (free, runs locally)."""
    import urllib.request
    import json as _json

    payload = _json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 512}
    }).encode()

    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = _json.loads(resp.read().decode())
            return data.get("response", "")
    except Exception as e:
        logger.warning(f"Ollama unavailable: {e}. Returning raw context.")
        return None


async def search_financial_docs(query: str, top_k: int = 5) -> dict:
    """
    Search financial documents using FAISS + sentence-transformers.
    Optionally generates an answer using Ollama (local free LLM).
    """
    try:
        import faiss
        import numpy as np

        embedder = _load_embedder()
        index, chunks = _load_or_build_index()

        if not chunks:
            return {
                "status": "no_documents",
                "message": "No documents indexed. Add .txt or .pdf files to data/sample_docs/ and restart.",
                "query": query
            }

        # Embed the query
        query_embedding = embedder.encode([query], show_progress_bar=False)
        query_embedding = np.array(query_embedding, dtype="float32")

        # Search FAISS
        k = min(top_k, len(chunks))
        distances, indices = index.search(query_embedding, k)

        # Collect retrieved chunks
        retrieved = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(chunks):
                chunk = chunks[idx]
                retrieved.append({
                    "chunk_id": chunk["chunk_id"],
                    "source": chunk["source"],
                    "text": chunk["text"][:500],  # truncate for readability
                    "similarity_score": float(1 / (1 + dist))  # normalize distance
                })

        # Build context for LLM
        context = "\n\n---\n\n".join([r["text"] for r in retrieved])
        prompt = (
            f"You are a financial analyst assistant. "
            f"Answer the question based ONLY on the provided context.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer concisely and cite the source document when possible:"
        )

        # Try Ollama (free local LLM)
        llm_answer = _query_ollama(prompt)

        result = {
            "status": "success",
            "query": query,
            "chunks_retrieved": len(retrieved),
            "sources": retrieved,
        }

        if llm_answer:
            result["answer"] = llm_answer
        else:
            result["answer"] = (
                "Ollama not running. Raw retrieved context returned. "
                "Start Ollama with: `ollama serve` and pull a model: `ollama pull mistral`"
            )
            result["raw_context"] = context[:1000]

        return result

    except Exception as e:
        logger.error(f"search_financial_docs error: {e}")
        return {"status": "error", "error": str(e), "query": query}
