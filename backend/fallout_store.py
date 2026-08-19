"""
Fallout Knowledge-Base Store
----------------------------
ChromaDB + BM25 hybrid search over the CLOSED fallout tickets (the historical KB).

Embedding policy (problem-side only — the resolution is NEVER embedded):
    document = short_description + Description + Subcategory + Service Type
Everything else (Location ID, TN, order ref, Resolution Code, Resolution Notes,
referenced Service ID, state) is stored as metadata and used AFTER retrieval.

The KB is (re)built from ServiceNow on demand via build_kb().
"""

import os
import re
import math
import hashlib
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

import servicenow_client

load_dotenv()

CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "chroma_db")
COLLECTION_NAME = "fallout_tickets"

METADATA_FIELDS = [
    "number", "state", "short_description", "subcategory", "location_id", "tn",
    "order_ref", "order_type", "service_type", "resolution_code",
    "referenced_service_id", "description", "work_notes", "resolution_notes",
]

_client = None
_collection = None
_embed_fn = None

_bm25_index = None
_bm25_corpus = []   # list of {"id", "metadata"}


def _tokenize(text: str) -> list:
    return re.findall(r"\w+", (text or "").lower())


def _get_embedding_function():
    global _embed_fn
    if _embed_fn is None:
        _embed_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=os.getenv("OPENAI_API_KEY"),
            model_name=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
        )
    return _embed_fn


def build_document(ticket: dict) -> str:
    """Problem-side text that gets embedded + keyword-indexed. Resolution excluded."""
    parts = [
        ticket.get("short_description", ""),
        ticket.get("description", ""),
        ticket.get("subcategory", ""),
        ticket.get("service_type", ""),
    ]
    return "\n".join(p for p in parts if p).strip()


def _doc_hash(ticket: dict) -> str:
    """Fingerprint of the KB-relevant content of a ticket. Changes when the
    problem text, resolution, code, or state changes — used to detect updates
    so only changed tickets are re-embedded on sync."""
    basis = "|".join([
        build_document(ticket),
        str(ticket.get("resolution_notes", "") or ""),
        str(ticket.get("resolution_code", "") or ""),
        str(ticket.get("state", "") or ""),
    ])
    return hashlib.md5(basis.encode("utf-8")).hexdigest()


def _metadata(ticket: dict) -> dict:
    meta = {k: str(ticket.get(k, "") or "") for k in METADATA_FIELDS}
    meta["doc_hash"] = _doc_hash(ticket)   # for incremental sync change-detection
    return meta


# ── init ────────────────────────────────────────────────────────────────

def init_collection():
    global _client, _collection
    _client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    _collection = _client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=_get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )
    _init_bm25()
    return _collection


def get_collection():
    global _collection
    if _collection is None:
        init_collection()
    return _collection


# ── KB build / sync from ServiceNow ─────────────────────────────────────

def build_kb() -> int:
    """Clear and rebuild the KB collection from the CLOSED ServiceNow fallout
    tickets. Returns the number of KB tickets indexed."""
    global _client, _collection
    if _client is None:
        init_collection()
    try:
        _client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    _collection = _client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=_get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )

    kb = servicenow_client.fetch_closed_kb()
    if not kb:
        print("[FALLOUT-KB] No closed tickets found in ServiceNow.")
        _init_bm25()
        return 0

    ids = [t["number"] for t in kb]
    docs = [build_document(t) for t in kb]
    metas = [_metadata(t) for t in kb]
    _collection.upsert(ids=ids, documents=docs, metadatas=metas)
    print(f"[FALLOUT-KB] Indexed {len(ids)} closed KB tickets: {', '.join(ids)}")
    _init_bm25()
    return len(ids)


def sync_kb(closed_tickets: list = None) -> dict:
    """Incrementally reconcile the KB with the CURRENT closed tickets, WITHOUT a
    full rebuild:
        * add tickets that were newly closed,
        * re-embed tickets whose content/resolution changed (detected by doc_hash),
        * drop tickets that were deleted or re-opened (no longer closed).
    Only changed tickets are re-embedded, so this is cheap to call often (e.g. on
    every queue load) — keeping the KB current with ServiceNow closes/updates
    without needing a restart. Pass the already-fetched closed list to avoid a
    second ServiceNow round-trip.
    """
    global _collection
    if _collection is None:
        init_collection()
    if closed_tickets is None:
        closed_tickets = servicenow_client.fetch_closed_kb()

    existing = _collection.get(include=["metadatas"])
    existing_ids = existing.get("ids") or []
    existing_hash = {i: (m or {}).get("doc_hash", "")
                     for i, m in zip(existing_ids, existing.get("metadatas") or [])}

    desired = {t["number"]: t for t in closed_tickets if t.get("number")}
    desired_ids = set(desired)

    to_delete = [i for i in existing_ids if i not in desired_ids]
    to_upsert = [num for num, t in desired.items()
                 if existing_hash.get(num) != _doc_hash(t)]

    if to_delete:
        _collection.delete(ids=to_delete)
    if to_upsert:
        _collection.upsert(
            ids=to_upsert,
            documents=[build_document(desired[n]) for n in to_upsert],
            metadatas=[_metadata(desired[n]) for n in to_upsert],
        )
    if to_delete or to_upsert:
        _init_bm25()
        print(f"[FALLOUT-KB] sync: +{len(to_upsert)} upserted, -{len(to_delete)} removed, size={count()}")
    return {"upserted": len(to_upsert), "removed": len(to_delete), "kb_size": count()}


# ── BM25 ────────────────────────────────────────────────────────────────

def _init_bm25():
    global _bm25_index, _bm25_corpus
    try:
        if _collection is None:
            return
        result = _collection.get(include=["documents", "metadatas"])
        ids = result.get("ids") or []
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        if not ids:
            _bm25_index, _bm25_corpus = None, []
            return
        _bm25_corpus = []
        tokenized = []
        for doc_id, doc, meta in zip(ids, documents, metadatas):
            _bm25_corpus.append({"id": doc_id, "metadata": meta})
            tokenized.append(_tokenize(doc))
        _bm25_index = BM25Okapi(tokenized)
        print(f"[FALLOUT-KB] BM25 index built with {len(_bm25_corpus)} tickets.")
    except Exception as e:
        print(f"[WARN] BM25 init failed: {e}")
        _bm25_index, _bm25_corpus = None, []


def rebuild_bm25():
    _init_bm25()


# ── hybrid search ───────────────────────────────────────────────────────

def _embed_query(query_text: str):
    try:
        return _get_embedding_function()([query_text])[0]
    except Exception as e:
        print(f"[WARN] Query embedding failed: {e}")
        return None


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def search(query_text: str, k: int = 5) -> list:
    """Hybrid search over the KB. Returns up to k results as
    {id, similarity, rrf_score, metadata}, best first."""
    query_embedding = _embed_query(query_text)
    semantic = _semantic_search(query_text, n=20, query_embedding=query_embedding)
    keyword = _bm25_search(query_text, n=20)
    merged = _reciprocal_rank_fusion(semantic, keyword)
    merged = _fill_missing_similarities(query_embedding, merged)
    merged.sort(key=lambda r: r["similarity"], reverse=True)
    return merged[:k]


def _semantic_search(query_text, n=20, query_embedding=None):
    collection = get_collection()
    kwargs = {"n_results": n}
    if query_embedding is not None:
        kwargs["query_embeddings"] = [query_embedding]
    else:
        kwargs["query_texts"] = [query_text]
    results = collection.query(**kwargs)
    if not results["ids"] or not results["ids"][0]:
        return []
    out = []
    for i, doc_id in enumerate(results["ids"][0]):
        out.append({
            "id": doc_id,
            "similarity": round(1 - results["distances"][0][i], 4),
            "metadata": results["metadatas"][0][i],
        })
    return out


def _bm25_search(query_text, n=20):
    if _bm25_index is None or not _bm25_corpus:
        return []
    scores = _bm25_index.get_scores(_tokenize(query_text))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [{"id": _bm25_corpus[i]["id"], "metadata": _bm25_corpus[i]["metadata"]}
            for i in ranked if scores[i] > 0][:n]


def _reciprocal_rank_fusion(semantic, keyword, k=60, semantic_weight=0.6, keyword_weight=0.4):
    """Fuse the semantic and keyword result lists by Reciprocal Rank Fusion: each
    hit scores weight/(k+rank) from each list it appears in, and the scores add.
    This blends both rankings using only rank position (robust to the two search
    methods being on different score scales). Semantic is weighted higher (0.6 vs
    0.4). The true cosine similarity is carried through for the confidence gate."""
    rrf, id_to_meta, id_to_sim = {}, {}, {}
    for rank, item in enumerate(semantic, start=1):
        did = item["id"]
        rrf[did] = rrf.get(did, 0.0) + semantic_weight / (k + rank)
        id_to_meta[did] = item["metadata"]
        id_to_sim[did] = item["similarity"]
    for rank, item in enumerate(keyword, start=1):
        did = item["id"]
        rrf[did] = rrf.get(did, 0.0) + keyword_weight / (k + rank)
        if did not in id_to_meta:
            id_to_meta[did] = item["metadata"]
            id_to_sim[did] = 0.0
    merged = sorted(rrf.items(), key=lambda x: x[1], reverse=True)
    return [{"id": did, "similarity": id_to_sim[did], "rrf_score": round(s, 6),
             "metadata": id_to_meta[did]} for did, s in merged]


def _fill_missing_similarities(query_embedding, results):
    """Backfill true cosine similarity for keyword-only hits (similarity 0.0),
    so the confidence gate reflects hybrid relevance, not just semantic top-N."""
    if query_embedding is None:
        return results
    missing = [r["id"] for r in results if r.get("similarity", 0.0) == 0.0 and r.get("id")]
    if not missing:
        return results
    try:
        fetched = get_collection().get(ids=missing, include=["embeddings"])
        id_to_emb = dict(zip(fetched.get("ids", []), fetched.get("embeddings", []) or []))
    except Exception as e:
        print(f"[WARN] embedding backfill failed: {e}")
        return results
    for r in results:
        if r.get("similarity", 0.0) == 0.0:
            emb = id_to_emb.get(r.get("id"))
            if emb is not None and len(emb):
                r["similarity"] = round(_cosine(query_embedding, emb), 4)
    return results


def count() -> int:
    return get_collection().count()
