from __future__ import annotations

import hashlib
import logging
import os
import re
from typing import Any

import chromadb
from openai import OpenAI
import lib_llm_ext

if __package__:
    from . import frame_algebra, frame_helpers
else:  # PeTTa loads plugins directly from their directory.
    import frame_algebra
    import frame_helpers

CHROMA_DB_PATH = os.environ.get("CHROMA_DB_PATH", "./chroma_db")
FRAME_SKETCH_COLLECTION_BASE = os.environ.get("FRAME_SKETCH_COLLECTION", "cfv2_frame_sketches")
FRAME_EMBED_MODEL = os.environ.get("FRAME_EMBED_MODEL", "text-embedding-3-large")

_chroma_client = None
_collections: dict[str, Any] = {}
_openai_client = None


def _provider_name(provider: Any) -> str:
    p = str(provider or "OpenAI").strip().strip('"')
    p = re.sub(r"[^A-Za-z0-9_\-]", "", p)
    return p or "OpenAI"


def _collection_name(provider: str) -> str:
    # Separate collections prevent dimension conflicts between OpenAI and Local embeddings.
    return f"{FRAME_SKETCH_COLLECTION_BASE}_{provider.lower()}"[:63]


def _get_collection(provider: str):
    global _chroma_client, _collections
    provider = _provider_name(provider)
    name = _collection_name(provider)
    if name not in _collections:
        if _chroma_client is None:
            _chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        _collections[name] = _chroma_client.get_or_create_collection(
            name=name,
            embedding_function=None,
        )
    return _collections[name]


def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI()
    return _openai_client


# -----------------------------------------------------------------------------
# S-expression helpers
# -----------------------------------------------------------------------------

def _strip_outer_quotes(x: Any) -> str:
    s = "" if x is None else str(x).strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    return s


def _compact(x: Any, limit: int = 900) -> str:
    s = _strip_outer_quotes(x)
    s = re.sub(r"\s+", " ", s).strip()
    # A cut through a list or quoted field must still be one readable value.
    return s if len(s) <= limit else _quote(s[:limit - 16] + "...<truncated>")


def _sym(x: Any, default: str = "UNKNOWN") -> str:
    s = _strip_outer_quotes(x)
    return s if re.fullmatch(r"[A-Za-z0-9_:.\-]+", s) else default


def _quote(x: Any) -> str:
    s = "" if x is None else str(x)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def _float(x: Any, default: float = 0.0) -> float:
    try:
        return float(_strip_outer_quotes(x))
    except Exception:
        return default


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -----------------------------------------------------------------------------
# Frame parsing/document creation
# -----------------------------------------------------------------------------

def _forms(text: str, depth: int):
    """Read only direct children. The loop also wraps incoming text in _quote_."""
    masked = re.sub(r"(?<=\()_quote_.*?(?<!\\)_quote_", lambda m: " " * len(m[0]), text, flags=re.S)
    for i, end, level in frame_helpers._form_spans(masked):
        if level == depth:
            yield text[i:end]


def _entries(results: str | list):
    """Only an actual result entry can assert a fact, never text inside a note."""
    if isinstance(results, list):
        for entry in results:
            if (isinstance(entry, list) and len(entry) == 3 and entry[0] == "Entry"
                    and isinstance(entry[1], str) and isinstance(entry[2], (str, int, float))):
                yield entry[1], str(entry[2])
        return
    for form in _forms(results, 1):
        match = re.fullmatch(r'\(Entry\s+("\w+"|\w+)\s+("[^"]+"|[\w./:-]+)\)', form)
        if match:
            yield tuple(_strip_outer_quotes(value) for value in match.groups())


def _sketch_fields(raw: str | list):
    """PeTTa passes nested lists. Only stored documents and legacy callers use text."""
    if isinstance(raw, list):
        for frame in [raw] if raw[:1] == ["Frame"] else raw:
            if isinstance(frame, list) and frame[:1] == ["Frame"]:
                yield {key: value for key, value in frame[1:] if value != []}
        return

    text = str(raw).strip()
    for expr in _forms(text, 0 if re.match(r"\(Frame\s", text) else 1):
        if not re.match(r"\(Frame\s", expr):
            continue
        fields = {}
        for form in _forms(expr, 1):
            parts = form[1:-1].split(None, 1)
            if len(parts) == 2 and parts[1].strip() != "()":
                fields[parts[0]] = parts[1].strip()
        yield fields


def _parse_frame_sketches(compact_frames_repr: str | list) -> list[dict[str, Any]]:
    frames = []
    for fields in _sketch_fields(compact_frames_repr):
        frame_id = _sym(fields.get("frameID") or fields.get("FrameID"))
        if frame_id == "UNKNOWN":
            continue
        results = fields.get("results", "")
        entries = list(_entries(results))
        if isinstance(results, list):
            results = "(" + " ".join(f"(Entry {_quote(k)} {_quote(v)})" for k, v in entries) + ")"
        directive = fields.get("deliverable") or fields.get("deliverables")
        raw_directive = directive[0] if isinstance(directive, list) else directive
        if isinstance(directive, list):
            # Only the first deliverable is the directive. Quote it for Chroma.
            directive = f"({_quote(raw_directive)})"
        frames.append({
            "frameID": frame_id,
            "parentID": _sym(fields.get("parentID") or fields.get("parent-frameID")),
            "status": _sym(fields.get("status")),
            "priority": _float(fields.get("priority")),
            "deliverable": _compact(directive),
            "raw_directive": str(raw_directive or ""),
            "results": _compact(results),
            "entries": entries,
            "source": _sym(fields.get("source")),
            "mode": _sym(fields.get("mode") or fields.get("frame-mode")),
            "summary": _compact(fields.get("completed-summary")),
            "constraints": _compact(fields.get("constraints")),
            "created": _strip_outer_quotes(fields.get("created-at")),
        })
    return frames


def _frame_document(frame: dict[str, Any]) -> str:
    # Compact representation used for retrieval and classification.
    return (
        f"(Frame "
        f"(frameID {frame['frameID']}) "
        f"(parentID {frame['parentID']}) "
        f"(status {frame['status']}) "
        f"(priority {frame['priority']}) "
        f"(deliverable {frame['deliverable']}) "
        f"(results {frame['results']}))"
    )


def _frame_metadata(frame: dict[str, Any], provider: str, content_hash: str) -> dict[str, Any]:
    return {
        "frameID": frame["frameID"],
        "parentID": frame["parentID"],
        "status": frame["status"],
        "priority": float(frame["priority"]),
        "source": frame["source"],
        "mode": frame["mode"],
        "embeddingProvider": provider,
        "contentHash": content_hash,
    }


# -----------------------------------------------------------------------------
# Embedding providers
# -----------------------------------------------------------------------------

def _embed_texts_openai(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    client = _get_openai_client()
    response = client.embeddings.create(model=FRAME_EMBED_MODEL, input=texts)
    return [list(item.embedding) for item in response.data]


class _LocalEmbeddingUnavailable(RuntimeError):
    """Retrieval can fall back to direct session evidence."""


def _embed_texts_local(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    try:
        # The provider caches the model and holds the tokenizer lock for the batch.
        lib_llm_ext.initLocalEmbedding()
        return lib_llm_ext.useLocalEmbedding(texts)
    except Exception as exc:
        raise _LocalEmbeddingUnavailable from exc


def _embed_texts(texts: list[str], provider: str) -> list[list[float]]:
    provider = _provider_name(provider)
    if provider.lower() == "openai":
        return _embed_texts_openai(texts)
    if provider.lower() == "local":
        return _embed_texts_local(texts)
    raise ValueError(f"Unknown embedding provider: {provider}")


# -----------------------------------------------------------------------------
# Chroma upsert/search using explicit embeddings
# -----------------------------------------------------------------------------

def _existing_hashes(collection, ids: list[str]) -> dict[str, str]:
    if not ids:
        return {}
    try:
        result = collection.get(ids=ids, include=["metadatas"])
    except Exception:
        return {}
    out: dict[str, str] = {}
    for fid, meta in zip(result.get("ids", []) or [], result.get("metadatas", []) or []):
        if meta and "contentHash" in meta:
            out[str(fid)] = str(meta["contentHash"])
    return out


def _upsert_changed_frames(frames: list[dict[str, Any]], provider: str) -> dict[str, list[float]]:
    """
    Upserts only new/changed frames.
    Returns embeddings computed during this call: frameID -> embedding.
    """
    if not frames:
        return {}

    provider = _provider_name(provider)
    collection = _get_collection(provider)

    ids = [f["frameID"] for f in frames if f["frameID"] != "UNKNOWN"]
    old_hashes = _existing_hashes(collection, ids)

    changed_ids = []
    changed_docs = []
    changed_metadata = []

    for frame in frames:
        fid = frame["frameID"]
        if not fid or fid == "UNKNOWN":
            continue
        doc = _frame_document(frame)
        content_hash = _hash_text(f"{provider}:{FRAME_EMBED_MODEL}:{doc}")
        if old_hashes.get(fid) == content_hash:
            continue
        changed_ids.append(fid)
        changed_docs.append(doc)
        changed_metadata.append(_frame_metadata(frame, provider, content_hash))

    if not changed_ids:
        return {}

    embeddings = _embed_texts(changed_docs, provider)
    computed = dict(zip(changed_ids, embeddings, strict=True))
    collection.upsert(ids=changed_ids, embeddings=embeddings, documents=changed_docs,
                      metadatas=changed_metadata)
    return computed


def _search_top_k(query_frame: dict[str, Any], query_embedding: list[float], provider: str, top_k: int) -> list[dict[str, Any]]:
    if not query_embedding:
        return []

    collection = _get_collection(provider)
    if collection.count() <= 1:
        return []

    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=max(1, int(top_k) + 1),
        include=["documents", "metadatas"],
    )

    ids = result.get("ids", [[]])[0]
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    hits = [{"frameID": str(fid), "document": doc, "metadata": meta or {}}
            for fid, doc, meta in zip(ids, docs, metas) if fid != query_frame["frameID"]]
    return hits[:int(top_k)]


# -----------------------------------------------------------------------------
# Symbolic composition
# -----------------------------------------------------------------------------

def _parse_relation_classes(relation_classes_repr: str) -> set[str]:
    classes = re.findall(r"[A-Za-z][A-Za-z0-9_\-]*", str(relation_classes_repr))
    ignored = {"RelationClasses", "ClassList", "List", "Set", "Class", "Classes"}
    return set(classes) - ignored


def _existing_edges(text: str):
    """Read only the endpoints and class of direct relation atoms."""
    keys = ("FrameID-1", "Class", "FrameID-2")
    for form in _forms(text, 1):
        if form.startswith("(Relation "):
            fields = frame_helpers._fields(form, *keys)
            edge = tuple(_sym(fields.get(key)) for key in keys)
            if "UNKNOWN" not in edge:
                yield edge


def _candidates(hits: list[dict[str, Any]], snapshots: str | list) -> dict[str, dict[str, Any]]:
    """Prefer the latest live snapshot. Use remaining session frames to check ambiguity."""
    current = {f["frameID"]: f for f in _parse_frame_sketches(snapshots)}
    candidates = {}
    for hit in hits:
        fid = hit["frameID"]
        if fid in current:
            candidates[fid] = current[fid]
        else:
            stored = _parse_frame_sketches(hit.get("document") or "")
            if len(stored) == 1 and stored[0]["frameID"] == fid:
                frame = stored[0]
                # Search documents compact whitespace and cannot prove a message replay.
                frame["raw_directive"] = ""
                # Chroma keeps these fields outside the embedded document.
                for key in ("source", "mode"):
                    if frame[key] == "UNKNOWN":
                        frame[key] = _sym(hit.get("metadata", {}).get(key))
                candidates[fid] = frame
    candidates.update(current)
    return candidates


def _relations_to_sexpr(relations: list[dict[str, Any]]) -> str:
    if not relations:
        return "()"
    atoms = []
    for relation in relations:
        atoms.append(
            f"(Relation "
            f"(FrameID-1 {relation['frameID1']}) "
            f"(FrameID-2 {relation['frameID2']}) "
            f"(Class {relation['class']}) "
            f"(Reason {_quote(relation['reason'])}) "
            f"(Confidence {relation['confidence']:.4f}))"
        )
    return f"({' '.join(atoms)})"


# -----------------------------------------------------------------------------
# Main MeTTa py-call entrypoint
# -----------------------------------------------------------------------------

def cfv2_compose_frame_relations(
    compact_frames_repr: str | list,
    query_frame_id_repr: str,
    relation_classes_repr: str,
    embedding_provider_repr: str = "OpenAI",
    top_k: int = 5,
    current_frames_repr: str | list = "()",
    focus_id_repr: str = "()",
    channel_repr: str = "",
    existing_relations_repr: str = "()",
    previous_reply: list | None = None,
) -> str:
    """Retrieve candidate frames and prove direct relations without a chat request.

    Args:
        compact_frames_repr:
            compact Frame atoms as PeTTa lists or legacy text.

        query_frame_id_repr:
            current/new frame ID.

        relation_classes_repr:
            allowed classes, e.g.
            (DuplicateOf ContinuationOf FollowUp SubgoalOf ParentOf DependsOn Blocks
             Supersedes SameProject SameFailureCluster RelatedButSeparate Unrelated)

        embedding_provider_repr:
            OpenAI or Local. Local calls lib_llm_ext.useLocalEmbedding.

        top_k:
            retrieved candidate count.

        current_frames_repr:
            current-session compact frames; later snapshots of the same ID win.
            Refreshes retrieved candidate context without changing embeddings.
        focus_id_repr:
            frame in focus before admission, for explicit resume requests.
        channel_repr:
            message format for extracting the sender from user directives.
        existing_relations_repr:
            current relation space, used only for graph consistency checks.
        previous_reply:
            Recent [owner, answer] pairs, newest first. Never indexed.

    Returns:
        String S-expression:
        ((Relation (FrameID-1 FrameA) (FrameID-2 FrameB)
                   (Class ContinuationOf) (Reason "...") (Confidence 1.0000)) ...)
    """
    provider = _provider_name(embedding_provider_repr)
    frames = _parse_frame_sketches(compact_frames_repr)
    query_frame_id = _sym(query_frame_id_repr)
    relation_classes = _parse_relation_classes(relation_classes_repr)

    if not frames or query_frame_id == "UNKNOWN" or not relation_classes or top_k <= 0:
        return "()"

    frame_by_id = {frame["frameID"]: frame for frame in frames}
    query_frame = frame_by_id.get(query_frame_id)
    if query_frame is None:
        return "()"

    embed_objects = None
    try:
        computed_embeddings = _upsert_changed_frames(frames, provider)
        query_embedding = computed_embeddings.get(query_frame_id)
        if query_embedding is None:
            query_embedding = _embed_texts([_frame_document(query_frame)], provider)[0]
    except _LocalEmbeddingUnavailable:
        logging.getLogger(__name__).warning("Local embedding unavailable, using direct frame evidence")
        hits = []
    else:
        hits = _search_top_k(query_frame, query_embedding, provider, top_k)
        # The comparison thresholds are specific to the local E5 encoder.
        if provider.casefold() == "local":
            embed_objects = getattr(lib_llm_ext, "useLocalEmbedding", None)
    candidates = _candidates(hits, current_frames_repr)
    candidates.pop(query_frame_id, None)
    replies = previous_reply if isinstance(previous_reply, list) else []
    if replies and isinstance(replies[0], str):  # Legacy single [owner, answer].
        replies = [replies]
    for reply in replies:
        match reply:
            case [str(fid), str(text)] if fid in candidates and candidates[fid]["raw_directive"]:
                candidates[fid]["reply"] = text
    relations = frame_algebra.compose(
        query_frame, candidates, {hit["frameID"] for hit in hits},
        relation_classes, _sym(focus_id_repr), top_k, _sym(channel_repr),
        existing=_existing_edges(existing_relations_repr),
        embed_objects=embed_objects,
    )
    return _relations_to_sexpr(relations)
