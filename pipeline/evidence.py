"""Evidence / provenance helpers for entities, relations, and triplets."""
from __future__ import annotations

import copy
from typing import Any


def _as_meta(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        meta = obj.get("metadata")
        return meta if isinstance(meta, dict) else {}
    meta = getattr(obj, "metadata", None)
    return meta if isinstance(meta, dict) else {}


def _entity_text(obj: Any) -> str:
    if isinstance(obj, dict):
        return str(obj.get("text") or obj.get("name") or "").strip()
    return str(getattr(obj, "text", "") or "").strip()


def _copy_evidence(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out = {k: copy.deepcopy(v) for k, v in raw.items()}
    return out or None


def extract_evidence(obj: Any) -> dict[str, Any] | None:
    """Return a copy of metadata.evidence when present."""
    return _copy_evidence(_as_meta(obj).get("evidence"))


def synthesize_entity_evidence(
    obj: Any,
    *,
    source_file: str = "",
) -> dict[str, Any]:
    """Build a minimal evidence locator from entity text / offsets."""
    text = _entity_text(obj)
    if isinstance(obj, dict):
        start = obj.get("start_char")
        end = obj.get("end_char")
        meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
    else:
        start = getattr(obj, "start_char", None)
        end = getattr(obj, "end_char", None)
        meta = _as_meta(obj)

    if start is None:
        start = meta.get("start_char")
    if end is None:
        end = meta.get("end_char")

    file_ref = source_file or str(meta.get("source_file") or "")
    return {
        "source_text": text,
        "source_file": file_ref,
        "start_char": start,
        "end_char": end,
    }


def ensure_entity_evidence(entities: list[Any], *, source_file: str = "") -> None:
    """Guarantee every entity has metadata.evidence (synthesize when missing)."""
    for ent in entities:
        meta = _as_meta(ent)
        if extract_evidence(ent):
            # Fill missing source_file on existing evidence when we know it.
            ev = meta.get("evidence")
            if isinstance(ev, dict) and source_file and not ev.get("source_file"):
                ev["source_file"] = source_file
            continue
        synthesized = synthesize_entity_evidence(ent, source_file=source_file)
        if not synthesized.get("source_text"):
            continue
        if isinstance(ent, dict):
            meta = dict(ent.get("metadata") or {})
            meta["evidence"] = synthesized
            ent["metadata"] = meta
            continue
        if not isinstance(meta, dict) or meta is not getattr(ent, "metadata", None):
            meta = dict(meta)
            try:
                ent.metadata = meta
            except Exception:
                continue
        meta["evidence"] = synthesized


def build_evidence_index(entities: list[Any]) -> dict[str, dict[str, Any]]:
    """Map casefolded entity text + surface forms -> evidence dict."""
    index: dict[str, dict[str, Any]] = {}
    for ent in entities:
        ev = extract_evidence(ent)
        if not ev:
            continue
        keys = {_entity_text(ent).casefold()}
        for sf in _as_meta(ent).get("surface_forms") or []:
            sf_cf = str(sf or "").strip().casefold()
            if sf_cf:
                keys.add(sf_cf)
        for key in keys:
            if key and key not in index:
                index[key] = ev
    return index


def _literal_object_evidence(
    obj_text: str,
    *,
    claim_evidence: dict[str, Any] | None,
    source_file: str,
) -> dict[str, Any]:
    """Evidence for a literal/datatype object on a triplet."""
    if claim_evidence:
        out = copy.deepcopy(claim_evidence)
        # Keep claim span, but record the literal value as the focal text.
        out["object_literal"] = obj_text
        if not out.get("source_file") and source_file:
            out["source_file"] = source_file
        return out
    return {
        "source_text": obj_text,
        "source_file": source_file,
        "start_char": None,
        "end_char": None,
        "object_literal": obj_text,
    }


def enrich_edge_endpoint_evidence(
    edge: dict[str, Any],
    evidence_index: dict[str, dict[str, Any]],
    *,
    source_file: str = "",
) -> dict[str, Any]:
    """Attach subject_evidence / object_evidence onto a serialized edge dict."""
    meta = edge.get("metadata") if isinstance(edge.get("metadata"), dict) else {}
    claim_ev = _copy_evidence(meta.get("evidence") or edge.get("evidence"))

    subj = str(edge.get("subject") or "").strip()
    obj = str(edge.get("object") or "").strip()
    oid = str(edge.get("object_id") or "").strip()
    literal = edge.get("object_literal")

    subject_ev = evidence_index.get(subj.casefold())
    if subject_ev is None and subj:
        subject_ev = {
            "source_text": subj,
            "source_file": source_file,
            "start_char": None,
            "end_char": None,
        }

    if oid:
        object_ev = evidence_index.get(obj.casefold())
        if object_ev is None and obj:
            object_ev = {
                "source_text": obj,
                "source_file": source_file,
                "start_char": None,
                "end_char": None,
            }
    else:
        # Datatype / literal object — use claim span when available.
        lit_text = str(literal if literal is not None else obj)
        object_ev = _literal_object_evidence(
            lit_text, claim_evidence=claim_ev, source_file=source_file
        )

    if subject_ev is not None:
        edge["subject_evidence"] = subject_ev
        meta["subject_evidence"] = subject_ev
    if object_ev is not None:
        edge["object_evidence"] = object_ev
        meta["object_evidence"] = object_ev
    if claim_ev is not None:
        edge["evidence"] = claim_ev
        meta.setdefault("evidence", claim_ev)

    edge["metadata"] = meta
    return edge


def attach_endpoint_evidence_to_extractions(
    *,
    entities: list[Any],
    relations: list[Any],
    triplets: list[Any],
    source_file: str = "",
) -> None:
    """Ensure entity evidence, then stamp subject/object evidence onto relations & triplets."""
    ensure_entity_evidence(entities, source_file=source_file)
    index = build_evidence_index(entities)

    for rel in relations:
        subj = getattr(rel, "subject", None)
        obj = getattr(rel, "object", None)
        subj_text = str(getattr(subj, "text", subj) or "").strip()
        obj_text = str(getattr(obj, "text", obj) or "").strip()
        # Preserve claim-level evidence already attached (e.g. verified LLM quote).
        # Only fill endpoint locators here — do not overwrite metadata.evidence.
        subj_ev = extract_evidence(subj) or index.get(subj_text.casefold())
        obj_ev = extract_evidence(obj) or index.get(obj_text.casefold())
        if subj_ev:
            _set_meta(rel, "subject_evidence", subj_ev)
        if obj_ev:
            _set_meta(rel, "object_evidence", obj_ev)

    for trip in triplets:
        subj_text = str(getattr(trip, "subject", "") or "").strip()
        obj_text = str(getattr(trip, "object", "") or "").strip()
        meta = _as_meta(trip)
        claim_ev = _copy_evidence(meta.get("evidence"))
        subj_ev = index.get(subj_text.casefold())
        if subj_ev is None and subj_text:
            subj_ev = {
                "source_text": subj_text,
                "source_file": source_file,
                "start_char": None,
                "end_char": None,
            }
        # Object is an entity if it appears in the index; otherwise treat as literal.
        if obj_text.casefold() in index:
            obj_ev = index[obj_text.casefold()]
        else:
            obj_ev = _literal_object_evidence(
                obj_text, claim_evidence=claim_ev, source_file=source_file
            )
        if subj_ev:
            _set_meta(trip, "subject_evidence", subj_ev)
        if obj_ev:
            _set_meta(trip, "object_evidence", obj_ev)


def _set_meta(obj: Any, key: str, value: Any) -> None:
    meta = getattr(obj, "metadata", None)
    if not isinstance(meta, dict):
        meta = {}
        try:
            obj.metadata = meta
        except Exception:
            return
    meta[key] = copy.deepcopy(value)
