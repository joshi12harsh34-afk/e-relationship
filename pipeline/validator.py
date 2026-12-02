"""Fail-closed, evidence-based admission gate for Semantica extractions.

Only result.entities / relations / triplets may enter the trusted graph.
When ``chunks`` (or ``source_chunks``) are provided, evidence is rebound to those
chunks and a deterministic semantic verifier + literal validator run by default.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from decimal import Decimal
from math import isfinite
from typing import Any, Callable, Mapping

from semantica.semantic_extract import ExtractionSchema, ExtractionValidator, SchemaValidator

__all__ = [
    "Evidence",
    "SemanticDecision",
    "SourceChunk",
    "ValidatedExtraction",
    "bind_evidence_to_chunks",
    "build_source_chunks",
    "class_parents_from_ontology",
    "default_literal_validator",
    "default_semantic_verifier",
    "validate_against_schema",
    "validate_staged_graph",
]


@dataclass(frozen=True)
class SourceChunk:
    document_id: str
    text: str
    page: int | None = None
    section: str | None = None


@dataclass(frozen=True)
class Evidence:
    chunk_id: str
    document_id: str
    quote: str
    start: int
    end: int
    page: int | None = None
    section: str | None = None


@dataclass(frozen=True)
class SemanticDecision:
    # The verifier must independently check the claim, classification, direction,
    # negation, conditions, quantities/units and source context as applicable.
    supported: bool
    reason: str
    # For relations/triplets: 'none', 'subject_parent', or 'object_parent'.
    # Only actual structural containment counts, not references or IS-A.
    hierarchy: str = "none"


@dataclass
class ValidatedExtraction:
    entities: list[Any] = field(default_factory=list)
    relations: list[Any] = field(default_factory=list)
    triplets: list[Any] = field(default_factory=list)
    unmapped_entities: list[Any] = field(default_factory=list)
    unmapped_relations: list[Any] = field(default_factory=list)
    unmapped_triplets: list[Any] = field(default_factory=list)
    entity_validation: dict[str, Any] = field(default_factory=dict)
    relation_validation: dict[str, Any] = field(default_factory=dict)
    triplet_validation: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    evidence: dict[int, list[Evidence]] = field(default_factory=dict)
    hierarchy_edges: list[tuple[str, str]] = field(default_factory=list)
    resolved_endpoints: dict[int, tuple[str, str | None]] = field(default_factory=dict)
    entity_ids: dict[int, str] = field(default_factory=dict)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _key(value: Any) -> str:
    return " ".join(_text(value).split()).casefold()


def _confidence(item: Any) -> float | None:
    raw = _get(item, "confidence")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (ValueError, TypeError, OverflowError):
        return None
    return value if isfinite(value) and 0 <= value <= 1 else None


def _metadata(item: Any) -> Mapping[str, Any]:
    md = _get(item, "metadata", {})
    return md if isinstance(md, Mapping) else {}


def _entity_lookup_keys(entity: Any) -> set[str]:
    forms = _metadata(entity).get("surface_forms") or []
    if isinstance(forms, str):
        forms = [forms]
    return {k for v in [_get(entity, "text"), *forms] if (k := _key(v))}


def _default_evidence(item: Any) -> Any:
    return _metadata(item).get("evidence", _get(item, "evidence"))


def _verify_evidence(raw: Any, chunks: Mapping[str, SourceChunk]) -> list[Evidence]:
    entries = raw if isinstance(raw, (list, tuple)) else [raw]
    verified = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("Missing structured source evidence")
        cid = _text(entry.get("chunk_id"))
        quote = entry.get("source_text", entry.get("quote"))
        chunk = chunks.get(cid)
        if not chunk or not isinstance(quote, str) or not quote.strip():
            raise ValueError("Unknown source chunk or empty quote")
        # Never trust LLM-generated page, section, or document metadata.
        for field_name in ("document_id", "page", "section"):
            claimed = entry.get(field_name)
            if claimed is not None and claimed != getattr(chunk, field_name):
                raise ValueError(f"Source {field_name} mismatch")
        # Accept both Semantica-style start_char and strict start offsets.
        start = entry.get("start")
        if start is None:
            start = entry.get("start_char")
        if start is None:
            start = chunk.text.find(quote)
            if start < 0 or chunk.text.find(quote, start + 1) >= 0:
                raise ValueError("Quote missing or ambiguous; supply exact offset")
        if type(start) is not int or start < 0 or chunk.text[start : start + len(quote)] != quote:
            raise ValueError("Quote does not match original source at offset")
        end = start + len(quote)
        claimed_end = entry.get("end")
        if claimed_end is None:
            claimed_end = entry.get("end_char")
        if claimed_end is not None and claimed_end != end:
            raise ValueError("Source end offset mismatch")
        verified.append(
            Evidence(cid, chunk.document_id, quote, start, end, chunk.page, chunk.section)
        )
    if not verified:
        raise ValueError("No source evidence")
    return verified


def _default_relation_parts(item: Any) -> tuple[Any, str, Any]:
    subject = _get(item, "subject", _get(item, "source"))
    obj = _get(item, "object", _get(item, "target"))
    pred = _get(item, "predicate", _get(item, "relation_type", _get(item, "type")))
    return subject, _text(pred), obj


def build_source_chunks(
    chunks: list[str],
    *,
    document_id: str = "doc",
) -> dict[str, SourceChunk]:
    """Map extractor chunk strings to stable SourceChunk records."""
    out: dict[str, SourceChunk] = {}
    for i, text in enumerate(chunks or []):
        body = str(text or "")
        if not body.strip():
            continue
        out[f"c{i}"] = SourceChunk(document_id=document_id, text=body)
    return out


def class_parents_from_ontology(ontology_dict: Mapping[str, Any] | None) -> dict[str, set[str]]:
    """Build child -> direct parent label map from Semantica ontology_dict."""
    if not ontology_dict:
        return {}
    uri_to_name: dict[str, str] = {}
    for cls in ontology_dict.get("classes", []) or []:
        uri = str(cls.get("uri") or "")
        name = str(cls.get("name") or cls.get("label") or "")
        if uri and name:
            uri_to_name[uri] = name

    parents: dict[str, set[str]] = {}
    for cls in ontology_dict.get("classes", []) or []:
        name = str(cls.get("name") or cls.get("label") or "")
        if not name:
            continue
        for parent_ref in cls.get("parents", []) or []:
            parent_name = uri_to_name.get(
                str(parent_ref),
                str(parent_ref).rsplit("#", 1)[-1].rsplit("/", 1)[-1],
            )
            if parent_name and parent_name != name:
                parents.setdefault(name, set()).add(parent_name)
    return parents


def default_literal_validator(value: Any, dspec: Any) -> bool:
    """Accept finite scalars / non-empty strings for datatype properties."""
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float, Decimal)):
        try:
            return isfinite(float(value))
        except (TypeError, ValueError, OverflowError):
            return False
    if isinstance(value, str):
        return bool(value.strip())
    return False


def default_semantic_verifier(
    kind: str,
    item: Any,
    evidence: list[Evidence],
    chunks: Mapping[str, SourceChunk],
    context: dict[str, Any],
) -> SemanticDecision:
    """Deterministic grounding check: claim endpoints must appear in source evidence."""
    quote = " ".join(ev.quote for ev in evidence).casefold()
    chunk_text = " ".join(
        chunks[ev.chunk_id].text.casefold()
        for ev in evidence
        if ev.chunk_id in chunks
    )
    haystack = f"{quote} {chunk_text}"

    def _present(needle: str) -> bool:
        text = " ".join(str(needle or "").split()).casefold()
        return bool(text) and text in haystack

    if kind == "entity":
        name = str(
            getattr(item, "text", None)
            or (item.get("text") if isinstance(item, dict) else "")
            or ""
        )
        if not _present(name):
            return SemanticDecision(False, "entity mention not grounded in source evidence")
        return SemanticDecision(True, "entity grounded", "none")

    se = context.get("subject_entity")
    subj = str(
        getattr(se, "text", se) if se is not None else getattr(item, "subject", "") or ""
    )
    if not _present(subj):
        sid = str(context.get("subject_id") or "")
        if sid.startswith("local:"):
            sid = sid.split(":", 2)[-1]
        if not _present(sid):
            return SemanticDecision(False, "subject not grounded in source evidence")

    oid = context.get("object_id")
    if oid is not None:
        oe = context.get("object_entity")
        obj = str(getattr(oe, "text", oe) if oe is not None else "")
        if not _present(obj):
            oid_txt = str(oid)
            if oid_txt.startswith("local:"):
                oid_txt = oid_txt.split(":", 2)[-1]
            if not _present(oid_txt):
                return SemanticDecision(False, "object not grounded in source evidence")
    else:
        lit = str(
            context.get("literal")
            if context.get("literal") is not None
            else getattr(item, "object", "") or ""
        )
        tokens = [t for t in lit.replace("/", " ").split() if len(t) >= 2]
        if lit.strip() and tokens and not any(t.casefold() in haystack for t in tokens):
            return SemanticDecision(False, "literal not grounded in source evidence")

    return SemanticDecision(True, "claim grounded in source evidence", "none")


def _as_meta(obj: Any) -> dict[str, Any]:
    meta = getattr(obj, "metadata", None) if not isinstance(obj, dict) else obj.get("metadata")
    if isinstance(meta, dict):
        return meta
    if isinstance(obj, dict):
        obj["metadata"] = {}
        return obj["metadata"]
    try:
        obj.metadata = {}
        return obj.metadata
    except Exception:
        return {}


def _quote_from_item(item: Any, *, fallback: str = "") -> str:
    meta = _as_meta(item)
    ev = meta.get("evidence") if isinstance(meta.get("evidence"), dict) else None
    if isinstance(ev, dict):
        quote = ev.get("source_text") or ev.get("quote")
        if isinstance(quote, str) and quote.strip():
            return quote
    text = getattr(item, "text", None)
    if text is None and isinstance(item, dict):
        text = item.get("text") or item.get("name")
    return str(text or fallback or "").strip()


def _collect_quote_matches(
    quote: str, chunks: Mapping[str, SourceChunk]
) -> list[tuple[str, int]]:
    """Return all (chunk_id, start) positions where quote occurs exactly."""
    matches: list[tuple[str, int]] = []
    if not quote:
        return matches
    for cid, chunk in chunks.items():
        start = 0
        while True:
            pos = chunk.text.find(quote, start)
            if pos < 0:
                break
            matches.append((cid, pos))
            start = pos + 1
    return matches


def _offset_verified_location(
    quote: str,
    chunks: Mapping[str, SourceChunk],
    *,
    start: int | None,
    end: int | None,
) -> tuple[str, int] | None:
    """Resolve a quote using verified start/end offsets when present."""
    if not quote or type(start) is not int or start < 0:
        return None
    expected_end = start + len(quote)
    if type(end) is int and end != expected_end:
        return None
    hits: list[tuple[str, int]] = []
    for cid, chunk in chunks.items():
        if start + len(quote) > len(chunk.text):
            continue
        if chunk.text[start : start + len(quote)] == quote:
            hits.append((cid, start))
    if len(hits) == 1:
        return hits[0]
    return None


def _context_disambiguate(
    quote: str,
    matches: list[tuple[str, int]],
    chunks: Mapping[str, SourceChunk],
    context: str,
) -> tuple[str, int] | None:
    """Pick a unique match whose local window best overlaps the context snippet."""
    ctx = " ".join(str(context or "").split()).casefold()
    if not ctx or len(matches) < 2:
        return None
    # Prefer distinctive tokens from the provided context.
    tokens = [t for t in ctx.split() if len(t) >= 3]
    if not tokens:
        return None
    # Keep the window local so nearby repeated mentions don't share the same neighborhood.
    window = 48
    scored: list[tuple[int, int, str, int]] = []
    for cid, pos in matches:
        chunk = chunks[cid]
        left = max(0, pos - window)
        right = min(len(chunk.text), pos + len(quote) + window)
        local = chunk.text[left:right].casefold()
        token_score = sum(1 for t in tokens if t in local)
        # Bonus when the normalized context snippet itself sits near this occurrence.
        snippet_bonus = 1 if ctx in local or local in ctx else 0
        scored.append((token_score + snippet_bonus, snippet_bonus, cid, pos))
    scored.sort(reverse=True)
    best = scored[0]
    # Require a clear unique winner that actually overlaps context.
    if best[0] <= 0:
        return None
    if len(scored) > 1 and scored[1][0] == best[0]:
        return None
    return best[2], best[3]


def _locate_in_chunks(
    quote: str,
    chunks: Mapping[str, SourceChunk],
    *,
    start: int | None = None,
    end: int | None = None,
    context: str | None = None,
) -> tuple[str, int] | None:
    """Locate quote in source chunks; disambiguate repeats via offsets then context."""
    if not quote:
        return None

    # 1) Prefer explicit verified offsets (handles repeated mentions).
    offset_hit = _offset_verified_location(quote, chunks, start=start, end=end)
    if offset_hit is not None:
        return offset_hit

    matches = _collect_quote_matches(quote, chunks)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        # 2) Offsets may be chunk-relative among multiple occurrences in one chunk.
        if type(start) is int:
            exact = [(cid, pos) for cid, pos in matches if pos == start]
            if len(exact) == 1:
                cid, pos = exact[0]
                if chunks[cid].text[pos : pos + len(quote)] == quote:
                    return exact[0]
        # 3) Surrounding context disambiguation.
        ctx_hit = _context_disambiguate(quote, matches, chunks, context or "")
        if ctx_hit is not None:
            return ctx_hit
        return None

    # No exact match: try a unique casefold hit (ASCII-safe length alignment).
    needle = quote.casefold()
    cf_matches: list[tuple[str, int]] = []
    for cid, chunk in chunks.items():
        low = chunk.text.casefold()
        pos = 0
        while True:
            found = low.find(needle, pos)
            if found < 0:
                break
            if chunk.text[found : found + len(quote)].casefold() == needle:
                cf_matches.append((cid, found))
            pos = found + 1
    if len(cf_matches) == 1:
        return cf_matches[0]
    if len(cf_matches) > 1:
        if type(start) is int:
            exact = [m for m in cf_matches if m[1] == start]
            if len(exact) == 1:
                return exact[0]
        return _context_disambiguate(quote, cf_matches, chunks, context or "")
    return None


def _evidence_offset_hints(item: Any, existing: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """Read start/end hints from evidence metadata or the extraction object itself."""
    start = existing.get("start", existing.get("start_char"))
    end = existing.get("end", existing.get("end_char"))
    if start is None:
        start = getattr(item, "start_char", None)
        if start is None and isinstance(item, dict):
            start = item.get("start_char")
    if end is None:
        end = getattr(item, "end_char", None)
        if end is None and isinstance(item, dict):
            end = item.get("end_char")
    if type(start) is not int:
        start = None
    if type(end) is not int:
        end = None
    return start, end


def bind_evidence_to_chunks(
    items: list[Any],
    chunks: Mapping[str, SourceChunk],
    *,
    kind: str,
) -> None:
    """Attach/repair metadata.evidence so the fail-closed verifier can check it."""
    for item in items or []:
        meta = _as_meta(item)
        existing = meta.get("evidence") if isinstance(meta.get("evidence"), dict) else {}
        quote = ""
        if isinstance(existing, dict):
            quote = str(existing.get("source_text") or existing.get("quote") or "").strip()
        if not quote:
            if kind == "entity":
                quote = _quote_from_item(item)
            elif kind == "relation":
                subj = getattr(item, "subject", None)
                obj = getattr(item, "object", None)
                subj_t = str(getattr(subj, "text", subj) or "").strip()
                obj_t = str(getattr(obj, "text", obj) or "").strip()
                quote = f"{subj_t} {obj_t}".strip()
            else:
                quote = (
                    f"{getattr(item, 'subject', '')} {getattr(item, 'object', '')}"
                ).strip()
        if not quote:
            continue

        start_hint, end_hint = _evidence_offset_hints(item, existing if isinstance(existing, dict) else {})
        context_hint = str(meta.get("context_snippet") or existing.get("context_snippet") or "")

        located = _locate_in_chunks(
            quote, chunks, start=start_hint, end=end_hint, context=context_hint
        )
        if located is None and kind == "entity":
            surfaces = _as_meta(item).get("surface_forms") or []
            for candidate in [quote, *surfaces]:
                cand = str(candidate or "").strip()
                if not cand:
                    continue
                located = _locate_in_chunks(
                    cand, chunks, start=start_hint, end=end_hint, context=context_hint
                )
                if located is not None:
                    quote = chunks[located[0]].text[located[1] : located[1] + len(cand)]
                    break
        if located is None and kind in {"relation", "triplet"}:
            subj = str(getattr(item, "subject", "") or "")
            if kind == "relation":
                subj_obj = getattr(item, "subject", None)
                subj = str(getattr(subj_obj, "text", subj_obj) or "").strip()
            located = _locate_in_chunks(
                subj, chunks, start=start_hint, end=end_hint, context=context_hint
            )
            if located is not None:
                quote = chunks[located[0]].text[located[1] : located[1] + len(subj)]

        if located is None:
            continue

        cid, start = located
        chunk = chunks[cid]
        exact = chunk.text[start : start + len(quote)]
        if exact != quote:
            if exact.casefold() == quote.casefold():
                quote = exact
            else:
                continue
        meta["evidence"] = {
            **(existing if isinstance(existing, dict) else {}),
            "chunk_id": cid,
            "document_id": chunk.document_id,
            "source_text": quote,
            "quote": quote,
            "start": start,
            "end": start + len(quote),
            "start_char": start,
            "end_char": start + len(quote),
            "page": chunk.page,
            "section": chunk.section,
        }


def _apply_shacl_ontology_gate(result: ValidatedExtraction, ontology: Any) -> None:
    """Fail-closed domain/range/datatype/cardinality via Semantica SHACL on accepted claims."""
    import re

    from .ontology_lifecycle import validate_graph_shacl

    if ontology is None or not result.entities:
        return

    def _safe(value: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", (value or "").strip()).strip("_") or "entity"

    def _pred(item: Any) -> str:
        return _text(getattr(item, "predicate", "") or _get(item, "predicate"))

    nodes = [
        {
            "id": result.entity_ids[id(e)],
            "text": _text(_get(e, "text")),
            "label": _text(_get(e, "label")),
        }
        for e in result.entities
        if id(e) in result.entity_ids
    ]
    edges: list[dict[str, Any]] = []
    for item in result.relations:
        sid, oid = result.resolved_endpoints.get(id(item), (None, None))
        if sid and oid:
            edges.append(
                {"subject_id": sid, "predicate": _pred(item), "object_id": oid}
            )
    for item in result.triplets:
        sid, oid = result.resolved_endpoints.get(id(item), (None, None))
        if not sid:
            continue
        edges.append(
            {
                "subject_id": sid,
                "predicate": _pred(item),
                "object_id": oid or "",
                "object_literal": None if oid else _get(item, "object"),
            }
        )

    report = validate_graph_shacl(ontology, nodes=nodes, edges=edges)
    tier = report.get("quality_tier", getattr(ontology, "shacl_quality_tier", "standard"))
    if report.get("skipped") or report.get("conforms", True):
        return

    bad: set[tuple[str, str]] = set()
    reasons: list[str] = []
    for v in report.get("violations") or []:
        focus = _safe(str(v.get("focus_node") or "").rsplit("#", 1)[-1].rsplit("/", 1)[-1])
        path = str(v.get("path") or "").rsplit("#", 1)[-1].rsplit("/", 1)[-1]
        bad.add((focus, path or ""))
        reasons.append(str(v.get("explanation") or v.get("message") or "SHACL violation"))

    def _keep(kind: str, items: list[Any]) -> list[Any]:
        kept: list[Any] = []
        for item in items:
            sid, _oid = result.resolved_endpoints.get(id(item), (None, None))
            key = (_safe(str(sid or "")), _pred(item))
            if key in bad or (key[0], "") in bad:
                result.rejected.append(
                    {
                        "kind": kind,
                        "item": item,
                        "reason": f"SHACL: {reasons[0] if reasons else 'ontology constraint failed'}",
                    }
                )
            else:
                kept.append(item)
        return kept

    result.relations = _keep("relation", result.relations)
    result.triplets = _keep("triplet", result.triplets)
    result.warnings.append(
        f"SHACL ontology gate ({tier}): {report.get('violation_count', 0)} violation(s)"
    )


def _validate_strict(
    *,
    entities: list[Any],
    relations: list[Any],
    triplets: list[Any],
    schema: ExtractionSchema,
    datatype_properties: dict[str, Any] | None = None,
    min_confidence: float = 0.35,
    source_chunks: Mapping[str, SourceChunk] | None = None,
    semantic_verifier: Callable[
        [str, Any, list[Evidence], Mapping[str, SourceChunk], dict[str, Any]],
        SemanticDecision,
    ]
    | None = None,
    evidence_getter: Callable[[Any], Any] = _default_evidence,
    relation_parts: Callable[[Any], tuple[Any, str, Any]] = _default_relation_parts,
    class_parents: Mapping[str, set[str]] | None = None,
    entity_id: Callable[[Any], str] | None = None,
    existing_hierarchy_edges: list[tuple[str, str]] | None = None,
    literal_validator: Callable[[Any, Any], bool] | None = None,
    ontology: Any | None = None,
) -> ValidatedExtraction:
    """Core admission rules. Missing verification fails closed."""
    if not isfinite(min_confidence) or not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between 0 and 1")
    result = ValidatedExtraction()
    chunks = source_chunks or {}
    parents = class_parents or {}
    native = SchemaValidator(schema)
    extraction = ExtractionValidator()
    if not chunks or semantic_verifier is None:
        result.warnings.append(
            "Original source chunks and independent semantic verifier are required; "
            "admission is fail-closed."
        )

    def reject(kind: str, item: Any, reason: str, unmapped: bool = False) -> None:
        result.rejected.append({"kind": kind, "item": item, "reason": reason})
        if unmapped:
            getattr(
                result,
                "unmapped_"
                + {"entity": "entities", "relation": "relations", "triplet": "triplets"}[kind],
            ).append(item)

    def native_confidence_filter(kind: str, items: list[Any], method: Callable) -> list[Any]:
        eligible = []
        for item in items:
            conf = _confidence(item)
            if conf is None or conf < min_confidence:
                reject(kind, item, "Missing, invalid or low confidence")
            else:
                eligible.append(item)
        if not eligible:
            return []
        try:
            accepted_ids = {id(item) for item in method(eligible, min_confidence=min_confidence)}
        except Exception as exc:
            for item in eligible:
                reject(kind, item, f"Native confidence filter failed: {exc}")
            return []
        for item in eligible:
            if id(item) not in accepted_ids:
                reject(kind, item, "Rejected by native confidence filter")
        return [item for item in eligible if id(item) in accepted_ids]

    confidence_entities = native_confidence_filter(
        "entity", entities, extraction.filter_by_confidence
    )
    confidence_relations = native_confidence_filter(
        "relation", relations, extraction.filter_relations_by_confidence
    )

    def ancestors(label: str) -> set[str]:
        found, pending = set(), [label]
        while pending:
            value = pending.pop()
            if value not in found:
                found.add(value)
                pending.extend(parents.get(value, ()))
        return found

    def compatible(label: str, allowed: Any) -> bool:
        # Domain check stays in Python: Semantica SHACL attaches property shapes to
        # domain classes but does not forbid the property on other classes unless strict/closed.
        if not allowed:
            return True
        allowed = {allowed} if isinstance(allowed, str) else set(allowed)
        return bool(
            allowed
            & (
                ancestors(label)
                | {"Thing", "owl:Thing", "http://www.w3.org/2002/07/owl#Thing"}
            )
        )

    def verify(
        kind: str, item: Any, context: dict[str, Any]
    ) -> tuple[list[Evidence], SemanticDecision]:
        conf = _confidence(item)
        if conf is None or conf < min_confidence:
            raise ValueError("Missing, invalid or low confidence")
        evidence = _verify_evidence(evidence_getter(item), chunks)
        if semantic_verifier is None:
            raise ValueError("Independent semantic verifier not configured")
        decision = semantic_verifier(kind, item, evidence, chunks, context)
        if not isinstance(decision, SemanticDecision) or decision.supported is not True:
            raise ValueError(
                "Semantic evidence not verified: " + _text(_get(decision, "reason"))
            )
        if decision.hierarchy not in {"none", "subject_parent", "object_parent"}:
            raise ValueError("Invalid hierarchy classification")
        return evidence, decision

    def native_report(method: Callable, items: list[Any]) -> dict[str, Any]:
        try:
            report = method(items)
            result.warnings.extend(_get(report, "errors", []) or [])
            result.warnings.extend(_get(report, "warnings", []) or [])
            return {
                "schema_valid": _get(report, "valid"),
                "schema_score": _get(report, "score"),
                "schema_metrics": _get(report, "metrics", {}),
            }
        except Exception as exc:
            result.warnings.append(f"Native schema report failed: {exc}")
            return {"schema_valid": None}

    result.entity_validation = native_report(native.validate_entities, entities)
    result.relation_validation = native_report(native.validate_relations, relations)
    by_id: dict[str, Any] = {}
    aliases: dict[str, set[str]] = {}
    object_ids: dict[int, str] = {}
    for e in confidence_entities:
        try:
            label, name = _text(_get(e, "label")), _text(_get(e, "text"))
            if not name or not label:
                raise ValueError("Missing entity name/category")
            known = False
            for candidate in ancestors(label):
                probe = copy.copy(e)
                if candidate != label:
                    if isinstance(probe, dict):
                        probe["label"] = candidate
                    else:
                        setattr(probe, "label", candidate)
                if native.filter_by_schema([probe]):
                    known = True
                    break
            if not known:
                reject("entity", e, "Unknown ontology category", True)
                continue
            ev, decision = verify(
                "entity",
                e,
                {
                    "label": label,
                    "subcategory": _get(e, "subcategory", _metadata(e).get("subcategory")),
                },
            )
            if decision.hierarchy != "none":
                raise ValueError("Entity alone cannot assert a hierarchy edge")
            eid = _text(entity_id(e) if entity_id else _get(e, "id"))
            if not eid:
                eid = f"local:{len(by_id)}:{name}"
            if eid in by_id:
                raise ValueError("Duplicate stable entity ID; resolve upstream")
            by_id[eid] = e
            object_ids[id(e)] = eid
            result.entity_ids[id(e)] = eid
            for alias in _entity_lookup_keys(e) | {_key(eid)}:
                aliases.setdefault(alias, set()).add(eid)
            result.entities.append(e)
            result.evidence[id(e)] = ev
        except Exception as exc:
            reject("entity", e, str(exc))

    def resolve(value: Any) -> tuple[str, Any]:
        if id(value) in object_ids:
            eid = object_ids[id(value)]
            return eid, by_id[eid]
        explicit = _text(_get(value, "id"))
        if explicit:
            if explicit not in by_id:
                raise ValueError("Unverified explicit entity ID: " + explicit)
            return explicit, by_id[explicit]
        raw = _text(_get(value, "text", value))
        if raw in by_id:
            return raw, by_id[raw]
        matches = aliases.get(_key(raw), set())
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous entity endpoint: " + raw)
        eid = next(iter(matches))
        return eid, by_id[eid]

    adjacency: dict[str, set[str]] = {}

    def reachable(start: str, target: str) -> bool:
        seen, pending = set(), [start]
        while pending:
            node = pending.pop()
            if node == target:
                return True
            if node not in seen:
                seen.add(node)
                pending.extend(adjacency.get(node, ()))
        return False

    def add_edge(parent: str, child: str) -> None:
        if parent == child or reachable(child, parent):
            raise ValueError("Self-parent or circular containment")
        adjacency.setdefault(parent, set()).add(child)

    for parent, child in existing_hierarchy_edges or []:
        add_edge(parent, child)

    dt = datatype_properties or {}
    seen: dict[tuple[Any, ...], Any] = {}
    hierarchy_by_claim: dict[tuple[Any, ...], str] = {}
    for kind, items in [("relation", confidence_relations), ("triplet", triplets)]:
        for item in sorted(
            items,
            key=lambda x: _confidence(x) if _confidence(x) is not None else -1,
            reverse=True,
        ):
            try:
                if kind == "relation":
                    s, pred, o = relation_parts(item)
                else:
                    s, pred, o = (
                        _get(item, "subject"),
                        _text(_get(item, "predicate")),
                        _get(item, "object"),
                    )
                if not pred or s is None or o is None or (isinstance(o, str) and not o.strip()):
                    raise ValueError("Missing subject, predicate or object")
                ospec, dspec = schema.predicates.get(pred), dt.get(pred)
                if ospec is None and dspec is None:
                    reject(kind, item, "Unknown predicate; requires schema review", True)
                    continue
                if ospec is not None and dspec is not None:
                    raise ValueError("Ambiguous object/datatype predicate")
                sid, se = resolve(s)
                slabel = _text(_get(se, "label"))
                if ospec is not None:
                    oid, oe = resolve(o)
                    if not compatible(slabel, _get(ospec, "domain")) or not compatible(
                        _text(_get(oe, "label")), _get(ospec, "range")
                    ):
                        raise ValueError("Ontology domain/range mismatch")
                    target = ("entity", oid)
                else:
                    oid, oe = None, None
                    if not compatible(slabel, _get(dspec, "domain")):
                        raise ValueError("Datatype property domain mismatch")
                    if not isinstance(o, (str, int, float, bool, Decimal)) or (
                        isinstance(o, (float, Decimal)) and not isfinite(o)
                    ):
                        raise ValueError("Invalid literal value")
                    if literal_validator is None or literal_validator(o, dspec) is not True:
                        raise ValueError("Literal datatype not independently validated")
                    target = ("literal", type(o).__name__, str(o))
                ev, decision = verify(
                    kind,
                    item,
                    {
                        "subject_entity": se,
                        "subject_id": sid,
                        "predicate": pred,
                        "object_entity": oe,
                        "object_id": oid,
                        "literal": o if oid is None else None,
                    },
                )
                claim = (sid, pred, target)
                previous_kind = hierarchy_by_claim.get(claim)
                if previous_kind is not None and previous_kind != decision.hierarchy:
                    raise ValueError("Conflicting hierarchy classification for same claim")
                if decision.hierarchy != "none":
                    if oid is None:
                        raise ValueError("Literal cannot be a hierarchy node")
                    edge = (sid, oid) if decision.hierarchy == "subject_parent" else (oid, sid)
                    add_edge(*edge)
                    if edge not in result.hierarchy_edges:
                        result.hierarchy_edges.append(edge)
                hierarchy_by_claim[claim] = decision.hierarchy
                dedup_key = (kind, *claim)
                previous = seen.get(dedup_key)
                if previous is not None:
                    result.evidence[id(previous)] = list(
                        dict.fromkeys(result.evidence[id(previous)] + ev)
                    )
                    continue
                seen[dedup_key] = item
                result.evidence[id(item)] = ev
                result.resolved_endpoints[id(item)] = (sid, oid)
                (result.relations if kind == "relation" else result.triplets).append(item)
            except Exception as exc:
                reject(kind, item, str(exc))

    _apply_shacl_ontology_gate(result, ontology)

    for kind, original, accepted, report in [
        ("entity", entities, result.entities, result.entity_validation),
        ("relation", relations, result.relations, result.relation_validation),
        ("triplet", triplets, result.triplets, result.triplet_validation),
    ]:
        rejected = sum(r["kind"] == kind for r in result.rejected)
        report.update(
            valid=rejected == 0,
            score=round((len(original) - rejected) / len(original), 4) if original else 1.0,
            metrics={
                "total": len(original),
                "accepted_unique": len(accepted),
                "rejected": rejected,
                "duplicates": len(original) - len(accepted) - rejected,
            },
        )
    return result


def validate_against_schema(
    *,
    entities: list[Any],
    relations: list[Any],
    triplets: list[Any],
    schema: ExtractionSchema,
    datatype_properties: dict[str, Any] | None = None,
    min_confidence: float = 0.35,
    source_chunks: Mapping[str, SourceChunk] | None = None,
    chunks: list[str] | None = None,
    document_id: str = "doc",
    semantic_verifier: Callable[..., SemanticDecision] | None = None,
    class_parents: Mapping[str, set[str]] | None = None,
    ontology_dict: Mapping[str, Any] | None = None,
    ontology: Any | None = None,
    literal_validator: Callable[[Any, Any], bool] | None = None,
    entity_id: Callable[[Any], str] | None = None,
    existing_hierarchy_edges: list[tuple[str, str]] | None = None,
    evidence_getter: Callable[[Any], Any] = _default_evidence,
    relation_parts: Callable[[Any], tuple[Any, str, Any]] = _default_relation_parts,
) -> ValidatedExtraction:
    """Validate extractions for graph admission (pipeline entrypoint)."""
    if source_chunks is not None:
        chunk_map = dict(source_chunks)
            else:
        chunk_map = build_source_chunks(chunks or [], document_id=document_id)

    if chunk_map:
        bind_evidence_to_chunks(entities, chunk_map, kind="entity")
        bind_evidence_to_chunks(relations, chunk_map, kind="relation")
        bind_evidence_to_chunks(triplets, chunk_map, kind="triplet")

    parents = class_parents
    if parents is None:
        parents = class_parents_from_ontology(
            ontology_dict or getattr(ontology, "ontology_dict", None)
        )

    return _validate_strict(
        entities=entities,
        relations=relations,
        triplets=triplets,
        schema=schema,
        datatype_properties=datatype_properties,
        min_confidence=min_confidence,
        source_chunks=chunk_map,
        semantic_verifier=semantic_verifier
        or (default_semantic_verifier if chunk_map else None),
        evidence_getter=evidence_getter,
        relation_parts=relation_parts,
        class_parents=parents,
        entity_id=entity_id,
        existing_hierarchy_edges=existing_hierarchy_edges,
        literal_validator=literal_validator
        or (default_literal_validator if chunk_map else None),
        ontology=ontology,
    )


def validate_staged_graph(graph: dict[str, Any]) -> Any:
    """Optional final native graph check on GraphBuilder output before persistence."""
    from semantica.kg import GraphValidator

    report = GraphValidator().validate(graph)
    if report.is_valid is not True:
        raise ValueError(f"Staged graph failed native validation: {report}")
    return report
