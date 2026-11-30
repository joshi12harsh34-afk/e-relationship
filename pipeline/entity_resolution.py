"""Multi-stage entity resolution using Semantica deduplication, normalization, and conflict resolution.

Pipeline stages:
1. Pre-resolution hygiene: deterministic compound tag-list splitting + inline acronym/alias extraction.
2. Context & normalization: Semantica EntityNormalizer + chunk context snippet attachment.
3. Multi-strategy blocking (union of retrievers):
   - Shared single structured tag/code index
   - Inline acronym / parenthetical alias index
   - Token-prefix overlap for organizations/documents/standards
   - Semantica DuplicateDetector (SimilarityCalculator)
4. Hard-conflict vetoes + ontology-derived type compatibility + 3-zone decision
   (auto-merge / batched LLM gray-zone adjudication / reject).
5. Type conflict reconciliation (Semantica ConflictDetector + ConflictResolver) +
   provenance-preserving merge (Semantica EntityMerger).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable

from pydantic import BaseModel, Field
from semantica.conflicts import ConflictDetector, ConflictResolver, ResolutionStrategy
from semantica.deduplication import DuplicateDetector, EntityMerger
from semantica.normalize import EntityNormalizer

from .ontology_loader import LoadedOntology

# Structured engineering/document tags & codes (e.g. 22-PK-3801, XV-38016, 6746-PIP-022-EC-0001)
_STRUCTURED_TAG_RE = re.compile(r"\b[A-Za-z0-9]{2,}(?:-[A-Za-z0-9/]+)+\b")

# Numbered document/section/revision discriminators (e.g. Annexure 2.1, Section 14.2, Rev 02, Line A)
_NUMBERED_DISCRIMINATOR_RE = re.compile(
    r"\b(annexure|section|clause|rev(?:ision)?|part|lot|line|phase|stage|table|fig(?:ure)?)\s*[-:.]?\s*([A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)\b",
    re.IGNORECASE,
)

# Inline acronym definitions: "Full Phrase (ACR)" or "ACR - Full Phrase" / "ACR – Full Phrase"
_PAREN_ALIAS_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9/&,\- ]{3,80}?)\s*\(\s*([A-Za-z0-9][A-Za-z0-9\-/&]{1,24})\s*\)"
)
_DASH_ACRONYM_RE = re.compile(
    r"(?:^|\n)\s*([A-Z]{2,10})\s*[-–—:]\s*([A-Z][A-Za-z0-9&,\- ]{4,80})(?=\s*(?:\n|$))"
)

# Legal/corporate suffixes stripped when building org comparison keys
_CORP_SUFFIX_RE = re.compile(
    r"\b(?:private|pvt|limited|ltd|inc|incorporated|corp|corporation|llc|llp|gmbh|co|company|india)\b\.?",
    re.IGNORECASE,
)

# General cross-type compatibility families (symmetric)
_COMPATIBLE_TYPE_FAMILIES: list[set[str]] = [
    {"System", "EngineeringPackage", "Subsystem", "Equipment"},
    {"Document", "Specification", "Drawing", "Datasheet", "ScopeOfWork", "BidDataSheet", "DocumentSection", "TenderSchedule", "Clarification", "Addendum"},
    {"Organization", "Bidder"},
    {"Standard", "LegalInstrument"},
    {"Requirement", "TechnicalRequirement", "CommercialRequirement", "FinancialRequirement", "LegalRequirement", "DeliveryRequirement", "WarrantyRequirement", "BidSubmissionRequirement", "EvaluationCriterion", "EligibilityCriterion", "QualificationRequirement", "PenaltyClause", "LiquidatedDamagesClause"},
    {"Material", "Product", "ProcessStream"},
]

# When merging compatible types in the same family, higher rank wins (more specific / container-accurate)
_TYPE_PREFERENCE_RANK: dict[str, int] = {
    "EngineeringPackage": 4,
    "Subsystem": 3,
    "System": 3,
    "Equipment": 2,
    "Component": 1,
    "Specification": 3,
    "Datasheet": 3,
    "Drawing": 3,
    "ScopeOfWork": 3,
    "BidDataSheet": 3,
    "DocumentSection": 2,
    "Document": 1,
    "Bidder": 2,
    "Organization": 2,
    "Standard": 2,
    "LegalInstrument": 1,
}


class _AdjudicationItem(BaseModel):
    pair_id: int
    verdict: str = Field(description="One of: same, different, unsure")
    canonical_name: str = ""
    canonical_type: str = ""
    reason: str = ""


class _AdjudicationBatch(BaseModel):
    decisions: list[_AdjudicationItem] = Field(default_factory=list)


@dataclass
class ResolutionReport:
    """Audit trail of entity resolution decisions."""

    input_count: int = 0
    split_count: int = 0
    output_count: int = 0
    auto_merges: list[dict[str, Any]] = field(default_factory=list)
    llm_adjudications: list[dict[str, Any]] = field(default_factory=list)
    vetoed_pairs: list[dict[str, Any]] = field(default_factory=list)
    type_conflicts_resolved: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_count": self.input_count,
            "split_count": self.split_count,
            "output_count": self.output_count,
            "auto_merge_count": len(self.auto_merges),
            "llm_adjudication_count": len(self.llm_adjudications),
            "vetoed_pair_count": len(self.vetoed_pairs),
            "type_conflict_count": len(self.type_conflicts_resolved),
            "auto_merges": self.auto_merges,
            "llm_adjudications": self.llm_adjudications,
            "vetoed_pairs": self.vetoed_pairs[:50],
            "type_conflicts_resolved": self.type_conflicts_resolved,
            "warnings": self.warnings,
        }


def extract_tags(text: str) -> set[str]:
    """Return normalized structured alphanumeric tag/code tokens found in text."""
    return {m.group(0).casefold() for m in _STRUCTURED_TAG_RE.finditer(text or "")}


def have_conflicting_tags(text_a: str, text_b: str) -> bool:
    """Return True if both texts contain structured tags that differ."""
    tags_a = extract_tags(text_a)
    tags_b = extract_tags(text_b)
    return bool(tags_a and tags_b and tags_a != tags_b)


def have_conflicting_discriminators(text_a: str, text_b: str) -> bool:
    """Hard veto: return True if two entities carry conflicting tags or numbered identifiers."""
    if have_conflicting_tags(text_a, text_b):
        return True
    disc_a: dict[str, set[str]] = {}
    disc_b: dict[str, set[str]] = {}
    for kind, num in _NUMBERED_DISCRIMINATOR_RE.findall(text_a or ""):
        disc_a.setdefault(kind.casefold()[:3], set()).add(num.casefold())
    for kind, num in _NUMBERED_DISCRIMINATOR_RE.findall(text_b or ""):
        disc_b.setdefault(kind.casefold()[:3], set()).add(num.casefold())
    for k in set(disc_a) & set(disc_b):
        if disc_a[k] != disc_b[k]:
            return True
    return False


def record_surface_form(obj: Any, text: str) -> None:
    """Track an entity's surface form in metadata['surface_forms']."""
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return
    meta = getattr(obj, "metadata", None)
    if not isinstance(meta, dict):
        meta = {}
        try:
            obj.metadata = meta
        except Exception:
            return
    forms = list(meta.get("surface_forms") or [])
    if cleaned not in forms:
        forms.append(cleaned)
        meta["surface_forms"] = forms


def extract_inline_aliases(chunks: list[str]) -> dict[str, set[str]]:
    """Extract general inline acronym & parenthetical alias pairs from document chunks."""
    aliases: dict[str, set[str]] = {}

    def _link(a: str, b: str) -> None:
        ca = " ".join(a.split()).strip(" .,:;-")
        cb = " ".join(b.split()).strip(" .,:;-")
        if len(ca) < 2 or len(cb) < 2 or ca.casefold() == cb.casefold():
            return
        aliases.setdefault(ca.casefold(), set()).add(cb.casefold())
        aliases.setdefault(cb.casefold(), set()).add(ca.casefold())

    for chunk in chunks or []:
        for full_name, short_code in _PAREN_ALIAS_RE.findall(chunk or ""):
            if len(short_code) >= 2 and not short_code.isdigit():
                _link(full_name, short_code)
                _link(f"{full_name} ({short_code})", short_code)
                _link(f"{full_name} ({short_code})", full_name)
        for acr, expansion in _DASH_ACRONYM_RE.findall(chunk or ""):
            _link(acr, expansion)
            _link(f"{acr} - {expansion}", acr)
            _link(f"{acr} - {expansion}", expansion)
    return aliases


def split_compound_tag_entities(entities: list[Any]) -> tuple[list[Any], int]:
    """Split entities whose text is a comma/'&'-separated list of multiple distinct structured tags."""
    out: list[Any] = []
    split_count = 0

    for ent in entities:
        text = str(getattr(ent, "text", "") or "").strip()
        tags = list(dict.fromkeys(m.group(0) for m in _STRUCTURED_TAG_RE.finditer(text)))
        if len(tags) >= 2 and ("," in text or "&" in text or " and " in text.casefold()):
            # Check that the text is primarily a list of tags (not a long descriptive sentence)
            non_tag = _STRUCTURED_TAG_RE.sub("", text)
            non_tag_words = [w for w in re.split(r"[\s,&/()\-]+", non_tag) if w]
            if len(non_tag_words) <= 3:
                split_count += 1
                for tag in tags:
                    cloned = _clone_entity_with_text(ent, tag, split_from=text)
                    out.append(cloned)
                continue
        out.append(ent)
    return out, split_count


def _clone_entity_with_text(entity: Any, new_text: str, *, split_from: str) -> Any:
    """Create a shallow copy of an entity object with updated text and metadata."""
    meta = dict(getattr(entity, "metadata", None) or {})
    meta["split_from"] = split_from
    meta["surface_forms"] = [new_text]
    cls = type(entity)
    try:
        return cls(
            text=new_text,
            label=getattr(entity, "label", ""),
            start_char=getattr(entity, "start_char", 0),
            end_char=getattr(entity, "end_char", 0),
            confidence=float(getattr(entity, "confidence", 1.0) or 1.0),
            metadata=meta,
        )
    except Exception:
        return {
            "text": new_text,
            "label": getattr(entity, "label", ""),
            "confidence": float(getattr(entity, "confidence", 1.0) or 1.0),
            "metadata": meta,
        }


def attach_context_snippets(entities: list[Any], chunks: list[str], window: int = 120) -> None:
    """Attach a short surrounding text snippet to each entity for context-aware resolution."""
    if not chunks:
        return
    lower_chunks = [c.casefold() for c in chunks]
    for ent in entities:
        meta = getattr(ent, "metadata", None)
        if isinstance(meta, dict) and meta.get("context_snippet"):
            continue
        txt = str(getattr(ent, "text", "") or "").strip()
        if not txt:
            continue
        needle = txt.casefold()
        for orig, low in zip(chunks, lower_chunks):
            pos = low.find(needle)
            if pos != -1:
                start = max(0, pos - window)
                end = min(len(orig), pos + len(txt) + window)
                snippet = " ".join(orig[start:end].split())
                if not isinstance(meta, dict):
                    meta = {}
                    try:
                        ent.metadata = meta
                    except Exception:
                        break
                meta["context_snippet"] = snippet
                break


def _norm_org_tokens(text: str) -> list[str]:
    cleaned = _CORP_SUFFIX_RE.sub(" ", text or "")
    cleaned = re.sub(r"[^A-Za-z0-9]+", " ", cleaned).strip().casefold()
    return [t for t in cleaned.split() if len(t) >= 2]


def _acronym_of(text: str) -> str:
    words = [w for w in re.split(r"[^A-Za-z0-9]+", text or "") if w]
    if len(words) < 2:
        return ""
    return "".join(w[0].lower() for w in words if w[0].isalpha())


class MultiStageEntityResolver:
    """General multi-stage entity resolver combining Semantica ER + domain guardrails + LLM adjudication."""

    def __init__(
        self,
        ontology: LoadedOntology,
        *,
        llm_adjudicator: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
        fuzzy_low_threshold: float = 0.72,
        fuzzy_auto_threshold: float = 0.92,
    ):
        self.ontology = ontology
        self.llm_adjudicator = llm_adjudicator
        self.fuzzy_low_threshold = fuzzy_low_threshold
        self.fuzzy_auto_threshold = fuzzy_auto_threshold

        self.entity_normalizer = EntityNormalizer()
        self.duplicate_detector = DuplicateDetector(
            similarity_threshold=fuzzy_low_threshold,
            confidence_threshold=0.60,
            top_k_per_entity=5,
        )
        self.entity_merger = EntityMerger(preserve_provenance=True)
        self.conflict_detector = ConflictDetector()
        self.conflict_resolver = ConflictResolver()

    def are_types_compatible(self, label_a: str, label_b: str) -> bool:
        """Check whether two ontology classes can refer to the same real-world entity."""
        if not label_a or not label_b or label_a == label_b:
            return True
        if "Other" in (label_a, label_b):
            return True
        for fam in _COMPATIBLE_TYPE_FAMILIES:
            if label_a in fam and label_b in fam:
                return True
        return False

    def _reconcile_cluster_type(
        self,
        members: list[dict[str, Any]],
        report: ResolutionReport,
    ) -> str:
        """Use Semantica ConflictDetector + ConflictResolver + ontology specificity to choose canonical type."""
        concepts = self.ontology.schema.concepts
        labels = [str(m.get("label") or "") for m in members if str(m.get("label") or "")]
        unique_labels = list(dict.fromkeys(labels))
        if not unique_labels:
            return "Other"
        if len(unique_labels) == 1:
            return unique_labels[0]

        # Run Semantica ConflictDetector on the cluster's type disagreement
        conflict_entities = [
            {
                "id": "cluster_entity",
                "name": m.get("text", ""),
                "type": m.get("label", ""),
                "confidence": m.get("confidence", 1.0),
                "source": m.get("id", ""),
            }
            for m in members
        ]
        try:
            type_conflicts = self.conflict_detector.detect_type_conflicts(conflict_entities) or []
            if type_conflicts:
                self.conflict_resolver.resolve_conflicts(
                    type_conflicts, strategy=ResolutionStrategy.VOTING
                )
        except Exception as exc:
            report.warnings.append(f"conflict resolution note: {exc}")

        # Choose winning canonical type: in-schema > specificity/container rank > frequency > confidence
        counts: dict[str, int] = {}
        max_conf: dict[str, float] = {}
        for m in members:
            lbl = str(m.get("label") or "")
            if not lbl:
                continue
            counts[lbl] = counts.get(lbl, 0) + 1
            max_conf[lbl] = max(max_conf.get(lbl, 0.0), float(m.get("confidence", 0.0) or 0.0))

        winner = max(
            unique_labels,
            key=lambda lbl: (
                1 if lbl in concepts and lbl != "Other" else 0,
                _TYPE_PREFERENCE_RANK.get(lbl, 0),
                counts.get(lbl, 0),
                max_conf.get(lbl, 0.0),
            ),
        )
        report.type_conflicts_resolved.append(
            {
                "members": [m.get("text", "") for m in members],
                "candidate_types": counts,
                "resolved_type": winner,
            }
        )
        return winner

    def _pick_canonical_text(self, members: list[dict[str, Any]], preferred: str = "") -> str:
        """Pick the cleanest canonical name for a merged cluster."""
        if preferred and preferred.strip():
            return preferred.strip()
        texts = [str(m.get("text") or "").strip() for m in members if str(m.get("text") or "").strip()]
        if not texts:
            return ""
        # If all members share a single structured tag and one member is the bare tag itself, keep the bare tag
        # so downstream tag queries stay crisp while preserving descriptive forms in surface_forms.
        tag_sets = [extract_tags(t) for t in texts]
        non_empty_tags = [ts for ts in tag_sets if len(ts) == 1]
        if non_empty_tags and len({next(iter(ts)) for ts in non_empty_tags}) == 1:
            bare_tag = next(iter(non_empty_tags[0]))
            for t in texts:
                if t.casefold() == bare_tag:
                    return t
        # Otherwise prefer the most informative (longest) non-sentence name
        concise = [t for t in texts if len(t) <= 80]
        return max(concise or texts, key=len)

    def resolve(
        self,
        entities: list[Any],
        *,
        chunks: list[str] | None = None,
    ) -> tuple[list[Any], ResolutionReport]:
        """Run full multi-stage entity resolution and return (canonical_entities, report)."""
        report = ResolutionReport(input_count=len(entities))
        if not entities:
            return [], report

        # Stage 1: Split compound tag lists + extract inline aliases from chunks
        working, split_count = split_compound_tag_entities(entities)
        report.split_count = split_count
        inline_aliases = extract_inline_aliases(chunks or [])

        # Stage 2: Attach context snippets + exact case-insensitive pre-merge
        attach_context_snippets(working, chunks or [])
        exact_groups: dict[str, list[Any]] = {}
        for e in working:
            txt = " ".join(str(getattr(e, "text", "") or "").split())
            if not txt:
                continue
            record_surface_form(e, txt)
            exact_groups.setdefault(txt.casefold(), []).append(e)

        concepts = self.ontology.schema.concepts
        pre_dedup: list[Any] = []
        for group in exact_groups.values():
            best = max(
                group,
                key=lambda e: (
                    1 if str(getattr(e, "label", "") or "") in concepts and str(getattr(e, "label", "") or "") != "Other" else 0,
                    _TYPE_PREFERENCE_RANK.get(str(getattr(e, "label", "") or ""), 0),
                    float(getattr(e, "confidence", 0.0) or 0.0),
                ),
            )
            group_labels = [str(getattr(m, "label", "") or "") for m in group if str(getattr(m, "label", "") or "")]
            if len(set(group_labels)) > 1:
                counts: dict[str, int] = {}
                for lbl in group_labels:
                    counts[lbl] = counts.get(lbl, 0) + 1
                report.type_conflicts_resolved.append(
                    {
                        "members": [str(getattr(m, "text", "") or "") for m in group],
                        "candidate_types": counts,
                        "resolved_type": str(getattr(best, "label", "") or ""),
                    }
                )
            for member in group:
                record_surface_form(best, getattr(member, "text", ""))
                for sf in (getattr(member, "metadata", None) or {}).get("surface_forms") or []:
                    record_surface_form(best, sf)
            pre_dedup.append(best)

        if len(pre_dedup) < 2:
            report.output_count = len(pre_dedup)
            return pre_dedup, report

        # Build normalized row dicts for Semantica DuplicateDetector & multi-strategy blocking
        rows: list[dict[str, Any]] = []
        for idx, e in enumerate(pre_dedup):
            txt = str(getattr(e, "text", "") or "").strip()
            lbl = str(getattr(e, "label", "") or "").strip()
            try:
                norm_name = str(self.entity_normalizer.normalize_entity(txt, lbl) or txt)
            except Exception:
                norm_name = txt
            meta = getattr(e, "metadata", None) or {}
            rows.append(
                {
                    "id": f"e{idx}",
                    "idx": idx,
                    "name": norm_name,
                    "text": txt,
                    "type": lbl,
                    "label": lbl,
                    "confidence": float(getattr(e, "confidence", 0.0) or 0.0),
                    "context": str(meta.get("context_snippet") or ""),
                    "metadata": meta,
                    "_src": e,
                }
            )

        # Stage 3: Multi-strategy blocking (union of candidate pairs)
        # Map canonical pair (i, j) with i < j -> (reason, score, zone)
        candidates: dict[tuple[int, int], tuple[str, float, str]] = {}

        def _add_candidate(i: int, j: int, reason: str, score: float, zone: str) -> None:
            if i == j:
                return
            a, b = (i, j) if i < j else (j, i)
            prev = candidates.get((a, b))
            # Prefer auto > gray, then higher score
            if prev is None or (zone == "auto" and prev[2] != "auto") or (zone == prev[2] and score > prev[1]):
                candidates[(a, b)] = (reason, score, zone)

        # Blocker A: Shared single structured tag (e.g. "22-PK-3801" <-> "Conveying System 22-PK-3801")
        tag_buckets: dict[str, list[int]] = {}
        for r in rows:
            tags = extract_tags(r["text"])
            if len(tags) == 1:
                tag_buckets.setdefault(next(iter(tags)), []).append(r["idx"])
        for tag, idxs in tag_buckets.items():
            if len(idxs) < 2:
                continue
            for p in range(len(idxs)):
                for q in range(p + 1, len(idxs)):
                    _add_candidate(idxs[p], idxs[q], f"shared_tag:{tag}", 0.96, "auto")

        # Blocker B: Inline acronym / parenthetical alias pairs (e.g. "PFD" <-> "Process flow diagrams (PFD)")
        text_to_idxs: dict[str, list[int]] = {}
        for r in rows:
            text_to_idxs.setdefault(r["text"].casefold(), []).append(r["idx"])
        for r in rows:
            t_cf = r["text"].casefold()
            for alias_cf in inline_aliases.get(t_cf, ()):
                for other_idx in text_to_idxs.get(alias_cf, ()):
                    _add_candidate(r["idx"], other_idx, "inline_alias", 0.95, "auto")

        # Blocker C: Semantica DuplicateDetector (SimilarityCalculator)
        try:
            sem_candidates = self.duplicate_detector.detect_duplicates(rows) or []
            for cand in sem_candidates:
                e1 = getattr(cand, "entity1", None) or {}
                e2 = getattr(cand, "entity2", None) or {}
                i1 = e1.get("idx")
                i2 = e2.get("idx")
                if i1 is None or i2 is None:
                    continue
                sim = float(getattr(cand, "similarity_score", 0.0) or 0.0)
                zone = "auto" if sim >= self.fuzzy_auto_threshold else "gray"
                _add_candidate(i1, i2, "semantica_similarity", sim, zone)
        except Exception as exc:
            report.warnings.append(f"Semantica DuplicateDetector skipped: {exc}")

        # Blocker D: Token/acronym overlap for non-tag entities (e.g., IOCL <-> IOCL, PANIPAT REFINERY; tkIS <-> thyssenkrupp)
        for i in range(len(rows)):
            toks_i = _norm_org_tokens(rows[i]["text"])
            if not toks_i:
                continue
            acr_i = _acronym_of(rows[i]["text"])
            for j in range(i + 1, len(rows)):
                if not self.are_types_compatible(rows[i]["label"], rows[j]["label"]):
                    continue
                toks_j = _norm_org_tokens(rows[j]["text"])
                if not toks_j:
                    continue
                set_i, set_j = set(toks_i), set(toks_j)
                shorter, longer = (set_i, set_j) if len(set_i) <= len(set_j) else (set_j, set_i)
                # Strict subset with meaningful token (len >= 3) or acronym match
                if shorter and shorter.issubset(longer) and any(len(t) >= 3 for t in shorter):
                    # Avoid matching single ultra-generic nouns like "system" or "document"
                    if len(shorter) == 1 and next(iter(shorter)) in {
                        "system", "document", "equipment", "component", "material",
                        "process", "specification", "standard", "drawing", "test",
                        "filter", "valve", "blower", "cooler", "hopper", "silo",
                    }:
                        continue
                    _add_candidate(i, j, "token_subset", 0.80, "gray")
                else:
                    acr_j = _acronym_of(rows[j]["text"])
                    txt_i_cf = re.sub(r"[^a-z0-9]", "", rows[i]["text"].casefold())
                    txt_j_cf = re.sub(r"[^a-z0-9]", "", rows[j]["text"].casefold())
                    if (len(txt_i_cf) >= 3 and txt_i_cf == acr_j) or (len(txt_j_cf) >= 3 and txt_j_cf == acr_i):
                        _add_candidate(i, j, "acronym_match", 0.85, "gray")

        # Stage 4: Hard vetoes + Type compatibility + 3-zone adjudication
        verified_merges: list[tuple[int, int, str, float, str]] = []
        gray_queue: list[dict[str, Any]] = []
        llm_preferred_names: dict[tuple[int, int], str] = {}

        for (i, j), (reason, score, zone) in sorted(candidates.items()):
            ra, rb = rows[i], rows[j]
            if have_conflicting_discriminators(ra["text"], rb["text"]):
                report.vetoed_pairs.append(
                    {"a": ra["text"], "b": rb["text"], "reason": "conflicting_discriminator", "source_blocker": reason}
                )
                continue
            if not self.are_types_compatible(ra["label"], rb["label"]):
                report.vetoed_pairs.append(
                    {
                        "a": ra["text"],
                        "b": rb["text"],
                        "reason": f"incompatible_types:{ra['label']}!={rb['label']}",
                        "source_blocker": reason,
                    }
                )
                continue

            if zone == "auto":
                verified_merges.append((i, j, reason, score, "auto"))
            elif self.llm_adjudicator is not None:
                gray_queue.append(
                    {
                        "pair_id": len(gray_queue),
                        "i": i,
                        "j": j,
                        "reason": reason,
                        "score": score,
                        "entity_a": {"name": ra["text"], "type": ra["label"], "context": ra["context"][:220]},
                        "entity_b": {"name": rb["text"], "type": rb["label"], "context": rb["context"][:220]},
                    }
                )

        # Batched LLM adjudication for gray-zone pairs (chunks of 20 pairs per call)
        if gray_queue and self.llm_adjudicator is not None:
            for start in range(0, len(gray_queue), 20):
                batch = gray_queue[start : start + 20]
                try:
                    decisions = self.llm_adjudicator(batch) or []
                except Exception as exc:
                    report.warnings.append(f"LLM adjudication batch skipped: {exc}")
                    decisions = []
                by_id = {d.get("pair_id"): d for d in decisions if isinstance(d, dict)}
                for item in batch:
                    dec = by_id.get(item["pair_id"]) or {}
                    verdict = str(dec.get("verdict") or "unsure").strip().casefold()
                    report.llm_adjudications.append(
                        {
                            "a": item["entity_a"]["name"],
                            "b": item["entity_b"]["name"],
                            "blocker": item["reason"],
                            "verdict": verdict,
                            "reason": str(dec.get("reason") or ""),
                        }
                    )
                    if verdict == "same":
                        i, j = item["i"], item["j"]
                        verified_merges.append((i, j, f"llm:{item['reason']}", item["score"], "llm"))
                        cname = str(dec.get("canonical_name") or "").strip()
                        if cname:
                            llm_preferred_names[(i, j)] = cname

        # Stage 5: Union-Find clustering with veto enforcement + Semantica EntityMerger + Type Reconciliation
        parent = list(range(len(rows)))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _can_union(x: int, y: int) -> bool:
            rx, ry = _find(x), _find(y)
            if rx == ry:
                return False
            members_x = [rows[k] for k in range(len(rows)) if _find(k) == rx]
            members_y = [rows[k] for k in range(len(rows)) if _find(k) == ry]
            for mx in members_x:
                for my in members_y:
                    if have_conflicting_discriminators(mx["text"], my["text"]):
                        return False
                    if not self.are_types_compatible(mx["label"], my["label"]):
                        return False
            return True

        for i, j, reason, score, mode in verified_merges:
            if _can_union(i, j):
                parent[_find(i)] = _find(j)
                if mode == "auto":
                    report.auto_merges.append(
                        {"a": rows[i]["text"], "b": rows[j]["text"], "reason": reason, "score": round(score, 3)}
                    )

        clusters: dict[int, list[dict[str, Any]]] = {}
        for idx, row in enumerate(rows):
            clusters.setdefault(_find(idx), []).append(row)

        resolved: list[Any] = []
        for members in clusters.values():
            if len(members) == 1:
                resolved.append(members[0]["_src"])
                continue

            # Merge via Semantica EntityMerger (preserve_provenance=True)
            try:
                op = self.entity_merger.merge_entity_group(
                    members, strategy="keep_highest_confidence"
                )
                merged = getattr(op, "merged_entity", None) or members[0]
            except Exception:
                merged = members[0]

            src = merged.get("_src") if isinstance(merged, dict) else None
            if src is None:
                src = members[0]["_src"]

            resolved_label = self._reconcile_cluster_type(members, report)
            preferred_name = ""
            member_idxs = {m["idx"] for m in members}
            for (pi, pj), cname in llm_preferred_names.items():
                if pi in member_idxs and pj in member_idxs:
                    preferred_name = cname
                    break
            canonical_text = self._pick_canonical_text(members, preferred=preferred_name)

            try:
                src.text = canonical_text
                src.label = resolved_label
            except Exception:
                pass

            for m in members:
                record_surface_form(src, m["text"])
                for sf in (m.get("metadata") or {}).get("surface_forms") or []:
                    record_surface_form(src, sf)

            resolved.append(src)

        report.output_count = len(resolved)
        return resolved, report


def build_llm_adjudicator(provider_name: str, model: str, *, temperature: float = 0.0):
    """Build a batched gray-zone entity resolution adjudicator using Semantica's registered provider."""
    from semantica.semantic_extract.registry import provider_registry

    def _adjudicate(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        provider_cls = provider_registry.get(provider_name)
        if provider_cls is None:
            return []
        provider = provider_cls(model=model, temperature=temperature, max_tokens=2048)
        lines = []
        for item in batch:
            a = item["entity_a"]
            b = item["entity_b"]
            lines.append(
                f"Pair {item['pair_id']}:\n"
                f"  A: name={a['name']!r}, type={a['type']!r}, context={a['context']!r}\n"
                f"  B: name={b['name']!r}, type={b['type']!r}, context={b['context']!r}"
            )
        prompt = (
            "Decide for each entity pair whether A and B refer to the EXACT SAME real-world entity "
            "in the document (verdict: 'same', 'different', or 'unsure').\n"
            "Rules:\n"
            "- Return 'same' for abbreviations/acronyms, corporate name variants, or bare tag vs titled tag "
            "referring to the same specific entity.\n"
            "- Return 'different' if they are distinct equipment items, distinct documents/annexures, "
            "or a generic concept vs a specific instance.\n"
            "- When uncertain, return 'unsure' (never force a false merge).\n"
            "- Return strict JSON matching: {\"decisions\": [{\"pair_id\": 0, \"verdict\": \"same|different|unsure\", "
            "\"canonical_name\": \"\", \"canonical_type\": \"\", \"reason\": \"\"}]}.\n\n"
            + "\n".join(lines)
        )
        typed = provider.generate_typed(prompt, _AdjudicationBatch, max_retries=2)
        return [d.model_dump() for d in getattr(typed, "decisions", []) or []]

    return _adjudicate
