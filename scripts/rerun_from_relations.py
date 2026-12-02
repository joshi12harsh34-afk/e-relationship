"""Resume pipeline from step 5 using existing step 1-4 artifacts.

Skips chunking / NER / coreference / entity resolution. Loads:
  - 01_chunks.json
  - 04_deduplicated_entities.json

Then re-runs:
  - 05 relations (evidence-aware Bedrock extractor) + triplets
  - 06 schema validation
  - 07 graph build
  - extraction.json

Run from the e-relationship folder:
  python scripts/rerun_from_relations.py --run-dir outputs/test
  python scripts/rerun_from_relations.py --run-dir outputs/test --file inputs/test.md
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantica.semantic_extract.types import Entity

from pipeline.config import ONTOLOGY_PATH, OUTPUT_DIR, get_settings
from pipeline.evidence import attach_endpoint_evidence_to_extractions
from pipeline.extractor import (
    OntologyGuidedExtractor,
    RawExtractionResult,
    _dump_entity,
    _dump_relation,
    _dump_triplet,
    _write_step,
)
from pipeline.graph_builder import build_knowledge_graph
from pipeline.ontology_loader import load_domain_ontology
from pipeline.relation_extract import extract_relations_with_evidence
from pipeline.validator import validate_against_schema


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _entity_from_dict(payload: dict[str, Any]) -> Entity:
    text = str(payload.get("text") or payload.get("name") or "").strip()
    label = str(payload.get("label") or payload.get("type") or "Entity").strip() or "Entity"
    meta = dict(payload.get("metadata") or {})
    start = payload.get("start_char", meta.get("start_char"))
    end = payload.get("end_char", meta.get("end_char"))
    try:
        start_i = int(start) if start is not None else 0
    except (TypeError, ValueError):
        start_i = 0
    try:
        end_i = int(end) if end is not None else start_i + len(text)
    except (TypeError, ValueError):
        end_i = start_i + len(text)
    try:
        conf = float(payload.get("confidence", 1.0) or 1.0)
    except (TypeError, ValueError):
        conf = 1.0
    return Entity(
        text=text,
        label=label,
        start_char=start_i,
        end_char=end_i,
        confidence=conf,
        metadata=meta,
    )


def _resolve_source_file(run_dir: Path, file_arg: Path | None) -> str:
    if file_arg is not None:
        target = file_arg if file_arg.is_absolute() else ROOT / file_arg
        if target.resolve().is_relative_to(ROOT):
            return target.resolve().relative_to(ROOT).as_posix()
        return target.name

    extraction_path = run_dir / "extraction.json"
    if extraction_path.is_file():
        try:
            prior = json.loads(extraction_path.read_text(encoding="utf-8"))
            source = str(prior.get("source") or "").strip()
            if source:
                return source
        except Exception:
            pass
    return f"inputs/{run_dir.name}.md"


def _entity_in_chunk(ent: Any, chunk_cf: str) -> bool:
    txt = str(getattr(ent, "text", "") or "").strip().casefold()
    if txt and txt in chunk_cf:
        return True
    for sf in (getattr(ent, "metadata", None) or {}).get("surface_forms") or []:
        sf_cf = str(sf or "").strip().casefold()
        if sf_cf and sf_cf in chunk_cf:
            return True
    return False


def run_steps_5_to_7(
    *,
    run_dir: Path,
    extractor: OntologyGuidedExtractor,
    source_file: str,
    min_confidence: float,
) -> dict[str, Any]:
    chunks_payload = _load_json(run_dir / "01_chunks.json")
    entities_payload = _load_json(run_dir / "04_deduplicated_entities.json")

    chunks = [str(c) for c in (chunks_payload.get("chunks") or [])]
    entities = [_entity_from_dict(e) for e in (entities_payload.get("entities") or []) if isinstance(e, dict)]
    if not chunks:
        raise ValueError(f"No chunks found in {run_dir / '01_chunks.json'}")
    if not entities:
        raise ValueError(f"No entities found in {run_dir / '04_deduplicated_entities.json'}")

    print(
        f"[resume] {run_dir.as_posix()} chunks={len(chunks)} entities={len(entities)} source={source_file}",
        flush=True,
    )

    common_opts = {
        "provider": "bedrock",
        "llm_model": extractor.settings.bedrock_model_id,
        "model": extractor.settings.bedrock_model_id,
        "temperature": extractor.settings.bedrock_temperature,
    }
    # Relations: no max_tokens — relation_extract uses a high ceiling itself.
    relation_opts = {**common_opts, "system_prompt": extractor._build_relation_system_prompt()}
    triplet_opts = {
        **common_opts,
        "max_tokens": extractor.settings.bedrock_max_tokens,
        "system_prompt": extractor._build_triplet_system_prompt(),
    }

    result = RawExtractionResult(source_file=source_file, chunks=list(chunks), entities=list(entities))
    applied_entity_aliases: dict[str, str] = {}
    applied_predicate_aliases: dict[str, str] = {}

    # --- Step 5: relations (evidence-aware) + triplets ---
    for idx, chunk in enumerate(chunks):
        chunk_lower = chunk.casefold()
        chunk_entities = [e for e in result.entities if _entity_in_chunk(e, chunk_lower)]
        if not chunk_entities:
            chunk_entities = result.entities

        chunk_rels: list[Any] = []
        try:
            print(f"[05] relations chunk {idx + 1}/{len(chunks)} entities={len(chunk_entities)}", flush=True)
            chunk_rels = (
                extract_relations_with_evidence(
                    chunk,
                    entities=chunk_entities,
                    relation_types=extractor.ontology.relation_types,
                    source_file=source_file,
                    min_confidence=min_confidence,
                    **relation_opts,
                )
                or []
            )
            result.relations.extend(chunk_rels)
        except Exception as exc:
            result.warnings.append(f"extract_relations failed on chunk: {exc}")
            print(f"[05] relations failed on chunk {idx + 1}: {exc}", flush=True)

        try:
            print(f"[05] triplets chunk {idx + 1}/{len(chunks)}", flush=True)
            trips = (
                extractor.triplet_extractor.extract_triplets(
                    chunk,
                    entities=chunk_entities,
                    relations=chunk_rels,
                    **triplet_opts,
                )
                or []
            )
            result.triplets.extend(trips)
        except Exception as exc:
            result.warnings.append(f"extract_triplets failed on chunk: {exc}")
            print(f"[05] triplets failed on chunk {idx + 1}: {exc}", flush=True)

    result.relations = extractor._normalize_and_deduplicate_relations(
        result.relations,
        applied_entity_aliases=applied_entity_aliases,
        applied_predicate_aliases=applied_predicate_aliases,
    )
    result.triplets = extractor._normalize_triplets(
        result.triplets,
        applied_predicate_aliases=applied_predicate_aliases,
    )
    attach_endpoint_evidence_to_extractions(
        entities=result.entities,
        relations=result.relations,
        triplets=result.triplets,
        source_file=source_file,
    )
    _write_step(
        run_dir,
        "05_raw_relations_triplets.json",
        {
            "relation_count": len(result.relations),
            "triplet_count": len(result.triplets),
            "relations": [_dump_relation(r) for r in result.relations],
            "triplets": [_dump_triplet(t) for t in result.triplets],
            "warnings": list(result.warnings),
        },
    )
    print(
        f"[05] wrote relations={len(result.relations)} triplets={len(result.triplets)}",
        flush=True,
    )

    # --- Step 6: validation ---
    print("[06] validating against schema", flush=True)
    validated = validate_against_schema(
        entities=result.entities,
        relations=result.relations,
        triplets=result.triplets,
        schema=extractor.ontology.schema,
        datatype_properties=extractor.ontology.datatype_properties,
        min_confidence=min_confidence,
        chunks=result.chunks,
        document_id=source_file,
        ontology_dict=extractor.ontology.ontology_dict,
        ontology=extractor.ontology,
    )
    _write_step(
        run_dir,
        "06_validated.json",
        {
            "entity_count": len(validated.entities),
            "relation_count": len(validated.relations),
            "triplet_count": len(validated.triplets),
            "unmapped_entity_count": len(validated.unmapped_entities),
            "unmapped_relation_count": len(validated.unmapped_relations),
            "unmapped_triplet_count": len(validated.unmapped_triplets),
            "entities": [_dump_entity(e) for e in validated.entities],
            "relations": [_dump_relation(r) for r in validated.relations],
            "triplets": [_dump_triplet(t) for t in validated.triplets],
            "validation": {
                "entities": validated.entity_validation,
                "relations": validated.relation_validation,
                "triplets": validated.triplet_validation,
            },
            "rejected_count": len(getattr(validated, "rejected", []) or []),
            "rejected": list(getattr(validated, "rejected", []) or []),
            "warnings": list(validated.warnings),
        },
    )
    _write_step(
        run_dir,
        "unmapped_candidates.json",
        {
            "source": source_file,
            "unmapped_entity_count": len(validated.unmapped_entities),
            "unmapped_relation_count": len(validated.unmapped_relations),
            "unmapped_triplet_count": len(validated.unmapped_triplets),
            "entities": [_dump_entity(e) for e in validated.unmapped_entities],
            "relations": [_dump_relation(r) for r in validated.unmapped_relations],
            "triplets": [_dump_triplet(t) for t in validated.unmapped_triplets],
        },
    )

    # --- Step 7: graph ---
    print("[07] building knowledge graph", flush=True)
    graph = build_knowledge_graph(
        source_file=source_file,
        entities=validated.entities,
        relations=validated.relations,
        triplets=validated.triplets,
        ontology=extractor.ontology,
    )
    _write_step(run_dir, "07_graph.json", graph)

    payload = {
        "source": source_file,
        "ontology": extractor.ontology.lifecycle_summary(),
        "entity_count": len(validated.entities),
        "relation_count": len(validated.relations),
        "triplet_count": len(validated.triplets),
        "unmapped_counts": {
            "entities": len(validated.unmapped_entities),
            "relations": len(validated.unmapped_relations),
            "triplets": len(validated.unmapped_triplets),
        },
        "validation": {
            "entities": validated.entity_validation,
            "relations": validated.relation_validation,
            "triplets": validated.triplet_validation,
        },
        "graph": graph,
        "warnings": result.warnings + validated.warnings,
        "resumed_from": "04_deduplicated_entities.json",
    }
    dest = run_dir / "extraction.json"
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(
        f"[done] {dest.as_posix()} "
        f"(entities={payload['entity_count']}, relations={payload['relation_count']}, "
        f"triplets={payload['triplet_count']}, graph_edges={graph['edge_count']}, "
        f"warnings={len(payload['warnings'])})",
        flush=True,
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resume extraction from step 5 using saved 01_chunks + 04_deduplicated_entities"
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=OUTPUT_DIR / "test",
        help="Existing per-file output directory containing 01_chunks.json and 04_deduplicated_entities.json "
        "(default: outputs/test)",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Optional source .md path used for provenance (default: from extraction.json or inputs/<run-dir>.md)",
    )
    parser.add_argument(
        "--ontology",
        type=Path,
        default=ONTOLOGY_PATH,
        help="Path to OWL/Turtle ontology file (default: ontology/domain.ttl)",
    )
    parser.add_argument(
        "--shacl-tier",
        choices=("basic", "standard", "strict"),
        default=None,
        help="SHACL quality tier (default: settings.shacl_quality_tier / standard)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = get_settings()

    run_dir = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    if not run_dir.is_dir():
        print(f"Run directory not found: {run_dir}")
        return 1

    # This resume path is Bedrock-only (ignores LLM_PROVIDER=ollama in .env).
    has_creds = bool(
        settings.bedrock_api_key
        or os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        or os.environ.get("AWS_ACCESS_KEY_ID")
    )
    if not has_creds:
        print("Missing Bedrock credentials. Set BEDROCK_API_KEY in .env")
        return 1
    print(f"[llm] provider=bedrock model={settings.bedrock_model_id}", flush=True)

    ontology_path = args.ontology if args.ontology.is_absolute() else ROOT / args.ontology
    ontology = load_domain_ontology(ontology_path, quality_tier=args.shacl_tier)
    extractor = OntologyGuidedExtractor(
        ontology=ontology, settings=settings, provider="bedrock"
    )
    source_file = _resolve_source_file(run_dir, args.file)

    run_steps_5_to_7(
        run_dir=run_dir,
        extractor=extractor,
        source_file=source_file,
        min_confidence=settings.min_extraction_confidence,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
