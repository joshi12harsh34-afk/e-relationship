# e-relationship

Ontology-driven **Entity, Relationship, and Triplet Extraction → Knowledge Graph** pipeline powered by **Semantica (`0.7.0`)**, **AWS Bedrock**, and **Neo4j**.

---

## Architecture

Each module has a single responsibility:

| Path | Responsibility |
| :--- | :--- |
| `ontology/domain.ttl` | OWL/Turtle domain ontology (`owl:Class`, `rdfs:subClassOf`, `owl:ObjectProperty` with `rdfs:domain`/`rdfs:range`, `owl:DatatypeProperty`). |
| `pipeline/config.py` | Settings (`pydantic-settings`) and workspace paths. |
| `pipeline/provider.py` | `BedrockProvider` registered with Semantica's `provider_registry`. |
| `pipeline/ontology_loader.py` | Ingests `ontology/domain.ttl` via `OntologyEngine`, runs `validate()`, `evaluate()`, `quality_check()`, registers the version in `VersionManager`, and builds `ExtractionSchema.from_owl()`. |
| `pipeline/ontology_lifecycle.py` | Lifecycle helpers: `run_quality_gate()`, `export_shacl_shapes()`, `compare_ontology_versions()`, and `bootstrap_draft_ontology()`. |
| `pipeline/chunker.py` | Splits Markdown documents using `semantica.split.split_recursive`. |
| `pipeline/extractor.py` | Runs `NamedEntityRecognizer`, `CoreferenceResolver`, `DuplicateDetector` + `EntityMerger`, `RelationExtractor`, and `TripletExtractor` guided by `ExtractionSchema`. |
| `pipeline/validator.py` | Applies `ExtractionValidator` (confidence filtering) and `SchemaValidator` (ontology conformance validation & filtering). |
| `pipeline/graph_builder.py` | Builds and validates the graph via `GraphBuilder`, `GraphValidator`, and `OntologyQualityGate`. |
| `main.py` | CLI entrypoint for extraction and ontology lifecycle commands. |
| `load_neo4j_graph.py` | Loads a per-file `outputs/<file_stem>/extraction.json` graph into Neo4j. |
| `docker-compose.yml` | Local Neo4j 5 Community + APOC container. |
| `tests/test_pipeline.py` | Unit tests for ontology loading, lifecycle checks, chunking, validation, and graph building. |

---

## Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment
Copy `.env.example` to `.env` and fill in your credentials:
```bash
cp .env.example .env
```

Key variables:
- `BEDROCK_API_KEY`, `AWS_REGION`, `BEDROCK_REGION`, `BEDROCK_MODEL_ID`
- `MIN_EXTRACTION_CONFIDENCE`, `EXTRACTION_CHUNK_CHARS`, `EXTRACTION_CHUNK_OVERLAP`
- `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`

### 3. Start Neo4j in Docker
```bash
docker compose up -d
```
- **Neo4j Browser**: `http://localhost:7474`
- **Bolt URI**: `bolt://localhost:7687`

---

## Usage

### Run Extraction
```bash
# Extract all Markdown files in inputs/
python main.py

# Extract a single file
python main.py --file inputs/commercial.md

# Extract a file with spaces in its name
python main.py --file "inputs/6746-PIP-022-EC-0001_02 1_advanced_auto.md"
```

### Per-Step Output Structure
Each processed file writes its step-by-step artifacts and final combined extraction under `outputs/<file_stem>/`:

```text
outputs/<file_stem>/
├── 01_chunks.json                 # Recursive Markdown chunks
├── 02_ner_entities.json           # Raw NER entities per chunk
├── 03_coreference.json            # Coreference resolution output
├── 04_deduplicated_entities.json  # Deduplicated & merged entities
├── 05_raw_relations_triplets.json # Raw extracted relations & triplets
├── 06_validated.json              # Confidence- & schema-validated extractions
├── 07_graph.json                  # Built KG, GraphValidator, QualityGate & SHACL results
└── extraction.json                # Final combined extraction payload
```

### Ontology Lifecycle Commands
```bash
# Export SHACL shapes from ontology/domain.ttl
python main.py --export-shacl ontology/shapes.ttl

# Export Markdown documentation for the ontology
python main.py --export-docs ontology/domain_docs.md

# Validate ontology coverage against competency questions
python main.py --check-cqs ontology/competency_questions.json

# Compare two ontology versions (diff + impact report + validation)
python main.py --compare-ontology ontology/prev.ttl --ontology ontology/domain.ttl
```

### Load Graph into Neo4j
```bash
python load_neo4j_graph.py --file "outputs/commercial/extraction.json"
```

### Run Tests
```bash
python -m unittest tests/test_pipeline.py -v
```
