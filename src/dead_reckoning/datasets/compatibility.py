"""Semantic compatibility is explicit; implementation provenance is recorded separately."""

import json
import platform
from importlib.metadata import version
from pathlib import Path

SEMANTIC_VERSION = 1
IMPLEMENTATION_VERSION = "dataset-pipeline-2"


def semantic_definition(definition, root):
    from dead_reckoning.datasets.artifacts import digest, read_artifact

    result = dict(definition)
    if "implementation" in result:
        verified = json.loads(Path(__file__).with_name("legacy_implementations.json").read_text())
        stage = "candidates" if result["kind"] == "candidates" else "labels"
        if result["implementation"] != verified[stage]:
            raise ValueError(
                "Unverified legacy implementation; preserve it and use a new artifact ID"
            )
    result.pop("implementation", None)
    result.pop("versions", None)
    result.setdefault("semantic_version", SEMANTIC_VERSION)
    if "source_candidate_id" in result:
        _, source = read_artifact(root, "candidates", result["source_candidate_id"])
        source_semantics = digest(semantic_definition(source["definition"], root))
        if result["source_candidate_definition"] not in {
            source["definition_fingerprint"],
            source_semantics,
        }:
            raise ValueError("Incompatible source candidate definition")
        result["source_candidate_definition"] = source_semantics
    return result


def provenance():
    from dead_reckoning.datasets.artifacts import file_hash

    base = Path(__file__).parents[1]
    files = [
        base / "config.py",
        *sorted((base / "data").rglob("*.py")),
        *sorted((base / "datasets").rglob("*.py")),
        *sorted((base / "features").rglob("*.py")),
        Path(__file__).with_name("legacy_implementations.json"),
    ]
    return {
        "implementation_version": IMPLEMENTATION_VERSION,
        "source_sha256": {str(p.relative_to(base)): file_hash(p) for p in files},
        "python": platform.python_version(),
        "environment": {
            name: version(name)
            for name in (
                "numpy",
                "duckdb",
                "polars",
                "pyarrow",
                "exchange-calendars",
            )
        },
    }
