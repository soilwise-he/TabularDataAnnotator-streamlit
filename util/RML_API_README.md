# RML export: developer guide

DataAnnotator generates RML mappings from annotated table metadata, converts
those mappings to YARRRML, and can execute RML against table data to produce
RDF Turtle.

## Code map

- [`rml_profile_api.py`](rml_profile_api.py): `build_rml`, `to_yarrrml` and
  the optional FastAPI adapter.
- [`rml_execution.py`](rml_execution.py): writes temporary CSV sources and runs
  RMLMapper against a generated mapping.
- [Export Metadata page](../pages/08_💾_Export_metadata_file.py): adapts
  session metadata and data to these APIs and presents downloads.
- [`run_metadata_rml.py`](../examples/run_metadata_rml.py): command-line
  runner for metadata and CSV files.

## Generate a mapping

Run from the repository root, using the project Python environment:

```python
from util.rml_profile_api import build_rml, to_yarrrml

metadata = {
    "samples": [
        {"name": "sample_id", "primary_key": True},
        {"name": "mass", "column_type": "float",
         "concept_role": "sosa:Property", "concept_uri": "schema:weight",
         "unit_uri": "qudt_unit:GM"},
    ]
}
result = build_rml(
    metadata,
    base_uri="https://example.org/data/",
    sources={"samples": "samples.csv"},
)
print(result["rml"])             # RML mapping, Turtle
print(result["warnings"])        # INFO/WARN dictionaries
print(to_yarrrml(result["rml"]))  # YARRRML mapping, YAML
```

`metadata` maps exact table keys to lists of column records. Relevant fields
include `name`, `primary_key`, `column_type`, `column_format`, `concept_role`,
`concept_uri`, `unit_uri`, `quantity_kind_uri`, `method`, `method_uri`,
`derived_from` and `fk_target`. A foreign-key target is `table.column` or a
JSON-encoded list of such strings; the table and column must exist. Table keys
may contain periods because targets are split at the last period.

`sources` maps table keys to CSV locations included in the mapping. If omitted,
the default is `<table key>.csv`; source files are not embedded. Use
comma-delimited, UTF-8 CSV without a BOM when executing the mapping. The API
does not read Excel or ZIP files. The export page removes regex parent rows
(`derived_from == "<self>"`) before calling the API.

`build_rml` returns `rml`, `summary` and `warnings`; `dry_run=True` adds a
`preview` of illustrative triples, not actual execution results. Optional
`namespaces` overrides default prefixes, and `foi_hierarchy` extends or
overrides the built-in child-to-parent feature hierarchy. Invalid inputs raise
errors. Despite being accepted by the function, `output_format` and
`validate_strict` currently have **no effect**: output is always Turtle and
warnings do not become errors.

`to_yarrrml` uses RDFLib and targets the RML structures generated here, not
arbitrary RML. It supports CSV sources, subject/object templates, datatypes,
functions and single-condition joins; unsupported structures can raise errors.

## Mapping behavior and constraints

- The first `primary_key` column determines row identity; if none is marked,
  the first metadata column is used and a warning is returned.
- `sosa:Property` creates an observation and result per non-empty measurement.
  Unit, quantity kind and method annotations apply to these observations/results.
  `method_uri` takes precedence over `method`; a plain-text `method` is a
  literal. Temporal roles apply to observations in the same row and table.
- A typed `sosa:FeatureOfInterest` column defines a feature identifier and its
  class. Foreign keys between feature identifiers establish shared identity;
  otherwise foreign keys generate bidirectional `dcterms:relation` joins.
  Local feature identifiers may be scoped by ancestor identifiers. Conflicting
  types or missing ancestor columns are errors. Derived feature identifiers
  must be materialized and have `derived_from` cleared before export.
- Derived values use a `column_format` regex with exactly one capture group.
  Date formats support numeric directives `%Y`, `%m`, `%d`, `%H`, `%M`, `%S`,
  `%f` and `%z` in supported combinations. Generated regex transformations do
  **not** validate source values: unmatched values pass through unchanged.
  Validate input values separately.
- Codelist values are currently literals; codelist vocabulary mapping is not
  implemented. Unknown column types generate warnings.

## Generate RDF

`generate_rdf_from_rml` builds a mapping using temporary local CSV files, runs
RMLMapper on the full supplied DataFrames, and returns Turtle plus mapping
warnings:

```python
import pandas as pd
from util.rml_execution import generate_rdf_from_rml

data = {"samples": pd.DataFrame({"sample_id": ["s1"], "mass": [1.5]})}
turtle, warnings = generate_rdf_from_rml(metadata, data, "https://example.org/data/")
```

The table keys must match metadata keys; every table must be non-empty and
contain the required source columns. Temporary files are cleaned up after the
run. Errors are raised for missing data, mapper failures and the five-minute
execution timeout.

Java must be on `PATH`. If `RMLMAPPER_JAR` is set, the runner uses that file;
otherwise it downloads the official RMLMapper 5.0.0 runnable JAR once to
`~/.cache/dataannotator/rmlmapper/` and verifies its size and SHA-256. The
first download requires internet access and approximately 103 MiB of space;
source tables are not sent in that download. For offline use, set
`RMLMAPPER_JAR` to an existing runnable JAR. Streamlit Community Cloud installs
Java using [`packages.txt`](../packages.txt); containers must install Java and
either provide the JAR or permit the download.

The export page offers **RDF from RML** and a separate **RDF from CSVW** path;
the latter does not run RMLMapper and can produce different RDF. Mapping
downloads use the user-specified source locations; RDF from RML instead uses
the current session tables and temporary source filenames.

For file-based runs, the CLI normalizes CSV input and requires an existing
output directory and explicit JAR path. For example:

```powershell
python examples\run_metadata_rml.py --metadata C:\data\metadata.csv --data C:\data\samples.csv --jar C:\tools\rmlmapper.jar --output-dir C:\data\results --base-uri https://example.org/data/
```

For multiple tables, repeat `--data "TABLE_KEY=C:\path\table.csv"`; keys must
match the metadata's `table` column. The runner refuses to overwrite output.

## Optional HTTP adapter

`create_fastapi_app()` requires FastAPI and exposes `POST /rml/build` with the
same metadata and options as `build_rml`. It generates a mapping; it does not
execute RML or provide an RDF execution endpoint. FastAPI is an optional
dependency, not required for the Streamlit export.

## Tests

From the repository root:

```powershell
python -m pytest test_rml_execution.py test_rml_export_page.py tests\test_rml_yarrrml.py tests\test_rml_namespaces.py -q
```

To include the RMLMapper integration tests, set `RMLMAPPER_JAR` to a runnable
JAR and ensure Java is on `PATH`; otherwise those tests are skipped.
