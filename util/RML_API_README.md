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

## Functionality overview

```mermaid
flowchart TD
    metadata["Column metadata by table"] --> build
    options["Base URI, namespaces, sources,<br/>FOI hierarchy and dry-run option"] --> build
    records["Optional source records<br/>for FOI profiling"] --> build
    http["Optional FastAPI<br/>POST /rml/build"] --> build

    subgraph api["RML profile API"]
        build["build_rml"] --> validate["Validate inputs and foreign keys;<br/>resolve namespaces and source locations"]
        validate --> features["Plan feature identity, hierarchy,<br/>associations and optional data profiling"]
        features --> mappings
        subgraph mappings["Generate RML mappings"]
            identity["Features, identifiers and<br/>foreign-key relations"]
            attributes["Attributes and typed literals"]
            observations["Observations and results:<br/>property, unit, quantity kind, method and time"]
            transforms["Regex-derived values<br/>and date transformations"]
            codespaces["Codespaces: item IRIs or literal fallback;<br/>codelist references"]
        end
        mappings --> result["RML Turtle, summary and warnings;<br/>optional illustrative preview"]
        validate -. "invalid input" .-> errors["Errors"]
        features -. "invalid or ambiguous plan" .-> errors
        result --> convert["to_yarrrml"]
        convert --> yaml["YARRRML YAML"]
    end

    subgraph execution["Separate execution helper"]
        dataframes["Table DataFrames"] --> runner["generate_rdf_from_rml"]
        metadata --> runner
        runner --> build
        result --> runner
        runner --> mapper["Temporary CSV files and RMLMapper"]
        mapper --> rdf["RDF Turtle and mapping warnings"]
    end
```

The HTTP adapter builds mappings only. RDF execution is separate; the API does
not execute mappings while generating RML or YARRRML.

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
`derived_from`, `fk_target`, `codespace` and `association_internal`. For a property,
`association_internal` names the Feature of Interest column in the same table
that the property describes. For a Feature of Interest column, it names that
feature's parent column. These explicit associations take precedence over
hierarchy inference and data profiling; non-empty targets that do not refer to
a Feature of Interest column in the same table are rejected. Blank associations
retain the existing inference behavior. A foreign-key target is `table.column` or a
JSON-encoded list of such strings; the table and column must exist. Table keys
may contain periods because targets are split at the last period.

`sources` maps table keys to CSV locations included in the mapping. If omitted,
the default is `<table key>.csv`; source files are not embedded. Use
comma-delimited, UTF-8 CSV without a BOM when executing the mapping. The API
does not read Excel or ZIP files. The export page removes regex parent rows
(`derived_from == "<self>"`) before calling the API.

### Select a feature using source data

Pass `data_by_table` to choose a feature independently for each observation
and ordinary mapped attribute:

```python
result = build_rml(
    metadata,
    sources={"samples": "samples.csv"},
    data_by_table={"samples": [
        {"sample_id": "s1", "mass": "1.5"},
        {"sample_id": "s2", "mass": "1.6"},
    ]},
)
print(result["summary"]["table_stats"]["samples"]["feature_targets"])
```

Provide a non-empty list of records for every metadata table, with all required
source and feature identifier columns. Values are strings or `None`, matching
the CSV input; `None` and `""` are both empty. The API does not read the
`sources` files. The FastAPI request also accepts `data_by_table`. Without it,
the existing deepest-feature-per-table selection is unchanged.

For each unassociated mapped column, the profiler groups source rows by the
**complete scoped identity** of each candidate FOI. A candidate is non-conflicting only if each
identified feature has at most one distinct value in that column. Empty values
count: `""` and `"A"` conflict. Rows with an incomplete candidate identity are
ignored for that candidate; at least one identified row is required. Regex-derived
columns are checked using their extracted values; unmatched values pass through
as in the mapping. Time-role columns stay table-local and are not independently
profiled. A linked table's phenomenon time may also be attached when it shares
the observation's selected feature identifier, as described below.

The broadest non-conflicting feature is chosen across the whole table; unrelated
eligible broadest features or no eligible feature cause an error. The result
reports the chosen FOI column under `summary.table_stats[table].feature_targets`.
Only feature identifier columns present in the column's own table are
candidates. A local FK column can identify a feature even when its FOI type
comes from the linked table, but profiling does not join that table's rows or
consider its other FOI columns. This is an inference from the supplied data,
not proof of domain meaning: regenerate
and review the mapping if the source data changes. Empty values influence
selection but do not by themselves create RDF values.
Profiled observation and result URIs also include the selected feature's
identifier components, so equal measurements for different features remain
separate even when the row key is shared.

`build_rml` returns `rml`, `summary` and `warnings`; `dry_run=True` adds a
`preview` of illustrative triples, not actual execution results. Optional
`namespaces` overrides default prefixes, and `foi_hierarchy` extends or
overrides the built-in child-to-parent feature hierarchy. Invalid inputs raise
errors. Output is always Turtle; warnings do not become errors.

The former `output_format` and `validate_strict` options have been removed
because they had no effect. Remove them from Python calls and HTTP payloads.
Use `to_yarrrml` for YAML output and inspect `warnings` to enforce your own
validation policy. Pass `dry_run`, `sources` and `data_by_table` by keyword;
this prevents old positional calls from silently changing meaning.

`to_yarrrml` uses RDFLib and targets the RML structures generated here, not
arbitrary RML. It supports CSV sources, subject/object templates, datatypes,
functions and single-condition joins; unsupported structures can raise errors.

## Mapping behavior and constraints

- The first `primary_key` column determines row identity; if none is marked,
  the first metadata column is used and a warning is returned.
- `sosa:Property` creates an observation and result per non-empty measurement.
  Unit, quantity kind and method annotations apply to these observations/results.
  `method_uri` takes precedence over `method`; a plain-text `method` is a
  literal. Temporal roles apply to observations in the same row and table as
  direct literals. A `sosa:phenomenonTime` column also applies to observations
  in a directly linked table when the foreign key joins the same selected
  feature identifier. The observation links to a `time:TemporalEntity` whose
  `rdf:value` is the typed date; empty or unmatched values create no link.
  Multiple matching dates produce multiple links. The temporal column's
  `association_internal`, if present, selects its feature; otherwise the
  table's default feature is used. Linked composite feature identities and
  cross-table `sosa:resultTime` are not mapped and produce warnings.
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
- `codespace` can be a whole-codelist absolute URI or a JSON array of objects
  with `value`, `uri` and `description`. For an array, exact source values with
  a non-empty URI become IRIs; other values remain literals. Matching uses the
  extracted value for regex-derived columns. Descriptions are not emitted.
  Item URIs must be absolute, and duplicate values or malformed metadata
  cause an error. Empty source values do not produce values.
- A whole-codelist URI leaves source values as literals and adds a
  `dcterms:references` link from the feature, or from the observation for a
  `sosa:Property`, when its value is non-empty. This does not assume the URI
  is a prefix for individual codes. Codespaces on feature identifiers,
  temporal columns, or columns without a mapped property are not used and
  generate a warning. The generated mapping uses RMLMapper's IDLab functions
  for conditional values.
- Unknown column types generate warnings.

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
match the metadata's `table` column. The runner profiles the supplied CSVs
before generating the mapping and prints the chosen FOI for each mapped column.
It refuses to overwrite output. Other callers, including the Streamlit export
and `generate_rdf_from_rml`, retain metadata-only selection unless they
explicitly supply source records to `build_rml`.
The CLI also writes `<stem>_mapping.yarrrml.yml` alongside the RML mapping
and RDF output, using `to_yarrrml` (requires RDFLib). Multi-table runs use
the stem `combined`.

## Optional HTTP adapter

`create_fastapi_app()` requires FastAPI and exposes `POST /rml/build` with the
same metadata and options as `build_rml`. It generates a mapping; it does not
execute RML or provide an RDF execution endpoint. FastAPI is an optional
dependency, not required for the Streamlit export.

## Tests

From the repository root:

```powershell
python -m pytest test_rml_api_options.py test_rml_codespace.py -q
```

To include the RMLMapper integration tests, set `RMLMAPPER_JAR` to a runnable
JAR and ensure Java is on `PATH`; otherwise those tests are skipped.
