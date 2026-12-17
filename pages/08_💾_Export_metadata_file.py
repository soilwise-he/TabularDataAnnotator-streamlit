import streamlit as st
import pandas as pd
import io
import json
import hashlib
import ast
import zipfile
import re
import socket
import uuid
from urllib.parse import quote as _url_quote
from urllib.parse import urlsplit
import threading
import tempfile
import time
import webbrowser
from datetime import date
from functools import partial
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import yaml
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import XSD

from ui.blocks import add_Soilwise_logo, add_Soilwise_contact_sidebar, add_clear_cache_button
from util.csvw_profile_api import build_csvw_from_app_metadata
from util.rml_profile_api import build_rml, to_yarrrml
from util.rml_execution import generate_rdf_from_rml
from util.metadata import (
    build_combined_metadata_export,
    build_relationship_summary_from_metadata,
    normalize_metadata_columns,
    parent_column_mask,
    safe_filename_component,
)

from csvwlib import CSVWConverter
from csvwlib.utils.rdf.Namespaces import Namespaces

RDF_ROW_WARNING_THRESHOLD = 50000
RDF_LIMITED_ROW_COUNT = 1000
CSVW = Namespace("http://www.w3.org/ns/csvw#")
DCTERMS = Namespace("http://purl.org/dc/terms/")

add_Soilwise_logo()
add_Soilwise_contact_sidebar()
add_clear_cache_button(key_prefix="export_page")
meta_key = "metadata_df"
if isinstance(st.session_state.get(meta_key), dict):
    st.session_state[meta_key] = normalize_metadata_columns(st.session_state[meta_key])

st.title("💾 Export Metadata")

st.markdown("""
Export your annotated metadata in various standardized formats:
- **CSV**: Simple tabular format for spreadsheets
- **TableSchema JSON**: Frictionless Data standard format
- **CSVW JSON**: W3C CSV on the Web format
- **RML and YARRRML**: Reusable mappings from CSV data to RDF
- **RDF**: RDF data generated from your tables using RML or CSVW
- **MCF YAML**: pygeometa Metadata Control File (ISO 19115 / OGC)
""")

# -------------------- Helper data and functions --------------------

st.markdown("""
    <style>
        .stTabs [data-baseweb="tab-list"] {
            gap: 2px;
        }

        .stTabs [data-baseweb="tab"] {
            height: 50px;
            background-color: #F0F2F6;
            border-radius: 4px 4px 0px 0px;
            padding-left: 12px;
            padding-right: 12px;
        }

        .stTabs [aria-selected="true"] {
            background-color: #FFFBF1;
        }

    </style>""", unsafe_allow_html=True)


def download_bytes(content: bytes, filename: str, mime: str = 'application/octet-stream'):
    st.download_button(label=f"📥 Download {filename}", data=content, file_name=filename, mime=mime)


def _safe_filename_component(value: str, fallback: str = "export") -> str:
    return safe_filename_component(value, fallback=fallback)


def _validate_mapping_base_uri(base_uri: str) -> str:
    parsed = urlsplit(base_uri.strip())
    if (parsed.scheme not in {"http", "https"} or not parsed.netloc
            or parsed.query or parsed.fragment
            or any(character.isspace() for character in base_uri)):
        raise ValueError("The mapping base URI must be an absolute HTTP(S) URI without a query or fragment.")
    return base_uri.strip()


def _rml_rdf_signature(metadata_signature: str, tables: dict, table_keys) -> str:
    digest = hashlib.sha256(metadata_signature.encode("utf-8"))
    for key in table_keys:
        frame = tables.get(key)
        digest.update(str(key).encode("utf-8"))
        if isinstance(frame, pd.DataFrame):
            digest.update(repr((frame.columns.tolist(), frame.dtypes.astype(str).tolist())).encode("utf-8"))
            digest.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
        else:
            digest.update(b"missing")
    return digest.hexdigest()



def _csvw_column_from_row(row):
    col = {"name": row['name']}

    if row.get('element'):
        col['titles'] = row['element']


    if row.get('concept_role'):
        col['type'] = row.get('concept_role')

        concept_uri_value = row.get('concept_uri') or row.get('element_uri')
        if concept_uri_value:
            col[row.get('concept_role')] = concept_uri_value

    if row.get('unit'):
        col['schema:unitCode'] = row['unit']
    if row.get('conversionMultiplier') is not None and row.get('conversionMultiplier') != '':
        try:
            col['qudt:conversionMultiplier'] = float(row['conversionMultiplier'])
        except (TypeError, ValueError):
            pass
    if row.get('conversionOffset') is not None and row.get('conversionOffset') != '':
        try:
            col['qudt:conversionOffset'] = float(row['conversionOffset'])
        except (TypeError, ValueError):
            pass
    
    if row.get('method') and not row['method']=="null":
        col['sosa:usedProcedure'] = row['method']
    if row.get('column_type'):
        if row['column_type']  in ['date', 'dateTime', 'time']:
            date_format = row.get('column_format')
            col['datatype'] = {"base": row['column_type'], "format": date_format} if date_format else row['column_type']
        else:
            col['datatype'] = row['column_type']
    if row.get('description'):
        col['dc:description'] = row['description']

    return col


def _build_csvw_table(table_df, url, foreign_keys=None):
    pk_rows = table_df[table_df.get("primary_key", pd.Series(False, index=table_df.index)).astype(bool)]
    pk = pk_rows["name"].iloc[0] if not pk_rows.empty else None

    foi_rows = table_df[
        table_df.get("concept_role", pd.Series("", index=table_df.index)).astype(str).str.strip()
        == "sosa:FeatureOfInterest"
    ]
    foi_column_name = foi_rows["name"].iloc[0] if not foi_rows.empty else None

    table_schema = {
        "columns": [_csvw_column_from_row(r) for _, r in table_df.iterrows()],
    }
    if pk:
        table_schema["primaryKey"] = pk
    
    if foreign_keys:
        table_schema["foreignKeys"] = foreign_keys

    # When available, identify each row resource by its Feature of Interest value.
    table_schema["aboutUrl"] = f"{{{foi_column_name}}}" if foi_column_name else r"{_row}"

    return {
        "url": url,
        "tableSchema": table_schema,
    }


def _build_foreign_keys(table_key: str, relationships_summary_df: pd.DataFrame, filename_dict: dict) -> list:
    """Build foreignKeys array for a given table based on table relationships.
    
    Args:
        table_key: The table name for which to build foreign keys
        relationships_summary_df: DataFrame containing all table relationships
        filename_dict: Dictionary mapping table names to their filenames
        
    Returns:
        List of foreign key definitions
    """
    foreign_keys = []
    
    if relationships_summary_df is None or relationships_summary_df.empty:
        return foreign_keys
    
    # Filter relationships where this table is the left table (the referencing table)
    relevant_rels = relationships_summary_df[
        (relationships_summary_df["left_table"] == table_key) & 
        (relationships_summary_df["relation"] != "not-linked") &
        (relationships_summary_df["left_id"].notna()) &
        (relationships_summary_df["left_id"] != "") &
        (relationships_summary_df["right_id"].notna()) &
        (relationships_summary_df["right_id"] != "")
    ]
    
    for _, rel in relevant_rels.iterrows():
        right_table = rel["right_table"]
        resource_url = filename_dict.get(right_table, f"{_safe_filename_component(right_table, 'table')}.csv")
        
        foreign_key = {
            "columnReference": rel["left_id"],
            "reference": {
                "resource": resource_url,
                "columnReference": rel["right_id"]
            }
        }
        foreign_keys.append(foreign_key)
    
    return foreign_keys


def _coerce_table_to_dataframe(table_obj, metadata_df: pd.DataFrame) -> pd.DataFrame | None:
    """Normalize supported table payloads to DataFrame for CSV broadcast.

    Supports DataFrame, raw CSV bytes, and raw CSV string.
    """
    if isinstance(table_obj, pd.DataFrame):
        return table_obj

    if isinstance(table_obj, (bytes, bytearray)):
        try:
            return pd.read_csv(io.BytesIO(table_obj))
        except Exception:
            return None

    if isinstance(table_obj, str):
        try:
            return pd.read_csv(io.StringIO(table_obj))
        except Exception:
            return None

    return None


def _normalize_table_key(value: str) -> str:
    text = str(value or "").strip().lower()
    if text.endswith(".csv"):
        text = text[:-4]
    return text


def _looks_like_metadata_df(df: pd.DataFrame) -> bool:
    metadata_columns = {
        "name", "column_type", "description", "unit_symbol","unit_uri", "method", "method_uri", "concept_role", "concept", "concept_uri", "column_format", "quantity_kind_uri"
    }
    cols = {str(c).strip().lower() for c in df.columns}
    return "name" in cols and (len(cols & metadata_columns) >= 3)


def _resolve_data_table_for_metadata(table_key: str, metadata_df: pd.DataFrame, data_by_table: dict) -> pd.DataFrame | None:
    """Find the matching source data table for a metadata table key.

    Tries direct key, normalized key aliases, then column-overlap matching.
    Rejects metadata-like DataFrames to avoid exporting metadata rows as CSV data.
    """
    metadata_column_names = set()
    if isinstance(metadata_df, pd.DataFrame) and "name" in metadata_df.columns:
        metadata_column_names = {
            str(v).strip() for v in metadata_df["name"].dropna().tolist() if str(v).strip()
        }

    # 1) direct lookup
    direct_candidate = _coerce_table_to_dataframe(data_by_table.get(table_key), metadata_df)
    if isinstance(direct_candidate, pd.DataFrame) and not _looks_like_metadata_df(direct_candidate):
        return direct_candidate

    # 2) normalized key lookup (with/without .csv)
    normalized_target = _normalize_table_key(table_key)
    for candidate_key, candidate_obj in data_by_table.items():
        if _normalize_table_key(candidate_key) != normalized_target:
            continue
        candidate_df = _coerce_table_to_dataframe(candidate_obj, metadata_df)
        if isinstance(candidate_df, pd.DataFrame) and not _looks_like_metadata_df(candidate_df):
            return candidate_df

    # 3) fallback by maximum overlap with expected column names
    best_df = None
    best_overlap = -1
    for _, candidate_obj in data_by_table.items():
        candidate_df = _coerce_table_to_dataframe(candidate_obj, metadata_df)
        if not isinstance(candidate_df, pd.DataFrame) or _looks_like_metadata_df(candidate_df):
            continue

        candidate_cols = {str(c).strip() for c in candidate_df.columns}
        overlap = len(metadata_column_names & candidate_cols)
        if overlap > best_overlap:
            best_overlap = overlap
            best_df = candidate_df

    if best_df is not None and best_overlap > 0:
        return best_df

    return None


def build_csvw_frame(metadata_by_table, fallback_filename, filename_dict, relationships_summary_df=None):

    context = [
        "http://www.w3.org/ns/csvw",
        # {"qudt": "http://qudt.org/vocab/unit"}
    ]

    table_entries = []
    for table_key, metadata_df in metadata_by_table.items():
        table_url = filename_dict.get(table_key, fallback_filename)
        foreign_keys = _build_foreign_keys(table_key, relationships_summary_df, filename_dict)
        table_entries.append(_build_csvw_table(metadata_df, table_url, foreign_keys if foreign_keys else None))

    if len(table_entries) == 1:
        table = table_entries[0]
        return {
            "@context": context,
            "url": table["url"],
            "tableSchema": table["tableSchema"]
        }

    return {
        "@context": context,
        "tables": table_entries
    }


def _find_free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _unique_csv_name(table_key: str, used_names: set[str]) -> str:
    base = _safe_filename_component(table_key, fallback="table")
    candidate = f"{base}.csv"
    idx = 2
    while candidate in used_names:
        candidate = f"{base}_{idx}.csv"
        idx += 1
    used_names.add(candidate)
    return candidate


def _generate_rdf_ttl_local(metadata_by_table: dict, data_by_table: dict) -> str:
    if not metadata_by_table:
        raise ValueError("No metadata available for RDF export.")

    with tempfile.TemporaryDirectory(prefix="csvw_export_") as tmpdir:
        tmp_path = Path(tmpdir)

        used_names = set()
        table_entries = []
        missing_data_tables = []

        for table_key, metadata_df in metadata_by_table.items():
            table_df = _resolve_data_table_for_metadata(table_key, metadata_df, data_by_table)
            if table_df is None:
                missing_data_tables.append(table_key)
                continue

            csv_name = _unique_csv_name(table_key, used_names)
            (tmp_path / csv_name).write_text(
                table_df.to_csv(index=False),
                encoding="utf-8",
            )
            table_entries.append(_build_csvw_table(metadata_df, csv_name))

        if missing_data_tables:
            raise ValueError(
                "Missing tabular data for: " + ", ".join(map(str, missing_data_tables))
            )

        csvw_local = {
            "@context": [
                "http://www.w3.org/ns/csvw",
                {"qudt": "http://qudt.org/vocab/unit"},
            ],
            "tables": table_entries,
        }

        metadata_name = "csvw-metadata.json"
        metadata_path = tmp_path / metadata_name
        metadata_path.write_text(
            json.dumps(csvw_local, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        port = _find_free_port()
        handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
        server = ThreadingHTTPServer(("127.0.0.1", port), handler)
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()

        try:
            metadata_url = f"http://127.0.0.1:{port}/{_url_quote(metadata_name)}"
            csv_url = f"http://127.0.0.1:{port}/{_url_quote(table_entries[0]['url'])}"

            # # Debug helper: open generated local CSV in default browser.
            # if DEBUG_OPEN_CSV_URL_DURING_RDF:
            #     try:
            #         webbrowser.open_new_tab(csv_url)
            #         if DEBUG_OPEN_CSV_PAUSE_SECONDS > 0:
            #             time.sleep(DEBUG_OPEN_CSV_PAUSE_SECONDS)
            #     except Exception:
            #         pass

            ttl = CSVWConverter.to_rdf(csv_url=csv_url, metadata_url=metadata_url, format="ttl")
            if isinstance(ttl, bytes):
                return ttl.decode("utf-8")

            return str(ttl)
            
        finally:
            server.shutdown()
            server.server_close()


def _prepare_rdf_source_tables(metadata_by_table: dict, data_by_table: dict, row_limit: int | None = None) -> tuple[dict, dict, list]:
    prepared_tables = {}
    table_sizes = {}
    missing_tables = []

    for table_key, metadata_df in metadata_by_table.items():
        table_df = _resolve_data_table_for_metadata(table_key, metadata_df, data_by_table)
        if table_df is None:
            missing_tables.append(table_key)
            continue

        table_sizes[table_key] = len(table_df)
        if row_limit is not None and len(table_df) > row_limit:
            prepared_tables[table_key] = table_df.head(row_limit).copy()
        else:
            prepared_tables[table_key] = table_df

    return prepared_tables, table_sizes, missing_tables


def _generate_rdf_payloads(metadata_by_table: dict, data_by_table: dict) -> tuple[dict, list]:
    rdf_payloads = {}
    rdf_errors = []

    for table_key, metadata_df in metadata_by_table.items():
        safe_table_key = _safe_filename_component(table_key, fallback="table")
        one_table_metadata = {table_key: metadata_df}

        try:
            ttl_text = _generate_rdf_ttl_local(
                metadata_by_table=one_table_metadata,
                data_by_table=data_by_table,
            )
            rdf_payloads[f"{safe_table_key}.ttl"] = ttl_text.encode("utf-8")
        except Exception as e:
            rdf_errors.append(f"{table_key}: {e}")

    return rdf_payloads, rdf_errors


def _prepare_csvwlib_rdf_document(
    csvw_document: dict,
    local_csv_url: str,
    source_df: pd.DataFrame,
) -> dict:
    """Prepare a shared CSVW document for csvwlib without changing its download form."""
    document = json.loads(json.dumps(csvw_document))
    document["url"] = local_csv_url
    columns = document.get("tableSchema", {}).get("columns", [])

    # csvwlib associates CSV cells with metadata by position rather than by
    # column name. The semantic exporter groups columns by role, so reorder the
    # temporary copy to the source header and omit duplicate semantic mappings
    # (for example, one time column mapped to several observations).
    real_columns_by_name = {
        str(column.get("name")): column
        for column in columns
        if not column.get("virtual") and column.get("name") is not None
    }
    ordered_real_columns = [
        real_columns_by_name.get(
            str(column_name),
            {"name": str(column_name), "datatype": "string"},
        )
        for column_name in source_df.columns
    ]
    virtual_columns = [column for column in columns if column.get("virtual")]
    columns[:] = ordered_real_columns + virtual_columns

    template_column_names = {
        column_name
        for column in columns
        for property_name in ("aboutUrl", "propertyUrl", "valueUrl")
        if isinstance((template := column.get(property_name)), str)
        for column_name in re.findall(r"\{([^{}]+)\}", template)
    }

    for column in columns:
        # csvwlib attempts to cast values even after reporting an incompatible
        # integer value. Widen only the temporary RDF document when a source
        # column contains a decimal fraction, preserving the downloadable CSVW.
        column_name = column.get("name")
        if (
            column.get("datatype") in {"integer", "int", "long", "short", "byte"}
            and column_name in source_df.columns
        ):
            numeric_values = pd.to_numeric(source_df[column_name], errors="coerce").dropna()
            if not numeric_values.empty and numeric_values.mod(1).ne(0).any():
                column["datatype"] = "decimal"

        # csvwlib concatenates URI-template values directly and therefore
        # cannot expand a value it already converted to an integer or float.
        if column_name in template_column_names:
            column["datatype"] = "string"

    return document


def _register_csvwlib_rdf_prefixes():
    """Add application CSVW prefixes missing from csvwlib's static registry."""
    original_all = Namespaces.all

    def extended_namespaces():
        return {
            **original_all(),
            "qudt": Namespace("http://qudt.org/1.1/schema/qudt#"),
            "geo": Namespace("http://www.w3.org/2003/01/geo/wgs84_pos#"),
        }

    Namespaces.all = staticmethod(extended_namespaces)
    return original_all


def _csvw_prefixes(document: dict) -> dict[str, str]:
    """Return the compact-IRI prefixes declared by a CSVW document."""
    prefixes = {
        "csvw": str(CSVW),
        "dcterms": str(DCTERMS),
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
        "sosa": "http://www.w3.org/ns/sosa/",
        "qudt": "http://qudt.org/1.1/schema/qudt#",
        "geo": "http://www.w3.org/2003/01/geo/wgs84_pos#",
        "schema": "https://schema.org/",
    }
    for context_item in document.get("@context", []):
        if isinstance(context_item, dict):
            prefixes.update({key: value for key, value in context_item.items() if isinstance(value, str)})
    return prefixes


def _template_value(value: object) -> str:
    """Render a dataframe value for a CSVW URI-template substitution."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _expand_csvw_template(template: str, row: pd.Series) -> str:
    """Expand CSVW `{column}` placeholders with values from one source row."""
    return re.sub(
        r"\{([^{}]+)\}",
        lambda match: _template_value(row[match.group(1)]) if match.group(1) in row.index else match.group(0),
        template,
    )


def _csvw_uri(value: object, prefixes: dict[str, str], row: pd.Series) -> URIRef | None:
    """Expand and resolve an absolute URI or a compact IRI from CSVW metadata."""
    if not isinstance(value, str) or not value:
        return None
    expanded = _expand_csvw_template(value, row)
    prefix, separator, local_name = expanded.partition(":")
    if separator and prefix in prefixes:
        expanded = f"{prefixes[prefix]}{local_name}"
    if ":" not in expanded:
        return None
    return URIRef(expanded)


def _csvw_literal(value: object, datatype: object) -> Literal:
    """Create a minimally typed RDF literal from one CSV data cell."""
    datatype_name = datatype.get("base") if isinstance(datatype, dict) else datatype
    if datatype_name in {"integer", "int", "long", "short", "byte"}:
        try:
            return Literal(int(value))
        except (TypeError, ValueError):
            pass
    if datatype_name in {"decimal", "double", "float", "number"}:
        try:
            return Literal(float(value))
        except (TypeError, ValueError):
            pass
    if datatype_name == "boolean":
        return Literal(str(value).strip().lower() in {"true", "1", "yes"})
    xsd_datatype = {
        "date": XSD.date,
        "dateTime": XSD.dateTime,
        "time": XSD.time,
    }.get(datatype_name)
    return Literal(str(value), datatype=xsd_datatype) if xsd_datatype else Literal(str(value))


def _materialise_csvw_sosa_graph(ttl: str, csvw_document: dict, source_df: pd.DataFrame) -> str:
    """Apply CSVW column templates exactly, including virtual-column subjects.

    csvwlib retains CSVW row provenance but currently ignores `aboutUrl` for
    virtual columns. Keep that provenance and rebuild semantic triples directly
    from the shared CSVW document.
    """
    converter_graph = Graph()
    converter_graph.parse(data=ttl, format="turtle")
    graph = Graph()
    for prefix, namespace in converter_graph.namespaces():
        graph.bind(prefix, namespace)
    for triple in converter_graph:
        if str(triple[1]).startswith(str(CSVW)):
            graph.add(triple)

    prefixes = _csvw_prefixes(csvw_document)
    for prefix, namespace in prefixes.items():
        graph.bind(prefix, Namespace(namespace))
    schema = csvw_document.get("tableSchema", {})
    table_about_url = csvw_document.get("aboutUrl", "")
    columns = schema.get("columns", [])

    for _, row in source_df.iterrows():
        for column in columns:
            if not isinstance(column, dict):
                continue
            property_uri = _csvw_uri(column.get("propertyUrl"), prefixes, row)
            subject_uri = _csvw_uri(column.get("aboutUrl") or table_about_url, prefixes, row)
            if property_uri is None or subject_uri is None:
                continue

            if column.get("virtual"):
                object_uri = _csvw_uri(column.get("valueUrl"), prefixes, row)
                object_value = object_uri if object_uri is not None else column.get("default")
                if object_value is None:
                    continue
                rdf_object = object_value if isinstance(object_value, URIRef) else Literal(str(object_value))
            else:
                column_name = column.get("name")
                if column_name not in source_df.columns:
                    continue
                cell_value = row[column_name]
                if pd.isna(cell_value):
                    continue
                rdf_object = _csvw_literal(cell_value, column.get("datatype"))
            graph.add((subject_uri, property_uri, rdf_object))

    return str(graph.serialize(format="turtle"))


def _generate_rdf_ttl_sosa(
    metadata_by_table: dict,
    data_by_table: dict,
    csvw_document: dict,
) -> str:
    """Convert a shared-exporter CSVW document to RDF using temporary local data."""
    if not metadata_by_table:
        raise ValueError("No metadata available for RDF export.")

    with tempfile.TemporaryDirectory(prefix="csvw_sosa_export_") as tmpdir:
        tmp_path = Path(tmpdir)

        used_names: set = set()
        local_filename_dict: dict = {}
        missing_data_tables: list = []
        source_df: pd.DataFrame | None = None

        for table_key, metadata_df in metadata_by_table.items():
            table_df = _resolve_data_table_for_metadata(table_key, metadata_df, data_by_table)
            if table_df is None:
                missing_data_tables.append(table_key)
                continue

            csv_name = _unique_csv_name(table_key, used_names)
            (tmp_path / csv_name).write_text(
                table_df.to_csv(index=False),
                encoding="utf-8",
            )
            local_filename_dict[table_key] = csv_name
            source_df = table_df

        if missing_data_tables:
            raise ValueError(
                "Missing tabular data for: " + ", ".join(map(str, missing_data_tables))
            )

        if len(local_filename_dict) != 1:
            raise ValueError("SOSA RDF conversion requires exactly one source table per document.")
        if source_df is None:
            raise ValueError("SOSA RDF conversion could not resolve the source table.")

        # Preserve the shared CSVW structure, redirect it to the temporary
        # local CSV, and expand prefixes unsupported by csvwlib.
        csvw_local = _prepare_csvwlib_rdf_document(
            csvw_document,
            next(iter(local_filename_dict.values())),
            source_df,
        )

        metadata_name = "csvw-sosa-metadata.json"
        (tmp_path / metadata_name).write_text(
            json.dumps(csvw_local, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        port = _find_free_port()
        handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
        server = ThreadingHTTPServer(("127.0.0.1", port), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()

        try:
            metadata_url = f"http://127.0.0.1:{port}/{_url_quote(metadata_name)}"
            csv_url = f"http://127.0.0.1:{port}/{_url_quote(csvw_local['url'])}"
            original_namespaces = _register_csvwlib_rdf_prefixes()
            try:
                ttl = CSVWConverter.to_rdf(csv_url=csv_url, metadata_url=metadata_url, format="ttl")
            finally:
                Namespaces.all = original_namespaces
            ttl_text = ttl.decode("utf-8") if isinstance(ttl, bytes) else str(ttl)
            return _materialise_csvw_sosa_graph(ttl_text, csvw_document, source_df)
        finally:
            server.shutdown()
            server.server_close()


def _generate_rdf_payloads_sosa(
    metadata_by_table: dict,
    data_by_table: dict,
    csvw_documents_by_table: dict,
) -> tuple[dict, list]:
    rdf_payloads: dict = {}
    rdf_errors:   list = []

    for table_key, metadata_df in metadata_by_table.items():
        safe_table_key = _safe_filename_component(table_key, fallback="table")
        one_table_metadata = {table_key: metadata_df}

        try:
            ttl_text = _generate_rdf_ttl_sosa(
                metadata_by_table=one_table_metadata,
                data_by_table=data_by_table,
                csvw_document=csvw_documents_by_table[table_key],
            )
            rdf_payloads[f"{safe_table_key}_sosa.ttl"] = ttl_text.encode("utf-8")
        except Exception as e:
            rdf_errors.append(f"{table_key}: {e}")

    return rdf_payloads, rdf_errors


def _foreign_key_table_key(resource: object, csvw_documents_by_table: dict) -> str | None:
    """Resolve a CSVW foreign-key resource to its metadata table key."""
    resource_text = str(resource or "").strip()
    if not resource_text:
        return None

    resource_name = Path(resource_text.split("?", 1)[0]).name.lower()
    for table_key, document in csvw_documents_by_table.items():
        document_url = str(document.get("url", "")).strip()
        if resource_text == document_url:
            return table_key
        document_name = Path(document_url.split("?", 1)[0]).name.lower()
        if resource_name and resource_name == document_name:
            return table_key
    return None


def _foreign_key_value(value: object) -> str | None:
    """Normalize a scalar key value without changing its lexical identity."""
    if value is None or pd.isna(value):
        return None
    value_text = str(value).strip()
    return value_text if value_text else None


def _csvw_described_resources(graph: Graph) -> dict[int, object]:
    """Map CSV data-row numbers to the RDF resource described by each row."""
    described_resources: dict[int, object] = {}
    for row, _, row_number in graph.triples((None, CSVW.rownum, None)):
        for _, _, resource in graph.triples((row, CSVW.describes, None)):
            try:
                described_resources[int(str(row_number))] = resource
            except (TypeError, ValueError):
                continue
    return described_resources


def _add_foreign_key_rdf_links(
    combined_graph: Graph,
    table_graphs: dict[str, Graph],
    data_by_table: dict,
    csvw_documents_by_table: dict,
) -> tuple[int, int]:
    """Add RDF relations for foreign-key values that resolve to an exported row."""
    added_links = 0
    unresolved_values = 0

    for source_table, source_document in csvw_documents_by_table.items():
        source_df = data_by_table.get(source_table)
        source_graph = table_graphs.get(source_table)
        foreign_keys = source_document.get("tableSchema", {}).get("foreignKeys", [])
        if not isinstance(source_df, pd.DataFrame) or source_graph is None or not isinstance(foreign_keys, list):
            continue

        source_resources = _csvw_described_resources(source_graph)
        for foreign_key in foreign_keys:
            if not isinstance(foreign_key, dict):
                continue
            local_column = foreign_key.get("columnReference")
            reference = foreign_key.get("reference", {})
            if not isinstance(local_column, str) or not isinstance(reference, dict):
                continue
            target_column = reference.get("columnReference")
            target_table = _foreign_key_table_key(reference.get("resource"), csvw_documents_by_table)
            if not isinstance(target_column, str) or target_table is None:
                continue

            target_df = data_by_table.get(target_table)
            target_graph = table_graphs.get(target_table)
            if (
                local_column not in source_df.columns
                or not isinstance(target_df, pd.DataFrame)
                or target_column not in target_df.columns
                or target_graph is None
            ):
                continue

            target_resources = _csvw_described_resources(target_graph)
            target_rows_by_value: dict[str, list[int]] = {}
            for target_row_number, target_value in enumerate(target_df[target_column].tolist(), start=1):
                value_key = _foreign_key_value(target_value)
                if value_key is not None:
                    target_rows_by_value.setdefault(value_key, []).append(target_row_number)

            for source_row_number, source_value in enumerate(source_df[local_column].tolist(), start=1):
                value_key = _foreign_key_value(source_value)
                source_resource = source_resources.get(source_row_number)
                target_row_numbers = target_rows_by_value.get(value_key, []) if value_key else []
                if source_resource is None or not target_row_numbers:
                    if value_key is not None:
                        unresolved_values += 1
                    continue
                for target_row_number in target_row_numbers:
                    target_resource = target_resources.get(target_row_number)
                    if target_resource is None:
                        unresolved_values += 1
                        continue
                    triple = (source_resource, DCTERMS.relation, target_resource)
                    if triple not in combined_graph:
                        combined_graph.add(triple)
                        added_links += 1

    return added_links, unresolved_values


def _build_harmonised_rdf_payload(
    rdf_payloads: dict,
    data_by_table: dict,
    csvw_documents_by_table: dict,
) -> tuple[bytes, int, int]:
    """Merge table RDF graphs and expose their foreign keys as RDF links."""
    combined_graph = Graph()
    combined_graph.bind("dcterms", DCTERMS)
    table_graphs: dict[str, Graph] = {}

    for table_key in csvw_documents_by_table:
        export_filename = f"{_safe_filename_component(table_key, fallback='table')}_sosa.ttl"
        rdf_bytes = rdf_payloads.get(export_filename)
        if rdf_bytes is None:
            continue
        table_graph = Graph()
        table_graph.parse(data=rdf_bytes.decode("utf-8"), format="turtle")
        table_graphs[table_key] = table_graph
        for triple in table_graph:
            combined_graph.add(triple)

    added_links, unresolved_values = _add_foreign_key_rdf_links(
        combined_graph=combined_graph,
        table_graphs=table_graphs,
        data_by_table=data_by_table,
        csvw_documents_by_table=csvw_documents_by_table,
    )
    return str(combined_graph.serialize(format="turtle")).encode("utf-8"), added_links, unresolved_values


# ==================== SOSA-aware CSVW ====================

_SOSA_CONTEXT = [
    "http://www.w3.org/ns/csvw",
    {
        "sosa": "http://www.w3.org/ns/sosa/",
        "qudt": "http://qudt.org/1.1/schema/qudt#",
        "dcterms": "http://purl.org/dc/terms/",
        "geo": "http://www.w3.org/2003/01/geo/wgs84_pos#",
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    },
]

#TODO: check relevance
_SPATIAL_ROLE_TO_PROPERTY = {
    "X": "geo:long",
    "Y": "geo:lat",
    "Z": "geo:alt",
    "WKT geometry": "geo:asWKT",
    "BBOX": "geo:asWKT",
}


def _sosa_virtual_cluster(
    obs_col: str,
    foi_col: str | None,
    base_url: str,
    unit_uri: str | None,
    concept_uri: str | None,
    method_uri: str | None,
    result_time_default: str | None,
) -> list:
    """Return the CSVW virtual-column cluster for one Observed Property column.

    Mirrors the pattern in soil-observation-data-encodings:
      Observation → hasResult → QuantityValue
                  → hasFeatureOfInterest → FOI
                  → observedProperty → concept
                  → usedProcedure → method
                  → resultTime (default or empty)
      QuantityValue → rdf:type, qudt:hasUnit
    """
    if foi_col:
        foi_node = f"{base_url}{{{foi_col}}}"
        obs_node = f"{base_url}{{{foi_col}}}/{obs_col}"
        qv_node  = f"{base_url}{{{foi_col}}}/{obs_col}/QV"
    else:
        foi_node = f"{base_url}{{_row}}"
        obs_node = f"{base_url}{{_row}}/{obs_col}"
        qv_node  = f"{base_url}{{_row}}/{obs_col}/QV"

    vc: list = []

    # --- Observation node ---
    vc.append({"virtual": True, "propertyUrl": "rdf:type",
               "aboutUrl": obs_node, "valueUrl": "sosa:Observation"})
    vc.append({"virtual": True, "propertyUrl": "sosa:hasFeatureOfInterest",
               "aboutUrl": obs_node, "valueUrl": foi_node})
    if concept_uri:
        vc.append({"virtual": True, "propertyUrl": "sosa:Property",
                   "aboutUrl": obs_node, "valueUrl": concept_uri})
    if method_uri:
        vc.append({"virtual": True, "propertyUrl": "sosa:usedProcedure",
                   "aboutUrl": obs_node, "valueUrl": method_uri})
    if result_time_default is not None:
        entry = {"virtual": True, "propertyUrl": "sosa:resultTime",
                 "aboutUrl": obs_node, "datatype": "dateTime"}
        if result_time_default:
            entry["default"] = result_time_default
        vc.append(entry)
    vc.append({"virtual": True, "propertyUrl": "sosa:hasResult",
               "aboutUrl": obs_node, "valueUrl": qv_node})

    # --- QuantityValue node ---
    vc.append({"virtual": True, "propertyUrl": "rdf:type",
               "aboutUrl": qv_node, "valueUrl": "qudt:QuantityValue"})
    if unit_uri:
        vc.append({"virtual": True, "propertyUrl": "qudt:hasUnit",
                   "aboutUrl": qv_node, "valueUrl": unit_uri})

    return vc


def _build_csvw_sosa_table(
    table_key: str,
    metadata_df: pd.DataFrame,
    url: str,
    base_url: str,
    foreign_keys: list | None = None,
) -> dict:
    """Build a SOSA-aware CSVW table with virtual columns.

    Real columns are classified by their bucket assignment (page 3):
      • FOI-ID              → propertyUrl dcterms:identifier on the FOI node
      • FOI - Spatial Info  → geo:lat / geo:long / etc. on the FOI node
      • FOI - Attribute     → concept_uri propertyUrl on the FOI node
      • Temporal (phenom.)  → sosa:phenomenonTime on the FOI node
      • Temporal (result)   → sosa:resultTime on the obs node (single obs col) or FOI node
      • Observed Property   → qudt:value on the QuantityValue node
                              + full virtual cluster per obs column
      • Unsorted            → flat passthrough (no propertyUrl)
    """
    if not base_url.endswith("/"):
        base_url += "/"

    meta_by_name: dict = {str(r["name"]): r for _, r in metadata_df.iterrows()}

    buckets         = st.session_state.get("column_buckets", {}).get(table_key, {})
    foi_cols        = buckets.get("Feature of Interest (FOI) - ID", [])
    obs_cols        = buckets.get("Observed Property", [])
    temporal_cols   = buckets.get("Temporal", [])
    spatial_cols    = buckets.get("FOI - Spatial Information", [])
    attr_cols       = buckets.get("FOI - Attribute", [])
    unsorted_cols   = buckets.get("Unsorted", [])

    foi_col = foi_cols[0] if foi_cols else None

    temporal_deepdive = st.session_state.get("temporal_deepdive", {}).get(table_key, {})
    spatial_types      = st.session_state.get("spatial_types", {}).get(table_key, {})
    spatial_fit_for_all        = st.session_state.get("spatial_fit_for_all", {}).get(table_key, {})

    # Unpack fit-for-all temporal ({"2024-01T00:00Z": "sosa:resultTime"} style)
    fit_all_time_value: str | None = None
    fit_all_time_role: str | None  = None
    fit_all = temporal_deepdive.get("__fit_for_all__")
    if isinstance(fit_all, dict):
        for val, role in fit_all.items():
            fit_all_time_value = str(val)
            fit_all_time_role  = str(role)
            break

    real_cols: list    = []
    virtual_cols: list = []

    # ------------------------------------------------------------------ #
    # 1. FOI-ID columns
    # ------------------------------------------------------------------ #
    for col in foi_cols:
        row = meta_by_name.get(col, {})
        c: dict = {"name": col, "propertyUrl": "dcterms:identifier"}
        if row.get("element"):
            c["titles"] = str(row["element"])
        if row.get("column_type"):
            c["datatype"] = str(row["column_type"])
        if row.get("description"):
            c["dc:description"] = str(row["description"])
        real_cols.append(c)

    # ------------------------------------------------------------------ #
    # 2. Spatial columns (real, on FOI node)
    # ------------------------------------------------------------------ #
    for col in spatial_cols:
        row  = meta_by_name.get(col, {})
        role = spatial_types.get(col)
        c = {
            "name": col,
            "propertyUrl": _SPATIAL_ROLE_TO_PROPERTY.get(role, "geo:location") if role else "geo:location",
        }
        if row.get("element"):
            c["titles"] = str(row["element"])
        if row.get("column_type"):
            c["datatype"] = str(row["column_type"])
        if row.get("description"):
            c["dc:description"] = str(row["description"])
        real_cols.append(c)

    # Spatial fit-for-all → virtual columns on FOI node
    for role, value in spatial_fit_for_all.items():
        if not value:
            continue
        foi_about = f"{base_url}{{{foi_col}}}" if foi_col else f"{base_url}{{_row}}"
        if "reference system" in role.lower():
            try:
                epsg = int(value)
                virtual_cols.append({
                    "virtual": True,
                    "propertyUrl": "dcterms:conformsTo",
                    "aboutUrl": foi_about,
                    "valueUrl": f"http://www.opengis.net/def/crs/EPSG/0/{epsg}",
                })
            except (ValueError, TypeError):
                pass
        elif role in _SPATIAL_ROLE_TO_PROPERTY:
            virtual_cols.append({
                "virtual": True,
                "propertyUrl": _SPATIAL_ROLE_TO_PROPERTY[role],
                "aboutUrl": foi_about,
                "default": str(value),
            })

    # ------------------------------------------------------------------ #
    # 3. Temporal columns — classify by role
    # ------------------------------------------------------------------ #
    result_time_cols:    list = []
    phenomenon_time_cols: list = []

    for col in temporal_cols:
        role = temporal_deepdive.get(col, fit_all_time_role or "sosa:phenomenonTime")
        if isinstance(role, dict):
            role = next(iter(role.values()), "sosa:phenomenonTime")
        row = meta_by_name.get(col, {})
        dt  = str(row.get("column_type") or "dateTime")
        fmt = str(row.get("column_format") or "")
        dt_val = {"base": dt, "format": fmt} if dt in ("date", "dateTime", "time") and fmt else dt

        if role == "sosa:resultTime":
            result_time_cols.append(col)
        else:
            phenomenon_time_cols.append(col)
            c = {"name": col, "propertyUrl": "sosa:phenomenonTime", "datatype": dt_val}
            if row.get("description"):
                c["dc:description"] = str(row["description"])
            real_cols.append(c)

    # ------------------------------------------------------------------ #
    # 4. Attribute columns (real, on FOI node)
    # ------------------------------------------------------------------ #
    for col in attr_cols:
        row = meta_by_name.get(col, {})
        c   = {"name": col}
        prop = str(row.get("concept_uri") or row.get("element_uri") or row.get("concept") or "").strip()
        if prop:
            c["propertyUrl"] = prop
        if row.get("element"):
            c["titles"] = str(row["element"])
        if row.get("column_type"):
            c["datatype"] = str(row["column_type"])
        if row.get("description"):
            c["dc:description"] = str(row["description"])
        real_cols.append(c)

    # ------------------------------------------------------------------ #
    # 5. Observed Property columns — real column on QV node + virtual cluster
    # ------------------------------------------------------------------ #
    for obs_col in obs_cols:
        row = meta_by_name.get(obs_col, {})

        if foi_col:
            qv_about  = f"{base_url}{{{foi_col}}}/{obs_col}/QV"
            obs_about = f"{base_url}{{{foi_col}}}/{obs_col}"
        else:
            qv_about  = f"{base_url}{{_row}}/{obs_col}/QV"
            obs_about = f"{base_url}{{_row}}/{obs_col}"

        # Real column: value lives on the QuantityValue node
        c: dict = {
            "name": obs_col,
            "aboutUrl": qv_about,
            "propertyUrl": "qudt:value",
            "datatype": str(row.get("column_type") or "number"),
        }
        if row.get("element"):
            c["titles"] = str(row["element"])
        if row.get("description"):
            c["dc:description"] = str(row["description"])
        real_cols.append(c)

        # Derive annotation URIs
        unit_uri    = str(row.get("unit_uri") or row.get("unit") or "").strip() or None
        concept_uri = str(row.get("concept_uri") or row.get("element_uri") or "").strip() or None
        method_uri  = str(row.get("method_uri") or "").strip()
        if method_uri in ("", "null", "None"):
            method_uri = None

        # resultTime default: fit-for-all value if role matches, else None
        result_time_default: str | None = None
        if fit_all_time_value and fit_all_time_role in ("sosa:resultTime", None):
            result_time_default = fit_all_time_value
        elif result_time_cols and len(obs_cols) > 1:
            # Multiple obs cols + real resultTime col → emit empty default
            # (CSVW virtual cols cannot reference cell values of other real cols)
            result_time_default = ""

        virtual_cols.extend(
            _sosa_virtual_cluster(
                obs_col=obs_col,
                foi_col=foi_col,
                base_url=base_url,
                unit_uri=unit_uri,
                concept_uri=concept_uri,
                method_uri=method_uri,
                result_time_default=result_time_default,
            )
        )

    # ------------------------------------------------------------------ #
    # 6. Result-time real column
    #    Single obs col: map time column aboutUrl to the obs node.
    #    Multiple obs cols: demote to phenomenonTime on FOI node.
    # ------------------------------------------------------------------ #
    for tc in result_time_cols:
        row = meta_by_name.get(tc, {})
        dt  = str(row.get("column_type") or "dateTime")
        fmt = str(row.get("column_format") or "")
        dt_val = {"base": dt, "format": fmt} if dt in ("date", "dateTime", "time") and fmt else dt

        if len(obs_cols) == 1 and foi_col:
            tc_about = f"{base_url}{{{foi_col}}}/{obs_cols[0]}"
            c = {"name": tc, "aboutUrl": tc_about,
                 "propertyUrl": "sosa:resultTime", "datatype": dt_val}
        else:
            c = {"name": tc, "propertyUrl": "sosa:phenomenonTime", "datatype": dt_val}

        if row.get("description"):
            c["dc:description"] = str(row["description"])
        real_cols.append(c)

    # ------------------------------------------------------------------ #
    # 7. Unsorted columns — flat passthrough
    # ------------------------------------------------------------------ #
    for col in unsorted_cols:
        row = meta_by_name.get(col, {})
        c   = {"name": col}
        if row.get("column_type"):
            c["datatype"] = str(row["column_type"])
        if row.get("description"):
            c["dc:description"] = str(row["description"])
        real_cols.append(c)

    # ------------------------------------------------------------------ #
    # 8. Optional: rdf:type virtual column for FOI node
    # ------------------------------------------------------------------ #
    if foi_col:
        foi_type = str(
            meta_by_name.get(foi_col, {}).get("concept_uri")
            or meta_by_name.get(foi_col, {}).get("element_uri")
            or ""
        ).strip()
        if foi_type:
            virtual_cols.insert(0, {
                "virtual": True,
                "propertyUrl": "rdf:type",
                "aboutUrl": f"{base_url}{{{foi_col}}}",
                "valueUrl": foi_type,
            })

    # ------------------------------------------------------------------ #
    # Assemble tableSchema
    # ------------------------------------------------------------------ #
    table_schema: dict = {"columns": real_cols + virtual_cols}
    if foi_col:
        table_schema["aboutUrl"]   = f"{base_url}{{{foi_col}}}"
        table_schema["primaryKey"] = foi_col
    if foreign_keys:
        table_schema["foreignKeys"] = foreign_keys

    return {"url": url, "tableSchema": table_schema}


def build_csvw_sosa_frame(
    metadata_by_table: dict,
    fallback_filename: str,
    filename_dict: dict,
    base_url: str,
    relationships_summary_df=None,
) -> dict:
    """Build a full CSVW document with SOSA virtual columns for all tables."""
    table_entries = []
    for table_key, mdf in metadata_by_table.items():
        table_url   = filename_dict.get(table_key, fallback_filename)
        foreign_keys = _build_foreign_keys(table_key, relationships_summary_df, filename_dict) \
                       if relationships_summary_df is not None else []
        table_entries.append(
            _build_csvw_sosa_table(table_key, mdf, table_url, base_url, foreign_keys or None)
        )

    if len(table_entries) == 1:
        return {
            "@context": _SOSA_CONTEXT,
            "url": table_entries[0]["url"],
            "tableSchema": table_entries[0]["tableSchema"],
        }
    return {"@context": _SOSA_CONTEXT, "tables": table_entries}


# ==================== MCF YAML ====================

_MCF_TYPE_MAP = {
    "integer": "integer", "int": "integer",
    "number": "number", "float": "number", "double": "number",
    "decimal": "number", "numeric": "number",
    "boolean": "boolean",
}


def _build_mcf_dict(table_key: str, metadata_df: pd.DataFrame) -> dict:
    """Build a pygeometa MCF 2.0 dict for one table from session state."""
    today = date.today().isoformat()

    # --- discovery / context info ---
    remote_meta = st.session_state.get("remote_context_metadata", {})
    title = str(remote_meta.get("title") or table_key)
    abstract = str(remote_meta.get("description") or "")

    # --- spatial extent ---
    spatial_fit_for_all = st.session_state.get("spatial_fit_for_all", {}).get(table_key, {})
    spatial_col_roles = {
        v for k, v in st.session_state.get("spatial_types", {}).get(table_key, {}).items()
        if k != "__fit_for_all__" and v
    }
    has_spatial = bool(spatial_col_roles) or bool(spatial_fit_for_all)

    raw_crs = spatial_fit_for_all.get("XY reference system", 4326)
    try:
        crs = int(raw_crs) if raw_crs else 4326
    except (ValueError, TypeError):
        crs = 4326

    bbox = [-180, -90, 180, 90]  # default world bbox
    bbox_raw = spatial_fit_for_all.get("BBOX")
    if bbox_raw:
        # 1. Explicit BBOX fit-for-all string
        try:
            parsed = [float(x) for x in str(bbox_raw).split(",")]
            if len(parsed) == 4:
                bbox = parsed
        except (ValueError, TypeError):
            pass
    else:
        # 2. Combine column data (min/max) with fit-for-all point values per axis.
        #    Column data takes priority; fit-for-all fills in any missing axis.
        _spatial_deepdive = st.session_state.get("spatial_deepdive", {}).get(table_key, {})
        _x_col = next((c for c, r in _spatial_deepdive.items() if r == "X" and c != "__fit_for_all__"), None)
        _y_col = next((c for c, r in _spatial_deepdive.items() if r == "Y" and c != "__fit_for_all__"), None)
        _full_df = st.session_state.get("tabular_data_dict", {}).get(table_key) if (_x_col or _y_col) else None

        # Resolve X axis
        _xmin, _xmax = None, None
        if _x_col and _full_df is not None and _x_col in _full_df.columns:
            try:
                _xs = pd.to_numeric(_full_df[_x_col], errors="coerce").dropna()
                if not _xs.empty:
                    _xmin, _xmax = float(_xs.min()), float(_xs.max())
            except (ValueError, TypeError):
                pass
        if _xmin is None and spatial_fit_for_all.get("X") is not None:
            try:
                _xmin = _xmax = float(spatial_fit_for_all["X"])
            except (ValueError, TypeError):
                pass

        # Resolve Y axis
        _ymin, _ymax = None, None
        if _y_col and _full_df is not None and _y_col in _full_df.columns:
            try:
                _ys = pd.to_numeric(_full_df[_y_col], errors="coerce").dropna()
                if not _ys.empty:
                    _ymin, _ymax = float(_ys.min()), float(_ys.max())
            except (ValueError, TypeError):
                pass
        if _ymin is None and spatial_fit_for_all.get("Y") is not None:
            try:
                _ymin = _ymax = float(spatial_fit_for_all["Y"])
            except (ValueError, TypeError):
                pass

        if _xmin is not None and _ymin is not None:
            bbox = [_xmin, _ymin, _xmax, _ymax]

    # --- temporal extent ---
    temporal_cols = (
        st.session_state.get("column_buckets", {})
        .get(table_key, {})
        .get("Temporal", [])
    )

    # --- file URL / distribution ---
    filename_dict = st.session_state.get("filename_dict", {})
    file_url = str(filename_dict.get(table_key, f"{_safe_filename_component(table_key)}.csv"))

    # #TODO: take keys from zenodo (?)
    # # --- observed property column names as keywords ---
    # obs_cols = (
    #     st.session_state.get("column_buckets", {})
    #     .get(table_key, {})
    #     .get("Observed Property", [])
    # )

    # --- content_info attributes from metadata_df ---
    attributes = []
    for _, row in metadata_df.iterrows():
        attr: dict = {"name": str(row.get("name", ""))}
        concept = str(row.get("concept") or row.get("name", "")).strip()
        description = str(row.get("description") or "").strip()
        usedProcedure = str(row.get("method_uri") or row.get("methode_uri") or row.get("method") or "").strip()
        inforamationRole = str(row.get("concept_role") or "").strip()

        if inforamationRole:
            attr["informationRole"] = inforamationRole
        if concept:
            attr["title"] = {"en": concept}
        if description:
            attr["abstract"] = {"en": description}
        if usedProcedure:
            attr["usedProcedure"] = usedProcedure
        raw_type = str(row.get("column_type") or "").lower().strip()

        # TODO: does this realy needs to be mapped?
        if raw_type:
            attr["type"] = _MCF_TYPE_MAP.get(raw_type, "string")
        unit = str(row.get("unit_uri") or row.get("unit") or "").strip()
        if unit:
            attr["units"] = unit
        unit_uri = str(row.get("concept_uri") or row.get("element_uri") or "").strip()
        if unit_uri:
            attr["url"] = unit_uri
        attributes.append(attr)

    # --- assemble MCF dict ---
    identification: dict = {
        "title": title,
        "abstract": abstract or "No description available.",
        "url": file_url,
        "status": "",
        "rights": "",
        "extents": {
            "spatial": [{"bbox": bbox, "crs": crs}],
        },
    }


    _tex = st.session_state.get("temporal_extent", {}).get(table_key, {})
    if temporal_cols or _tex.get("begin") or _tex.get("end"):
        identification["extents"]["temporal"] = [{"begin": _tex.get("begin") or "", "end": _tex.get("end") or ""}]

    # if obs_cols:
    #     identification["keywords"] = {
    #         "observed_properties": {
    #             "keywords": {"en": obs_cols},
    #             "keywords_type": "theme",
    #         }
    #     }

    # TODO: Detection
    spatial_section: dict = {"datatype": "textTable"}
    if has_spatial:
        spatial_section["geomtype"] = "point"

    mcf: dict = {
        "mcf": {"version": "2.0"},
        "metadata": {
            "identifier": str(uuid.uuid4()),
            "language": "en",
            "charset": "utf8",
            "hierarchylevel": "dataset",
            "dates": {"creation": today},
        },
        "spatial": spatial_section,
        "identification": identification,
        # "contact": {
        #     "pointOfContact": {
        #         "organization": "",
        #         "url": "",
        #         "individualname": "",
        #         "positionname": "",
        #         "phone": "",
        #         "fax": "",
        #         "address": "",
        #         "city": "",
        #         "administrativearea": "",
        #         "postalcode": "",
        #         "country": "",
        #         "email": "",
        #     }
        # },
        # "distribution": {
        #     _safe_filename_component(table_key, fallback="dataset"): {
        #         "url": file_url,
        #         "type": "WWW:LINK",
        #         "name": table_key,
        #         "description": title,
        #         "function": "download",
        #     }
        # },
        "content_info": {
            "type": "feature_catalogue",
            "attributes": attributes,
        },
    }
    return mcf


def _dot_safe_id(value: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9_]", "_", str(value or ""))
    return text or "table"


def _build_table_link_erd_dot(metadata_by_table: dict, relationships_summary_df: pd.DataFrame) -> str:
    """Build a Graphviz DOT diagram that visualizes table links in an ERD-like style."""
    lines = [
        "digraph ERD {",
        "  rankdir=LR;",
        "  graph [fontsize=10, fontname=Helvetica, labelloc=t, splines=polyline, nodesep=0.7, ranksep=1.0];",
        "  node [shape=record, fontsize=10, fontname=Helvetica, style=rounded];",
        "  edge [fontsize=9, fontname=Helvetica, color=\"#64748B\", fontcolor=\"#334155\", penwidth=0.8, arrowsize=0.8];",
    ]

    linked_columns_by_table: dict[str, set[str]] = {}
    if isinstance(relationships_summary_df, pd.DataFrame) and not relationships_summary_df.empty:
        edge_style_by_relation = {
            "one-to-one": {"arrowtail": "tee", "arrowhead": "tee"},
            "one-to-many": {"arrowtail": "tee", "arrowhead": "crow"},
            "many-to-one": {"arrowtail": "crow", "arrowhead": "tee"},
            "many-to-many": {"arrowtail": "crow", "arrowhead": "crow"},
        }

        for _, row in relationships_summary_df.iterrows():
            relation = str(row.get("relation", "")).strip()
            if relation == "not-linked":
                continue

            left_table = row.get("left_table")
            right_table = row.get("right_table")
            left_id = str(row.get("left_id") or "").strip()
            right_id = str(row.get("right_id") or "").strip()

            if left_table and left_id:
                linked_columns_by_table.setdefault(left_table, set()).add(left_id)
            if right_table and right_id:
                linked_columns_by_table.setdefault(right_table, set()).add(right_id)

    table_node_ids = {}
    for table_key, metadata_df in metadata_by_table.items():
        node_id = _dot_safe_id(table_key)
        while node_id in table_node_ids.values():
            node_id = f"{node_id}_x"
        table_node_ids[table_key] = node_id

        linked_cols = sorted(linked_columns_by_table.get(table_key, set()))
        max_cols = 4
        visible_cols = linked_cols[:max_cols]
        if len(linked_cols) > max_cols:
            visible_cols.append("...")

        col_block = "\\l".join(visible_cols) + ("\\l" if visible_cols else "")
        table_label = str(table_key).replace('"', '\\"')
        label = f"{{{table_label}|Linked keys\\l{col_block}}}" if col_block else f"{{{table_label}}}"
        lines.append(f'  "{node_id}" [label="{label}"];')

    if isinstance(relationships_summary_df, pd.DataFrame) and not relationships_summary_df.empty:
        for _, row in relationships_summary_df.iterrows():
            relation = str(row.get("relation", "")).strip()
            if relation == "not-linked":
                continue

            left_table = row.get("left_table")
            right_table = row.get("right_table")
            left_id = str(row.get("left_id") or "").strip()
            right_id = str(row.get("right_id") or "").strip()

            if left_table not in table_node_ids or right_table not in table_node_ids:
                continue

            cardinality = {
                "one-to-one": "1:1",
                "one-to-many": "1:N",
                "many-to-one": "N:1",
                "many-to-many": "N:N",
            }.get(relation, relation)

            edge_label = f"{left_id} -> {right_id} [{cardinality}]" if left_id and right_id else cardinality
            edge_label = edge_label.replace('"', '\\"')
            edge_style = edge_style_by_relation.get(relation, {"arrowtail": "none", "arrowhead": "normal"})

            lines.append(
                f'  "{table_node_ids[left_table]}" -> "{table_node_ids[right_table]}" '
                f'[dir=both, arrowtail={edge_style["arrowtail"]}, arrowhead={edge_style["arrowhead"]}, label="{edge_label}", labeldistance=1.2];'
            )

    lines.append("}")
    return "\n".join(lines)


def _is_preview_empty(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, float) and pd.isna(value):
        return True
    return False


def _prune_empty_preview_values(value):
    """Recursively remove null/empty values from preview payloads."""
    if isinstance(value, dict):
        pruned = {}
        for key, item in value.items():
            cleaned = _prune_empty_preview_values(item)
            if cleaned is None:
                continue
            if isinstance(cleaned, (dict, list, tuple, set)) and len(cleaned) == 0:
                continue
            pruned[key] = cleaned
        return pruned if pruned else None

    if isinstance(value, list):
        pruned = [item for item in (_prune_empty_preview_values(v) for v in value) if item is not None]
        return pruned if pruned else None

    if isinstance(value, tuple):
        pruned = tuple(item for item in (_prune_empty_preview_values(v) for v in value) if item is not None)
        return pruned if pruned else None

    if isinstance(value, set):
        pruned = {item for item in (_prune_empty_preview_values(v) for v in value) if item is not None}
        return pruned if pruned else None

    if _is_preview_empty(value):
        return None

    return value


def _is_meaningful_fit_value(value) -> bool:
    if value is None:
        return False
    if pd.isna(value):
        return False
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return False
        if stripped == "0":
            return False
        return True
    try:
        return float(value) != 0.0
    except (TypeError, ValueError):
        return True


def _build_fit_for_all_export_rows() -> list[dict]:
    """Collect fit-for-all temporal and spatial defaults for export as flat CSV rows."""
    rows: list[dict] = []
    column_buckets = st.session_state.get("column_buckets", {})
    temporal_deepdive = st.session_state.get("temporal_deepdive", {})
    temporal_precision = st.session_state.get("temporal_precision", {})
    spatial_deepdive = st.session_state.get("spatial_deepdive", {})
    temporal_precision_to_format = {
        "Year": "%Y",
        "Year-Month": "%Y-%m",
        "Date": "%Y-%m-%d",
        "DateTime (minute)": "%Y-%m-%dT%H:%M",
    }

    for table_key in column_buckets:
        temporal_fit_all = temporal_deepdive.get(table_key, {}).get("__fit_for_all__")
        if isinstance(temporal_fit_all, dict):
            for temporal_value, temporal_type in temporal_fit_all.items():
                if not _is_meaningful_fit_value(temporal_value):
                    continue
                rows.append({
                    "table": table_key,
                    "kind": "temporal",
                    "key": temporal_type,
                    "value": temporal_value,
                    "format": temporal_precision_to_format.get(
                        temporal_precision.get(table_key, {}).get("__fit_for_all__", ""),
                        temporal_precision.get(table_key, {}).get("__fit_for_all__", ""),
                    ),
                })

        spatial_fit_all = spatial_deepdive.get(table_key, {}).get("__fit_for_all__")
        if isinstance(spatial_fit_all, dict):
            for spatial_key, spatial_value in spatial_fit_all.items():
                if not _is_meaningful_fit_value(spatial_value):
                    continue
                rows.append({
                    "table": table_key,
                    "kind": "spatial",
                    "key": spatial_key,
                    "value": spatial_value,
                    "format": "",
                })

    return rows

# ==================== START UI ====================

# Check if metadata exists in session state
if meta_key not in st.session_state or not st.session_state[meta_key]:
    st.warning("⚠️ No metadata available. Please annotate your data first on the previous pages.")
    st.stop()

st.markdown("### Preview of Metadata")
meta_tabs = st.tabs(list(st.session_state[meta_key].keys()))
for tab, table_key in zip(meta_tabs, st.session_state[meta_key].keys()):
    with tab:
        metadata_df = st.session_state[meta_key][table_key]
        st.dataframe(metadata_df.loc[~parent_column_mask(metadata_df)], width='stretch')

        spatial_info_raw = st.session_state.get("spatial_deepdive", {}).get(table_key)
        temporal_info = st.session_state.get("temporal_deepdive", {}).get(table_key)
        spatial_info = _prune_empty_preview_values(spatial_info_raw)

        has_spatial = spatial_info is not None
        has_temporal = temporal_info is not None and (
            (isinstance(temporal_info, (dict, list, tuple, set, str)) and len(temporal_info) > 0)
            or (isinstance(temporal_info, pd.DataFrame) and not temporal_info.empty)
        )

        if has_spatial or has_temporal:
            c_1, c_2 = st.columns([1, 1])
            if has_temporal:
                c_1.dataframe(temporal_info)
            if has_spatial:
                c_2.json(spatial_info)


relationships_summary_df = st.session_state.get("table_relationships_summary_df", pd.DataFrame())
if not isinstance(relationships_summary_df, pd.DataFrame) or relationships_summary_df.empty:
    relationships_summary_df = build_relationship_summary_from_metadata(st.session_state.get(meta_key, {}))
    st.session_state["table_relationships_summary_df"] = relationships_summary_df.copy()
if isinstance(relationships_summary_df, pd.DataFrame) and not relationships_summary_df.empty:
    with st.expander("### Table Linking Summary ", expanded=False):
        erd_dot = _build_table_link_erd_dot(st.session_state[meta_key], relationships_summary_df)
        st.graphviz_chart(erd_dot, width='content')

# else:
#     st.info("No table-linking summary found yet. Configure links on the Linking Tables page to include them here.")

st.divider()
st.markdown("### Export Options")

# TODO; check usage and implementation for mulitpple tables
# Get the filename from session state if available
filename = st.session_state.get('uploaded_filename', 'data.csv')

# ==================== CSV EXPORT ====================
st.markdown("#### 1️⃣ CSV Export")
st.caption("All table metadata is combined in one CSV, identified by the table column.")

fit_for_all_rows = _build_fit_for_all_export_rows()
combined_metadata = build_combined_metadata_export(st.session_state[meta_key])
download_bytes(combined_metadata.to_csv(index=False).encode("utf-8"), "combined_metadata.csv", "text/csv")

if fit_for_all_rows:
    fit_for_all_df = pd.DataFrame(fit_for_all_rows)
    download_bytes(
        fit_for_all_df.to_csv(index=False).encode("utf-8"),
        "fit_for_all_temporal_spatial.csv",
        "text/csv",
    )
else:
    st.caption("No fit-for-all temporal or spatial defaults have been recorded yet.")

st.divider()

# ==================== TABLESCHEMA JSON ====================
st.markdown("#### 2️⃣ TableSchema JSON")
st.caption("Frictionless Data standard format - [Learn more](https://specs.frictionlessdata.io/table-schema/)")

if st.button("Generate TableSchema JSON", key="tableschema_button"):
    schema = {"fields": [], "primaryKey": None}
    for _, r in metadata_df.iterrows():
        f = {"name": r['name']}
        if r.get('column_type'):
            f['type'] = r['column_type']
        if r.get('description'):
            f['description'] = r['description']
        if r.get('unit'):
            f['unit'] = r['unit']
        if r.get('method'):
            f['method'] = r['method']
        if r.get('method_uri'):
            f['method_uri'] = r['method_uri']
        elif r.get('methode_uri'):
            f['method_uri'] = r['methode_uri']
        if r.get('concept'):
            f['title'] = r['concept_role']
        schema['fields'].append(f)
    
    st.json(schema, expanded=True)
    download_bytes(json.dumps(schema, indent=2).encode('utf-8'), 'tableschema.json', 'application/json')

st.divider()

# ==================== CSVW JSON ====================
st.markdown("#### 3️⃣ CSVW JSON")
st.caption("W3C CSV on the Web format - [Learn more](https://csvw.org/standards.html)")

_sosa_mode = st.checkbox(
    "Enhanced SOSA CSVW export",
    value=True,
    help=(
        "Generates SOSA-aligned virtual columns: each Observed Property column is encoded "
        "as a full `sosa:Observation → qudt:QuantityValue` sub-graph with unit, observed "
        "property URI, and procedure links — matching the soil-observation-data-encodings "
    ),
)

if _sosa_mode:
    # Derive a sensible default base URL from the first known file URL
    _fl = st.session_state.get("filename_dict", {})
    _default_base = re.sub(r"[^/\\]+$", "", str(next(iter(_fl.values()), ""))) if _fl else ""
    _base_url = st.text_input(
        "Base URL for resource identifiers",
        value=_default_base,
        placeholder="https://soilwise.eu/data",
        help=(
            "URI prefix for all Observation / FOI / QuantityValue nodes.  \n"
            "The source filename is retained in each table's identifier path.  \n"
            "Example: `https://soilwise.example.com/mydata/` and `file.csv` produce  \n"
            "`https://soilwise.example.com/mydata/file.csv/{ID}/{column}/QV`"
        ),
    )

if st.button("Generate CSVW JSON", key="csvw_button"):
    filename_dict = st.session_state.get("filename_dict", {})
    _rels = st.session_state.get("table_relationships_summary_df", pd.DataFrame())
    if not isinstance(_rels, pd.DataFrame) or _rels.empty:
        _rels = build_relationship_summary_from_metadata(st.session_state.get(meta_key, {}))
    _rels = _rels if isinstance(_rels, pd.DataFrame) and not _rels.empty else None
    if _sosa_mode:
        csvw_frame = build_csvw_from_app_metadata(
            metadata_by_table=st.session_state[meta_key],
            base_url=_base_url,
            filename_dict=filename_dict,
            # Coordinate roles and table-wide spatial defaults are not yet
            # persisted in the metadata dataframe.
            spatial_types=st.session_state.get("spatial_types", {}),
            spatial_fit_for_all=st.session_state.get("spatial_fit_for_all", {}),
            relationships=_rels.to_dict(orient="records") if _rels is not None else [],
        )
        out_filename = "_SoilWise_sosa.json"
    else:
        csvw_frame   = build_csvw_frame(
            metadata_by_table=st.session_state[meta_key],
            fallback_filename=filename,
            filename_dict=filename_dict,
            relationships_summary_df=_rels,
        )
        out_filename = "_SoilWise.json"

    st.session_state["last_csvw_export"] = {
        "content": csvw_frame,
        "filename": out_filename,
    }

last_csvw_export = st.session_state.get("last_csvw_export")
if isinstance(last_csvw_export, dict):
    st.json(last_csvw_export["content"])
    download_bytes(
        json.dumps(last_csvw_export["content"], indent=2).encode("utf-8"),
        last_csvw_export["filename"],
        "application/json",
    )

st.divider()

# ==================== RML AND YARRRML ====================
st.markdown("#### RML and YARRRML mappings")
st.caption(
    "Generate reusable mappings for all annotated tables. RDF export below can use RML or CSVW."
)
mapping_base_uri = st.text_input(
    "Base URI for mapping resource identifiers",
    value="https://soilwise.eu/data",
    key="mapping_base_uri",
)
st.caption(
    "Enter the CSV locations the mapping processor will read. Excel sheets and ZIP members "
    "must first be exported as separate CSV files."
)
mapping_sources = {}
for mapping_table in st.session_state[meta_key]:
    original_source = str(st.session_state.get("filename_dict", {}).get(mapping_table, ""))
    if urlsplit(original_source).path.lower().endswith(".csv"):
        default_source = original_source
    elif str(mapping_table).lower().endswith(".csv"):
        default_source = str(mapping_table)
    else:
        default_source = f"{_safe_filename_component(mapping_table, 'table')}.csv"
    mapping_sources[mapping_table] = st.text_input(
        f"CSV source for {mapping_table}",
        value=default_source,
        key=f"mapping_source_{mapping_table}",
    )

mapping_metadata = {
    table: frame.loc[~parent_column_mask(frame)].astype(object).where(
        pd.notna(frame.loc[~parent_column_mask(frame)]), None
    ).to_dict(orient="records")
    for table, frame in st.session_state[meta_key].items()
}
mapping_signature = json.dumps(
    [mapping_metadata, mapping_base_uri, mapping_sources], sort_keys=True, default=str
)
mapping_columns = st.columns(2)
for mapping_format, column in zip(("RML", "YARRRML"), mapping_columns):
    state_key = f"last_{mapping_format.lower()}_mapping_export"
    if column.button(f"Generate {mapping_format}", key=f"generate_{mapping_format.lower()}"):
        st.session_state.pop(state_key, None)
        try:
            st.write("#DEBUG")
            st.write(
                "Building RML with metadata:", mapping_metadata,
                "base URI:", mapping_base_uri,
                "sources:", mapping_sources
            )
            mapping_result = build_rml(
                mapping_metadata,
                base_uri=_validate_mapping_base_uri(mapping_base_uri),
                sources=mapping_sources,
            )
            mapping_text = mapping_result["rml"]
            if mapping_format == "YARRRML":
                mapping_text = to_yarrrml(mapping_text)
            st.session_state[state_key] = {
                "signature": mapping_signature,
                "content": mapping_text,
                "warnings": mapping_result["warnings"],
            }
        except Exception as error:
            st.error(f"Could not generate {mapping_format}: {error}")

    last_mapping_export = st.session_state.get(state_key)
    if isinstance(last_mapping_export, dict) and last_mapping_export["signature"] == mapping_signature:
        with column:
            for warning in last_mapping_export["warnings"]:
                message = f"{warning['field']}: {warning['message']}"
                if warning["severity"] == "WARN":
                    st.warning(message)
                else:
                    st.info(message)
            is_rml = mapping_format == "RML"
            download_bytes(
                last_mapping_export["content"].encode("utf-8"),
                "mapping.rml.ttl" if is_rml else "mapping.yarrrml.yml",
                "text/turtle" if is_rml else "application/yaml",
            )
            with st.expander(f"Preview {mapping_format} mapping"):
                st.code(last_mapping_export["content"], language="turtle" if is_rml else "yaml")

st.divider()

# ==================== RDF ====================
st.markdown("#### 4️⃣ RDF")
st.caption("Generate RDF data from your tables - [Learn more](https://www.w3.org/RDF/)")

tabular_data_dict = st.session_state.get("tabular_data_dict", {})
st.markdown("##### RDF from RML")
st.caption(
    "Runs RMLMapper on the full session tables using the mapping base URI above. "
    "The first run may download RMLMapper; Java is required."
)
run_rml_rdf = st.button("Generate RDF from RML", key="rml_rdf_button")
last_rml_rdf = st.session_state.get("last_rml_rdf_export")
if run_rml_rdf or isinstance(last_rml_rdf, dict):
    try:
        rml_rdf_signature = _rml_rdf_signature(mapping_signature, tabular_data_dict, mapping_metadata)
        if run_rml_rdf:
            st.session_state.pop("last_rml_rdf_export", None)
            last_rml_rdf = None
            with st.spinner("Generating RDF with RMLMapper..."):
                rdf_text, rml_warnings = generate_rdf_from_rml(
                    mapping_metadata,
                    tabular_data_dict,
                    _validate_mapping_base_uri(mapping_base_uri),
                )
            last_rml_rdf = {
                "signature": rml_rdf_signature,
                "content": rdf_text,
                "warnings": rml_warnings,
            }
            st.session_state["last_rml_rdf_export"] = last_rml_rdf

        if isinstance(last_rml_rdf, dict) and last_rml_rdf["signature"] == rml_rdf_signature:
            for warning in last_rml_rdf["warnings"]:
                message = f"{warning['field']}: {warning['message']}"
                if warning["severity"] == "WARN":
                    st.warning(message)
                else:
                    st.info(message)
            if not last_rml_rdf["content"].strip():
                st.warning("RMLMapper produced an empty RDF graph.")
            download_bytes(last_rml_rdf["content"].encode("utf-8"), "rml_output.ttl", "text/turtle")
            with st.expander("Preview RDF from RML"):
                st.code(last_rml_rdf["content"], language="turtle")
    except Exception as error:
        st.error(f"Could not generate RDF from RML: {error}")

st.markdown("##### RDF from CSVW")
_rdf_sosa_mode = st.checkbox(
    "Enhanced SOSA RDF export",
    value=True,
    key="rdf_sosa_mode",
    help=(
        "Generates RDF using the SOSA virtual-column CSVW as input, producing a full "
        "`sosa:Observation → qudt:QuantityValue` graph. "
        "Requires the same bucket assignments as the Enhanced SOSA CSVW export."
    ),
)

if _rdf_sosa_mode:
    _fl_rdf = st.session_state.get("filename_dict", {})
    _default_base_rdf = re.sub(r"[^/\\]+$", "", str(next(iter(_fl_rdf.values()), ""))) if _fl_rdf else ""
    _rdf_base_url = st.text_input(
        "Base URL for resource identifiers",
        value=_default_base_rdf,
        placeholder="https://example.org/dataset/",
        key="rdf_base_url",
        help=(
            "URI prefix used to construct Observation / FOI / QuantityValue node URIs.  "
            "Each table's source filename is included after this prefix. Same value as used "
            "in the Enhanced SOSA CSVW export above."
        ),
    )

rdf_table_sizes = {
    table_key: len(table_df)
    for table_key, table_df in tabular_data_dict.items()
    if isinstance(table_df, pd.DataFrame)
}

large_rdf_tables = {
    table_key: row_count
    for table_key, row_count in rdf_table_sizes.items()
    if row_count >= RDF_ROW_WARNING_THRESHOLD
}
has_large_rdf_tables = bool(large_rdf_tables)

if large_rdf_tables:
    large_tables_text = ", ".join(
        f"{table_key} ({row_count:,} rows)"
        for table_key, row_count in large_rdf_tables.items()
    )
    st.warning(
        "Large source tables detected. RDF generation will automatically use a limited dataset for speed. "
        f"Affected tables: {large_tables_text}."
    )

rdf_auto_col, rdf_force_col = st.columns(2)
run_auto_rdf = rdf_auto_col.button("Generate RDF", key="rdf_button")
if large_rdf_tables:
    run_force_full_rdf = rdf_force_col.button(
        "Generate RDF (full dataset)",
        key="rdf_button_force_full",
        help="Bypass automatic limiting and use full tables.",
    )
else:
    run_force_full_rdf = False

if run_auto_rdf or run_force_full_rdf:
    row_limit = None
    if run_auto_rdf and has_large_rdf_tables:
        row_limit = RDF_LIMITED_ROW_COUNT

    rdf_input_tables, _, rdf_missing_tables = _prepare_rdf_source_tables(
        metadata_by_table=st.session_state[meta_key],
        data_by_table=tabular_data_dict,
        row_limit=row_limit,
    )

    if rdf_missing_tables:
        st.info(
            "RDF export is missing source data for: "
            + ", ".join(map(str, rdf_missing_tables))
        )

    if row_limit is not None:
        st.caption(
            f"Generating RDF from at most {RDF_LIMITED_ROW_COUNT:,} rows per table for faster preview."
        )

    if _rdf_sosa_mode:
        rdf_filename_dict = st.session_state.get("filename_dict", {})
        rdf_relationships = st.session_state.get("table_relationships_summary_df", pd.DataFrame())
        if not isinstance(rdf_relationships, pd.DataFrame) or rdf_relationships.empty:
            rdf_relationships = build_relationship_summary_from_metadata(st.session_state[meta_key])

        # Use the same CSVW exporter as the CSVW JSON action. Each document is
        # made per table because its URL is replaced with a temporary local CSV
        # immediately before CSVW-to-RDF conversion.
        rdf_csvw_documents = {
            table_key: build_csvw_from_app_metadata(
                metadata_by_table={table_key: metadata_df},
                base_url=_rdf_base_url,
                filename_dict=rdf_filename_dict,
                spatial_types=st.session_state.get("spatial_types", {}),
                spatial_fit_for_all=st.session_state.get("spatial_fit_for_all", {}),
                relationships=(
                    rdf_relationships.to_dict(orient="records")
                    if isinstance(rdf_relationships, pd.DataFrame)
                    else []
                ),
            )
            for table_key, metadata_df in st.session_state[meta_key].items()
        }
        rdf_csvw_documents # DEBUG
        rdf_payloads, rdf_errors = _generate_rdf_payloads_sosa(
            metadata_by_table=st.session_state[meta_key],
            data_by_table=rdf_input_tables,
            csvw_documents_by_table=rdf_csvw_documents,
        )
        if rdf_payloads:
            try:
                harmonised_payload, relation_count, unresolved_count = _build_harmonised_rdf_payload(
                    rdf_payloads=rdf_payloads,
                    data_by_table=rdf_input_tables,
                    csvw_documents_by_table=rdf_csvw_documents,
                )
                rdf_payloads["_SoilWise_sosa.ttl"] = harmonised_payload
                st.caption(f"Harmonised RDF includes {relation_count} foreign-key relation(s).")
                if unresolved_count:
                    st.warning(
                        f"{unresolved_count} foreign-key value(s) could not be linked because no "
                        "matching exported target row was found."
                    )
            except Exception as error:
                rdf_errors.append(f"harmonised RDF: {error}")
        zip_filename = "metadata_rdf_sosa_exports.zip"
    else:
        rdf_payloads, rdf_errors = _generate_rdf_payloads(
            metadata_by_table=st.session_state[meta_key],
            data_by_table=rdf_input_tables,
        )
        zip_filename = "metadata_rdf_exports.zip"

    st.session_state["last_rdf_export"] = {
        "payloads": rdf_payloads,
        "errors": rdf_errors,
        "zip_filename": zip_filename,
    }

last_rdf_export = st.session_state.get("last_rdf_export")
if isinstance(last_rdf_export, dict):
    rdf_payloads = last_rdf_export["payloads"]
    rdf_errors = last_rdf_export["errors"]
    zip_filename = last_rdf_export["zip_filename"]

    if rdf_errors:
        st.error(
            "Failed to generate RDF for:\n\n"
            + "\n".join(f"- {err}" for err in rdf_errors)
        )

    if not rdf_payloads:
        st.warning("No RDF output generated.")
    elif len(rdf_payloads) > 1:
        column_zip, column_individual = st.columns([2, 5])
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, mode='w', compression=zipfile.ZIP_DEFLATED) as zf:
            for export_filename, export_bytes in rdf_payloads.items():
                zf.writestr(export_filename, export_bytes)

        with column_zip:
            download_bytes(zip_buf.getvalue(), zip_filename, 'application/zip')

        with column_individual:
            with st.expander("Preview and download individual RDF files", expanded=False):
                for export_filename, export_bytes in rdf_payloads.items():
                    download_bytes(export_bytes, export_filename, 'text/turtle')
                for export_filename, export_bytes in rdf_payloads.items():
                    st.markdown(f"**{export_filename}**")
                    st.code(export_bytes.decode("utf-8"), language="turtle")
    else:
        for export_filename, export_bytes in rdf_payloads.items():
            st.code(export_bytes.decode("utf-8"), language="turtle")
            download_bytes(export_bytes, export_filename, 'text/turtle')


st.divider()

# ==================== MCF YAML EXPORT ====================
st.markdown("#### 5️⃣ MCF YAML")
st.caption(
    "pygeometa Metadata Control File format - "
    "[Learn more](https://geopython.github.io/pygeometa/reference/mcf/)"
)

if st.button("Generate MCF YAML", key="mcf_button"):
    mcf_payloads = {}
    mcf_errors = []
    for table_key, tbl_metadata_df in st.session_state[meta_key].items():
        safe_key = _safe_filename_component(table_key, fallback="table")
        try:
            mcf_dict = _build_mcf_dict(table_key, tbl_metadata_df)
            mcf_yaml = yaml.dump(
                mcf_dict,
                allow_unicode=True,
                default_flow_style=False,
                sort_keys=False,
            )
            mcf_payloads[f"{safe_key}.mcf.yml"] = mcf_yaml.encode("utf-8")
        except Exception as e:
            mcf_errors.append(f"{table_key}: {e}")

    if mcf_errors:
        st.error("Failed to generate MCF for:\n\n" + "\n".join(f"- {err}" for err in mcf_errors))

    if not mcf_payloads:
        st.warning("No MCF output generated.")
    elif len(mcf_payloads) > 1:
        column_zip, column_individual = st.columns([2, 5])
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for export_filename, export_bytes in mcf_payloads.items():
                zf.writestr(export_filename, export_bytes)
        with column_zip:
            download_bytes(zip_buf.getvalue(), "metadata_mcf_exports.zip", "application/zip")
        with column_individual:
            with st.expander("Download individual MCF files", expanded=False):
                for export_filename, export_bytes in mcf_payloads.items():
                    download_bytes(export_bytes, export_filename, "text/yaml")
        # Preview first table
        first_key = next(iter(mcf_payloads))
        st.code(mcf_payloads[first_key].decode("utf-8"), language="yaml")
    else:
        for export_filename, export_bytes in mcf_payloads.items():
            st.code(export_bytes.decode("utf-8"), language="yaml")
            download_bytes(export_bytes, export_filename, "text/yaml")


st.markdown("### 💡 Tips")
st.info("""
- **CSV**: Best for sharing with colleagues or importing into spreadsheet applications
- **TableSchema**: Use when sharing data that follows Frictionless Data standards
- **CSVW**: Ideal for semantic web and linked data applications
- **RML / YARRRML**: Reusable mappings for transforming CSV data into RDF
- **RDF**: Export your table data as Turtle using RML or CSVW
- **MCF YAML**: pygeometa Metadata Control File for ISO 19115 / OGC metadata catalogues

All formats preserve your metadata annotations and are ready for FAIR data publication.
""")


