import json
import os
import re
from typing import Any, Dict, Sequence

import pandas as pd

from csvwlib.utils.NumericUtils import NumericUtils
from csvwlib.utils.datatypeutils import is_compatible_with_datatype

import streamlit as st


METADATA_EXPORT_FILENAME_SUFFIX = "_metadata.csv"


LEGACY_COLUMN_RENAMES = {
    "datatype": "column_type",
    "dateTime format": "column_format",
    "element_uri": "concept_uri",
}


METADATA_COLUMN_ORDER = [
    "name",
    "column_type",
    "column_format",
    "derived_from",
    "group_index",
    "fk_target",
    "association_internal",
    "concept_role",
    "concept",
    "concept_uri",
    "unit_symbol",
    "unit_uri",
    "quantity_kind_uri",
    "method",
    "method_uri",
    "description",
    "codespace",
]




def safe_filename_component(value: str, fallback: str = "export") -> str:
    """Normalize arbitrary text into a filesystem-safe filename component."""
    text = str(value) if value is not None else ""
    # Windows-invalid filename chars: <>:"/\\|?* plus control chars.
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text)
    text = text.strip().strip(".")
    return text or fallback


def build_metadata_export_filename(table_key: str, fallback: str = "table") -> str:
    """Build canonical metadata export filename for a table key."""
    return f"{safe_filename_component(table_key, fallback=fallback)}{METADATA_EXPORT_FILENAME_SUFFIX}"


def build_combined_metadata_export(metadata_by_table: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Combine table metadata for CSV export."""
    frames = []
    for table_key, metadata in metadata_by_table.items():
        frame = metadata.loc[~parent_column_mask(metadata)].drop(columns=["primary_key"], errors="ignore").copy()
        frame.insert(0, "table", table_key)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False)


def build_filename_match_tokens(value: str) -> set[str]:
    """Build normalized filename tokens used for table/metadata matching."""
    raw = str(value or "").strip()
    base = os.path.basename(raw)
    variants = {raw, base}
    tokens: set[str] = set()

    for variant in variants:
        candidate = str(variant or "").strip().lower()
        if not candidate:
            continue

        tokens.add(candidate)

        if candidate.endswith(METADATA_EXPORT_FILENAME_SUFFIX):
            candidate = candidate[: -len(METADATA_EXPORT_FILENAME_SUFFIX)]
            if candidate:
                tokens.add(candidate)

        if candidate.endswith(".csv"):
            stem = candidate[:-4]
            if stem:
                tokens.add(stem)

        safe_candidate = safe_filename_component(candidate, fallback="").lower()
        if safe_candidate:
            tokens.add(safe_candidate)

    return tokens


def parent_column_mask(df: pd.DataFrame) -> pd.Series:
    if "derived_from" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["derived_from"].fillna("").astype(str).str.strip().eq("<self>")


def _reorder_metadata_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Apply a stable canonical column order for metadata tables.

    Known metadata columns are ordered first; any extra columns are preserved
    in their existing order after the canonical set.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        return df

    ordered_existing = [col for col in METADATA_COLUMN_ORDER if col in df.columns]
    remaining = [col for col in df.columns if col not in ordered_existing]
    return df[ordered_existing + remaining]


def _ensure_arrow_safe_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all object-dtype columns are safe for Arrow serialization.
    
    Arrow infers types from column contents. Empty string columns without explicit
    dtype can be misinterpreted as boolean or other types. This function ensures
    all string-like columns have explicit 'object' dtype.
    """
    result = df.copy()
    for col in result.columns:
        if result[col].dtype == "object":
            # Already object dtype; ensure it's not misinterpreted
            # by converting to string if it contains only nulls/empty strings
            if result[col].isna().all() or (result[col].astype(str).str.strip() == "").all():
                result[col] = result[col].astype("object")
        elif result[col].dtype == "bool" and result[col].isna().any():
            # Boolean columns with NaN should be object dtype
            result[col] = result[col].astype("object")
    return result


def normalize_metadata_columns(metadata_dict: Dict) -> Dict:
    """Migrate legacy metadata column names to the current storage schema.

    Legacy migration is only applied when legacy columns are detected.
    """
    if not isinstance(metadata_dict, dict):
        return metadata_dict

    normalized = metadata_dict.copy()
    for table_key, table_df in normalized.items():
        if not isinstance(table_df, pd.DataFrame):
            continue

        md = table_df.copy()
        for col in ["fk_target", "association_internal", "codespace"]:
            if col not in md.columns:
                md[col] = pd.Series([""] * len(md), dtype="object", index=md.index)
        md["association_internal"] = md["association_internal"].fillna("").astype(str)

        legacy_codelist_columns = ["codelist_annotation_mode", "codelist_annotation", "codelist_uri", "codelist_details"]
        if any(col in md.columns for col in legacy_codelist_columns):
            def legacy_codespace(row: pd.Series) -> str:
                existing = row.get("codespace")
                if pd.notna(existing) and str(existing).strip():
                    return str(existing).strip()
                mode = row.get("codelist_annotation_mode")
                mode = str(mode).strip().lower() if pd.notna(mode) else ""
                annotation = row.get("codelist_annotation")
                annotation = str(annotation).strip().lower() if pd.notna(annotation) else ""
                uri = row.get("codelist_uri")
                uri = str(uri).strip() if pd.notna(uri) else ""
                details = row.get("codelist_details")
                details = str(details).strip() if pd.notna(details) else ""
                if mode == "items" or annotation == "per value":
                    return details
                if mode == "uri" or annotation == "whole codelist uri":
                    return uri or details
                return uri or details

            if not md.empty:
                md["codespace"] = md.apply(legacy_codespace, axis=1)
            md = md.drop(columns=legacy_codelist_columns, errors="ignore")

        has_legacy_columns = any(col in md.columns for col in LEGACY_COLUMN_RENAMES)
        if has_legacy_columns:
            for old_col, new_col in LEGACY_COLUMN_RENAMES.items():
                if old_col not in md.columns:
                    continue
                if new_col in md.columns:
                    needs_fill = md[new_col].isna() | (md[new_col].astype(str).str.strip() == "")
                    md.loc[needs_fill, new_col] = md.loc[needs_fill, old_col]
                    md = md.drop(columns=[old_col])
                else:
                    md = md.rename(columns={old_col: new_col})

            # Swap element/concept only when migrating from legacy shape.
            if "element" in md.columns and "concept" in md.columns:
                old_element = md["element"].copy()
                old_concept = md["concept"].copy()
                md["concept_role"] = old_concept
                md["concept"] = old_element
            elif "element" in md.columns and "concept" not in md.columns:
                md["concept"] = md["element"]
                md["concept_role"] = pd.Series([""] * len(md), dtype="object", index=md.index)
            elif "concept" in md.columns and "element" not in md.columns:
                md["concept_role"] = md["concept"]
                md["concept"] = pd.Series([""] * len(md), dtype="object", index=md.index)

        if "group_index" in md.columns:
            md["group_index"] = md["group_index"].fillna("").astype(str)

        md = _reorder_metadata_columns(md)
        # Ensure all columns have Arrow-safe dtypes before storing
        md = _ensure_arrow_safe_dtypes(md)

        normalized[table_key] = md

    return normalized


def format_fk_target(table_id: str, column_id: str) -> str:
    """Format a foreign-key pointer as tableID.columnID."""
    if table_id is None or column_id is None:
        return ""
    table_text = str(table_id).strip()
    column_text = str(column_id).strip()
    if not table_text or not column_text:
        return ""
    return f"{table_text}.{column_text}"


def parse_fk_targets(value) -> list[str]:
    """Split a metadata fk_target field into a list of target pointers."""
    if value is None or pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []

    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except (TypeError, ValueError):
            return []

    return [text] if text else []


def apply_data_editor_updates(base_df: pd.DataFrame, edited_df: pd.DataFrame, update_columns: Sequence[str]) -> pd.DataFrame:
    """Apply data-editor edits back to the saved metadata frame by row order, not by index label.

    Streamlit reindexes `st.data_editor` output from 0..n-1 even when the source dataframe
    had a different index. Using the editor's index labels to update the original frame can
    therefore lag by one edit and appear "stale". Matching rows by position keeps the widget
    and saved state in sync.
    """
    if not isinstance(base_df, pd.DataFrame) or not isinstance(edited_df, pd.DataFrame):
        return base_df

    updated = base_df.copy()
    if updated.empty and edited_df.empty:
        return updated

    row_count = len(updated)
    if len(edited_df) != row_count:
        editor_rows = edited_df.reset_index(drop=True)
        if len(editor_rows) < row_count:
            filler = pd.DataFrame({col: [""] * (row_count - len(editor_rows)) for col in editor_rows.columns})
            editor_rows = pd.concat([editor_rows, filler], ignore_index=True)
        else:
            editor_rows = editor_rows.iloc[:row_count].reset_index(drop=True)
    else:
        editor_rows = edited_df.reset_index(drop=True)

    for column in update_columns:
        if column not in editor_rows.columns:
            continue
        updated[column] = editor_rows[column].to_numpy()

    return updated


def merge_fk_targets(current_value, new_target: str) -> str:
    """Append a foreign-key pointer without duplicating entries.

    Single values remain a plain pointer string for readability, while multiple values
    are encoded as a JSON array to keep CSV output safe and unambiguous.
    """
    incoming = [*parse_fk_targets(current_value), *parse_fk_targets(new_target)]
    seen = set()
    merged = []
    for item in incoming:
        normalized = str(item).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        merged.append(normalized)

    if not merged:
        return ""
    if len(merged) == 1:
        return merged[0]
    return json.dumps(merged, ensure_ascii=False)


def sync_relationships_to_metadata(metadata_dict: Dict, relationship_records: list[dict]) -> Dict:
    """Persist linking information on the metadata row that owns the local foreign key.

    The referencing table keeps the pointer on the actual FK column row, formatted as
    `tableID.columnID`. When one column references multiple external columns, values are
    stored as a JSON array so the metadata stays in the same dataframe without CSV
    delimiter collisions.

    The current relationship declarations are the source of truth. Existing fk_target
    values are cleared before the active declarations are written, so changing the
    selected local column cannot leave an obsolete pointer in metadata.
    """
    if not isinstance(metadata_dict, dict):
        return metadata_dict

    synced = metadata_dict.copy()
    desired_targets: dict[str, dict[str, list[str]]] = {}

    for record in relationship_records or []:
        if not isinstance(record, dict):
            continue

        left_table = str(record.get("left_table") or "").strip()
        relation = record.get("relation")
        left_id = str(record.get("left_id") or record.get("last_left_id") or "").strip()
        right_table = str(record.get("right_table") or "").strip()
        right_id = str(record.get("right_id") or record.get("last_right_id") or "").strip()

        if not left_table:
            continue

        if relation == "not-linked":
            continue

        if not left_id or not right_table or not right_id:
            continue

        target_value = format_fk_target(right_table, right_id)
        if not target_value:
            continue

        desired_targets.setdefault(left_table, {}).setdefault(left_id, []).append(target_value)

    for table_key, table_df in synced.items():
        if not isinstance(table_df, pd.DataFrame):
            continue

        if "name" not in table_df.columns:
            continue

        table_df = table_df.copy()
        if "fk_target" not in table_df.columns:
            table_df["fk_target"] = pd.Series([""] * len(table_df), dtype="object", index=table_df.index)
        else:
            table_df["fk_target"] = pd.Series([""] * len(table_df), dtype="object", index=table_df.index)

        for idx, row in table_df.iterrows():
            column_name = str(row.get("name") or "").strip()
            if not column_name:
                continue

            target_values = desired_targets.get(table_key, {}).get(column_name, [])
            deduped: list[str] = []
            seen: set[str] = set()
            for target in target_values:
                normalized = str(target).strip()
                if not normalized or normalized in seen:
                    continue
                seen.add(normalized)
                deduped.append(normalized)

            if not deduped:
                continue

            table_df.at[idx, "fk_target"] = (
                deduped[0]
                if len(deduped) == 1
                else json.dumps(deduped, ensure_ascii=False)
            )

        synced[table_key] = table_df

    return synced


def build_relationship_summary_from_metadata(metadata_dict: Dict) -> pd.DataFrame:
    """Reconstruct the table-linking summary from metadata fk_target pointers.

    This keeps the metadata dataframe as the source of truth while still exposing a
    tabular relationship summary for older code paths and UI export consumers.
    """
    rows = []
    if not isinstance(metadata_dict, dict):
        return pd.DataFrame(rows)

    for table_key, table_df in metadata_dict.items():
        if not isinstance(table_df, pd.DataFrame):
            continue
        if "name" not in table_df.columns or "fk_target" not in table_df.columns:
            continue

        for _, row in table_df.iterrows():
            column_name = str(row.get("name") or "").strip()
            if not column_name:
                continue
            for target in parse_fk_targets(row.get("fk_target")):
                if "." not in target:
                    continue
                target_table, target_column = target.split(".", 1)
                rows.append(
                    {
                        "left_table": table_key,
                        "right_table": target_table.strip(),
                        "relation": "many-to-one",
                        "left_id": column_name,
                        "right_id": target_column.strip(),
                    }
                )

    return pd.DataFrame(rows)


def _normalize_regex_pattern(value: Any) -> str:
    """Accept plain regex strings and common Python-style raw-string wrappers."""
    if value is None:
        return ""

    text = str(value).strip()
    if not text:
        return ""

    if text[:2].lower() == "r" and len(text) >= 3 and text[1] in {'"', "'"} and text[-1] == text[1]:
        text = text[2:-1]
    elif len(text) >= 2 and text[0] in {'"', "'"} and text[-1] == text[0]:
        text = text[1:-1]

    return text.strip()


DATE_LIKE_COLUMN_TYPES = {
    "date",
    "datetime",
    "dateTime",
    "datetimeStamp",
    "dateTimeStamp",
    "time",
    "duration",
    "daytimeduration",
    "dayTimeDuration",
    "yearmonthduration",
    "yearMonthDuration",
    "gday",
    "gDay",
    "gmonth",
    "gMonth",
    "gmonthday",
    "gMonthDay",
    "gyear",
    "gYear",
    "gyearmonth",
    "gYearMonth",
}


def should_validate_regex_for_column_type(column_type: Any) -> bool:
    """Regex is only a fit for non-temporal, plain-text patterns."""
    normalized = str(column_type or "").strip().lower()
    if not normalized:
        return True

    if normalized in DATE_LIKE_COLUMN_TYPES:
        return False

    temporal_tokens = ("date", "time", "duration", "year", "month", "day")
    if any(token in normalized for token in temporal_tokens):
        return False

    return True


def is_regex_pattern(value: Any) -> bool:
    """Return True when a value is a valid regex pattern."""
    pattern = _normalize_regex_pattern(value)

    if not pattern:
        return False

    try:
        re.compile(pattern)
    except re.error:
        return False
    return True


def infer_csvw_datatype_from_values(values: Sequence[Any], sample_size: int = 200) -> str:
    """Infer the same CSVW datatype used for ordinary metadata columns."""
    series = pd.Series([str(value).strip() for value in list(values)[:sample_size] if str(value).strip()])
    if series.empty:
        return "string"

    counts = {"integer": 0, "float": 0, "dateTime": 0, "date": 0, "time": 0, "boolean": 0, "json": 0}
    string_values: list[str] = []
    total = 0

    for val in series:
        if val == "":
            continue
        total += 1

        v = val.replace(",", ".")
        if NumericUtils.is_numeric(v):
            try:
                f = float(v)
                counts["integer" if f == int(f) else "float"] += 1
            except (ValueError, OverflowError):
                counts["float"] += 1
            continue

        if is_compatible_with_datatype(val, "boolean") and val.lower() in {"true", "false", "1", "0"}:
            counts["boolean"] += 1
            continue

        if val.strip().startswith(("{", "[")):
            try:
                json.loads(val)
                counts["json"] += 1
                continue
            except (TypeError, ValueError):
                pass

        if any(sep in val for sep in ["/", "-", ".", ":"]):
            try:
                parsed = pd.to_datetime(val)
                if parsed.hour != 0 or parsed.minute != 0 or parsed.second != 0:
                    counts["dateTime"] += 1
                else:
                    counts["date"] += 1
                continue
            except Exception:
                pass

            try:
                pd.to_datetime(val, format="%H:%M:%S")
                counts["time"] += 1
                continue
            except Exception:
                pass

        string_values.append(val)

    if total == 0:
        return "string"

    threshold = 0.8
    for dt in ("integer", "float", "boolean", "dateTime", "date", "time", "json"):
        if counts[dt] / total >= threshold:
            if dt == "integer" and counts["float"] > 0:
                return "float"
            return dt

    if len(string_values) / total >= threshold and len(set(string_values)) <= max(20, len(string_values) * 0.7):
        return "codelist"
    return "string"


def apply_regex_extraction(
    metadata_df: pd.DataFrame,
    source_column_name: str,
    regex_pattern: str,
    source_data_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply regex extraction: mark parent column, add virtual columns to metadata.
    
    Args:
        metadata_df: Current metadata DataFrame
        source_column_name: Name of column to extract from
        regex_pattern: Full regex pattern with capture groups
        source_data_df: Original data DataFrame (to materialize extracted columns)
    
    Returns:
        (updated_metadata_df, updated_data_df) with:
        - Parent row marked with derived_from="<self>" to identify it as parent
        - Virtual column rows inserted with derived_from=source_column_name
        - Data columns materialized in source_data_df
    """
    # Validate regex and get groups
    try:
        compiled = re.compile(regex_pattern)
    except re.error:
        return metadata_df.copy(), source_data_df.copy()
    
    if compiled.groups == 0:
        return metadata_df.copy(), source_data_df.copy()
    
    # Build virtual column metadata rows
    virtual_rows = build_regex_group_metadata_rows(
        regex_pattern,
        source_column_name,
        base_row={col: "" for col in metadata_df.columns},
        source_values=source_data_df[source_column_name].dropna().astype(str).tolist(),
    )
    
    if not virtual_rows:
        return metadata_df.copy(), source_data_df.copy()
    
    result_metadata = metadata_df.copy()
    
    # Build a map of existing virtual columns to preserve user edits
    existing_virtual_map = {}
    existing_virtual = result_metadata[
        result_metadata["derived_from"].fillna("").astype(str).str.strip() == source_column_name
    ]
    for _, row in existing_virtual.iterrows():
        existing_virtual_map[row["name"]] = row.to_dict()
    
    # If virtual columns already exist, remove them before adding new ones
    if not existing_virtual.empty:
        result_metadata = result_metadata[
            result_metadata["derived_from"].fillna("").astype(str).str.strip() != source_column_name
        ].copy()
    
    # Mark the parent row with derived_from="<self>" to identify it as a parent column
    parent_mask = result_metadata["name"] == source_column_name
    if parent_mask.any():
        result_metadata.loc[parent_mask, "derived_from"] = f"<self>"
    
    # Update virtual rows: add provenance columns and isolated patterns
    for idx, row in enumerate(virtual_rows):
        group_idx = idx + 1
        col_name = row["name"]
        row["derived_from"] = source_column_name  # Points to parent column name
        row["group_index"] = str(group_idx)
        # Create pattern that isolates this specific capture group
        row["column_format"] = _isolate_capture_group(regex_pattern, group_idx)
        
        # Preserve the datatype if this virtual column existed before.
        if col_name in existing_virtual_map:
            existing_row = existing_virtual_map[col_name]
            if existing_row.get("column_type", "").strip():
                row["column_type"] = existing_row["column_type"]
    
    # Add virtual column rows
    virtual_df = pd.DataFrame(virtual_rows)
    result_metadata = pd.concat([result_metadata, virtual_df], ignore_index=True)
    result_metadata["group_index"] = result_metadata["group_index"].fillna("").astype(str)
    
    # Materialize extracted data in source_data_df
    obsolete_columns = set(existing_virtual_map) - {row["name"] for row in virtual_rows}
    result_data = source_data_df.drop(columns=list(obsolete_columns), errors="ignore").copy()
    for row in virtual_rows:
        col_name = row["name"]
        # Use the isolated pattern to extract just this group
        isolated_pattern = row["column_format"]
        result_data[col_name] = _extract_column_via_regex(
            result_data[source_column_name],
            isolated_pattern,
            1  # Always extract group 1 from the isolated pattern
        )
    
    return result_metadata, result_data


def _isolate_capture_group(full_pattern: str, group_index: int) -> str:
    r"""Convert full pattern to isolate single capture group.
    
    Example:
        ^(\d{4})-(\d{2})-(\d{2})$ with group_index=1 → ^(\d{4})-(?:\d{2})-(?:\d{2})$
    """
    # Transform the pattern to isolate a specific capture group
    # by converting all OTHER capture groups to non-capturing groups
    cleaned = _normalize_regex_pattern(full_pattern)
    if not cleaned:
        return full_pattern
    
    try:
        regex = re.compile(cleaned)
    except re.error:
        return full_pattern
    
    # Validate group_index is in range
    if group_index < 1 or group_index > regex.groups:
        return full_pattern
    
    # Walk through pattern and replace capture groups
    result = []
    i = 0
    capture_group_count = 0
    
    while i < len(cleaned):
        char = cleaned[i]
        
        # Handle escaped characters
        if char == '\\' and i + 1 < len(cleaned):
            result.append(char)
            result.append(cleaned[i + 1])
            i += 2
            continue
        
        # Handle character classes [...]
        if char == '[':
            result.append(char)
            i += 1
            # Find closing ]
            while i < len(cleaned):
                result.append(cleaned[i])
                if cleaned[i] == ']' and (i == 0 or cleaned[i-1] != '\\'):
                    i += 1
                    break
                i += 1
            continue
        
        # Handle capture/non-capture groups
        if char == '(' and (i == 0 or cleaned[i-1] != '\\'):
            # Check if it's a non-capturing group (?:...)
            if i + 1 < len(cleaned) and cleaned[i+1] == '?':
                # Non-capturing group, keep as-is
                result.append(char)
                i += 1
                continue
            
            # It's a capturing group
            capture_group_count += 1
            
            if capture_group_count == group_index:
                # Keep this group as-is (capturing)
                result.append(char)
            else:
                # Convert to non-capturing group: (... → (?:...
                result.append('(')
                result.append('?')
                result.append(':')
            
            i += 1
            continue
        
        result.append(char)
        i += 1
    
    return ''.join(result)


def _extract_column_via_regex(series: pd.Series, pattern: str, group_index: int = 1) -> pd.Series:
    """Extract specific capture group from regex pattern and return as Series."""
    try:
        compiled = re.compile(pattern)
    except re.error:
        return pd.Series([None] * len(series), index=series.index)
    
    # Check if the requested group exists
    if compiled.groups < group_index:
        return pd.Series([None] * len(series), index=series.index)
    
    result = []
    for value in series:
        if pd.isna(value):
            result.append(None)
            continue
        text = str(value).strip()
        match = compiled.fullmatch(text)
        if match is None:
            result.append(None)
            continue
        # Extract the specified capture group
        try:
            result.append(match.group(group_index))
        except (IndexError, AttributeError):
            result.append(None)
    
    return pd.Series(result, index=series.index)


def build_regex_group_metadata_rows(
    pattern: Any,
    source_column_name: str,
    base_row: dict[str, Any] | None = None,
    source_values: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """Create metadata rows for a regex capture-group split.

    Each group gets an artificial name in the form ``original_column.$1`` so it can
    be treated as a real derived column and assigned its own datatype/format.
    """
    cleaned = _normalize_regex_pattern(pattern)
    if not cleaned:
        return []

    try:
        regex = re.compile(cleaned)
    except re.error:
        return []

    if regex.groups == 0:
        return []

    base = dict(base_row or {})
    rows: list[dict[str, Any]] = []
    extracted_values: dict[int, list[str]] = {idx: [] for idx in range(1, regex.groups + 1)}

    if source_values is not None:
        for value in source_values:
            text = str(value).strip()
            if not text:
                continue
            match = regex.fullmatch(text)
            if match is None:
                continue
            for idx in range(1, regex.groups + 1):
                group_value = match.group(idx)
                if group_value is not None:
                    extracted_values[idx].append(group_value)

    for idx in range(1, regex.groups + 1):
        row = {**base}
        row["name"] = f"{str(source_column_name).strip()}.${idx}"
        values = extracted_values.get(idx, [])
        row["column_type"] = infer_csvw_datatype_from_values(values) if values else ""
        row["column_format"] = _isolate_capture_group(pattern, idx)
        rows.append(row)

    return rows


def evaluate_regex_format(
    pattern: Any,
    samples: Sequence[Any] | None = None,
    sample_limit: int = 25,
) -> dict[str, Any]:
    """Validate a regex and report how it matches representative values.

    Returns a structured result that can be displayed as UI feedback without
    depending on a Streamlit session.
    """
    cleaned = _normalize_regex_pattern(pattern)
    if not cleaned:
        return {
            "valid": False,
            "message": "No regex pattern supplied.",
            "matched": 0,
            "failed": 0,
            "coverage": 0.0,
            "groups": [],
        }

    try:
        regex = re.compile(cleaned)
    except re.error as exc:
        return {
            "valid": False,
            "message": f"Invalid regex: {exc}",
            "matched": 0,
            "failed": 0,
            "coverage": 0.0,
            "groups": [],
        }

    if samples is None:
        return {
            "valid": True,
            "message": "Regex is valid.",
            "matched": 0,
            "failed": 0,
            "coverage": 1.0,
            "groups": [],
        }

    sample_values = [str(item).strip() for item in list(samples)[:sample_limit] if str(item).strip()]

    matched = 0
    failed = 0
    groups: list[list[str]] = []

    for value in sample_values:
        match = regex.fullmatch(value)
        if match is None:
            failed += 1
            continue

        matched += 1
        groups.append([match.group(index) for index in range(1, regex.groups + 1)])

    total = matched + failed
    return {
        "valid": True,
        "message": (
            "Regex is valid and matches the sampled values."
            if total
            else "Regex is valid, but no sample values were checked."
        ),
        "matched": matched,
        "failed": failed,
        "coverage": (matched / total) if total else 1.0,
        "groups": groups,
    }


def _merge_metadata_rows(
    metadata_df: pd.DataFrame,
    current_meta: pd.DataFrame,
    overwrite: str,
) -> pd.DataFrame:
    md = current_meta.copy()
    for _, row in metadata_df.iterrows():
        name = row.get("name")
        if name not in md["name"].values:
            continue

        idx = md.index[md["name"] == name][0]
        
        for col in md.columns:
            # Ensure column exists in the target DataFrame before writing.
            if col not in md.columns:
                md[col] = None

            source_col = col
            # Backward compatibility: allow legacy payloads that still use element_uri.
            if col == "concept_uri" and source_col not in row and "element_uri" in row:
                source_col = "element_uri"

            current_value = md.at[idx, col]
            if overwrite == "no_overwrite" and pd.notna(current_value) and current_value not in [None, ""]:
                continue

            can_write_value = overwrite == "yes" and source_col in row and pd.notna(row[source_col]) and row[source_col] != ""
            can_write_including_blanks = overwrite == "yes_incl_blanks" and source_col in row
            if not (can_write_value or can_write_including_blanks):
                continue

            value = row[source_col]
            md.loc[idx, col] = str(value) if isinstance(value, dict) else value

    return md


def apply_new_metadata_info(
                            new_metadata: Dict,
                            current_meta: Dict,
                            overwrite: str = "no_overwrite",
                        ) -> Dict:
    """Merge metadata updates for either single-table DataFrames or table dictionaries."""
    if new_metadata is None:
        return current_meta

    md_dict = current_meta.copy()
    for key, metadata in new_metadata.items():
        if key not in md_dict:
            continue

        if isinstance(metadata, pd.DataFrame):
            metadata_df = metadata
        elif isinstance(metadata, dict):
            metadata_df = pd.DataFrame(metadata)
        else:
            st.write(f"⚠️ Warning: Metadata for key '{key}' is not in a recognized format (dict or DataFrame). Skipping.")
            continue  # Skip if metadata is neither a dict nor a DataFrame

        md_dict[key] = _merge_metadata_rows(metadata_df, md_dict[key], overwrite)

    return md_dict
