from cProfile import label
import re
import os
from datetime import date, datetime, timedelta
from pathlib import Path
import requests
import pandas as pd
import streamlit as st
import hashlib, json
from streamlit_sortables import sort_items
from ui.blocks import add_Soilwise_logo, add_clear_cache_button
from util.metadata import normalize_metadata_columns, parent_column_mask

add_Soilwise_logo()
add_clear_cache_button(key_prefix="column_sorting_page")

st.set_page_config(page_title="Column Sorting",
                   layout="wide",
                   initial_sidebar_state='collapsed')

st.title("🪣 Sort Columns into Buckets")
st.markdown(
    "Drag and drop the columns from your dataset into the appropriate buckets. "
    "This helps classify each column by its role and align with SOSA standards."
)

BUCKET_NAMES = [
    "Unsorted",
    "Feature of Interest (FOI) - ID",
    "FOI - Spatial Information",
    "FOI - Attribute",
    "Observed Property",
    "Temporal",
]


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


# --------------- gather column names from all loaded tables ---------------
meta_key = "metadata_df"
if isinstance(st.session_state.get(meta_key), dict):
    st.session_state[meta_key] = normalize_metadata_columns(st.session_state[meta_key])

meta_dict = st.session_state.get(meta_key)
if not meta_dict:
    st.warning("⚠️ No data loaded yet. Please go to the **Input** page first and upload a dataset.")
    st.stop()

# Build per-table column lists and metadata lookup
_table_columns: dict[str, list[str]] = {}
_col_meta: dict[str, dict[str, dict]] = {}  # table_name -> col_name -> info
for table_name, df in meta_dict.items():
    df = df.loc[~parent_column_mask(df)]
    cols = []
    _col_meta[table_name] = {}
    for _, row in df.iterrows():
        col_name = str(row["name"])
        if col_name not in cols:
            cols.append(col_name)
            _col_meta[table_name][col_name] = {
                "column_type": str(row.get("column_type", "")).lower(),
                "name": col_name.lower(),
                "description": str(row.get("description", "")).lower(),
                "concept_role": str(row.get("concept_role", "")).strip(),
                "concept_uri": str(row.get("concept_uri", "")).strip(),
            }
    _table_columns[table_name] = cols

# Enrich _col_meta with AI-derived signals (has_uom, high_confidence_method).
for _tbl, _col_dict in _col_meta.items():
    _uom_cols: set[str] = set()
    _ai_uom = st.session_state.get("AI_var_UoM", {})
    if _tbl in _ai_uom:
        _uom_df = _ai_uom[_tbl]
        if "name" in _uom_df.columns and "UoM" in _uom_df.columns:
            _uom_cols = set(
                _uom_df.loc[_uom_df["UoM"].astype(str).str.strip() != "", "name"].astype(str)
            )
    _high_conf_cols: set[str] = set()
    _ai_methode = st.session_state.get("AI_var_Methode", {})
    if _tbl in _ai_methode:
        _meth_df = _ai_methode[_tbl]
        if "name" in _meth_df.columns and "confidence" in _meth_df.columns:
            _high_conf_cols = set(
                _meth_df.loc[
                    _meth_df["confidence"].astype(str).str.strip().str.lower() == "high",
                    "name",
                ].astype(str)
            )
    for _col, _info in _col_dict.items():
        _info["has_uom"] = _col in _uom_cols
        _info["high_confidence_method"] = _col in _high_conf_cols

if not _table_columns:
    st.warning("⚠️ No columns found in the loaded data.")
    st.stop()

# --------------- auto-guess bucket for a column ---------------
_TEMPORAL_DTYPES = {"date", "datetime", "time", "datetimestamp", "gday", "gyear", "gmonth", "gyearmonth", "gmonthday"}

_SPATIAL_X_PATTERN = re.compile(
    r"\b(easting|longitude|lon|lng|long|x_coord|xcoord|x_pos|xpos)\b"
    r"|(?<![a-z])x(?![a-z])",
    re.IGNORECASE,
)
_SPATIAL_Y_PATTERN = re.compile(
    r"\b(northing|latitude|lat|y_coord|ycoord|y_pos|ypos)\b"
    r"|(?<![a-z])y(?![a-z])",
    re.IGNORECASE,
)
_SPATIAL_Z_PATTERN = re.compile(
    r"\b(altitude|elevation|height|z_coord|zcoord|z_pos|zpos)\b"
    r"|(?<![a-z])z(?![a-z])",
    re.IGNORECASE,
)
_SPATIAL_CRS_PATTERN = re.compile(
    r"\b(crs|epsg|srid|proj|projection|reference.?system|coord.?ref|geom|geometry|wkt|wkb)\b",
    re.IGNORECASE,
)

_FOI_ID_PATTERN = re.compile(
    r"\b(id|ids|identifier|identifiers|site[._-]?id|sample[._-]?id|station[._-]?id"
    r"|location[._-]?id|plot[._-]?id|point[._-]?id|obs[._-]?id|observation[._-]?id"
    r"|key|code|uuid|guid|pk|primary[._-]?key|ref|reference)\b",
    re.IGNORECASE,
)

# Combined pattern for bucket auto-detection — union of all role patterns.
_SPATIAL_PATTERN = re.compile(
    "|".join(
        p.pattern for p in [
            _SPATIAL_X_PATTERN,
            _SPATIAL_Y_PATTERN,
            _SPATIAL_Z_PATTERN,
            _SPATIAL_CRS_PATTERN,
        ]
    ),
    re.IGNORECASE,
)


def _secret_or_env(secret_group: str, secret_name: str, env_names: list[str]) -> str:
    """Return configured secret value, or first non-empty environment fallback."""
    secret_value = st.secrets.get(secret_group, {}).get(secret_name)
    if secret_value:
        return secret_value

    for env_name in env_names:
        env_value = os.getenv(env_name)
        if env_value:
            return env_value

    return ""


def _load_foi_concepts() -> list[dict[str, str | list[str]]]:
    """Load configured FOI classes; leave unassigned classes to 'No class'."""
    profile_file = Path(__file__).resolve().parents[1] / "data" / "domain_profiles" / "soil_observation" / "foi_concepts.json"
    try:
        payload = json.loads(profile_file.read_text(encoding="utf-8"))
        concepts = payload.get("concepts", [])
        if isinstance(concepts, list) and concepts:
            normalized = []
            for concept in concepts:
                if not isinstance(concept, dict):
                    continue
                tag = str(concept.get("tag", "")).strip()
                label = str(concept.get("label", "")).strip()
                concept_uri = str(concept.get("concept_uri", "")).strip()
                if not tag or not label or not concept_uri:
                    continue
                has_part = concept.get("hasPart", [])
                if not isinstance(has_part, list) or not all(
                    isinstance(uri, str) and uri.strip() for uri in has_part
                ):
                    st.warning(f"Invalid hasPart configuration for {label}; its hierarchy links are ignored.")
                    has_part = []
                normalized.append({
                    "tag": tag,
                    "label": label,
                    "concept_uri": concept_uri,
                    "description": str(concept.get("description", "")).strip(),
                    "aliases": concept.get("aliases", []),
                    "hasPart": [uri.strip() for uri in has_part],
                })
            if normalized:
                return normalized
    except (OSError, ValueError) as exc:
        st.warning(f"Could not load FOI class configuration; select 'No class': {exc}")
    return []


@st.cache_data(show_spinner=False)
def _check_epsg(code: int, api_key: str) -> tuple[bool | None, str]:
    """Validate an EPSG code via the MapTiler Coordinates API.

    Returns (True, crs_name) if valid, (False, msg) if not found,
    or (None, msg) on network/config error.
    """
    if not api_key:
        return None, "No MapTiler API key configured"
    try:
        url = f"https://api.maptiler.com/coordinates/search/EPSG:{int(code)}.json"
        resp = requests.get(url, params={"key": api_key, "limit": 5}, timeout=5)
        resp.raise_for_status()
        for result in resp.json().get("results", []):
            rid = result.get("id", {})
            if rid.get("authority") == "EPSG" and int(rid.get("code", -1)) == int(code):
                return True, result.get("name", f"EPSG:{code}")
        return False, f"EPSG:{code} not found"
    except Exception as exc:
        return None, str(exc)


def _guess_spatial_role(col_name: str) -> str:
    """Best-guess spatial role for a column name: X, Y, Z, or XY reference system."""
    name = col_name.lower()
    if _SPATIAL_Z_PATTERN.search(name):
        return "Z"
    if _SPATIAL_X_PATTERN.search(name):
        return "X"
    if _SPATIAL_Y_PATTERN.search(name):
        return "Y"
    if _SPATIAL_CRS_PATTERN.search(name):
        return "XY reference system"
    return None


_BUCKET_TO_URI = {
    "Feature of Interest (FOI) - ID": "sosa:FeatureOfInterest",
    "Observed Property": "sosa:Property",
    "FOI - Spatial Information": "geo:Feature",
    "FOI - Attribute": "schema:Property",
}

#"geo": "http://www.w3.org/2003/01/geo/wgs84_pos#",
_SPATIAL_ROLE_TO_PROPERTY = {
    "X": "geo:long",
    "Y": "geo:lat",
    "Z": "geo:alt",
    "WKT geometry": "geo:asWKT",
    "BBOX": "geo:asWKT",
}

_URI_TO_BUCKET = {uri: bucket for bucket, uri in _BUCKET_TO_URI.items()}
for temporal_uri in ["sosa:phenomenonTime", "sosa:resultTime"]:
    _URI_TO_BUCKET[temporal_uri] = "Temporal"

_FOI_CONCEPTS = _load_foi_concepts()
_configured_foi_uris = {entry["concept_uri"] for entry in _FOI_CONCEPTS}
for _metadata in meta_dict.values():
    _imported_fois = _metadata.loc[
        ~parent_column_mask(_metadata)
        & _metadata["concept_role"].eq("sosa:FeatureOfInterest")
    ].fillna("")
    for _, _row in _imported_fois.iterrows():
        _uri = str(_row["concept_uri"]).strip()
        if _uri and _uri not in _configured_foi_uris:
            _FOI_CONCEPTS.append({
                "tag": "imported:" + _uri,
                "label": str(_row["concept"]).strip() or _uri,
                "concept_uri": _uri,
                "description": "",
                "aliases": [],
                "hasPart": [],
            })
            _configured_foi_uris.add(_uri)
_FOI_BY_TAG = {entry["tag"]: entry for entry in _FOI_CONCEPTS}
_FOI_BY_URI = {entry["concept_uri"]: entry for entry in _FOI_CONCEPTS}
_FOI_TAGS = list(_FOI_BY_TAG.keys())
_FOI_NONE_OPTION = "__none__"

_FOI_PARTS = {
    entry["concept_uri"]: entry["hasPart"]
    for entry in _FOI_CONCEPTS
}
_FOI_DESCENDANTS = {}
for _uri in _FOI_PARTS:
    _pending = list(_FOI_PARTS[_uri])
    _descendants = set()
    while _pending:
        _part = _pending.pop()
        if _part in _descendants:
            continue
        _descendants.add(_part)
        _pending.extend(_FOI_PARTS.get(_part, []))
    _FOI_DESCENDANTS[_uri] = _descendants

_FOI_HIERARCHY_CYCLIC = any(uri in descendants for uri, descendants in _FOI_DESCENDANTS.items())
if _FOI_HIERARCHY_CYCLIC:
    st.warning(
        "The FOI hasPart configuration contains a cycle; column associations will use "
        "column order and FOI hierarchy associations cannot be inferred."
    )


def _bucket_from_concept(concept: str | None) -> str | None:
    """Map an already-known concept URI back to a bucket when metadata was preloaded."""
    if not concept:
        return None
    normalized = str(concept).strip()
    return _URI_TO_BUCKET.get(normalized)


def _preferred_bucket_for_column(tbl: str, col_name: str) -> str:
    """Prefer preloaded concept metadata when available; otherwise use heuristics."""
    info = _col_meta.get(tbl, {}).get(col_name, {})
    concept_bucket = _bucket_from_concept(info.get("concept_role"))
    if concept_bucket:
        return concept_bucket
    return _guess_bucket(info)


def _guess_bucket(info: dict) -> str:
    """Return the best-guess bucket name for a column based on its metadata."""

    if info["column_type"] in _TEMPORAL_DTYPES:
        return "Temporal"

    if _SPATIAL_PATTERN.search(info["name"]) or _SPATIAL_PATTERN.search(info["description"]):
        return "FOI - Spatial Information"

    if _FOI_ID_PATTERN.search(info["name"]) or _FOI_ID_PATTERN.search(info["description"]):
        return "Feature of Interest (FOI) - ID"

    # AI-derived signals: a non-empty UoM or a high-confidence method are indicators of an Observed Property.
    if info.get("has_uom") or info.get("high_confidence_method"):
        return "Observed Property"

    #return "Unsorted"
    return "FOI - Attribute"


def _guess_foi_associations(
    columns: list[str], foi_cols: list[str], non_foi_cols: list[str],
    foi_tags: dict[str, str], data: pd.DataFrame | None,
) -> dict[str, str]:
    """Choose a conflict-free FOI for each column, preferring broader known classes."""
    data_columns = list(data.columns) if isinstance(data, pd.DataFrame) else []
    ordered_columns = data_columns + [col for col in columns if col not in data_columns]
    ordered_fois = [col for col in ordered_columns if col in foi_cols]
    if not ordered_fois:
        return {col: "" for col in non_foi_cols}
    if len(ordered_fois) == 1:
        return {col: ordered_fois[0] for col in non_foi_cols}

    uris = {
        col: _FOI_BY_TAG.get(foi_tags.get(col), {}).get("concept_uri")
        for col in ordered_fois
    }
    if not _FOI_HIERARCHY_CYCLIC and all(uris.values()) and all(
        uris[left] == uris[right]
        or uris[right] in _FOI_DESCENDANTS.get(uris[left], set())
        or uris[left] in _FOI_DESCENDANTS.get(uris[right], set())
        for i, left in enumerate(ordered_fois)
        for right in ordered_fois[i + 1:]
    ):
        ordered_fois = sorted(ordered_fois, key=lambda col: sum(
            uris[col] in _FOI_DESCENDANTS.get(uris[other], set())
            for other in ordered_fois if other != col
        ))

    guesses = {}
    for col in non_foi_cols:
        guesses[col] = ""
        if not isinstance(data, pd.DataFrame) or col not in data.columns:
            continue
        values = data[col].astype("string").str.strip().replace("", pd.NA)
        for foi in ordered_fois:
            if foi not in data.columns:
                continue
            identifiers = data[foi].astype("string").str.strip()
            valid = identifiers.notna() & identifiers.ne("")
            if not valid.any() or not values[valid].notna().any():
                continue
            pairs = pd.DataFrame({"foi": identifiers[valid], "value": values[valid]})
            if pairs.groupby("foi", sort=False)["value"].nunique(dropna=False).le(1).all():
                guesses[col] = foi
                break
    return guesses


def _guess_foi_hierarchy(
    foi_cols: list[str], foi_tags: dict[str, str],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Find each FOI's nearest available parent, leaving ambiguous parents blank."""
    parents = {col: "" for col in foi_cols}
    ambiguous = {}
    if _FOI_HIERARCHY_CYCLIC:
        return parents, ambiguous

    uris = {
        col: _FOI_BY_TAG.get(foi_tags.get(col), {}).get("concept_uri")
        for col in foi_cols
    }
    for child in foi_cols:
        child_uri = uris[child]
        if not child_uri:
            continue
        candidates = [
            parent for parent in foi_cols
            if uris[parent] and uris[parent] != child_uri
            and child_uri in _FOI_DESCENDANTS.get(uris[parent], set())
        ]
        nearest = [
            parent for parent in candidates
            if not any(
                uris[parent] != uris[other]
                and uris[other] in _FOI_DESCENDANTS.get(uris[parent], set())
                for other in candidates
            )
        ]
        if len(nearest) == 1:
            parents[child] = nearest[0]
        elif len(nearest) > 1:
            ambiguous[child] = nearest
    return parents, ambiguous


# --------------- initialise buckets in session state (per table) ---------------

if "column_buckets" not in st.session_state:
    st.session_state["column_buckets"] = {}

for tbl, cols in _table_columns.items():
    if tbl not in st.session_state["column_buckets"]:
        # Prefer already-loaded metadata concepts, otherwise fall back to heuristics.
        buckets = {b: [] for b in BUCKET_NAMES}
        for col in cols:
            bucket = _preferred_bucket_for_column(tbl, col)
            buckets[bucket].append(col)

        # Preserve explicit FOI IDs; limit only heuristic ID guesses.
        foi_id_key = "Feature of Interest (FOI) - ID"
        if len(buckets[foi_id_key]) > 1:
            explicit_ids = [
                col for col in buckets[foi_id_key]
                if _bucket_from_concept(_col_meta[tbl][col]["concept_role"]) == foi_id_key
            ]
            kept_ids = explicit_ids or buckets[foi_id_key][:1]
            buckets["Unsorted"] = [
                col for col in buckets[foi_id_key] if col not in kept_ids
            ] + buckets["Unsorted"]
            buckets[foi_id_key] = kept_ids
        # Fallback: if still no FOI ID, assign the leftmost column that is
        # currently in Unsorted (i.e. not already Temporal or Spatial).
        if not buckets[foi_id_key]:
            for col in cols:
                if col in buckets["Unsorted"]:
                    buckets["Unsorted"].remove(col)
                    buckets[foi_id_key].append(col)
                    break

        st.session_state["column_buckets"][tbl] = buckets
    else:
        # Sync: add new columns, remove stale ones while respecting preloaded metadata.
        existing = {
            item
            for bucket_items in st.session_state["column_buckets"][tbl].values()
            for item in bucket_items
        }
        for col in cols:
            if col not in existing:
                preferred_bucket = _preferred_bucket_for_column(tbl, col)
                st.session_state["column_buckets"][tbl][preferred_bucket].append(col)
        col_set = set(cols)
        for bucket in st.session_state["column_buckets"][tbl]:
            st.session_state["column_buckets"][tbl][bucket] = [
                c for c in st.session_state["column_buckets"][tbl][bucket] if c in col_set
            ]

# Remove tables that no longer exist
for old_tbl in list(st.session_state["column_buckets"]):
    if old_tbl not in _table_columns:
        del st.session_state["column_buckets"][old_tbl]

if "column_bucket_snapshot" not in st.session_state:
    st.session_state["column_bucket_snapshot"] = {}

for tbl, buckets in st.session_state["column_buckets"].items():
    current_assignments = {
        col: bucket for bucket, columns in buckets.items() for col in columns
    }
    previous_assignments = st.session_state["column_bucket_snapshot"].get(tbl, {})
    moved_columns = {
        col for col, bucket in current_assignments.items()
        if col in previous_assignments and previous_assignments[col] != bucket
    }
    if moved_columns:
        metadata = st.session_state[meta_key][tbl]
        moved_mask = ~parent_column_mask(metadata) & metadata["name"].isin(moved_columns)
        metadata.loc[moved_mask, ["concept", "concept_uri"]] = ""
    st.session_state["column_bucket_snapshot"][tbl] = current_assignments

for old_tbl in list(st.session_state["column_bucket_snapshot"]):
    if old_tbl not in _table_columns:
        del st.session_state["column_bucket_snapshot"][old_tbl]

# --------------- loop-invariant UI constants ---------------
_TEMPORAL_OPTIONS = ["sosa:phenomenonTime", "sosa:resultTime"]
_TEMPORAL_FIT_FOR_ALL_OPTIONS = ["No temporal information available"] + _TEMPORAL_OPTIONS
_SPATIAL_OPTIONS = ["X", "Y", "Z", "XY reference system", "Z reference system", "WKT geometry", "BBOX"]
_TEMPORAL_PRECISION = {
    "Year": "%Y",
    "Year-Month": "%Y-%m",
    "Date": "%Y-%m-%d",
    "DateTime (minute)": "%Y-%m-%dT%H:%M",
    #"DateTime (second)": "%Y-%m-%dT%H:%M:%S",
}
# BUCKET_NAMES order (div:nth-of-type skips the injected <style> element):
# 1=Unsorted, 2=FOI-ID, 3=FOI-Spatial, 4=FOI-Attribute, 5=ObservedProperty, 6=Temporal
_BUCKET_HINTS = {
    2: "Including primary_keys columns \A and foreign keys columns",
    4: "Descriptive attribute (e.g. country)",
    5: "Observation, requiring more \A information like unit and/or \A procedure (e.g. temperature)",
}

_HINT_CSS = "\n".join(
    f"""
    .sortable-component > div:nth-of-type({n}) .sortable-container-header::after {{
        content: "{hint}";
        display: block;
        font-size: 0.72em;
        font-weight: normal;
        opacity: 0.65;
        white-space: pre-line;
        line-height: 1.3;
        padding-top: 2px;
    }}"""
    for n, hint in _BUCKET_HINTS.items()
)

# --------------- render per-table tabs ---------------
tab_labels = list(_table_columns.keys())
_tabs = st.tabs(tab_labels)


for tab, tbl in zip(_tabs, tab_labels):
    with tab:
        tbl_buckets = st.session_state["column_buckets"][tbl]
        items = [
            {"header": bucket, "items": tbl_buckets[bucket]}
            for bucket in BUCKET_NAMES
        ]
        

        # Key based on the *set* of columns (not their bucket assignments).
        # This means the component is stable (no remount) while the user
        # drags items between buckets, eliminating flicker. It only remounts
        # when the actual column list changes (i.e. new data was loaded).
        _all_cols = sorted(col for bucket_cols in tbl_buckets.values() for col in bucket_cols)
        _col_hash = hashlib.md5(json.dumps(_all_cols).encode()).hexdigest()[:8]

        st.markdown("#### Drag columns between the buckets below")


        # Data preview for the current table
        preview_map = st.session_state.get("tabular_data_dict_preview")
        if isinstance(preview_map, dict) and tbl in preview_map:
            with st.expander(f"Table: {tbl}", expanded=False):
                preview = preview_map[tbl]
                st.dataframe(preview.loc[:, preview.columns.isin(_table_columns[tbl])], width='stretch')

        sorted_items = sort_items(
            items,
            multi_containers=True,
            direction="vertical",
            custom_style=_HINT_CSS,
            key=f"sortable_{tbl}_{_col_hash}",
        )

        # Persist. st.rerun() keeps the expanders below in sync with the
        # new bucket assignment. The stable key above ensures the sortable
        # component is NOT remounted on that rerun → no flicker.
        if sorted_items:
            new_buckets = {entry["header"]: entry["items"] for entry in sorted_items}
            if new_buckets != tbl_buckets:
                st.session_state["column_buckets"][tbl] = new_buckets
                st.rerun()

        # --- Feature of Interest class selection ---
        foi_cols = tbl_buckets.get("Feature of Interest (FOI) - ID", [])
        with st.expander("Deepdive Feature of Interest Classes", expanded=True):
            if "foi_deepdive" not in st.session_state:
                st.session_state["foi_deepdive"] = {}
            if tbl not in st.session_state["foi_deepdive"]:
                st.session_state["foi_deepdive"][tbl] = {}

            # Remove stale entries when columns move out of FOI bucket.
            st.session_state["foi_deepdive"][tbl] = {
                c: v for c, v in st.session_state["foi_deepdive"][tbl].items() if c in foi_cols
            }

            if foi_cols:
                st.caption("Drag each Feature of Interest ID column into its matching class.")
                no_class_header = "No predefined class (will be matched later)"
                foi_bucket_tags = {}
                for tag in _FOI_TAGS:
                    label = _FOI_BY_TAG[tag]["label"]
                    header = (
                        f"{label} ({tag})"
                        if label == no_class_header or label in foi_bucket_tags
                        else label
                    )
                    foi_bucket_tags[header] = tag
                foi_bucket_tags[no_class_header] = _FOI_NONE_OPTION
                foi_buckets = {header: [] for header in foi_bucket_tags}
                for fcol in foi_cols:
                    current_tag = st.session_state["foi_deepdive"][tbl].get(fcol)
                    if current_tag not in _FOI_BY_TAG and current_tag != _FOI_NONE_OPTION:
                        _existing_uri_series = st.session_state["metadata_df"][tbl].loc[
                            st.session_state["metadata_df"][tbl]["name"] == fcol,
                            "concept_uri",
                        ]
                        _existing_uri = ""
                        if not _existing_uri_series.empty:
                            _existing_uri = str(_existing_uri_series.iloc[0]).strip()
                        current_tag = _FOI_BY_URI.get(_existing_uri, {}).get("tag", _FOI_NONE_OPTION)
                    if current_tag not in foi_bucket_tags.values():
                        current_tag = _FOI_NONE_OPTION
                    st.session_state["foi_deepdive"][tbl][fcol] = current_tag
                    header = next(
                        header for header, tag in foi_bucket_tags.items()
                        if tag == current_tag
                    )
                    foi_buckets[header].append(fcol)

                _foi_hash = hashlib.md5(json.dumps(sorted(foi_cols)).encode()).hexdigest()[:8]
                foi_sorted_items = sort_items(
                    [
                        {"header": header, "items": columns}
                        for header, columns in foi_buckets.items()
                    ],
                    multi_containers=True,
                    direction="vertical",
                    key=f"foi_sortable_{tbl}_{_foi_hash}",
                )
                if foi_sorted_items:
                    for entry in foi_sorted_items:
                        tag = foi_bucket_tags[entry["header"]]
                        for fcol in entry["items"]:
                            st.session_state["foi_deepdive"][tbl][fcol] = tag

                for fcol in foi_cols:
                    tag = st.session_state["foi_deepdive"][tbl].get(fcol)
                    if tag in _FOI_BY_TAG:
                        concept = _FOI_BY_TAG[tag]
                        details = [concept["description"], f"URI: {concept['concept_uri']}"]
                        st.caption(f"{fcol} — {concept['label']}: {' · '.join(detail for detail in details if detail)}")
            else:
                st.info("No FOI ID columns selected. Drag columns into the 'Feature of Interest (FOI) - ID' bucket to classify them.", icon="ℹ️")

        # --- Temporal sub-type selection ---
        temporal_cols = tbl_buckets.get("Temporal", [])
        temporal_formats_for_table = {}
        with st.expander("Deepdive Temporal Column Types", expanded=True):
            
            # initialise per-table dict
            if "temporal_deepdive" not in st.session_state:
                st.session_state["temporal_deepdive"] = {}
            if "temporal_precision" not in st.session_state:
                st.session_state["temporal_precision"] = {}
            if tbl not in st.session_state["temporal_deepdive"]:
                st.session_state["temporal_deepdive"][tbl] = {}
            if tbl not in st.session_state["temporal_precision"]:
                st.session_state["temporal_precision"][tbl] = {}
            # clean up stale entries
            st.session_state["temporal_deepdive"][tbl] = {
                c: v for c, v in st.session_state["temporal_deepdive"][tbl].items()
                if c in temporal_cols or c == "__fit_for_all__"
            }
            st.session_state["temporal_precision"][tbl] = {
                c: v for c, v in st.session_state["temporal_precision"][tbl].items()
                if c in temporal_cols or c == "__fit_for_all__"
            }

            if temporal_cols:
                st.caption(
                    "For each temporal column, choose the appropriate SOSA type: \n "
                    " - [phenomenonTime](https://www.w3.org/TR/vocab-ssn/#SOSAphenomenonTime) - The time that the Result of an Observation applies to the FeatureOfInterest. (e.g. time of sampling) \n "
                    " - [resultTime](https://www.w3.org/TR/vocab-ssn/#SOSAresultTime) - The result time is the instant of time when the Observation was completed. (e.g. time in lab of measurement)"
                )

                
                for tcol in temporal_cols:
                    info = _col_meta[tbl][tcol]
                    cur = st.session_state["temporal_deepdive"][tbl].get(tcol)
                    if cur not in _TEMPORAL_OPTIONS:
                        cur = next(
                            (value for value in (info["concept_uri"], info["concept_role"])
                             if value in _TEMPORAL_OPTIONS),
                            _TEMPORAL_OPTIONS[0],
                        )
                    description_tcol = st.session_state["metadata_df"][tbl][st.session_state["metadata_df"][tbl]["name"]==tcol]["description"].iloc[0]
                    desc = "-> " + description_tcol if description_tcol else ""
                    st.markdown(
                        f"**{tcol}**"
                        + (f"<br><span style='font-size:0.8em;opacity:0.6;'>{desc}</span>" if desc else ""),
                        unsafe_allow_html=True,
                    )
                    sel = st.radio(
                        tcol,
                        _TEMPORAL_OPTIONS,
                        label_visibility="collapsed",
                        index=_TEMPORAL_OPTIONS.index(cur),
                        horizontal=True,
                        key=f"temporal_type_{tbl}_{tcol}",
                    )
                    st.session_state["temporal_deepdive"][tbl][tcol] = sel

                st.session_state["temporal_deepdive"][tbl].pop("__fit_for_all__", None)
                st.session_state["temporal_precision"][tbl].pop("__fit_for_all__", None)
            else:
                st.info("No temporal columns selected. Drag and drop temporal columns in the 'Temporal' bucket or indicate a 'fit-for-all' timestamp manually below.", icon="ℹ️")

                # TODO: Do we need to also implement dateranges? Of Periodes; e.g. Q1 -> iso notation 2026-01/P3M (periode of 3 months starting Jan 1st, 2026) https://en.wikipedia.org/wiki/ISO_8601#Durations
                
                fit_for_all_type = st.radio(
                    "Temporal type - fit-for-all",
                    _TEMPORAL_FIT_FOR_ALL_OPTIONS,
                    horizontal=True,
                    key=f"temporal_fit_for_all_type_{tbl}",
                )
                no_information_selected = fit_for_all_type == "No temporal information available"
                fit_precision = st.selectbox(
                    "Datetime format input",
                    help = "indicate the format of the temporal column(s) in this table, if you want to apply a fit-for-all format for parsing timestamps. This will be applied to all columns in the 'Temporal' bucket that don't have an individual format specified above.",
                    options=list(_TEMPORAL_PRECISION.keys()) + ["Freeform"],
                    index=list(_TEMPORAL_PRECISION.keys()).index("DateTime (minute)"),
                    key=f"temporal_fit_for_all_precision_{tbl}",
                    disabled=no_information_selected,
                )

                today = date.today()
                default_year = max(1, min(9999, today.year))
                fit_value = ""

                if no_information_selected:
                    st.caption("No information selected. All fit-for-all temporal inputs are disabled.")
                    st.session_state["temporal_deepdive"][tbl].pop("__fit_for_all__", None)
                    st.session_state["temporal_precision"][tbl].pop("__fit_for_all__", None)
                elif fit_precision == "Year":
                    year_val = st.number_input(
                        "Year",
                        min_value=1,
                        max_value=9999,
                        value=default_year,
                        step=1,
                        key=f"temporal_fit_for_all_year_{tbl}",
                        disabled=no_information_selected,
                    )
                    fit_value = f"{int(year_val):04d}"
                elif fit_precision == "Year-Month":
                    ym_year_col, ym_month_col = st.columns(2)
                    with ym_year_col:
                        year_val = st.number_input(
                            "Year",
                            min_value=1,
                            max_value=9999,
                            value=default_year,
                            step=1,
                            key=f"temporal_fit_for_all_yearmonth_year_{tbl}",
                            disabled=no_information_selected,
                        )
                    with ym_month_col:
                        month_val = st.selectbox(
                            "Month",
                            options=list(range(1, 13)),
                            index=today.month - 1,
                            key=f"temporal_fit_for_all_yearmonth_month_{tbl}",
                            disabled=no_information_selected,
                        )
                    fit_value = f"{int(year_val):04d}-{int(month_val):02d}"
                elif fit_precision == "Date":
                    date_val = st.date_input(
                        "Date",
                        value=today,
                        key=f"temporal_fit_for_all_date_{tbl}",
                        disabled=no_information_selected,
                    )
                    fit_value = date_val.isoformat()
                elif fit_precision == "DateTime (minute)":
                    dt_date_col, dt_time_col = st.columns(2)
                    with dt_date_col:
                        date_val = st.date_input(
                            "Date",
                            value=today,
                            key=f"temporal_fit_for_all_dt_min_date_{tbl}",
                            disabled=no_information_selected,
                        )
                    with dt_time_col:
                        time_val = st.time_input(
                            "Time",
                            value=datetime.now().replace(second=0, microsecond=0).time(),
                            step=timedelta(minutes=1),
                            key=f"temporal_fit_for_all_dt_min_time_{tbl}",
                            disabled=no_information_selected,
                        )
                    fit_value = f"{date_val.isoformat()}T{time_val.strftime('%H:%M')}"
                elif fit_precision == "Freeform":
                    fit_value = st.text_input(
                        "DateTime value (freeform)",
                        value="",
                        placeholder="2026-09-16T14:30",
                        key=f"temporal_fit_for_all_value_freeform_{tbl}",
                        disabled=no_information_selected,
                    ).strip()
                    fit_format = st.text_input(
                        "Datetime format (freeform)",
                        value="%Y-%m-%dT%H:%M",
                        placeholder="%Y-%m-%dT%H:%M",
                        help="Use a strptime/ISO-style format string, e.g. %Y-%m-%d or %Y-%m-%dT%H:%M.",
                        key=f"temporal_fit_for_all_format_freeform_{tbl}",
                        disabled=no_information_selected,
                    ).strip()



                if not no_information_selected:
                    if fit_precision != "Freeform":
                        fit_format = _TEMPORAL_PRECISION[fit_precision]
                    st.caption(f"Check: `{fit_value}` | Format: `{fit_format}`")

                    st.session_state["temporal_deepdive"][tbl]["__fit_for_all__"] = {
                        fit_value: fit_for_all_type
                    }
                    st.session_state["temporal_precision"][tbl]["__fit_for_all__"] = fit_format

        
        # --- Spatial sub-type selection ---

        spatial_cols = tbl_buckets.get("FOI - Spatial Information", [])


        if "spatial_deepdive" not in st.session_state:
            st.session_state["spatial_deepdive"] = {}
        if tbl not in st.session_state["spatial_deepdive"]:
            st.session_state["spatial_deepdive"][tbl] = {}
        # clean up stale entries
        st.session_state["spatial_deepdive"][tbl] = {
            c: v for c, v in st.session_state["spatial_deepdive"][tbl].items()
            if c in spatial_cols
        }
       
        with st.expander("Deepdive Spatial Column Types", expanded=True):
            if spatial_cols:
                st.caption(
                    "For each spatial column, provide some more context:  \n"
                    #"please provide EPSG information [epsg.io](https://epsg.io/) "
                )



                set_columns = st.columns(max(4, len(spatial_cols)))

                for i, scol in enumerate(spatial_cols):
                    cur = st.session_state["spatial_deepdive"][tbl].get(scol)
                    if cur is None or cur not in _SPATIAL_OPTIONS:
                        cur = _guess_spatial_role(scol)
                    description_scol = st.session_state["metadata_df"][tbl][st.session_state["metadata_df"][tbl]["name"]==scol]["description"].iloc[0]
                    with set_columns[i]:
                        desc = "-> " + description_scol if description_scol else ""
                        st.markdown(
                            f"**{scol}**"
                            + (f"<br><span style='font-size:0.8em;opacity:0.6;'>{desc}</span>" if desc else ""),
                            unsafe_allow_html=True,
                        )
                        sel = st.selectbox(
                            scol,
                            label_visibility="collapsed",
                            options=[None]+_SPATIAL_OPTIONS,
                            index=(_SPATIAL_OPTIONS.index(cur)+1 if cur in _SPATIAL_OPTIONS else 0),
                            key=f"spatial_type_{tbl}_{scol}",
                        )
                    st.session_state["spatial_deepdive"][tbl][scol] = sel

            # Roles that are not yet assigned to any column
            assigned_spatial_features = {
                v for v in st.session_state["spatial_deepdive"][tbl].values()
                if v is not None
            }

            # Remove fit-for-all entries whose role is now covered by a column
            if "spatial_fit_for_all" not in st.session_state:
                st.session_state["spatial_fit_for_all"] = {}
            if tbl not in st.session_state["spatial_fit_for_all"]:
                st.session_state["spatial_fit_for_all"][tbl] = {}
            spatial_fit_for_all_tbl = st.session_state["spatial_fit_for_all"][tbl]

            def _has_meaningful_value(value) -> bool:
                if value is None:
                    return False
                if pd.isna(value):
                    return False
                if isinstance(value, str):
                    stripped = value.strip()
                    return bool(stripped) and stripped != "0"
                try:
                    return float(value) != 0.0
                except (TypeError, ValueError):
                    return True

            def _default_or_existing(existing_fit, suggested_fit):
                if _has_meaningful_value(existing_fit):
                    return existing_fit
                return suggested_fit if suggested_fit is not None else existing_fit

            existing_x_value = spatial_fit_for_all_tbl.get("X")
            existing_y_value = spatial_fit_for_all_tbl.get("Y")
            existing_z_value = spatial_fit_for_all_tbl.get("Z")
            existing_xy_reference_system = spatial_fit_for_all_tbl.get("XY reference system")
            existing_z_reference_system = spatial_fit_for_all_tbl.get("Z reference system")

            has_xy_context = (
                bool({"X", "Y"} & assigned_spatial_features)
                or _has_meaningful_value(existing_x_value)
                or _has_meaningful_value(existing_y_value)
            )
            has_z_context = (
                "Z" in assigned_spatial_features
                or _has_meaningful_value(existing_z_value)
            )

            show_xy_reference_system = has_xy_context
            show_z_reference_system = has_z_context

            if not show_xy_reference_system:
                spatial_fit_for_all_tbl.pop("XY reference system", None)
                st.session_state.pop(f"spatial_fit_for_all_{tbl}_XY reference system", None)
            if not show_z_reference_system:
                spatial_fit_for_all_tbl.pop("Z reference system", None)
                st.session_state.pop(f"spatial_fit_for_all_{tbl}_Z reference system", None)

            available_spatial_features = []
            for spatial_feature in _SPATIAL_OPTIONS:
                if spatial_feature in assigned_spatial_features:
                    continue
                if spatial_feature == "XY reference system" and not show_xy_reference_system:
                    continue
                if spatial_feature == "Z reference system" and not show_z_reference_system:
                    continue
                available_spatial_features.append(spatial_feature)

            st.session_state["spatial_fit_for_all"][tbl] = {
                spatial_feature: v
                for spatial_feature, v in st.session_state["spatial_fit_for_all"][tbl].items()
                if spatial_feature not in assigned_spatial_features
            }

            if available_spatial_features:
                st.markdown("**Alternative: Fit-for-all values for unassigned context**")
                st.caption(
                    "The following spatial context items have no column assigned. "
                    "You can provide a default value for all observations."
                )

                set_unassigned_columns = st.columns(max(4, len(available_spatial_features)))

                for i, spatial_feature in enumerate(available_spatial_features):
                    # Use the stored value if the key exists; only fall back to
                    # the suggested default when the spatial_feature has never been visited.
                    existing_fit = st.session_state["spatial_fit_for_all"][tbl].get(spatial_feature)

                    suggested_fit = None
                    if spatial_feature == "XY reference system" and has_xy_context:
                        suggested_fit = 4326
                    elif spatial_feature == "Z reference system" and has_z_context:
                        suggested_fit = 9389

                    existing_fit = _default_or_existing(existing_fit, suggested_fit)

                    help_text = "Please provide an [EPSG code](https://epsg.io/) (e.g. 4326 for WGS 84, 9389 for EVRF2019 height)  \n Enter '0' to delete" if "reference system" in spatial_feature else None

                    if spatial_feature not in {"WKT geometry", "BBOX"}:
                        fit = set_unassigned_columns[i].number_input(
                            spatial_feature,
                            value=existing_fit,
                            help=help_text,
                            key=f"spatial_fit_for_all_{tbl}_{spatial_feature}"
                            )
                    else:
                        fit = set_unassigned_columns[i].text_input(
                            spatial_feature,
                            value=existing_fit if existing_fit is not None else "",
                            help=help_text,
                            key=f"spatial_fit_for_all_{tbl}_{spatial_feature}"
                        )
                    st.session_state["spatial_fit_for_all"][tbl][spatial_feature] = fit

                    if "reference system" in spatial_feature and fit:
                        _maptiler_key = _secret_or_env("MAPTILER", "api_key", ["MAPTILER_API_KEY", "MAPTILER_KEY"])
                        _epsg_valid, _epsg_name = _check_epsg(int(fit), _maptiler_key)
                        if _epsg_valid is True:
                            set_unassigned_columns[i].caption(f"✅ [{_epsg_name}](https://epsg.io/{int(fit)})")
                        elif _epsg_valid is False:
                            set_unassigned_columns[i].caption(f"❌ EPSG:{int(fit)} not found")

                # Rebuild fit-for-all dict from all accumulated role→value pairs.
                st.session_state["spatial_deepdive"][tbl]["__fit_for_all__"] = {
                    spatial_feature: fit
                    for spatial_feature, fit in st.session_state["spatial_fit_for_all"][tbl].items()
                }

            coordinate_warning_placeholder = st.empty()

        meta_df = st.session_state[meta_key][tbl]
        active_mask = ~parent_column_mask(meta_df)
        unsorted_cols = set(tbl_buckets.get("Unsorted", []))
        non_foi_cols = [
            col for col in _table_columns[tbl]
            if col not in foi_cols and col not in unsorted_cols
        ]
        association_by_col = (
            meta_df.loc[active_mask, ["name", "association_internal"]]
            .drop_duplicates("name")
            .set_index("name")["association_internal"]
            .fillna("")
            .astype(str)
            .to_dict()
        )
        states = st.session_state.setdefault("association_guess_state", {})
        state = states.setdefault(tbl, {"automatic": {}, "manual": set()})
        automatic = state["automatic"]
        manual = state["manual"]
        retained_cols = set(_table_columns[tbl]) - set(foi_cols)
        for col in list(automatic):
            if col not in retained_cols:
                del automatic[col]
        manual.intersection_update(retained_cols)

        foi_configuration = (
            tuple(
                (col, st.session_state["foi_deepdive"][tbl].get(col))
                for col in _table_columns[tbl] if col in foi_cols
            ),
            tuple(sorted(
                (uri, tuple(sorted(parts))) for uri, parts in _FOI_PARTS.items()
            )),
        )
        first_evaluation = bool(foi_cols) and state.get("configuration") is None
        if first_evaluation:
            state["configuration"] = foi_configuration

        if foi_cols and not state.get("hierarchy_initialized"):
            parents, ambiguous_parents = _guess_foi_hierarchy(
                foi_cols, st.session_state["foi_deepdive"][tbl]
            )
            association_by_col.update(parents)
            state["hierarchy_ambiguities"] = ambiguous_parents
            state["hierarchy_initialized"] = True
        elif state.get("hierarchy_initialized"):
            for col in set(foi_cols) - set(state.get("hierarchy_columns", [])):
                association_by_col[col] = ""
        state["hierarchy_columns"] = list(foi_cols)

        guesses = _guess_foi_associations(
            _table_columns[tbl], foi_cols, non_foi_cols,
            st.session_state["foi_deepdive"][tbl],
            st.session_state.get("tabular_data_dict", {}).get(tbl),
        )
        for col in non_foi_cols:
            current = association_by_col.get(col, "")
            if col in automatic and current != automatic[col]:
                del automatic[col]
                manual.add(col)
            if col not in automatic and col not in manual:
                if current:
                    manual.add(col)
                else:
                    automatic[col] = guesses[col]
                    association_by_col[col] = guesses[col]
            elif first_evaluation and col in automatic:
                automatic[col] = guesses[col]
                association_by_col[col] = guesses[col]

        unavailable = sorted({
            association_by_col.get(col, "") for col in non_foi_cols
            if association_by_col.get(col, "") and association_by_col[col] not in foi_cols
        })
        if len(foi_cols) > 1:
            with st.expander("Deepdive Feature of Interest Associations", expanded=True):
                st.markdown(
                    "Assign each sorted non-FOI column to the feature it describes or observes. "
                    "Choosing the correct level ensures that attributes, coordinates and observations "
                    "are linked to the right feature rather than another feature in the same row. "
                    "For example, site coordinates describe the site, while a specimen measurement "
                    "describes the specimen."
                )
                st.caption(
                    "FOI hierarchy links point from each child FOI to its nearest available parent "
                    "according to the configured hasPart relationships."
                )
                st.caption(
                    "Suggestions prefer the broadest known FOI class with no conflicting values, "
                    "or the leftmost FOI when the configured hasPart relationships do not order "
                    "all selected FOI classes. A conflict occurs when an "
                    "FOI identifier has different values for the same column, including a missing "
                    "value alongside a present one. Review these guesses: "
                    "drag each column to its correct FOI, or to Unassigned if unsure."
                )
                if state.get("configuration") != foi_configuration:
                    reevaluation_prompt = st.empty()
                    with reevaluation_prompt.container():
                        st.caption(
                            "The FOI configuration has changed. Re-evaluating replaces current "
                            "sorted-column associations, including manual and imported assignments, "
                            "and the FOI hierarchy."
                        )
                        reevaluate = st.button(
                            "Re-evaluate associations", key=f"reevaluate_associations_{tbl}"
                        )
                    if reevaluate:
                        for col in non_foi_cols:
                            automatic.pop(col, None)
                        automatic.update(guesses)
                        manual.difference_update(non_foi_cols)
                        association_by_col.update(guesses)
                        parents, ambiguous_parents = _guess_foi_hierarchy(
                            foi_cols, st.session_state["foi_deepdive"][tbl]
                        )
                        association_by_col.update(parents)
                        state["hierarchy_ambiguities"] = ambiguous_parents
                        state["configuration"] = foi_configuration
                        state["revision"] = state.get("revision", 0) + 1
                        unavailable = []
                        reevaluation_prompt.empty()
                foi_selections = st.session_state["foi_deepdive"][tbl]
                hierarchy_lines = []
                for col in foi_cols:
                    concept = _FOI_BY_TAG.get(foi_selections.get(col), {})
                    label = concept.get("label", "No predefined class")
                    parent = association_by_col.get(col, "")
                    if parent:
                        parent_concept = _FOI_BY_TAG.get(foi_selections.get(parent), {})
                        parent_label = parent_concept.get(
                            "label", "No predefined class" if parent in foi_cols else "Unavailable"
                        )
                        target = f"{parent} [{parent_label}]"
                    else:
                        target = "No parent assigned"
                    hierarchy_lines.append(f"{col} [{label}] → {target}\n")
                with st.container(border=True):
                    st.caption(
                            "FOI hierarchy:  \n"
                            + "  \n".join(
                                f"» {line.strip()}" for line in hierarchy_lines
                            )
                        )
                for child, candidates in state.get("hierarchy_ambiguities", {}).items():
                    if child in foi_cols and not association_by_col.get(child):
                        st.warning(
                            f"FOI '{child}' has multiple possible parents ({', '.join(candidates)}); "
                            "its hierarchy association is unassigned."
                        )
                invalid_foi_parents = [
                    col for col in foi_cols
                    if association_by_col.get(col) and association_by_col[col] not in foi_cols
                ]
                if invalid_foi_parents:
                    st.warning(
                        "Some FOI hierarchy associations refer to unavailable FOIs: "
                        + ", ".join(invalid_foi_parents)
                        + ". Re-evaluate the associations."
                    )
                headers = {"Unassigned": ""}
                headers.update({f"FOI: {col}": col for col in foi_cols})
                headers.update({f"Unavailable FOI: {col}": col for col in unavailable})
                association_buckets = {header: [] for header in headers}
                target_headers = {target: header for header, target in headers.items()}
                for col in non_foi_cols:
                    association_buckets[target_headers[association_by_col.get(col, "")]].append(col)

                unmatched_cols = [
                    col for col in non_foi_cols if col in automatic and not automatic[col]
                ]
                if unmatched_cols:
                    column_names = ", ".join(
                        re.sub(r"([\\`*_{}\[\]()#+\-.!$>~|])", r"\\\1", col)
                        for col in unmatched_cols
                    )
                    st.warning(
                        "Some columns could not be matched without conflicting values or sufficient data. "
                        f"Assign them manually: {column_names}"
                    )
                if unavailable:
                    st.warning("Some associations refer to FOI columns that are no longer available. Reassign or unassign them.")
                if non_foi_cols:
                    association_hash = hashlib.md5(
                        json.dumps([
                            sorted(non_foi_cols), sorted(foi_cols), unavailable,
                            sorted(automatic.items()), state.get("revision", 0),
                        ]).encode()
                    ).hexdigest()[:8]
                    association_items = sort_items(
                        [{"header": header, "items": columns} for header, columns in association_buckets.items()],
                        multi_containers=True,
                        direction="vertical",
                        key=f"association_sortable_{tbl}_{association_hash}",
                    )
                    if association_items:
                        for entry in association_items:
                            for col in entry["items"]:
                                target = headers[entry["header"]]
                                if target != association_by_col.get(col, ""):
                                    automatic.pop(col, None)
                                    manual.add(col)
                                association_by_col[col] = target
                coordinate_warning_placeholder = st.empty()
        elif unavailable:
            st.warning(
                "Some associations refer to FOI columns that are no longer available. "
                "Restore the FOI columns to review these associations."
            )

        if len(foi_cols) <= 1 and any(
            association_by_col.get(col) and association_by_col[col] not in foi_cols
            for col in foi_cols
        ):
            st.warning(
                "An FOI hierarchy association refers to an unavailable FOI. "
                "Restore the FOI columns to re-evaluate the hierarchy."
            )

        coordinate_cols = {
            col: role for col, role in st.session_state["spatial_deepdive"][tbl].items()
            if role in ("X", "Y", "Z")
        }
        coordinate_targets = {association_by_col.get(col, "") for col in coordinate_cols}
        if coordinate_cols and (
            any(target not in foi_cols for target in coordinate_targets)
            or len(coordinate_targets) > 1
        ):
            details = ", ".join(
                f"{col} ({role}): {association_by_col.get(col) or 'Unassigned'}"
                for col, role in coordinate_cols.items()
            )
            coordinate_warning_placeholder.warning(
                f"Spatial coordinate columns (X, Y, Z) must be assigned to the same FOI. {details}"
            )

        association_mask = active_mask & meta_df["name"].isin(non_foi_cols)
        meta_df.loc[association_mask, "association_internal"] = (
            meta_df.loc[association_mask, "name"].map(association_by_col)
        )
        foi_association_mask = active_mask & meta_df["name"].isin(foi_cols)
        meta_df.loc[foi_association_mask, "association_internal"] = (
            meta_df.loc[foi_association_mask, "name"].map(association_by_col)
        )

        # --- getting information in session state ---

        # Write bucket assignments into the 'concept_role' column of metadata_df.
        meta_df = st.session_state[meta_key][tbl]
        active_mask = ~parent_column_mask(meta_df)
        col_to_uri = {}
        for bucket, bucket_cols in tbl_buckets.items():
            if bucket == "Temporal":
                # use per-column sub-type selection
                tt = st.session_state.get("temporal_deepdive", {}).get(tbl, {})
                for col in bucket_cols:
                    col_to_uri[col] = tt.get(col, "sosa:phenomenonTime")
                continue
            uri = _BUCKET_TO_URI.get(bucket)
            if not uri:
                continue
            for col in bucket_cols:
                col_to_uri[col] = uri

        # Moving a column back to Unsorted explicitly removes its bucket-derived type.
        for col in tbl_buckets.get("Unsorted", []):
            col_to_uri[col] = ""

        existing_concepts_type = meta_df["concept_role"].astype(str).str.strip()
        mapped_concepts = meta_df["name"].map(col_to_uri)
        meta_df.loc[active_mask, "concept_role"] = mapped_concepts.fillna(existing_concepts_type).loc[active_mask].astype(str).str.strip()

        temporal_selection = {
            col: st.session_state["temporal_deepdive"][tbl][col]
            for col in temporal_cols
        }
        mapped_temporal = meta_df["name"].map(temporal_selection)
        temporal_mask = active_mask & mapped_temporal.isin(_TEMPORAL_OPTIONS)
        stale_temporal_mask = (
            active_mask & ~temporal_mask
            & meta_df["concept_uri"].fillna("").astype(str).str.strip().isin(_TEMPORAL_OPTIONS)
        )
        stale_temporal_concept_mask = stale_temporal_mask & (
            meta_df["concept"].fillna("").astype(str).str.strip()
            == meta_df["concept_uri"].fillna("").astype(str).str.strip().str.split(":").str[-1]
        )
        meta_df.loc[stale_temporal_concept_mask, "concept"] = ""
        meta_df.loc[stale_temporal_mask, "concept_uri"] = ""
        if temporal_mask.any():
            meta_df.loc[temporal_mask, "concept"] = mapped_temporal.loc[temporal_mask].str.split(":").str[-1]
            meta_df.loc[temporal_mask, "concept_uri"] = mapped_temporal.loc[temporal_mask]

        # Persist selected FOI classes to metadata concept/concept_uri.
        if "foi_types" not in st.session_state:
            st.session_state["foi_types"] = {}
        foi_tag_by_col = {
            col: st.session_state.get("foi_deepdive", {}).get(tbl, {}).get(col)
            for col in tbl_buckets.get("Feature of Interest (FOI) - ID", [])
        }
        st.session_state["foi_types"][tbl] = {
            col: tag for col, tag in foi_tag_by_col.items() if tag in _FOI_BY_TAG
        }

        mapped_foi_tags = meta_df["name"].map(foi_tag_by_col)
        foi_mask = mapped_foi_tags.isin(_FOI_TAGS) & active_mask
        if foi_mask.any():
            mapped_foi_labels = mapped_foi_tags.map(lambda tag: _FOI_BY_TAG.get(tag, {}).get("label", ""))
            mapped_foi_uris = mapped_foi_tags.map(lambda tag: _FOI_BY_TAG.get(tag, {}).get("concept_uri", ""))

            meta_df.loc[foi_mask, "concept"] = mapped_foi_labels.loc[foi_mask].astype(str).str.strip()
            meta_df.loc[foi_mask, "concept_uri"] = mapped_foi_uris.loc[foi_mask].astype(str).str.strip()

            meta_df.loc[active_mask, "concept"] = meta_df.loc[active_mask, "concept"].astype(str).str.strip()
            meta_df.loc[active_mask, "concept_uri"] = meta_df.loc[active_mask, "concept_uri"].astype(str).str.strip()

        # Explicit opt-out clears FOI class concept fields so matcher can fill later.
        foi_none_mask = mapped_foi_tags.eq(_FOI_NONE_OPTION) & active_mask
        if foi_none_mask.any():
            meta_df.loc[foi_none_mask, "concept"] = ""
            meta_df.loc[foi_none_mask, "concept_uri"] = ""

        # Persist selected spatial roles and map them to semantic geo properties.
        if "spatial_types" not in st.session_state:
            st.session_state["spatial_types"] = {}
        spatial_role_by_col = {
            col: st.session_state.get("spatial_deepdive", {}).get(tbl, {}).get(col)
            for col in tbl_buckets.get("FOI - Spatial Information", [])
        }
        st.session_state["spatial_types"][tbl] = {
            col: role for col, role in spatial_role_by_col.items() if role
        }

        mapped_spatial_roles = meta_df["name"].map(spatial_role_by_col)
        spatial_mask = mapped_spatial_roles.notna() & active_mask
        if spatial_mask.any():
            mapped_spatial_properties = mapped_spatial_roles.map(_SPATIAL_ROLE_TO_PROPERTY)

            # For selected spatial columns: concept is the selected role label.
            meta_df.loc[spatial_mask, "concept"] = mapped_spatial_roles.loc[spatial_mask].astype(str).str.strip()

            # For selected spatial columns: concept_uri is mapped geo property,
            # or blank if the role has no direct URI mapping (e.g. reference systems).
            meta_df.loc[spatial_mask, "concept_uri"] = mapped_spatial_properties.loc[spatial_mask].fillna("").astype(str)

            meta_df.loc[active_mask, "concept"] = meta_df.loc[active_mask, "concept"].astype(str).str.strip()
            meta_df.loc[active_mask, "concept_uri"] = meta_df.loc[active_mask, "concept_uri"].astype(str).str.strip()

        st.session_state[meta_key][tbl] = meta_df

        # --- Derive temporal extent ---
        if "temporal_extent" not in st.session_state:
            st.session_state["temporal_extent"] = {}
        _td = st.session_state.get("temporal_deepdive", {}).get(tbl, {})
        _fit_all = _td.get("__fit_for_all__")
        _t_begin = None
        _t_end = None
        if _fit_all:
            # fit_for_all is {fit_value: temporal feature}; fixed-point extent
            _fit_value, _fit_feature = next(iter(_fit_all.items()))
            _t_begin = _fit_value
            _t_end = _fit_value
        else:
            _temporal_bucket = tbl_buckets.get("Temporal", [])
            _phenom_cols = [c for c in _temporal_bucket if _td.get(c) == "sosa:phenomenonTime"]
            _result_cols = [c for c in _temporal_bucket if _td.get(c) == "sosa:resultTime"]
            _time_col = (_phenom_cols or _result_cols or [None])[0]
            if _time_col:
                _full_df = st.session_state.get("tabular_data_dict", {}).get(tbl)
                if _full_df is not None and _time_col in _full_df.columns:
                    _parsed = pd.to_datetime(_full_df[_time_col], errors="coerce").dropna()
                    if not _parsed.empty:
                        _t_begin = _parsed.min().isoformat()
                        _t_end = _parsed.max().isoformat()
        st.session_state["temporal_extent"][tbl] = {"begin": _t_begin, "end": _t_end}

        meta_df.loc[active_mask]


fit_for_all_rows = []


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


for tbl in st.session_state.get("column_buckets", {}):
    temporal_fit_all = st.session_state.get("temporal_deepdive", {}).get(tbl, {}).get("__fit_for_all__")
    temporal_precision = st.session_state.get("temporal_precision", {}).get(tbl, {}).get("__fit_for_all__")
    temporal_format = _TEMPORAL_PRECISION.get(temporal_precision, temporal_precision or "")
    if temporal_fit_all:
        temporal_value, temporal_type = next(iter(temporal_fit_all.items()))
        if _is_meaningful_fit_value(temporal_value):
            fit_for_all_rows.append({
                "table": tbl,
                "kind": "temporal",
                "key": temporal_type,
                "value": temporal_value,
                "format": temporal_format,
            })

    spatial_fit_all = st.session_state.get("spatial_deepdive", {}).get(tbl, {}).get("__fit_for_all__")
    if spatial_fit_all:
        for spatial_key, spatial_value in spatial_fit_all.items():
            if not _is_meaningful_fit_value(spatial_value):
                continue
            fit_for_all_rows.append({
                "table": tbl,
                "kind": "spatial",
                "key": spatial_key,
                "value": spatial_value,
                "format": "",
            })

if fit_for_all_rows:
    st.markdown("---")
    st.markdown("### Fit-for-all summary")
    st.dataframe(pd.DataFrame(fit_for_all_rows), width="stretch", hide_index=True)