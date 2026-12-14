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


@st.cache_data(show_spinner=False)
def _load_foi_concepts() -> list[dict[str, str | list[str]]]:
    """Load configurable FOI class concepts for the deepdive selector."""
    profile_file = Path(__file__).resolve().parents[1] / "data" / "domain_profiles" / "soil_observation" / "foi_concepts.json"
    fallback = [{
        "tag": "feature_of_interest",
        "label": "FeatureOfInterest",
        "concept_uri": "sosa:FeatureOfInterest",
        "description": "Default FOI concept.",
        "aliases": [],
    }]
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
                normalized.append({
                    "tag": tag,
                    "label": label,
                    "concept_uri": concept_uri,
                    "description": str(concept.get("description", "")).strip(),
                    "aliases": concept.get("aliases", []),
                })
            if normalized:
                return normalized
    except Exception:
        pass
    return fallback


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
_FOI_BY_TAG = {entry["tag"]: entry for entry in _FOI_CONCEPTS}
_FOI_BY_URI = {entry["concept_uri"]: entry for entry in _FOI_CONCEPTS}
_FOI_TAGS = list(_FOI_BY_TAG.keys())
_FOI_NONE_OPTION = "__none__"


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

        # Keep only the leftmost FOI-ID match; demote the rest to Unsorted.
        foi_id_key = "Feature of Interest (FOI) - ID"
        if len(buckets[foi_id_key]) > 1:
            # Preserve original left-to-right order (cols list) to find leftmost.
            ordered = [c for c in cols if c in buckets[foi_id_key]]
            buckets["Unsorted"] = ordered[1:] + buckets["Unsorted"]
            buckets[foi_id_key] = [ordered[0]]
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
                st.caption("For each Feature of Interest ID column, select the matching FOI class.")
                for fcol in foi_cols:
                    current_tag = st.session_state["foi_deepdive"][tbl].get(fcol)
                    if current_tag not in _FOI_BY_TAG:
                        _existing_uri_series = st.session_state["metadata_df"][tbl].loc[
                            st.session_state["metadata_df"][tbl]["name"] == fcol,
                            "concept_uri",
                        ]
                        _existing_uri = ""
                        if not _existing_uri_series.empty:
                            _existing_uri = str(_existing_uri_series.iloc[0]).strip()
                        current_tag = _FOI_BY_URI.get(_existing_uri, {}).get("tag", _FOI_TAGS[0])

                    description_fcol = st.session_state["metadata_df"][tbl][st.session_state["metadata_df"][tbl]["name"] == fcol]["description"].iloc[0]
                    desc = "-> " + description_fcol if description_fcol else ""
                    st.markdown(
                        f"**{fcol}**"
                        + (f"<br><span style='font-size:0.8em;opacity:0.6;'>{desc}</span>" if desc else ""),
                        unsafe_allow_html=True,
                    )
                    selected_tag = st.selectbox(
                        f"FOI class for {fcol}",
                        options=[_FOI_NONE_OPTION] + _FOI_TAGS,
                        index=([_FOI_NONE_OPTION] + _FOI_TAGS).index(current_tag) if current_tag in _FOI_TAGS else 0,
                        format_func=lambda tag: "No class (let matcher decide)" if tag == _FOI_NONE_OPTION else _FOI_BY_TAG[tag]["label"],
                        key=f"foi_class_{tbl}_{fcol}",
                    )
                    st.session_state["foi_deepdive"][tbl][fcol] = selected_tag

                    if selected_tag == _FOI_NONE_OPTION:
                        st.caption("FOI class left unassigned. A matcher can assign it later.")
                    else:
                        selected_entry = _FOI_BY_TAG[selected_tag]
                        if selected_entry.get("description"):
                            st.caption(selected_entry["description"])
                        selected_uri = str(selected_entry.get("concept_uri", "")).strip()
                        if selected_uri:
                            st.caption(f"URI: {selected_uri}")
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