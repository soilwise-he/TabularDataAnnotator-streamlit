import streamlit as st
import pandas as pd
import io
import json
from datetime import datetime
from typing import List, Dict
import os
import hashlib
import re
import numpy as np
from tqdm import tqdm
import requests
import ast
import csv
import sqlite3
from ui.blocks import add_Soilwise_contact_sidebar,add_Soilwise_logo,add_clear_cache_button
from pathlib import Path
from typing import Optional, Sequence, Union
from collections import defaultdict
from util.metadata import apply_new_metadata_info, normalize_metadata_columns, parent_column_mask


st.set_page_config(page_title="Tabular Soil Data Annotation", layout="wide")
add_Soilwise_logo()
add_clear_cache_button(key_prefix="Keyword_Matcher")

meta_key = f"metadata_df"
if isinstance(st.session_state.get(meta_key), dict):
    st.session_state[meta_key] = normalize_metadata_columns(st.session_state[meta_key])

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




def _read_bytes(source: Union[Path, str, "st.runtime.uploaded_file_manager.UploadedFile"]) -> bytes:
    if hasattr(source, "getvalue"):          # UploadedFile
        return source.getvalue()
    return Path(source).read_bytes()         # path-like

@st.cache_resource()
def read_csv_with_sniffer(uploaded_file) -> pd.DataFrame:
    raw = _read_bytes(uploaded_file)
    #raw = uploaded_file.getvalue()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        import chardet
        enc = chardet.detect(raw)["encoding"] or "cp1252"
        text = raw.decode(enc, errors="replace")

    dialect_uploaded = csv.Sniffer().sniff(text, delimiters=[",", ";", "\t", "|"])
    separator_uploaded = dialect_uploaded.delimiter
    df = pd.read_csv(io.StringIO(text), sep=separator_uploaded)
    return df


def download_bytes(content: bytes, filename: str, mime: str = 'application/octet-stream'):
    st.download_button(label=f"Download {filename}", data=content, file_name=filename, mime=mime)

CACHE_FILE = "data/openai_cache.json"



# Cache Management for optimal LLM usage
def load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_cache(cache):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)

def make_hash(context_text: str, variable_names: list,provider:str):
    """Generate a reproducible hash for this exact query."""
    text = provider.strip() + "|" + context_text.strip() + "|" + ",".join(variable_names)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def get_cached_result(context_text, variable_names,provider):
    cache = load_cache()
    key = make_hash(context_text, variable_names,provider)
    return cache.get(key)

def store_result(context_text, variable_names, response_text, provider):
    cache = load_cache()
    key = make_hash(context_text, variable_names,provider)
    old_entry = cache.get(key)

    new_version = (old_entry["version"] + 1) if old_entry else 1
    cache[key] = {
        "context_excerpt": context_text[:500],
        "variables": variable_names,
        "response": response_text,
        "version": new_version,
        "timestamp": datetime.now().isoformat(),
        "provider": provider
    }
    save_cache(cache)

def parse_openai_json(raw_text: str):
    # Remove markdown code fences
    raw_text = re.sub(r"^```(json)?\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)

    # Try to find first {...} block
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in the OpenAI response")
    
    json_str = match.group(0)

    # Parse
    return json.loads(json_str)

def get_response_OpenAI(prompt: str) -> str:
    client = st.session_state.get("openai_client")

    if client is None:
        raise RuntimeError("OpenAI client not configured. Add your OpenAI API key in the sidebar.")
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
    )
    return response.choices[0].message.content 

def get_response_Apertus(prompt: str) -> str:
    
    client = st.session_state.get("apertus_client")
    if client is None:
        raise RuntimeError("Apertus client not configured. Add your Apertus API key in the sidebar.")
    

    url = "https://api.publicai.co/v1/chat/completions"

    payload = {
        "model": "swiss-ai/apertus-8b-instruct",
        "messages": [{"role": "user","content": prompt}
        ]
    }

    resp = client.post(url, json=payload, timeout=600)
    resp.raise_for_status()
    j = resp.json()
    # try to mirror OpenAI chat response shape
    try:
        return j["choices"][0]["message"]["content"]
    except Exception:
        # fallback: return raw json string for debugging
        return json.dumps(j, indent=2, ensure_ascii=False)

# def get_response_Apertus(prompt: str) -> str:


#     messages_think = [
#         {"role": "user", "content": prompt}
#     ]

#     text = Apertus_tokenizer.apply_chat_template(
#         messages_think,
#         tokenize=False,
#         add_generation_prompt=True,
#     )

#     model_inputs = Apertus_tokenizer([text], return_tensors="pt", add_special_tokens=False).to(Apertus_model.device)

#     # Generate the output
#     generated_ids = Apertus_model.generate(**model_inputs)

#     # Get and decode the output
#     output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :]
#     print(Apertus_tokenizer.decode(output_ids, skip_special_tokens=True))

#     return Apertus_tokenizer.decode(output_ids, skip_special_tokens=True)


@st.cache_data(show_spinner=False)
def load_sentence_model(modelname="all-MiniLM-L6-v2"):
    with st.spinner(f"🔄 Loading embedding model '{modelname}'... This may take some time."):
        from sentence_transformers import SentenceTransformer # Heavy loader
        model = SentenceTransformer(modelname)
    return model


def display_source_name(source_id: str | None) -> str | None:
    """Return a user-facing source name while retaining canonical IDs in metadata."""
    if source_id and source_id.startswith("local_vocabularies:"):
        return Path(source_id.removeprefix("local_vocabularies:")).stem
    return source_id


@st.cache_data
def load_vocab_indexes(modelname="all-MiniLM-L6-v2"):
    """Load vocabulary-pipeline FAISS artifacts and matcher-compatible metadata."""
    with st.spinner(f"🔄 Loading FAISS indexes and vocabulary for '{modelname}'..."):
        import faiss # Heavy loader

        # Loading in FAISS indexes of preprocessed vocab embeddings
        index_lib = faiss.read_index(f"data/vocabulary-{modelname.replace('/','--')}.index")

        # Loading library
        meta_data_lib = np.load(
            f"data/vocabulary-{modelname.replace('/','--')}-meta.npz", allow_pickle=True
        )
        # The pipeline's canonical fields are concept_uri, source_id, label_type,
        # and definition_en.  Keep the matcher on its existing display fields while
        # accepting both its legacy archive schema and the canonical one.
        raw_metadata = meta_data_lib["id_to_meta"].item()
        meta_data_dict = {}
        for identifier, item in raw_metadata.items():
            metadata = dict(item)
            metadata.setdefault("uri", metadata.get("concept_uri"))
            metadata.setdefault("source", metadata.get("source_id"))
            metadata.setdefault("QC_label", metadata.get("label_type"))
            metadata.setdefault("definition", metadata.get("definition_en"))
            metadata["source"] = display_source_name(metadata.get("source"))
            if not metadata.get("uri") or not metadata.get("label"):
                raise ValueError(
                    "Vocabulary metadata must provide either canonical "
                    "'concept_uri'/'label' fields or legacy 'uri'/'label' fields."
                )
            meta_data_dict[int(identifier)] = metadata

    return index_lib, meta_data_dict


@st.cache_data(show_spinner=False)
def load_ansis_unit_maps_from_sqlite(db_path: str = "data/vocabulary.sqlite"):
    """Load ANSIS unit/kind metadata keyed by concept URI from SQLite."""
    database_path = Path(db_path)
    if not database_path.exists():
        raise FileNotFoundError(f"Vocabulary SQLite database not found: {database_path}")

    applicable_unit_map = {}
    quantity_kind_map = {}

    with sqlite3.connect(database_path) as con:
        cur = con.cursor()
        rows = cur.execute(
            """
            SELECT concept_uri, metadata_json
            FROM vocabulary
            WHERE lower(source_id) LIKE '%ansis%'
            """
        ).fetchall()

    for concept_uri, metadata_json in rows:
        if not metadata_json:
            continue
        try:
            metadata = json.loads(metadata_json)
        except json.JSONDecodeError:
            continue

        applicable_unit = metadata.get("applicable_unit") or metadata.get("applicableUnit")
        quantity_kind = metadata.get("quantity_kind") or metadata.get("quantityKind")

        if applicable_unit:
            applicable_unit_map[concept_uri] = applicable_unit
        if quantity_kind:
            quantity_kind_map[concept_uri] = quantity_kind

    return applicable_unit_map, quantity_kind_map

def embed_vocab(word, definition=None, alpha=0.6):
    """
        Generates a semantic embedding for a given word, optionally influenced by its definition.

        Parameters:
        ----------
        word : str
            The target word to embed.
        definition : str or list, optional
            A textual definition or list of definitions to enrich the word embedding.
            If None or invalid, the word embedding is used alone.
        alpha : float, default=0.8
            Weighting factor between the word and definition embeddings.
            - alpha = 1.0: use only the word embedding
            - alpha = 0.0: use only the definition embedding
            - 0.0 < alpha < 1.0: blend both embeddings

        Returns:
        -------
        np.ndarray
            A normalized vector representing the blended embedding.
    """
    # encode separately
    emb_word = model.encode(word, normalize_embeddings=True)
    
    # definition embedding
    if definition and isinstance(definition, str) and definition.strip() and definition.lower() != 'nan':
        emb_def = model.encode(definition, normalize_embeddings=True)
    elif isinstance(definition, list) and len(definition) > 0:
        emb_def_list = model.encode(definition, normalize_embeddings=True)
        emb_def = emb_def_list.mean(axis=0)
    else:
        emb_def = emb_word
    
    # weighted combination
    vec = alpha * emb_word + (1 - alpha) * emb_def
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec

@st.cache_resource
def find_nearest_vocab(df_descriptions, _index_lib, meta_data_dict, k_nearest=4)-> Dict:
    """
    Find nearest vocabulary matches for each variable description
    using both prefLabel and altLabel indexes.
    Deduplicate URIs with preference for prefLabel matches.
    Return all unique URIs sorted by similarity.
    """
    matches = []

    for _, row in tqdm(df_descriptions.iterrows(), total=len(df_descriptions), desc="🔍 Matching with vocabulary"):
        query = row["name"]
        definition = row["description"]
        q_emb = embed_vocab(query, definition).astype("float32").reshape(1, -1)

        # Search in combined index
        D_match, I_match = _index_lib.search(q_emb, k=k_nearest)

        # to get a 1D array
        indices = I_match.flatten()
        distances = D_match.flatten()

        # Combine all into a flat list of dicts.
        # The FAISS index is inner-product on normalized vectors, so convert
        # similarity to a true distance-like value where smaller is better.
        combined = [
            {
                "query": query,
                "definition": definition,
                "id": f"{query}__{int(idx)}",
                **meta_data_dict[int(idx)],  # unpack nested keys
                "Distance": float(1.0 - dist),
            }
            for idx, dist in zip(indices, distances)
            if idx in meta_data_dict
        ]

        df_comb = pd.DataFrame(combined)

        # Smaller distances are better. Prefer prefLabels only when distances are otherwise tied.
        df_comb = df_comb.sort_values(
            by=["QC_label", "Distance"],
            ascending=[True, True],
            key=lambda col: col.map({"prefLabel": 0, "altLabel": 1}).fillna(2) if col.name == "QC_label" else col
        )

        # Deduplicate URIs — keep prefLabel version if present
        df_comb = df_comb.drop_duplicates(subset="uri", keep="first")

        df_comb = df_comb.sort_values(by="Distance", ascending=True)

        matches.extend(df_comb.to_dict(orient="records"))

    # #  Final global sort on similarity
    # if matches:
    #     df_out = pd.DataFrame(matches).sort_values(by="Similarity", ascending=True)

    return matches


def add_visual_row_group(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a 'Group' emoji/marker column based on changes in the 'query' column.
    Works safely in st.data_editor (no styling applied).
    """
    query_change = df["query"].ne(df["query"].shift()).cumsum()
    df = df.copy()
    df["Group Marker"] = query_change.map(lambda x: "🔶" if x % 2 == 0 else "🔷") # other emoji options: ⬛⬜
    # Optionally move marker column to the front
    df.insert(0, " ", df.pop("Group Marker"))
    return df

def make_clickable_links(uris):
    # Convert list of URIs into HTML links separated by commas
    return ", ".join(f'<a href="{u}" target="_blank">{u}</a>' for u in uris)


def sources_selector_ncols(unique_sources, key_prefix="src", n=4):
    """
    Render sources as checkboxes in 3 columns with Select all / Deselect all buttons.
    Returns: list[str] of selected sources.
    """
    unique_sources = list(unique_sources)  # ensure indexable
    unique_sources_sorted = sorted(unique_sources)

    # --- Buttons row
    c1, c2, c3 = st.columns([1, 1, 3])
    with c1:
        select_all = st.button("Select all", width='stretch',icon="✅")
    with c2:
        deselect_all = st.button("Deselect all", width='stretch',icon="🟩")

    # Apply button actions by updating session_state for all checkbox keys
    if select_all:
        for s in unique_sources_sorted:
            st.session_state[f"{key_prefix}_{s}"] = True

    if deselect_all:
        for s in unique_sources_sorted:
            st.session_state[f"{key_prefix}_{s}"] = False

    st.write("Select sources:")

    # --- 3 column checkbox grid
    cols = st.columns(n)
    selected = []

    for i, s in enumerate(unique_sources_sorted):
        col = cols[i % n]
        with col:
            # Initialize default only once (if key not present)
            k = f"{key_prefix}_{s}"
            if k not in st.session_state:
                st.session_state[k] = True  # default checked

            checked = st.checkbox(s, key=k)
            if checked:
                selected.append(s)

    return selected

def is_allowed_source(meta_id, meta_data_dict, selected_sources):
    """
    Returns True if the metadata item belongs to a selected source.
    - If selected_sources is empty → allow nothing
    - If source is missing → exclude
    """
    if not selected_sources:
        return False

    meta = meta_data_dict.get(meta_id)
    if not meta:
        return False

    return meta.get("source") in selected_sources

def _default_for_value(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return None
    if isinstance(v, str):
        return ""
    if isinstance(v, list):
        return []
    if isinstance(v, dict):
        return {}
    return None

def make_blank_hit_smart(query, hits, force_keys=("query", "source")):
    sample = {}
    keys = set()

    for h in hits:
        if not isinstance(h, dict):
            continue
        keys.update(h.keys())
        for k, v in h.items():
            if k not in sample and v is not None:
                sample[k] = v

    keys.update(force_keys)

    blank = {k: _default_for_value(sample.get(k)) for k in keys}
    blank["query"] = query
    return blank


def _clear_vocab_widget_state_for_table(table_key: str) -> None:
    """Clear widget/session keys that are scoped to one matcher table tab."""
    key_text = str(table_key)
    for state_key in list(st.session_state.keys()):
        if (
            state_key.startswith(f"radio_{key_text}_")
            or state_key.startswith(f"custom_uri_{key_text}_")
            or state_key.startswith(f"k_nearest_{key_text}_")
            or state_key == f"_sel_hash_{key_text}"
        ):
            del st.session_state[state_key]


def _prune_vocab_state_for_removed_tables(active_table_keys: set[str]) -> None:
    """Drop stale matcher state for tables that no longer exist in metadata."""
    dict_state_keys = [
        "vocab_oversized_matching_results",
        "vocab_matching_results",
        "vocab_row_selection",
        "vocab_row_selection_status",
        "vocab_custom_uri",
        "df_selection_keywords",
    ]

    for dict_key in dict_state_keys:
        table_map = st.session_state.get(dict_key)
        if not isinstance(table_map, dict):
            continue
        stale_keys = [k for k in list(table_map.keys()) if str(k) not in active_table_keys]
        for stale_key in stale_keys:
            table_map.pop(stale_key, None)
            _clear_vocab_widget_state_for_table(stale_key)


def _prune_vocab_results_for_parent_columns(metadata_dict: dict) -> None:
    for key, metadata in metadata_dict.items():
        eligible_names = set(metadata.loc[~parent_column_mask(metadata), "name"])
        removed_ids = set()

        raw_results = st.session_state.get("vocab_oversized_matching_results", {})
        if key in raw_results:
            removed_ids.update(
                hit.get("id") for hit in raw_results[key] if hit.get("query") not in eligible_names
            )
            raw_results[key] = [
                hit for hit in raw_results[key] if hit.get("query") in eligible_names
            ]

        grouped_results = st.session_state.get("vocab_matching_results", {})
        if key in grouped_results:
            removed_ids.update(
                hit.get("id")
                for query, hits in grouped_results[key].items() if query not in eligible_names
                for hit in hits
            )
            grouped_results[key] = {
                query: hits for query, hits in grouped_results[key].items()
                if query in eligible_names
            }

        selections = st.session_state.get("vocab_row_selection", {}).get(key, {})
        for hit_id in removed_ids:
            selections.pop(hit_id, None)

        custom_uris = st.session_state.get("vocab_custom_uri", {}).get(key, {})
        for query in list(custom_uris):
            if query not in eligible_names:
                del custom_uris[query]

        selected_frames = st.session_state.get("df_selection_keywords", {})
        if key in selected_frames and "query" in selected_frames[key].columns:
            selected_frames[key] = selected_frames[key].loc[
                selected_frames[key]["query"].isin(eligible_names)
            ].copy()

        unit_guesses = st.session_state.get("ansis_UoM", {}).get(key, {})
        for query in list(unit_guesses):
            if query not in eligible_names:
                del unit_guesses[query]


@st.cache_resource()
def get_UoM_Ansis_guess(dict_vocab:Dict, dicts_selection:Dict)-> Dict:
    results_dict = defaultdict(dict)
    for key, k_dict in dict_vocab.items():

        dict_selection = dicts_selection.get(key, {})

        results_dict[key]= defaultdict(dict)
        filtered_results_ansis = [
            hit for hit in k_dict
            if str(hit.get("source", "")).casefold() == "ansis"
        ]
        for hit in k_dict:
            results_dict[key][hit.get('query')]=defaultdict(dict)

        for hit in filtered_results_ansis:
            selected = dict_selection[hit.get('id')]
            hit['Selected'] = selected
            uri = hit.get("uri")
            hit['applicableUnit'] = applicable_unit_map.get(uri,'')
            hit['quantityKind'] = quantity_kind_map.get(uri,'')
            results_dict[key][hit.get('query')].setdefault("Potential_UoM", []).append((hit['applicableUnit'],hit['quantityKind']))
            if selected:
                results_dict[key][hit.get('query')]['selected_UoM'] = (hit['applicableUnit'],hit['quantityKind'])
            
        return results_dict


@st.fragment
def _render_vocab_tab(key):
    """Render one vocabulary-matching tab as a fragment (partial rerun on interaction)."""
    meta_df = st.session_state["metadata_df"][key]
    eligible_metadata = meta_df.loc[~parent_column_mask(meta_df)]
    eligible_names = set(eligible_metadata["name"])
    grouped_sorted = {
        query: hits for query, hits in st.session_state["vocab_matching_results"][key].items()
        if query in eligible_names
    }

    if key not in st.session_state["vocab_custom_uri"]:
        st.session_state["vocab_custom_uri"][key] = {}

    query_list = list(grouped_sorted.keys())

    # Build a lookup for query descriptions from the metadata table
    query_desc_map = {}
    if "name" in eligible_metadata.columns and "description" in eligible_metadata.columns:
        for _, r in eligible_metadata[["name", "description"]].iterrows():
            desc = r["description"]
            if isinstance(desc, str) and desc.strip():
                query_desc_map[r["name"]] = desc

    for query in query_list:
        hits_all = grouped_sorted[query]

        with st.expander(f"**{query}**", expanded=True):
            # Show the variable's own description from the metadata table
            q_desc = query_desc_map.get(query)
            if q_desc:
                st.caption(f"📋 {q_desc}")

            col_radio, col_k = st.columns([6, 1])

            with col_k:
                k_nearest_key = f"k_nearest_{key}_{query}"
                k_nearest = st.number_input(
                    " \# of suggestions",
                    min_value=1, max_value=min(50, len(hits_all)),
                    value=min(5, len(hits_all)),
                    key=k_nearest_key,
                )

            hits_display = hits_all[:k_nearest]

            # Build radio options: None, hits, Custom URI
            option_ids = (
                ["__none__"]
                + [h["id"] for h in hits_display]
                + ["__custom__"]
            )

            # Build display labels (first line: label + source + distance)
            def _fmt(opt, _hits=hits_display):
                if opt == "__none__":
                    return "⛔ None (no match)"
                if opt == "__custom__":
                    return "✏️ Custom URI"
                for h in _hits:
                    if h["id"] == opt:
                        dist = h.get("Distance")
                        dist_str = f"(dist: {dist:.4f})" if isinstance(dist, (int, float)) else ""
                        return (
                            f"{h['label']}  —  {h.get('source', '')}  "
                            f"{dist_str}"
                        )
                return opt

            # Build captions (second line: description/definition)
            def _caption(opt, _hits=hits_display):
                if opt in ("__none__", "__custom__"):
                    return ""
                for h in _hits:
                    if h["id"] == opt:
                        defn = h.get("definition") or h.get("description") or ""
                        if not isinstance(defn, str):
                            return ""
                        return defn
                return ""

            captions = [_caption(o) for o in option_ids]

            radio_key = f"radio_{key}_{query}"

            # If the stored selection is no longer in the visible options
            # (e.g. k_nearest decreased), reset to closest hit.
            if st.session_state.get(radio_key) not in option_ids:
                st.session_state[radio_key] = option_ids[1] if len(option_ids) > 2 else "__none__"

            with col_radio:
                selected = st.radio(
                    f"Select match for *{query}*",
                    options=option_ids,
                    format_func=_fmt,
                    captions=captions,
                    key=radio_key,
                    label_visibility="collapsed",
                )

            # Show custom URI input when that option is chosen
            if selected == "__custom__":
                custom_val = st.session_state["vocab_custom_uri"][key].get(query, "")
                custom_uri = st.text_input(
                    "Enter custom URI:",
                    value=custom_val,
                    key=f"custom_uri_{key}_{query}",
                )
                st.session_state["vocab_custom_uri"][key][query] = custom_uri

            # Show details of selected hit
            if selected not in ("__none__", "__custom__"):
                for h in hits_display:
                    if h["id"] == selected:
                        if h.get("uri"):
                            st.caption(f"🔗 {h['uri']}")
                        break

    # --- Derive backward-compatible session state ---
    if key in st.session_state.get("vocab_row_selection", {}):
        for rid in st.session_state["vocab_row_selection"][key]:
            st.session_state["vocab_row_selection"][key][rid] = False

    all_selected_rows = []
    for query in query_list:
        hits_all = grouped_sorted[query]
        radio_key = f"radio_{key}_{query}"
        sel = st.session_state.get(radio_key, "__none__")

        if sel not in ("__none__", "__custom__"):
            st.session_state["vocab_row_selection"][key][sel] = True
            for h in hits_all:
                if h["id"] == sel:
                    all_selected_rows.append(h)
                    break
        elif sel == "__custom__":
            custom_uri = st.session_state["vocab_custom_uri"][key].get(query, "")
            if custom_uri:
                all_selected_rows.append({
                    "query": query,
                    "label": "",
                    "uri": custom_uri,
                    "source": "manual",
                    "id": f"{query}__custom",
                    "Distance": 0.0,
                })

    selected_rows_df = pd.DataFrame(all_selected_rows) if all_selected_rows else pd.DataFrame()
    st.session_state["df_selection_keywords"][key] = selected_rows_df
    
    # Anchor link to scroll back to the top of the matching section
    st.markdown(
        '<a href="#vocab-match-anchor" style="text-decoration:none;">⬆ Back to top</a>',
        unsafe_allow_html=True,
    )
    


    # --- Summary of selections ---
    unique_queries = query_list

    if not selected_rows_df.empty:
        st.markdown("##### ➜ Selected Matches")

        summary_df = (
            selected_rows_df
            .groupby("query", sort=False, as_index=False)
            .agg({
                "label": lambda x: list(set(x)),
                "uri": lambda x: list(set(x)),
            })
        )

        missing = [q for q in unique_queries if q not in summary_df["query"].values]
        if missing:
            df_missing = pd.DataFrame({
                "query": missing,
                "label": [[] for _ in missing],
                "uri":   [[] for _ in missing],
            })
            summary_df = pd.concat([summary_df, df_missing], ignore_index=True)

        # summary_df["element_uri"] = summary_df.apply(
        #     lambda row: {label: uri for label, uri in zip(row["label"], row["uri"])},
        #     axis=1,
        # )
        summary_df["concept_uri"] = summary_df["uri"].apply(lambda x: x[0] if x else "")

        summary_df["query"] = pd.Categorical(
            summary_df["query"], categories=unique_queries, ordered=True
        )
        summary_df = summary_df.sort_values("query").reset_index(drop=True)
        summary_df["label"] = summary_df["label"].apply(lambda x: ", ".join(x))
        summary_df["uri"] = summary_df["uri"].apply(lambda x: " || ".join(x))
        st.dataframe(
            summary_df,
            column_config={
                "query": st.column_config.TextColumn(label="variable"),
                "uri": st.column_config.LinkColumn(),
                "concept_uri": None,
            },
        )

        summary_df = summary_df.rename(columns={"query": "name", "label": "concept"})
        updated_metadata = apply_new_metadata_info(
            {key: summary_df}, {key: eligible_metadata}, overwrite='yes_incl_blanks'
        )[key]
        updated_columns = [col for col in summary_df.columns if col != "name" and col in meta_df.columns]
        meta_df.loc[~parent_column_mask(meta_df), updated_columns] = updated_metadata[updated_columns]

    else:
        st.info("No rows selected.")

    # Propagate selection changes to the full page (outside this fragment).
    # Hash the current selections; only trigger an app-level rerun when something changed
    # to avoid an infinite rerun loop.
    _sel_hash = hashlib.md5(
        json.dumps(all_selected_rows, sort_keys=True, default=str).encode()
    ).hexdigest()
    _prev_hash_key = f"_sel_hash_{key}"
    if st.session_state.get(_prev_hash_key) != _sel_hash:
        st.session_state[_prev_hash_key] = _sel_hash
        st.rerun(scope="app")


# PIN -------------------- UI --------------------
st.title("🕵️ STEP 3 : Keyword Matching")

st.markdown("""
This step links your column names to standardised vocabulary terms from scientific thesauri (e.g. ANSIS, AGROVOC, GLOSIS).

**How it works:**
1. Select the vocabulary **sources** you want to select from, this can also be adapted later.
2. Click **Find Vocabulary Terms In Thesaurus**. The tool uses a semantic embedding model to find the closest matching terms (nearest neighbors) for each variable.
3. For each variable, review the suggested matches and pick the best one (or enter a custom URI). You have the option to get more suggestions by increasing the number of nearest neighbors.
4. If none of the suggestions are suitable, you can select "None (no match)" to indicate that no match was found. Please consider in this case to contact a domain expert to add the missing concept to a vocabulary. This will increase the FAIRness of your dataset and help the community.


> ⚠️ **Important:** Variable descriptions (added in Step 2) are practically essential for good matching. Short or cryptic column names alone are rarely enough. The model blends the variable name *and* its description when searching, and without a description the results are often too generic to be useful.
""")

st.markdown(""" --- """)

if meta_key not in st.session_state or st.session_state.get(meta_key) is None:
    st.info("No metadata found. Please upload a data file with recognizable columns or a metadata file in step 1 to proceed with keyword matching.")
    
else:
    meta_dict= st.session_state[meta_key]
    _prune_vocab_state_for_removed_tables({str(k) for k in meta_dict.keys()})
    _prune_vocab_results_for_parent_columns(meta_dict)
    st.markdown("### Element matcher")

    modelname = "models_local/all-MiniLM-L6-v2"
    model = load_sentence_model(modelname = modelname)

    
    index_vocabs, dict_vocabs = load_vocab_indexes(modelname = modelname)
    unique_sources = {
        v.get("source")
        for v in dict_vocabs.values()
        if v.get("source")
    }

    vocab_list = [v["label"] for v in dict_vocabs.values() if "label" in v]

    selected_sources = sources_selector_ncols(unique_sources)


    if "vocab_oversized_matching_results" not in st.session_state:
        st.session_state["vocab_oversized_matching_results"] = {}


    if "vocab_row_selection" not in st.session_state:
        st.session_state["vocab_row_selection"] = {}

    if "vocab_row_selection_status" not in st.session_state:
        st.session_state["vocab_row_selection_status"] = {}

    if "df_selection_keywords" not in st.session_state:
        st.session_state["df_selection_keywords"] = {}
    
    # Scroll anchor
    st.markdown('<a id="vocab-match-anchor"></a>', unsafe_allow_html=True)


    if st.button("Find Vocabulary Terms In Thesaury"):

        # _EXCLUDED_ELEMENTS = {"sosa:FeatureOfInterest", "schema:Property", "geo:Feature", "sosa:phenomenonTime", "sosa:resultTime"}
        _EXCLUDED_ELEMENTS = {"sosa:FeatureOfInterest","geo:Feature", "sosa:phenomenonTime", "sosa:resultTime", ""}

        for key, meta_df in meta_dict.items():
            # Force a clean rebuild of tab state for this table on every new run.
            _clear_vocab_widget_state_for_table(key)

            meta_df_for_matching = meta_df.loc[~parent_column_mask(meta_df)]
            if "concept_role" in meta_df_for_matching.columns:
                # Skip excluded role types only when a concept is already present.
                concept_role_values = meta_df_for_matching["concept_role"].fillna("").astype(str).str.strip()
                in_excluded_type = concept_role_values.isin(_EXCLUDED_ELEMENTS)

                concept_values = meta_df_for_matching.get("concept", pd.Series("", index=meta_df_for_matching.index)).fillna("").astype(str).str.strip()
                concept_uri_values = meta_df_for_matching.get("concept_uri", pd.Series("", index=meta_df_for_matching.index)).fillna("").astype(str).str.strip()

                empty_tokens = {"", "none", "null", "nan"}
                has_concept_info = (~concept_values.str.lower().isin(empty_tokens)) | (~concept_uri_values.str.lower().isin(empty_tokens))

                # Keep rows in matcher when concept is still missing, even for geo/time roles.
                should_skip = in_excluded_type & has_concept_info
                meta_df_for_matching = meta_df_for_matching[~should_skip]

            
            with st.spinner(f"🔎 Finding nearest vocabulary terms - {key}..."):
                raw_result_listdict = find_nearest_vocab(
                    meta_df_for_matching,             # dataframe with searchterm. necesarry columns; ["Variable", "Description"]
                    _index_lib=index_vocabs,          # FAISS index
                    meta_data_dict=dict_vocabs,      # mapping dict
                    k_nearest=50
                )
            
            st.session_state["vocab_oversized_matching_results"][key] = raw_result_listdict
            st.session_state["vocab_row_selection"][key] = {}
            for result in raw_result_listdict:
                key_result = result.get('id')
                st.session_state["vocab_row_selection"][key][key_result]=False
            st.session_state["vocab_row_selection_status"][key]="initialised"
        

        st.success("✅ Matching complete!")

    if "vocab_matching_results" not in st.session_state:
        st.session_state["vocab_matching_results"] = {}


    if st.session_state["vocab_oversized_matching_results"]:

        if not selected_sources:
            st.warning("⚠️ Please select at least one vocabulary source.")
            st.stop()

        for key, k_dict in st.session_state["vocab_oversized_matching_results"].items():
            filtered_results = [
                hit for hit in k_dict
                if hit.get("source") in selected_sources
            ]

            grouped = defaultdict(list)
            for hit in filtered_results:
                grouped[hit["query"]].append(hit)

            # keep filtered-out items and return blanks
            original_headers = list(dict.fromkeys(hit.get("query") for hit in k_dict))
            
            grouped_incl_blank = {
                q: grouped.get(q, [make_blank_hit_smart(q, k_dict)])
                for q in original_headers
            }


            # Store all filtered+sorted hits per query (sliced later by k_nearest input)
            grouped_sorted = {}
            keys_closest_filtered = []
            for query, hits in grouped_incl_blank.items():
                hits_sorted = sorted(hits, key=lambda x: x["Distance"])
                keys_closest_filtered.append(hits_sorted[0]["id"])
                grouped_sorted[query] = hits_sorted

            st.session_state["vocab_matching_results"][key] = grouped_sorted

            # Auto-select the closest hit per query on first run
            if st.session_state["vocab_row_selection_status"][key] == "initialised":
                for query, hits_sorted in grouped_sorted.items():
                    radio_key = f"radio_{key}_{query}"
                    if radio_key not in st.session_state:
                        st.session_state[radio_key] = hits_sorted[0]["id"]
                # Keep vocab_row_selection in sync for downstream UoM code
                for kid in keys_closest_filtered:
                    st.session_state["vocab_row_selection"][key][kid] = True
                st.session_state["vocab_row_selection_status"][key] = "first proces done"


    if "vocab_custom_uri" not in st.session_state:
        st.session_state["vocab_custom_uri"] = {}

    if st.session_state["vocab_matching_results"]:



        tab_labels_matching = list(st.session_state["vocab_matching_results"].keys())
        tabs_matching = st.tabs(tab_labels_matching)

        st.divider()
        for tab_idx, (tab, key) in enumerate(zip(tabs_matching, tab_labels_matching), start=1):
            with tab:
                _render_vocab_tab(key)

                # Anchor link to scroll back to the top of the matching section
                st.markdown(
                    '<a href="#vocab-match-anchor" style="text-decoration:none;">⬆ Back to top</a>',
                    unsafe_allow_html=True,
                )


    # Prep UoM section with Ansis links
    if st.session_state["vocab_oversized_matching_results"]:

        try:
            applicable_unit_map, quantity_kind_map = load_ansis_unit_maps_from_sqlite()
        except Exception as exc:
            st.warning(
                f"Could not load metadata from SQLite ({exc}). "
                "Unit suggestions may be incomplete."
            )
            applicable_unit_map, quantity_kind_map = {}, {}

        for key, meta_df in meta_dict.items():
            if "ansis_UoM" not in st.session_state:
                st.session_state["ansis_UoM"] = defaultdict(dict)

            dict_selection = st.session_state["vocab_row_selection"]
            st.session_state["ansis_UoM"] = get_UoM_Ansis_guess(st.session_state["vocab_oversized_matching_results"], dict_selection)




    

    st.markdown("#### Current state of your metadata table:")

    # Create one tab per key
    tab_labels = list(st.session_state[meta_key].keys())
    tabs = st.tabs(tab_labels)
    error_handling_tabs = st.empty()
    error_tabs = []

    for tab, key in zip(tabs, tab_labels):
        df = st.session_state[meta_key][key]
        with tab:
            st.dataframe(df.loc[~parent_column_mask(df)])


# -------------------- reach us --------------------
add_Soilwise_contact_sidebar()
