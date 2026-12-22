"""Convert DataAnnotator metadata to RML (Resource Description Framework Mapping Language).

The module is dependency-free and can be called directly from Streamlit or any Python context::

    from util.rml_profile_api import build_rml
    result = build_rml(metadata_by_table, base_uri="https://soilwise.eu/data/")

RML is a W3C standard for describing how to transform tabular data (CSV, databases) into RDF triples.
This module generates RML (Turtle format) from soil observation metadata, including:
- Semantic property mappings (concept_uri, method_uri, unit_uri)
- Derived columns with GREL regex extraction functions
- Shared feature identities and hierarchical relationships across tables
- Namespace management and validation warnings

``create_fastapi_app`` is an optional adapter for future HTTP deployment;
it imports FastAPI only when that adapter is used. All exporter logic remains
stateless and independent of Streamlit session state.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any
from urllib.parse import quote, urlsplit


# Default RML namespaces and prefixes
DEFAULT_NAMESPACES = {
    "ex": "http://example.org/",
    "rml": "http://semweb.mmlab.be/ns/rml#",
    "rr": "http://www.w3.org/ns/r2rml#",
    "ql": "http://semweb.mmlab.be/ns/ql#",
    "grel": "http://users.ugent.be/~bjdmeest/function/grel.ttl#",
    "fnml": "http://semweb.mmlab.be/ns/fnml#",
    "fno": "https://w3id.org/function/ontology#",
    "idlab-fn": "http://example.com/idlab/function/",
    "sosa": "http://www.w3.org/ns/sosa/",
    "time": "http://www.w3.org/2006/time#",
    "qudt": "http://qudt.org/1.1/schema/qudt#",
    "qudt_schema": "http://qudt.org/schema/qudt/",
    "qudt_unit": "http://qudt.org/vocab/unit/",
    "dcterms": "http://purl.org/dc/terms/",
    "geo": "http://www.w3.org/2003/01/geo/wgs84_pos#",
    "schema": "https://schema.org/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "dcat": "http://www.w3.org/ns/dcat#",
    "envo": "http://purl.obolibrary.org/obo/ENVO_",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
}

XSD_TYPES = set(
    "anyURI base64Binary boolean date dateTime dateTimeStamp decimal integer long int short byte "
    "nonNegativeInteger positiveInteger unsignedLong unsignedInt unsignedShort unsignedByte "
    "nonPositiveInteger negativeInteger double duration dayTimeDuration yearMonthDuration float "
    "gDay gMonth gMonthDay gYear gYearMonth hexBinary QName string normalizedString token "
    "language Name NMTOKEN time".split()
)
SPECIAL_DATATYPES = {
    "codelist": "http://www.w3.org/2001/XMLSchema#string",
    "number": "http://www.w3.org/2001/XMLSchema#double",
    "xml": "http://www.w3.org/1999/02/22-rdf-syntax-ns#XMLLiteral",
    "html": "http://www.w3.org/1999/02/22-rdf-syntax-ns#HTML",
    "json": "http://www.w3.org/ns/csvw#JSON",
}
DATE_TYPES = {"date", "dateTime", "dateTimeStamp", "time", "gDay", "gMonth", "gMonthDay", "gYear", "gYearMonth"}
FK_TARGET_FIELD = "fk_target"

ISO28258_prefix = "http://w3id.org/glosis/model/iso28258/2013/"
# Child-to-parent defaults for structural feature relationships, not subclasses.
SOIL_FOI_HIERARCHY = {
    "profile": "soilplot",
    "soilplot": "soilsite",
    "profileelement": "profile",
    "specimen": "profileelement", #TODO: check
}

@dataclass
class RMLExportRequest:
    """JSON-compatible input for the RML exporter.

    ``metadata_by_table`` is the app's ``metadata_df`` represented as JSON:
    each table key maps to an array of metadata records describing columns.
    """

    metadata_by_table: dict[str, list[dict[str, Any]]]
    base_uri: str = "https://example.com"
    namespaces: dict[str, str] = field(default_factory=dict)
    foi_hierarchy: dict[str, str] = field(default_factory=dict)
    dry_run: bool = False
    sources: dict[str, str] = field(default_factory=dict)
    data_by_table: dict[str, list[dict[str, str | None]]] | None = None

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> RMLExportRequest:
        """Create a request object from JSON-compatible app state."""
        if not isinstance(payload, dict):
            raise ValueError("The RML export payload must be a JSON object.")
        metadata_by_table = payload.get("metadata_by_table")
        base_uri = payload.get("base_uri", "https://example.com")
        if not isinstance(metadata_by_table, dict):
            raise ValueError("metadata_by_table must be an object keyed by table name.")
        for table_key, rows in metadata_by_table.items():
            if not isinstance(table_key, str) or not isinstance(rows, list):
                raise ValueError("Each metadata_by_table value must be an array of records.")
            if not all(isinstance(row, dict) for row in rows):
                raise ValueError(f"Metadata rows for '{table_key}' must be objects.")

        return cls(
            metadata_by_table=metadata_by_table,
            base_uri=base_uri,
            namespaces=payload.get("namespaces", {}),
            foi_hierarchy=payload.get("foi_hierarchy", {}),
            dry_run=payload.get("dry_run", False),
            sources=payload.get("sources", {}),
            data_by_table=payload.get("data_by_table"),
        )


def _text(value: Any) -> str:
    """Return a stripped string, treating null-like values as absent."""
    if value is None:
        return ""
    value = str(value).strip()
    return "" if value.lower() in {"", "null", "none", "nan"} else value

#TODO: check usage scenario
def _is_true(value: Any) -> bool:
    """Interpret JSON and CSV boolean values without treating text as truthy."""
    return value is True or _text(value).lower() in {"true", "1", "yes"}


def _extract_prefix_from_uri(uri: str) -> str | None:
    """Extract namespace prefix from a full URI. Example: https://w3c.github.io/ → w3c."""
    if not uri:
        return None
    # Try common patterns: http://domain/path/ → extract meaningful domain/path part
    parsed = urlsplit(uri)
    if parsed.netloc:
        # Use domain or domain + first path segment
        domain = parsed.netloc.replace("www.", "").replace(".org", "").replace(".com", "").split(".")[0]
        if parsed.path and parsed.path.strip("/"):
            first_segment = parsed.path.strip("/").split("/")[0]
            return f"{domain}_{first_segment}".lower()[:20]
        return domain.lower()
    return None


def _available_prefix(prefix: str, namespaces: dict[str, str]) -> str:
    candidate = prefix
    suffix = 2
    while candidate in namespaces:
        candidate = f"{prefix}_{suffix}"
        suffix += 1
    return candidate


def _collect_namespaces(metadata_by_table: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    """Auto-extract unique namespace URIs from metadata."""
    namespaces = {}
    uri_fields = ["concept_uri", "method_uri", "unit_uri", "quantity_kind_uri", "codespace"]
    
    for table_rows in metadata_by_table.values():
        for row in table_rows:
            for field in uri_fields:
                uri = _text(row.get(field))
                if field == "codespace" and uri.startswith("["):
                    continue
                if uri and "://" in uri:
                    # Extract namespace (URI up to last / or #)
                    if "#" in uri:
                        ns = uri.rsplit("#", 1)[0] + "#"
                    else:
                        ns = uri.rsplit("/", 1)[0] + "/"
                    
                    # Assign prefix if not already seen
                    if ns and ns not in namespaces.values():
                        prefix = _extract_prefix_from_uri(ns)
                        if prefix:
                            namespaces[_available_prefix(prefix, namespaces)] = ns
    
    return namespaces


def _merge_namespaces(
    auto_namespaces: dict[str, str],
    user_namespaces: dict[str, str] | None,
    defaults: dict[str, str] | None = None,
) -> dict[str, str]:
    """Merge namespaces without overwriting explicit prefixes or duplicating discovered URIs."""
    if defaults is None:
        defaults = DEFAULT_NAMESPACES
    
    merged = defaults.copy()
    if user_namespaces:
        merged.update(user_namespaces)
    for prefix, uri in auto_namespaces.items():
        if uri not in merged.values():
            merged[_available_prefix(prefix, merged)] = uri
    return merged


def _resolve_uri(uri_or_prefixed: str, namespaces: dict[str, str]) -> str:
    """Format a full IRI or declared prefixed name for Turtle.

    Full IRIs are shortened to a declared prefix when possible (longest namespace wins).
    """
    if not uri_or_prefixed:
        return ""

    def safe(local: str) -> bool:
        return bool(re.fullmatch(r"[A-Za-z0-9_:][A-Za-z0-9_.:-]*", local)) and not local.endswith(".")

    if "://" not in uri_or_prefixed and not uri_or_prefixed.lower().startswith("urn:"):
        prefix, separator, local = uri_or_prefixed.partition(":")
        prefix = prefix if prefix in namespaces else prefix.lower()
        if not separator or prefix not in namespaces:
            raise ValueError(f"Unknown prefix in {uri_or_prefixed!r}")
        if not local or safe(local):
            return f"{prefix}:{local}"
        uri_or_prefixed = namespaces[prefix] + local

    if re.search(r'[\x00-\x20<>"{}|^`\\]', uri_or_prefixed):
        raise ValueError(f"Invalid IRI: {uri_or_prefixed!r}")
    matches = [(p, ns) for p, ns in namespaces.items()
               if ns and uri_or_prefixed.startswith(ns) and safe(uri_or_prefixed[len(ns):])]
    if matches:
        prefix, ns = max(matches, key=lambda m: len(m[1]))
        return f"{prefix}:{uri_or_prefixed[len(ns):]}"
    return f"<{uri_or_prefixed}>"


def _escape_turtle_string(s: str) -> str:
    """Escape string for Turtle output."""
    s = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    return s


def _escape_turtle_localname(s: str) -> str:
    """Create a valid Turtle local name from a string."""
    # Replace spaces and special chars with underscores
    s = re.sub(r"[^\w\-.]", "_", s)
    # Ensure starts with letter or underscore
    if s and s[0].isdigit():
        s = "_" + s
    return s or "_unknown"


FeatureKey = tuple[str, str]


@dataclass
class _FeaturePlan:
    templates: dict[FeatureKey, str] = field(default_factory=dict)
    classes: dict[FeatureKey, str] = field(default_factory=dict)
    targets: dict[str, str] = field(default_factory=dict)
    associations: dict[FeatureKey, str] = field(default_factory=dict)
    relations: dict[str, list[tuple[str, str, str]]] = field(default_factory=dict)
    parents: dict[FeatureKey, FeatureKey] = field(default_factory=dict)
    scopes: dict[FeatureKey, tuple[str, ...]] = field(default_factory=dict)


def _feature_kind(uri: str) -> str:
    local = re.split(r"[/#:]", uri)[-1].lower()
    return {"site": "soilsite", "plot": "soilplot", "sample": "specimen"}.get(local, local)


def _build_feature_plan(
    metadata: dict[str, list[dict[str, Any]]],
    links: dict[str, set[tuple[str, str, str]]],
    namespaces: dict[str, str],
    hierarchy: dict[str, str] | None,
    base_uri: str,
    warnings: list[dict[str, str]],
) -> _FeaturePlan:
    plan = _FeaturePlan()
    columns = {(table, _text(row.get("name"))): row
               for table, rows in metadata.items() for row in rows if _text(row.get("name"))}
    feature_roles = {
        "sosa:FeatureOfInterest",
        DEFAULT_NAMESPACES["sosa"] + "FeatureOfInterest",
    }
    feature_columns = {
        table: {
            _text(row.get("name"))
            for row in rows
            if _text(row.get("name")) and _text(row.get("concept_role")) in feature_roles
        }
        for table, rows in metadata.items()
    }
    for (table, column), row in columns.items():
        association = _text(row.get("association_internal"))
        if not association:
            continue
        if association not in feature_columns[table]:
            raise ValueError(
                f"{table}.{column}: association_internal must name a Feature of Interest "
                f"column in the same table; got {association!r}."
            )
        plan.associations[table, column] = association

    components = {key: key for key in columns}

    def root(key: FeatureKey) -> FeatureKey:
        while components[key] != key:
            components[key] = components[components[key]]
            key = components[key]
        return key

    for table, joins in links.items():
        for column, target_table, target_column in sorted(joins):
            left, right = root((table, column)), root((target_table, target_column))
            components[right] = left
    groups: dict[FeatureKey, list[FeatureKey]] = {}
    for key in columns:
        groups.setdefault(root(key), []).append(key)

    types: dict[FeatureKey, str] = {}
    for group, members in groups.items():
        annotations = []
        is_feature = False
        for key in members:
            row = columns[key]
            if _text(row.get("concept_role")) not in feature_roles:
                continue
            is_feature = True
            uri = _text(row.get("concept_uri"))
            if uri:
                term = _resolve_uri(uri, namespaces)
                if term.startswith("<"):
                    uri = term[1:-1]
                else:
                    prefix, local = term.split(":", 1)
                    uri = namespaces[prefix] + local
                if uri != DEFAULT_NAMESPACES["sosa"] + "FeatureOfInterest":
                    annotations.append((key, uri))
        if len({uri for _, uri in annotations}) > 1:
            details = ", ".join(f"{table}.{column} ({uri})" for (table, column), uri in annotations)
            raise ValueError(f"Conflicting feature types: {details}")
        if is_feature:
            types[group] = annotations[0][1] if annotations else DEFAULT_NAMESPACES["sosa"] + "FeatureOfInterest"

    # Untyped legacy exports retain the original one-resource-per-row mapping.
    if (not plan.associations
            and not any(uri != DEFAULT_NAMESPACES["sosa"] + "FeatureOfInterest" for uri in types.values())):
        return plan

    primary_keys = {
        table: next((_text(row.get("name")) for row in rows if _is_true(row.get("primary_key"))),
                    _text(rows[0].get("name")) if rows else "")
        for table, rows in metadata.items()
    }
    anchors = {group: next((key for key in members if primary_keys[key[0]] == key[1]), members[0])
               for group, members in groups.items() if group in types}
    global_keys = {group for group, members in groups.items()
                   if any(primary_keys[table] == column for table, column in members)}
    type_parents = {_feature_kind(child): _feature_kind(parent)
                    for child, parent in {**SOIL_FOI_HIERARCHY, **(hierarchy or {})}.items()}

    def ancestors(kind: str) -> list[str]:
        chain = []
        while kind in type_parents:
            kind = type_parents[kind]
            if kind in chain:
                raise ValueError("Feature hierarchy contains a cycle.")
            chain.append(kind)
        return chain

    for kind in type_parents:
        ancestors(kind)
    known_kinds = set(type_parents) | set(type_parents.values())
    parents: dict[FeatureKey, set[FeatureKey]] = {}
    table_features: dict[str, list[FeatureKey]] = {}
    for table in metadata:
        features = [key for key in columns if key[0] == table and root(key) in types]
        if not features:
            continue
        if len({root(key) for key in features}) != len(features):
            raise ValueError(f"{table}: multiple columns identify the same feature; keep one identifier per feature.")
        table_features[table] = features
        local_parents: dict[FeatureKey, FeatureKey] = {}
        for index, key in enumerate(features):
            explicit_parent = plan.associations.get(key)
            if explicit_parent:
                parent = (table, explicit_parent)
                if root(parent) == root(key):
                    raise ValueError(
                        f"{table}.{key[1]}: association_internal points to the same feature identity."
                    )
            else:
                kind = _feature_kind(types[root(key)])
                chain = ancestors(kind)
                candidates = [candidate for candidate in features
                              if _feature_kind(types[root(candidate)]) in chain]
                if candidates:
                    parent = min(candidates, key=lambda candidate: (
                        chain.index(_feature_kind(types[root(candidate)])),
                        abs(features.index(candidate) - index),
                    ))
                    if features.index(parent) > index:
                        warnings.append({"severity": "WARN", "field": f"{table}.{key[1]}",
                                         "message": "Configured feature hierarchy overrides column order."})
                elif kind not in known_kinds and index:
                    parent = features[index - 1]
                else:
                    continue
            local_parents[key] = parent
            plan.parents[key] = parent
            parents.setdefault(root(key), set()).add(root(parent))

        def depth(key: FeatureKey, seen: set[FeatureKey]) -> int:
            if key in seen:
                raise ValueError(f"{table}: inferred feature hierarchy contains a cycle.")
            parent = local_parents.get(key)
            return 0 if parent is None else 1 + depth(parent, seen | {key})

        target = max(features, key=lambda key: (depth(key, set()), features.index(key)))
        plan.targets[table] = target[1]
        relations = []
        for child, parent in local_parents.items():
            parent_type, child_type = types[root(parent)], types[root(child)]
            predicate = {
                (ISO28258_prefix + "Site", ISO28258_prefix + "Plot"): ISO28258_prefix + "Site.samplingPlot",
                (ISO28258_prefix + "Plot", ISO28258_prefix + "Profile"): ISO28258_prefix + "Plot.profile",
                (ISO28258_prefix + "Profile", ISO28258_prefix + "ProfileElement"): ISO28258_prefix + "Profile.element",
            }.get((parent_type, child_type))
            if predicate:
                relations.append((parent[1], _resolve_uri(predicate, namespaces), child[1]))
            elif child_type == DEFAULT_NAMESPACES["sosa"] + "Sample":
                relations.append((child[1], "sosa:isSampleOf", parent[1]))
            else:
                relations.append((parent[1], "dcterms:hasPart", child[1]))
                warnings.append({"severity": "WARN", "field": f"{table}.{child[1]}",
                                 "message": "No configured ontology predicate for this feature relation; using dcterms:hasPart."})
        plan.relations[table] = relations

    def scope(group: FeatureKey, seen: set[FeatureKey]) -> list[FeatureKey]:
        if group in seen:
            raise ValueError("Feature identity scopes contain a cycle.")
        if group in global_keys or group not in parents:
            return [group]
        candidates = parents[group]
        if len(candidates) != 1:
            raise ValueError(f"{group}: conflicting parent features for a locally scoped identifier.")
        return scope(next(iter(candidates)), seen | {group}) + [group]

    for table, features in table_features.items():
        local = {root(key): key[1] for key in features}
        for key in features:
            if _text(columns[key].get("derived_from")):
                raise ValueError(f"{table}.{key[1]}: materialize derived feature identifiers and clear derived_from.")
            group = root(key)
            anchor_table, anchor_column = anchors[group]
            scopes = scope(group, set())
            if any(part not in local for part in scopes):
                raise ValueError(f"{table}.{key[1]}: a linked feature requires its ancestor identifiers in this table.")
            suffix = "/".join("{" + _escape_turtle_string(local[part]) + "}" for part in scopes)
            plan.scopes[key] = tuple(local[part] for part in scopes)
            plan.templates[key] = (
                f"{base_uri}feature/{quote(anchor_table, safe='')}/{quote(anchor_column, safe='')}/{suffix}"
            )
            plan.classes[key] = _resolve_uri(types[group], namespaces)
    map_ids = [f"{_escape_turtle_localname(table)}__{_escape_turtle_localname(column)}"
               for table, column in plan.templates]
    if len(set(map_ids)) != len(map_ids):
        raise ValueError("Feature map identifiers collide after Turtle escaping; rename the affected columns.")
    return plan


def _profile_feature_target(
    table: str,
    mapping: dict[str, Any],
    rows: list[dict[str, str | None]],
    plan: _FeaturePlan,
) -> str:
    """Choose the broadest unambiguous feature with one distinct value per identity."""
    column = mapping["name"]
    source = mapping["derived_from"] if mapping["is_derived"] else column
    pattern = None
    if mapping["is_derived"]:
        _build_grel_function_map(column, mapping["column_format"], source, table)
        pattern = re.compile(mapping["column_format"])
    candidates = [key for key in plan.templates if key[0] == table]
    required = {source} | {name for key in candidates for name in plan.scopes[key]}
    for index, row in enumerate(rows, 1):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"{table}.{column}: data row {index} missing columns: {sorted(missing)}")
    eligible = []
    for key in candidates:
        values: dict[tuple[str, ...], str] = {}
        conflict = False
        for row in rows:
            identity = tuple(row[name] or "" for name in plan.scopes[key])
            if any(value == "" for value in identity):
                continue
            value = row[source] or ""
            if pattern:
                match = pattern.fullmatch(value)
                if match:
                    value = match.group(1) or ""
            if identity in values and values[identity] != value:
                conflict = True
                break
            values[identity] = value
        if values and not conflict:
            eligible.append(key)

    def has_eligible_ancestor(key: FeatureKey) -> bool:
        while key in plan.parents:
            key = plan.parents[key]
            if key in eligible:
                return True
        return False

    broadest = [key for key in eligible if not has_eligible_ancestor(key)]
    if not broadest:
        raise ValueError(f"{table}.{column}: no non-conflicting feature has usable identifiers.")
    if len(broadest) > 1:
        raise ValueError(f"{table}.{column}: ambiguous broadest features: {[key[1] for key in broadest]}.")
    return broadest[0][1]


def _build_feature_maps(table: str, plan: _FeaturePlan) -> str:
    maps = []
    for (feature_table, column), template in plan.templates.items():
        if feature_table != table:
            continue
        lines = [
            f"ex:Feature_{_escape_turtle_localname(table)}__{_escape_turtle_localname(column)}",
            "    a rr:TriplesMap ;",
            f"    rml:logicalSource ex:LogicalSource_{_escape_turtle_localname(table)} ;",
            f'    rr:subjectMap [ rr:template "{template}" ; rr:class sosa:FeatureOfInterest, {plan.classes[table, column]} ] ;',
            f'    rr:predicateObjectMap [ rr:predicate dcterms:identifier ; rr:objectMap [ rml:reference "{_escape_turtle_string(column)}" ] ]',
        ]
        for subject, predicate, target in plan.relations.get(table, []):
            if subject == column:
                lines[-1] += " ;"
                lines.append(
                    f'    rr:predicateObjectMap [ rr:predicate {predicate} ; '
                    f'rr:objectMap [ rr:template "{plan.templates[table, target]}" ] ]'
                )
        lines[-1] += " ."
        maps.append("\n".join(lines))
    return "\n\n".join(maps)


def _build_grel_function_map(column_name: str, column_format: str, derived_from: str, table_name: str) -> str:
    """Generate RML function map for regex-based column derivation using GREL."""
    if not column_format:
        raise ValueError(f"Derived column {table_name}.{column_name} requires a regex in column_format.")
    try:
        pattern = re.compile(column_format)
    except re.error as exc:
        raise ValueError(f"Invalid regex for {table_name}.{column_name}: {exc}") from exc
    if pattern.groups != 1:
        raise ValueError(f"Derived column {table_name}.{column_name} requires exactly one capture group.")
    return f"""fnml:functionValue [
            rml:logicalSource ex:LogicalSource_{_escape_turtle_localname(table_name)} ;
            rr:predicateObjectMap [
                rr:predicate fno:executes ;
                rr:objectMap [ rr:constant grel:string_replace ]
            ] ;
            rr:predicateObjectMap [
                rr:predicate grel:valueParameter ;
                rr:objectMap [ rml:reference "{_escape_turtle_string(derived_from)}" ]
            ] ;
            rr:predicateObjectMap [
                rr:predicate grel:p_string_find ;
                rr:objectMap [ rr:constant "^(?:{_escape_turtle_string(column_format)})$" ]
            ] ;
            rr:predicateObjectMap [
                rr:predicate grel:p_string_replace ;
                rr:objectMap [ rr:constant "$1" ]
            ]
        ]"""


def _column_datatype(column_mapping: dict[str, Any]) -> str:
    column_type = column_mapping["column_type"]
    if column_type in XSD_TYPES:
        return f"http://www.w3.org/2001/XMLSchema#{column_type}"
    return SPECIAL_DATATYPES.get(column_type, "")


def _date_format_map(column_mapping: dict[str, Any], table_name: str) -> tuple[str, str] | None:
    column_type = column_mapping["column_type"]
    fmt = column_mapping["column_format"]
    if column_type not in DATE_TYPES or not fmt or column_mapping["is_derived"]:
        return None

    fields: dict[str, int] = {}
    pattern = ""
    index = 0
    while index < len(fmt):
        if fmt[index] != "%":
            pattern += re.escape(fmt[index])
            index += 1
            continue
        token = fmt[index:index + 2]
        patterns = {
            "%Y": r"\d{4}", "%m": r"\d{2}", "%d": r"\d{2}",
            "%H": r"\d{2}", "%M": r"\d{2}", "%S": r"\d{2}",
            "%f": r"\d{1,6}", "%z": r"(?:Z|[+-]\d{2}:?\d{2})",
        }
        if token not in patterns or token in fields:
            raise ValueError(f"Unsupported date format {fmt!r} for {table_name}.{column_mapping['name']}.")
        fields[token] = len(fields) + 1
        pattern += f"({patterns[token]})"
        index += 2

    date_fields = {"%Y", "%m", "%d"}
    time_fields = {"%H", "%M"}
    present = set(fields)
    zone = {"%z"} if "%z" in present else set()
    components = present - zone
    if column_type == "date" and components == {"%Y", "%m"}:
        column_mapping["datatype"] = "http://www.w3.org/2001/XMLSchema#gYearMonth"
        order = ["%Y", "%m"]
        separator = "-"
    elif column_type == "date" and components == date_fields:
        order = ["%Y", "%m", "%d"]
        separator = "-"
    elif column_type in {"gDay", "gMonth", "gMonthDay", "gYear", "gYearMonth"}:
        parts = {
            "gDay": ({"%d"}, "---", ["%d"]),
            "gMonth": ({"%m"}, "--", ["%m"]),
            "gMonthDay": ({"%m", "%d"}, "--", ["%m", "%d"]),
            "gYear": ({"%Y"}, "", ["%Y"]),
            "gYearMonth": ({"%Y", "%m"}, "", ["%Y", "%m"]),
        }
        expected, prefix, order = parts[column_type]
        if components != expected:
            raise ValueError(f"Unsupported date format {fmt!r} for {table_name}.{column_mapping['name']}.")
        replacement = prefix + "-".join(f"${fields[token]}" for token in order)
        return pattern, replacement + (f"${fields['%z']}" if zone else "")
    elif column_type in {"dateTime", "dateTimeStamp", "time"} and (
        (column_type == "time" and time_fields <= components and components <= time_fields | {"%S", "%f"})
        or (column_type in {"dateTime", "dateTimeStamp"} and date_fields | time_fields <= components
            and components <= date_fields | time_fields | {"%S", "%f"})
    ) and ("%f" not in components or "%S" in components) and (column_type != "dateTimeStamp" or zone):
        date_part = "-".join(f"${fields[t]}" for t in ("%Y", "%m", "%d")) + "T" if column_type != "time" else ""
        replacement = date_part + ":".join(f"${fields[t]}" for t in ("%H", "%M"))
        replacement += f":${fields['%S']}" if "%S" in fields else ":00"
        if "%f" in fields:
            replacement += f".${fields['%f']}"
        if zone:
            replacement += f"${fields['%z']}"
        return pattern, replacement
    else:
        raise ValueError(f"Unsupported date format {fmt!r} for {table_name}.{column_mapping['name']}.")
    replacement = separator.join(f"${fields[token]}" for token in order)
    return pattern, replacement + (f"${fields['%z']}" if zone else "")


def _grel_replace(value_map: str, pattern: str, replacement: str, table_name: str) -> str:
    return f"""fnml:functionValue [
            rml:logicalSource ex:LogicalSource_{_escape_turtle_localname(table_name)} ;
            rr:predicateObjectMap [
                rr:predicate fno:executes ;
                rr:objectMap [ rr:constant grel:string_replace ]
            ] ;
            rr:predicateObjectMap [
                rr:predicate grel:valueParameter ;
                rr:objectMap [ {value_map} ]
            ] ;
            rr:predicateObjectMap [
                rr:predicate grel:p_string_find ;
                rr:objectMap [ rr:constant "{_escape_turtle_string(pattern)}" ]
            ] ;
            rr:predicateObjectMap [
                rr:predicate grel:p_string_replace ;
                rr:objectMap [ rr:constant "{_escape_turtle_string(replacement)}" ]
            ]
        ]"""


def _build_literal_value_map(
    column_mapping: dict[str, Any], table_name: str, include_datatype: bool = True,
) -> str:
    date_format = _date_format_map(column_mapping, table_name)
    datatype = column_mapping.get("datatype", "")
    datatype_line = f" ;\n            rr:datatype <{datatype}>" if datatype and include_datatype else ""
    if column_mapping["is_derived"]:
        value_map = _build_grel_function_map(
            column_mapping["name"], column_mapping["column_format"], column_mapping["derived_from"], table_name
        )
    elif date_format:
        pattern, replacement = date_format
        value_map = _grel_replace(
            f'rml:reference "{_escape_turtle_string(column_mapping["name"])}"',
            f"^(?:{pattern})$", replacement, table_name,
        )
        if "%z" in column_mapping["column_format"]:
            value_map = _grel_replace(value_map, r"([+-]\d{2})(\d{2})$", "$1:$2", table_name)
    else:
        value_map = f'rml:reference "{_escape_turtle_string(column_mapping["name"])}"'
    return value_map + datatype_line


def _parse_codespace(row: dict[str, Any], table_name: str) -> tuple[str, dict[str, str]]:
    codespace = _text(row.get("codespace"))
    if not codespace:
        return "", {}
    field = f"{table_name}.{_text(row.get('name'))}"

    def absolute_uri(value: str) -> bool:
        if re.search(r'[\x00-\x20\x7f\s<>"{}|\\^`]', value):
            return False
        try:
            parsed = urlsplit(value)
        except ValueError:
            return False
        return bool(parsed.scheme and (parsed.scheme.lower() not in {"http", "https"} or parsed.netloc))

    if not codespace.startswith("["):
        if not absolute_uri(codespace):
            raise ValueError(f"{field}: codespace must be an absolute URI or a JSON array.")
        return codespace, {}
    try:
        items = json.loads(codespace)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field}: invalid codespace JSON: {exc.msg}") from exc
    if not isinstance(items, list):
        raise ValueError(f"{field}: codespace must be a JSON array.")
    uris: dict[str, str] = {}
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("value"), str) or not item["value"].strip():
            raise ValueError(f"{field}: each codespace item must have a non-empty string value.")
        value = item["value"].strip()
        if value in seen:
            raise ValueError(f"{field}: duplicate codespace value {value!r}.")
        seen.add(value)
        uri = item.get("uri", "")
        if not isinstance(uri, str):
            raise ValueError(f"{field}: codespace URI for {value!r} must be a string.")
        uri = uri.strip()
        if uri:
            if not absolute_uri(uri):
                raise ValueError(f"{field}: codespace URI for {value!r} must be an absolute URI.")
            uris[value] = uri
    return "", uris


def _function_map(function: str, parameters: list[tuple[str, str]], table: str) -> str:
    source = f"ex:LogicalSource_{_escape_turtle_localname(table)}"
    maps = [
        f"rr:predicateObjectMap [ rr:predicate fno:executes ; rr:objectMap [ rr:constant {function} ] ]"
    ]
    maps.extend(
        f"rr:predicateObjectMap [ rr:predicate {predicate} ; rr:objectMap [ {value} ] ]"
        for predicate, value in parameters
    )
    return f"fnml:functionValue [ rml:logicalSource {source} ; " + " ; ".join(maps) + " ]"


def _constant_string(value: str) -> str:
    return f'rr:constant "{_escape_turtle_string(value)}"'


def _codespace_value_maps(mapping: dict[str, Any]) -> list[str]:
    table = mapping["table"]
    source = _build_literal_value_map(mapping, table, include_datatype=False)
    fallback = source
    result = []
    for value, uri in mapping["codespace_items"].items():
        expected = _constant_string(value)
        iri = _function_map("idlab-fn:decide", [
            ("idlab-fn:str", source),
            ("idlab-fn:expectedStr", expected),
            ("idlab-fn:result", _constant_string(uri)),
        ], table)
        result.append(f"{iri} ; rr:termType rr:IRI")
        condition = _function_map("idlab-fn:notEqual", [
            ("grel:valueParameter", source),
            ("grel:valueParameter2", expected),
        ], table)
        fallback = _function_map("idlab-fn:trueCondition", [
            ("idlab-fn:strBoolean", condition),
            ("idlab-fn:str", fallback),
        ], table)
    if mapping["datatype"]:
        fallback += f' ; rr:datatype <{mapping["datatype"]}>'
    result.append(fallback)
    return result


def _codespace_scheme_map(mapping: dict[str, Any]) -> str:
    source = _build_literal_value_map(mapping, mapping["table"], include_datatype=False)
    is_null = _function_map("idlab-fn:isNull", [
        ("idlab-fn:str", source),
    ], mapping["table"])
    not_null = _function_map("grel:boolean_not", [
        ("grel:bool_b", is_null),
    ], mapping["table"])
    condition = _function_map("idlab-fn:notEqual", [
        ("grel:valueParameter", source),
        ("grel:valueParameter2", _constant_string("")),
    ], mapping["table"])
    nonempty = _function_map("idlab-fn:trueCondition", [
        ("idlab-fn:strBoolean", condition),
        ("idlab-fn:str", _constant_string(mapping["codespace_uri"])),
    ], mapping["table"])
    value = _function_map("idlab-fn:trueCondition", [
        ("idlab-fn:strBoolean", not_null),
        ("idlab-fn:str", nonempty),
    ], mapping["table"])
    return ("rr:predicateObjectMap [ rr:predicate dcterms:references ; "
            f"rr:objectMap [ {value} ; rr:termType rr:IRI ] ]")


def _build_column_mapping(
    row: dict[str, Any],
    table_name: str,
    namespaces: dict[str, str],
) -> dict[str, Any] | None:
    """Build RML triple map for a single column."""
    name = _text(row.get("name"))
    if not name:
        return None
    
    column_type = _text(row.get("column_type"))
    concept_uri = _text(row.get("concept_uri"))
    concept_role = _text(row.get("concept_role"))
    method_uri = _text(row.get("method_uri"))
    unit_uri = _text(row.get("unit_uri"))
    quantity_kind_uri = _text(row.get("quantity_kind_uri"))
    method = _text(row.get("method"))  # Fallback method value
    derived_from = _text(row.get("derived_from"))
    column_format = _text(row.get("column_format"))
    fk_target = _text(row.get(FK_TARGET_FIELD))
    codespace_uri, codespace_items = _parse_codespace(row, table_name)
    
    concept_uri = _resolve_uri(concept_uri, namespaces)
    if method_uri or re.match(r"^(?:[A-Za-z][A-Za-z0-9+.-]*://|urn:|[A-Za-z_][\w.-]*:\S+$)", method):
        method_uri = _resolve_uri(method_uri or method, namespaces)
    elif method:
        method_uri = json.dumps(method, ensure_ascii=False)
    unit_uri = _resolve_uri(unit_uri, namespaces)
    quantity_kind_uri = _resolve_uri(quantity_kind_uri, namespaces)
    
    mapping = {
        "name": name,
        "column_type": column_type,
        "table": table_name,
        "concept_uri": concept_uri,
        "concept_role": concept_role,
        "is_codelist": column_type == "codelist",
        "has_method": bool(method_uri),
        "has_unit": bool(unit_uri),
        "method_uri": method_uri,
        "unit_uri": unit_uri,
        "quantity_kind_uri": quantity_kind_uri,
        "is_derived": bool(derived_from),
        "derived_from": derived_from,
        "column_format": column_format,
        "has_fk": bool(fk_target),
        "fk_target": fk_target,
        "codespace_uri": codespace_uri,
        "codespace_items": codespace_items,
    }
    mapping["datatype"] = _column_datatype(mapping)
    
    return mapping


def _build_turtle_header(namespaces: dict[str, str]) -> str:
    """Generate Turtle @prefix and @base declarations."""
    prefixes = [
        "# RML mapping for soil observations",
        "# Generated by DataAnnotator RML exporter",
        "",
    ]
    
    for prefix, uri in sorted(namespaces.items()):
        prefixes.append(f"@prefix {prefix}: <{uri}> .")
    
    prefixes.append("")
    return "\n".join(prefixes)


def _build_logical_table(table_name: str, source: str) -> str:
    """Generate RML logical source definition for CSV source."""
    return f"""ex:LogicalSource_{_escape_turtle_localname(table_name)}
    a rml:LogicalSource ;
    rml:source "{_escape_turtle_string(source)}" ;
    rml:referenceFormulation ql:CSV ."""


def _build_subject_map(table_name: str, primary_key_col: str, base_uri: str) -> str:
    """Generate RML subject map using primary key."""
    subject_template = f"{base_uri}{{{{table_name}}}}{{{{primary_key}}}}"
    return f"""    rr:subjectMap [
        rr:template "{subject_template}" ;
        rr:class sosa:Observation
    ] ."""


def _build_property_object_map(
    column_mapping: dict[str, Any],
    base_uri: str,
    is_codelist: bool = False,
) -> str:
    """Generate RML predicate-object maps for a property."""
    concept_uri = column_mapping["concept_uri"]
    values = (_codespace_value_maps(column_mapping) if column_mapping["codespace_items"]
              else [_build_literal_value_map(column_mapping, column_mapping["table"])])
    maps = [
        f"rr:predicateObjectMap [ rr:predicate {concept_uri} ; rr:objectMap [ {value} ] ]"
        for value in values
    ]
    if column_mapping["codespace_uri"]:
        maps.append(_codespace_scheme_map(column_mapping))
    return " ;\n    ".join(maps)


def _build_measurement_triple_map(
    column_mapping: dict[str, Any],
    table_name: str,
    base_uri: str,
    primary_key_col: str,
    temporal_columns: list[dict[str, Any]],
    linked_times: list[tuple[str, str, str, str]],
    feature_template: str | None = None,
    feature_identity_columns: tuple[str, ...] = (),
) -> str:
    """Generate observation and result maps, including same-row temporal values."""
    name = column_mapping["name"]
    concept_uri = column_mapping["concept_uri"]
    local_col = _escape_turtle_localname(name)
    
    table_path = quote(table_name, safe="")
    column_path = quote(name, safe="")
    key = _escape_turtle_string(primary_key_col)
    value = _escape_turtle_string(name)
    source_value = _escape_turtle_string(column_mapping["derived_from"]) if column_mapping["is_derived"] else value
    subject_suffix = f"{table_path}/{{{key}}}/{column_path}/{{{source_value}}}"
    if feature_identity_columns:
        subject_suffix += "/foi/" + "/".join(
            "{" + _escape_turtle_string(column) + "}" for column in feature_identity_columns
        )
    observation = f"{base_uri}observation/{subject_suffix}"
    result = f"{base_uri}result/{subject_suffix}"
    sample = feature_template or f"{base_uri}sample/{table_path}/{{{key}}}"
    source = f"ex:LogicalSource_{_escape_turtle_localname(table_name)}"
    map_id = f"{_escape_turtle_localname(table_name)}_{local_col}"
    concept_line = ""
    if concept_uri:
        concept_line = f"""
    rr:predicateObjectMap [
        rr:predicate sosa:observedProperty ;
        rr:objectMap [ rr:constant {concept_uri} ]
    ] ;"""
    method_line = ""
    if column_mapping.get("has_method"):
        method_line = f"""
    rr:predicateObjectMap [
        rr:predicate sosa:usedProcedure ;
        rr:objectMap [ rr:constant {column_mapping['method_uri']} ]
    ] ;"""
    if column_mapping["codespace_uri"]:
        method_line += "\n    " + _codespace_scheme_map(column_mapping) + " ;"
    time_lines = ""
    for temporal in temporal_columns:
        time_lines += f"""
    rr:predicateObjectMap [
        rr:predicate {temporal['concept_role']} ;
        rr:objectMap [
            {_build_literal_value_map(temporal, table_name)}
        ]
    ] ;"""
    for role, time_map, child, parent in linked_times:
        time_lines += f"""
    rr:predicateObjectMap [
        rr:predicate {role} ;
        rr:objectMap [
            rr:parentTriplesMap {time_map} ;
            rr:joinCondition [
                rr:child "{_escape_turtle_string(child)}" ;
                rr:parent "{_escape_turtle_string(parent)}"
            ]
        ]
    ] ;"""
    lines = [
        f"ex:Observation_{map_id}",
        f"    a rr:TriplesMap ;",
        f"    rml:logicalSource {source} ;",
        f'    rr:subjectMap [ rr:template "{observation}" ; rr:class sosa:Observation ] ;',
        f'    rr:predicateObjectMap [ rr:predicate sosa:hasFeatureOfInterest ; rr:objectMap [ rr:template "{sample}" ] ] ;',
        f'    rr:predicateObjectMap [ rr:predicate sosa:hasResult ; rr:objectMap [ rr:template "{result}" ] ] ;'
        + concept_line + method_line + time_lines,
        "",
        "",
        f"ex:Result_{map_id}",
        "    a rr:TriplesMap ;",
        f"    rml:logicalSource {source} ;",
        f'    rr:subjectMap [ rr:template "{result}" ; rr:class sosa:Result ] ;',
    ]
    lines[5] = lines[5].rstrip().rstrip(";") + " ."
    
    # Result value property
    values = (_codespace_value_maps(column_mapping) if column_mapping["codespace_items"]
              else [_build_literal_value_map(column_mapping, table_name)])
    for value_map in values:
        lines.append(f"    rr:predicateObjectMap [ rr:predicate rdf:value ; rr:objectMap [ {value_map} ] ] ;")
    
    # Unit property (if present)
    if column_mapping.get("has_unit"):
        unit_uri = column_mapping.get("unit_uri", "")
        lines.append(f"    rr:predicateObjectMap [")
        lines.append(f"        rr:predicate qudt_schema:unit ;")
        lines.append(f"        rr:objectMap [")
        lines.append(f"            rr:constant {unit_uri}")
        lines.append(f"        ]")
        lines.append(f"    ] ;")
    
    # Quantity kind (if present)
    if column_mapping.get("quantity_kind_uri"):
        qk_uri = column_mapping.get("quantity_kind_uri")
        lines[-1] = lines[-1].rstrip(" ;") + " ;"
        lines.append(f"    rr:predicateObjectMap [")
        lines.append(f"        rr:predicate qudt_schema:hasQuantityKind ;")
        lines.append(f"        rr:objectMap [")
        lines.append(f"            rr:constant {qk_uri}")
        lines.append(f"        ]")
        lines.append(f"    ] .")
    else:
        # Remove trailing semicolon from last property
        lines[-1] = lines[-1].rstrip(" ;") + " ."
    
    return "\n".join(lines)


def _build_linked_time_map(
    column_mapping: dict[str, Any], feature_column: str, base_uri: str,
) -> tuple[str, str]:
    table = column_mapping["table"]
    name = column_mapping["name"]
    source_name = column_mapping["derived_from"] if column_mapping["is_derived"] else name
    map_id = f"ex:LinkedTime_{_escape_turtle_localname(table)}__{_escape_turtle_localname(name)}"
    template = (
        f"{base_uri}time/{quote(table, safe='')}/{quote(name, safe='')}/"
        f"{{{_escape_turtle_string(feature_column)}}}/{{{_escape_turtle_string(source_name)}}}"
    )
    return map_id, f"""{map_id}
    a rr:TriplesMap ;
    rml:logicalSource ex:LogicalSource_{_escape_turtle_localname(table)} ;
    rr:subjectMap [ rr:template "{template}" ; rr:class time:TemporalEntity ] ;
    rr:predicateObjectMap [
        rr:predicate rdf:value ;
        rr:objectMap [ {_build_literal_value_map(column_mapping, table)} ]
    ] ."""


def _build_fk_property_map(name: str, target_table: str, target_col: str) -> str:
    """Generate a generic relation between rows whose link values match."""
    return f"""rr:predicateObjectMap [
        rr:predicate dcterms:relation ;
        rr:objectMap [
            rr:parentTriplesMap ex:TriplesMap_{_escape_turtle_localname(target_table)} ;
            rr:joinCondition [
                rr:child "{_escape_turtle_string(name)}" ;
                rr:parent "{_escape_turtle_string(target_col)}"
            ]
        ]
    ]"""


def build_rml(
    metadata_by_table: dict[str, list[dict[str, Any]]],
    base_uri: str = "https://example.com",
    namespaces: dict[str, str] | None = None,
    foi_hierarchy: dict[str, str] | None = None,
    *,
    dry_run: bool = False,
    sources: dict[str, str] | None = None,
    data_by_table: dict[str, list[dict[str, str | None]]] | None = None,
) -> dict[str, Any]:
    """Generate RML mapping from DataAnnotator metadata.

    Args:
        metadata_by_table: Dict mapping table names to lists of column metadata dicts.
        base_uri: Base URI for data instances (default: https://example.com).
        namespaces: Optional dict of prefix → URI overrides.
        foi_hierarchy: Optional dict of child_concept → parent_concept for FOI hierarchy.
        dry_run: If True, include preview and validation summary.
        sources: Optional table-key to CSV source mapping; defaults to "<table key>.csv".
        data_by_table: Optional source records for data-driven per-column feature selection.

    Returns:
        Dict with keys:
        - "rml": Generated RML as string (Turtle format)
        - "summary": Metadata about generation (table count, mapping count, etc.)
        - "warnings": List of validation warnings
        - "preview": Sample triples (if dry_run=True)
    """

    if not isinstance(metadata_by_table, dict) or not metadata_by_table:
        raise ValueError("metadata_by_table must be a non-empty dict keyed by table name.")

    if sources is not None and (
        not isinstance(sources, dict)
        or any(key not in metadata_by_table or not isinstance(value, str) or not value.strip()
               for key, value in sources.items())
    ):
        raise ValueError("sources must map existing table keys to non-empty CSV source strings.")
    if data_by_table is not None:
        if not isinstance(data_by_table, dict) or set(data_by_table) != set(metadata_by_table):
            raise ValueError("data_by_table must contain exactly the metadata table keys.")
        for table, records in data_by_table.items():
            if not isinstance(records, list) or not records or any(
                not isinstance(row, dict) or any(
                    not isinstance(key, str) or not (value is None or isinstance(value, str))
                    for key, value in row.items()
                ) for row in records
            ):
                raise ValueError(f"{table}: data_by_table must contain non-empty lists of string-valued records.")
    local_names = [_escape_turtle_localname(key) for key in metadata_by_table]
    if len(set(local_names)) != len(local_names):
        raise ValueError("Table keys must have distinct Turtle identifiers after escaping.")

    links: dict[str, set[tuple[str, str, str]]] = {key: set() for key in metadata_by_table}
    for table, rows in metadata_by_table.items():
        for row in rows:
            target_value = _text(row.get(FK_TARGET_FIELD))
            if not target_value:
                continue
            name = _text(row.get("name"))
            if target_value.startswith("["):
                try:
                    targets = json.loads(target_value)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{table}.{name}: invalid fk_target JSON: {exc.msg}") from exc
                if not isinstance(targets, list) or not targets or not all(
                    isinstance(target, str) and target.strip() for target in targets
                ):
                    raise ValueError(f"{table}.{name}: fk_target must contain non-empty table.column strings.")
            else:
                targets = [target_value]
            for target in targets:
                target = target.strip()
                target_table, separator, target_col = target.rpartition(".")
                if (not name or not separator or target_table not in metadata_by_table
                        or not any(_text(column.get("name")) == target_col
                                   for column in metadata_by_table[target_table])):
                    raise ValueError(f"{table}.{name}: invalid fk_target {target!r}; expected an existing table.column.")
                links[table].add((name, target_table, target_col))
                links[target_table].add((target_col, table, name))

    # Normalize base_uri to end with /
    if not base_uri.endswith('/'):
        base_uri = base_uri + '/'

    warnings: list[dict[str, str]] = []
    all_mappings: list[dict[str, Any]] = []

    # Collect and merge namespaces
    auto_ns = _collect_namespaces(metadata_by_table)
    merged_namespaces = _merge_namespaces(auto_ns, namespaces)
    features = _build_feature_plan(
        metadata_by_table, links, merged_namespaces, foi_hierarchy, base_uri, warnings
    )
    mappings_by_table = {
        table: [_build_column_mapping(row, table, merged_namespaces) for row in rows]
        for table, rows in metadata_by_table.items()
    }
    linked_time_maps: dict[tuple[str, str], str] = {}
    linked_time_warnings: set[tuple[str, str]] = set()
    linked_time_ids: dict[str, tuple[str, str]] = {}

    # Build RML header
    rml_lines = [_build_turtle_header(merged_namespaces)]

    # Track primary keys and FOI columns per table
    table_stats = {}

    # Process each table
    for table_name, rows in metadata_by_table.items():
        table_stats[table_name] = {
            "mappings": 0,
            "functions": 0,
            "fk_links": 0,
            "primary_key": None,
        }

        if not rows:
            warnings.append({
                "severity": "WARN",
                "field": f"table:{table_name}",
                "message": f"Table '{table_name}' has no column metadata.",
            })
            continue

        # Find primary key
        primary_key_col = None
        for row in rows:
            if _is_true(row.get("primary_key")):
                primary_key_col = _text(row.get("name"))
                table_stats[table_name]["primary_key"] = primary_key_col
                break

        if not primary_key_col:
            warnings.append({
                "severity": "WARN",
                "field": f"table:{table_name}",
                "message": f"Table '{table_name}' has no primary_key column; using first column as ID.",
            })
            if rows:
                primary_key_col = _text(rows[0].get("name"))
                table_stats[table_name]["primary_key"] = primary_key_col
        if not primary_key_col:
            raise ValueError(f"{table_name}: a non-empty primary-key column name is required.")

        # Build logical source
        rml_lines.append("")
        rml_lines.append(_build_logical_table(table_name, (sources or {}).get(table_name, f"{table_name}.csv")))
        rml_lines.append(_build_feature_maps(table_name, features))

        # Build subject map
        rml_lines.append("")
        local_table = _escape_turtle_localname(table_name)
        rml_lines.append(f"ex:TriplesMap_{local_table}")
        rml_lines.append(f"    a rr:TriplesMap ;")
        rml_lines.append(f"    rml:logicalSource ex:LogicalSource_{local_table} ;")

        if primary_key_col:
            feature_column = features.targets.get(table_name)
            subject_template = (
                features.templates[table_name, feature_column] if feature_column
                else f"{base_uri}sample/{quote(table_name, safe='')}/{{{_escape_turtle_string(primary_key_col)}}}"
            )
            classes = (
                f"sosa:FeatureOfInterest, {features.classes[table_name, feature_column]}"
                if feature_column else "sosa:Sample, sosa:FeatureOfInterest"
            )
            rml_lines.append(f"    rr:subjectMap [")
            rml_lines.append(f"        rr:template \"{subject_template}\" ;")
            rml_lines.append(f"        rr:class {classes}")
            rml_lines.append(f"    ] ;")

        # Process columns and collect measurement triple maps
        property_maps = []
        profiled_property_maps = []
        measurement_triple_maps = []
        derived_predicates: dict[str, str] = {}
        link_columns = {name for name, _, _ in links[table_name]}
        for name, target_table, target_col in sorted(links[table_name]):
            if (table_name, name) not in features.templates:
                property_maps.append("    " + _build_fk_property_map(name, target_table, target_col))

        column_mappings = mappings_by_table[table_name]
        temporal_columns = [
            mapping for mapping in column_mappings
            if mapping and mapping["concept_role"] in {"sosa:phenomenonTime", "sosa:resultTime"}
        ]
        profiled_targets: dict[str, str] = {}

        for col_mapping in column_mappings:
            if not col_mapping:
                continue

            all_mappings.append(col_mapping)
            table_stats[table_name]["mappings"] += 1
            if col_mapping["has_fk"]:
                table_stats[table_name]["fk_links"] += 1
            if ((col_mapping["has_unit"] or col_mapping["has_method"])
                    and col_mapping["concept_role"] != "sosa:Property"):
                warnings.append({
                    "severity": "WARN",
                    "field": f"{table_name}.{col_mapping['name']}",
                    "message": "Unit and method annotations require concept_role sosa:Property and will not be mapped.",
                })
            if ((col_mapping["codespace_uri"] or col_mapping["codespace_items"])
                    and ((table_name, col_mapping["name"]) in features.templates
                         or col_mapping["concept_role"] in {"sosa:phenomenonTime", "sosa:resultTime"}
                         or (not col_mapping["concept_uri"]
                             and col_mapping["concept_role"] != "sosa:Property"))):
                warnings.append({
                    "severity": "WARN",
                    "field": f"{table_name}.{col_mapping['name']}",
                    "message": "Codespace annotations are not mapped for feature identifiers, "
                               "temporal columns, or columns without a mapped property.",
                })
            if (table_name, col_mapping["name"]) in features.templates:
                continue

            # Validation warnings
            is_temporal = col_mapping["concept_role"] in {"sosa:phenomenonTime", "sosa:resultTime"}
            if (not col_mapping["concept_uri"] and not is_temporal
                    and col_mapping["name"] not in link_columns):
                warnings.append({
                    "severity": "INFO",
                    "field": f"{table_name}.{col_mapping['name']}",
                    "message": ("Column has no concept_uri; observedProperty will be omitted."
                                if col_mapping["concept_role"] == "sosa:Property"
                                else "Column has no concept_uri; will not be mapped to vocabulary."),
                })

            # Warn on type mismatches (not fatal)
            if col_mapping["column_type"] and not col_mapping["datatype"]:
                warnings.append({
                    "severity": "WARN",
                    "field": f"{table_name}.{col_mapping['name']}",
                    "message": f"Unknown column_type '{col_mapping['column_type']}'.",
                })

            if (col_mapping["column_type"] in DATE_TYPES
                    and col_mapping["column_format"] and not col_mapping["is_derived"]
                    and not col_mapping["has_fk"]
                    and (col_mapping["concept_uri"] or col_mapping["has_unit"] or col_mapping["has_method"]
                         or is_temporal or col_mapping["concept_role"] == "sosa:Property")):
                warnings.append({
                    "severity": "WARN",
                    "field": f"{table_name}.{col_mapping['name']}",
                    "message": "Date conversion does not validate source values; validate them against column_format before mapping.",
                })

            if is_temporal:
                continue
            associated_target = features.associations.get((table_name, col_mapping["name"]))
            if associated_target:
                profiled_targets[col_mapping["name"]] = associated_target
            elif (data_by_table is not None and table_name in features.targets
                    and (col_mapping["concept_role"] == "sosa:Property" or col_mapping["concept_uri"])):
                profiled_targets[col_mapping["name"]] = _profile_feature_target(
                    table_name, col_mapping, data_by_table[table_name], features
                )
            if col_mapping["concept_role"] == "sosa:Property":
                if col_mapping["is_derived"]:
                    table_stats[table_name]["functions"] += 1
                feature_column = profiled_targets.get(
                    col_mapping["name"], features.targets.get(table_name, "")
                )
                linked_times = []
                for child, target_table, parent in sorted(links[table_name]):
                    if child != feature_column or target_table == table_name:
                        continue
                    for temporal in mappings_by_table[target_table]:
                        if not temporal or temporal["concept_role"] not in {"sosa:phenomenonTime", "sosa:resultTime"}:
                            continue
                        temporal_feature = features.associations.get(
                            (target_table, temporal["name"]), features.targets.get(target_table, "")
                        )
                        if parent != temporal_feature:
                            continue
                        warning_key = (target_table, temporal["name"])
                        if temporal["concept_role"] == "sosa:resultTime":
                            if warning_key not in linked_time_warnings:
                                warnings.append({
                                    "severity": "WARN",
                                    "field": f"{target_table}.{temporal['name']}",
                                    "message": "Linked resultTime values cannot be mapped as direct literals; "
                                               "place the column in the observation table.",
                                })
                                linked_time_warnings.add(warning_key)
                            continue
                        if (len(features.scopes.get((table_name, child), ())) != 1
                                or len(features.scopes.get((target_table, parent), ())) != 1):
                            if warning_key not in linked_time_warnings:
                                warnings.append({
                                    "severity": "WARN",
                                    "field": f"{target_table}.{temporal['name']}",
                                    "message": "Linked temporal values cannot be mapped across composite feature identities.",
                                })
                                linked_time_warnings.add(warning_key)
                            continue
                        map_id, time_map = _build_linked_time_map(temporal, parent, base_uri)
                        if map_id in linked_time_ids and linked_time_ids[map_id] != warning_key:
                            raise ValueError("Linked time map identifiers collide after Turtle escaping; "
                                             "rename the affected columns.")
                        linked_time_ids[map_id] = warning_key
                        linked_time_maps[warning_key] = time_map
                        linked_times.append((temporal["concept_role"], map_id, child, parent))
                measurement_triple_maps.append(_build_measurement_triple_map(
                    col_mapping, table_name, base_uri, primary_key_col, temporal_columns, linked_times,
                    features.templates.get((table_name, profiled_targets.get(
                        col_mapping["name"], features.targets.get(table_name, "")
                    ))),
                    features.scopes.get((table_name, profiled_targets.get(col_mapping["name"], "")), ()),
                ))
            # Derived columns
            elif col_mapping["is_derived"]:
                if not col_mapping["concept_uri"]:
                    continue
                table_stats[table_name]["functions"] += 1
                previous = derived_predicates.setdefault(col_mapping["concept_uri"], col_mapping["name"])
                if previous != col_mapping["name"]:
                    warnings.append({
                        "severity": "WARN",
                        "field": f"{table_name}.{col_mapping['name']}",
                        "message": (f"Derived columns '{previous}' and '{col_mapping['name']}' share predicate "
                                    f"{col_mapping['concept_uri']}; their values become indistinguishable "
                                    "(e.g. upper/lower depth). Use a distinct concept_uri per derived column."),
                    })
                if col_mapping["name"] in profiled_targets:
                    profiled_property_maps.append((col_mapping, profiled_targets[col_mapping["name"]]))
                    continue
                if col_mapping["codespace_items"] or col_mapping["codespace_uri"]:
                    property_maps.append("    " + _build_property_object_map(col_mapping, base_uri))
                    continue
                property_maps.append("")
                property_maps.append(f"    # Derived column: {col_mapping['name']} from {col_mapping['derived_from']}")
                property_maps.append(f"    rr:predicateObjectMap [")
                concept_uri = col_mapping['concept_uri']
                property_maps.append(f"        rr:predicate {concept_uri} ;")
                property_maps.append(f"        rr:objectMap [")
                # _build_grel_function_map returns lines without outer indentation; strip and re-indent
                grel_map_text = _build_literal_value_map(col_mapping, table_name).strip()
                # Add proper base + extra indentation
                indented_lines = "\n".join(f"            {line}" if line and not line.startswith(" ") else line for line in grel_map_text.split("\n"))
                property_maps.append(indented_lines)
                property_maps.append(f"        ]")
                property_maps.append(f"    ]")
            # Regular properties
            elif col_mapping["concept_uri"]:
                if col_mapping["name"] in profiled_targets:
                    profiled_property_maps.append((col_mapping, profiled_targets[col_mapping["name"]]))
                    continue
                property_maps.append("")
                property_maps.append(f"    # Property: {col_mapping['name']}")
                # _build_property_object_map returns multi-line Turtle with internal indentation
                prop_map_text = _build_property_object_map(col_mapping, base_uri).strip()
                # Add 4-space base indentation to each line that doesn't already have it
                indented_lines = "\n".join(f"    {line}" if line and not line.startswith(" ") else line for line in prop_map_text.split("\n"))
                property_maps.append(indented_lines)

        # Join property maps with semicolons, except the last one which gets a period
        if property_maps:
            # First, split any multi-line entries
            flattened_maps = []
            for item in property_maps:
                if "\n" in item:
                    flattened_maps.extend(item.split("\n"))
                else:
                    flattened_maps.append(item)
            
            # Now add with proper semicolon/period handling
            for i, line in enumerate(flattened_maps):
                # Find the next non-empty line to check if we need a semicolon
                next_line_idx = i + 1
                while next_line_idx < len(flattened_maps) and not flattened_maps[next_line_idx].strip():
                    next_line_idx += 1
                
                if line.endswith("]"):
                    # This line ends a block; check if there's more content after it
                    if next_line_idx < len(flattened_maps):
                        # There's more content, add a semicolon
                        rml_lines.append(line + " ;")
                    else:
                        # Last line, add a period
                        rml_lines.append(line + " .")
                else:
                    rml_lines.append(line)
        else:
            # No property maps, close the triple map
            rml_lines[-1] = rml_lines[-1].rstrip(" ;") + " ."

        if data_by_table is not None or profiled_targets:
            table_stats[table_name]["feature_targets"] = profiled_targets
        for index, (mapping, target) in enumerate(profiled_property_maps):
            template = features.templates[table_name, target]
            prop = _build_property_object_map(mapping, base_uri)
            rml_lines.append(
                f'\nex:ProfiledProperty_{local_table}_{index}\n'
                f'    a rr:TriplesMap ;\n'
                f'    rml:logicalSource ex:LogicalSource_{local_table} ;\n'
                f'    rr:subjectMap [ rr:template "{template}" ] ;\n'
                f'    {prop} .'
            )

        # Add measurement triple maps after the main observation triple map
        for measurement_map in measurement_triple_maps:
            rml_lines.append("")
            rml_lines.append(measurement_map)

    for time_map in linked_time_maps.values():
        rml_lines.append("")
        rml_lines.append(time_map)

    # Build output
    rml_turtle = "\n".join(rml_lines)

    summary = {
        "tables_count": len(metadata_by_table),
        "mappings_count": len(all_mappings),
        "functions_count": sum(ts["functions"] for ts in table_stats.values()),
        "fk_links_count": sum(ts["fk_links"] for ts in table_stats.values()),
        "table_stats": table_stats,
    }

    preview = []
    if dry_run:
        # Generate sample preview triples (first 10 observation-property pairs)
        preview_lines = [
            "# Sample triples that would be generated from this RML:",
            "# (These are example URIs and values)",
            "",
        ]
        sample_id = 1
        for table_name, mappings in [(t, [m for m in all_mappings if m["table"] == t]) for t in metadata_by_table]:
            if not mappings:
                continue
            for mapping in mappings[:3]:  # First 3 columns per table
                if mapping["concept_uri"]:
                    obs_uri = f"{base_uri}{table_name}/obs_{sample_id}"
                    if mapping["is_codelist"]:
                        preview_lines.append(f"{obs_uri} {mapping['concept_uri']} <http://example.org/vocab/value_1> .")
                    else:
                        preview_lines.append(f"{obs_uri} {mapping['concept_uri']} \"sample_value\" .")
                    sample_id += 1
        preview = preview_lines

    result = {
        "rml": rml_turtle,
        "summary": summary,
        "warnings": warnings,
    }

    if dry_run:
        result["preview"] = preview

    return result


def to_yarrrml(rml_turtle: str) -> str:
    """Convert generated RML Turtle to YARRRML (YAML format)."""
    from rdflib import Graph, Namespace, URIRef
    from rdflib.namespace import RDF

    if not isinstance(rml_turtle, str) or not rml_turtle.strip():
        raise ValueError("rml_turtle must be a non-empty Turtle string.")

    graph = Graph()
    graph.parse(data=rml_turtle, format="turtle")

    rr = Namespace("http://www.w3.org/ns/r2rml#")
    rml = Namespace("http://semweb.mmlab.be/ns/rml#")
    fnml = Namespace("http://semweb.mmlab.be/ns/fnml#")
    fno = Namespace("https://w3id.org/function/ontology#")
    ql = Namespace("http://semweb.mmlab.be/ns/ql#")
    used_prefixes: set[str] = set()

    class YARRRMLLiteral(str):
        pass

    def qname(term: URIRef) -> str:
        name = graph.namespace_manager.qname(term)
        prefix, separator, _ = name.partition(":")
        if separator and prefix:
            used_prefixes.add(prefix)
        return name

    def template_value(value: str) -> str:
        return re.sub(r"\{([^{}]+)\}", r"$(\1)", value)

    def predicate_value(predicate_object_map: Any) -> URIRef:
        predicate = graph.value(predicate_object_map, rr.predicate)
        if predicate is None:
            predicate_map = graph.value(predicate_object_map, rr.predicateMap)
            predicate = graph.value(predicate_map, rr.constant) if predicate_map is not None else None
        if not isinstance(predicate, URIRef):
            raise ValueError("YARRRML conversion requires each predicate to be a constant IRI.")
        return predicate

    def function_value(function_map: Any) -> dict[str, Any]:
        executes = None
        parameters = []
        for predicate_object_map in graph.objects(function_map, rr.predicateObjectMap):
            predicate = predicate_value(predicate_object_map)
            object_map = graph.value(predicate_object_map, rr.objectMap)
            if predicate == fno.executes:
                executes = graph.value(object_map, rr.constant) if object_map is not None else None
                continue
            if object_map is None:
                raise ValueError("YARRRML conversion found a function parameter without an object map.")
            parameter_value = object_map_value(object_map)
            if isinstance(parameter_value, dict) and set(parameter_value) == {"value"}:
                parameter_value = parameter_value["value"]
            parameters.append({
                "parameter": qname(predicate),
                "value": parameter_value,
            })

        if not isinstance(executes, URIRef):
            raise ValueError("YARRRML conversion requires each function map to define fno:executes.")
        result: dict[str, Any] = {
            "function": qname(executes),
            "parameters": sorted(parameters, key=lambda parameter: parameter["parameter"]),
        }
        return result

    def object_map_value(object_map: Any) -> Any:
        function_map = graph.value(object_map, fnml.functionValue)
        if function_map is not None:
            value: Any = function_value(function_map)
        elif graph.value(object_map, rr.parentTriplesMap) is not None:
            target_map = graph.value(object_map, rr.parentTriplesMap)
            mapping_name = mapping_names.get(target_map)
            if mapping_name is None:
                raise ValueError(f"YARRRML conversion found an unknown parent TriplesMap: {target_map}.")
            value = {"mapping": mapping_name}
            joins = list(graph.objects(object_map, rr.joinCondition))
            if len(joins) > 1:
                raise ValueError("YARRRML conversion does not support multiple join conditions.")
            if joins:
                child = graph.value(joins[0], rr.child)
                parent = graph.value(joins[0], rr.parent)
                if child is None or parent is None:
                    raise ValueError("YARRRML conversion found an incomplete join condition.")
                value["condition"] = {
                    "function": "equal",
                    "parameters": [
                        ["str1", f"$({child})", "s"],
                        ["str2", f"$({parent})", "o"],
                    ],
                }
            return value
        else:
            reference = graph.value(object_map, rml.reference)
            template = graph.value(object_map, rr.template)
            constant = graph.value(object_map, rr.constant)
            if reference is not None:
                value = {"value": YARRRMLLiteral(f"$({reference})")}
            elif template is not None:
                value = {"value": YARRRMLLiteral(template_value(str(template))), "type": "iri"}
            elif constant is not None:
                value = (
                    {"value": qname(constant), "type": "iri"}
                    if isinstance(constant, URIRef)
                    else {"value": YARRRMLLiteral(str(constant))}
                )
            else:
                raise ValueError("YARRRML conversion found an unsupported object map.")

        datatype = graph.value(object_map, rr.datatype)
        language = graph.value(object_map, rr.language)
        term_type = graph.value(object_map, rr.termType)
        if isinstance(value, dict) and "mapping" not in value:
            if datatype is not None:
                value["datatype"] = qname(datatype)
            if language is not None:
                value["language"] = str(language)
            if term_type == rr.IRI:
                value["type"] = "iri"
        return value

    triples_maps = sorted(graph.subjects(RDF.type, rr.TriplesMap), key=str)
    if not triples_maps:
        raise ValueError("The Turtle input does not contain any RML TriplesMaps.")

    mapping_names: dict[Any, str] = {}
    for triples_map in triples_maps:
        local_name = str(triples_map).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
        mapping_name = _escape_turtle_localname(local_name)
        if mapping_name in mapping_names.values():
            raise ValueError(f"YARRRML mapping name collision for {mapping_name!r}.")
        mapping_names[triples_map] = mapping_name

    mappings: dict[str, Any] = {}
    for triples_map in triples_maps:
        mapping_name = mapping_names[triples_map]
        logical_source = graph.value(triples_map, rml.logicalSource)
        if logical_source is None:
            raise ValueError(f"TriplesMap {mapping_name!r} has no RML logical source.")
        source = graph.value(logical_source, rml.source)
        if source is None:
            raise ValueError(f"TriplesMap {mapping_name!r} has no RML source.")
        formulation = graph.value(logical_source, rml.referenceFormulation)
        formulation_name = str(formulation).rsplit("#", 1)[-1].lower() if formulation else "csv"
        if formulation_name != "csv":
            raise ValueError(
                f"YARRRML conversion currently supports CSV sources, not {formulation_name!r}."
            )
        mapping: dict[str, Any] = {
            "sources": [[f"{source}~{formulation_name}"]],
        }

        subject_map = graph.value(triples_map, rr.subjectMap)
        if subject_map is None:
            raise ValueError(f"TriplesMap {mapping_name!r} has no R2RML subject map.")
        subject_template = graph.value(subject_map, rr.template)
        subject_constant = graph.value(subject_map, rr.constant)
        if subject_template is not None:
            mapping["subjects"] = YARRRMLLiteral(template_value(str(subject_template)))
        elif isinstance(subject_constant, URIRef):
            mapping["subjects"] = qname(subject_constant)
        else:
            raise ValueError(f"TriplesMap {mapping_name!r} has an unsupported subject map.")

        predicate_objects = []
        for class_iri in sorted(graph.objects(subject_map, rr["class"]), key=str):
            predicate_objects.append({
                "predicates": "a",
                "objects": {"value": qname(class_iri), "type": "iri"},
            })

        for predicate_object_map in sorted(
            graph.objects(triples_map, rr.predicateObjectMap), key=str
        ):
            predicate = qname(predicate_value(predicate_object_map))
            object_maps = sorted(graph.objects(predicate_object_map, rr.objectMap), key=str)
            if not object_maps:
                raise ValueError(f"TriplesMap {mapping_name!r} has a predicate without an object map.")
            for object_map in object_maps:
                object_value = object_map_value(object_map)
                if isinstance(object_value, dict) and (
                    "function" in object_value or "mapping" in object_value
                ):
                    object_value = [object_value]
                predicate_objects.append({
                    "predicates": predicate,
                    "objects": object_value,
                })

        if predicate_objects:
            mapping["predicateobjects"] = predicate_objects
        mappings[mapping_name] = mapping

    namespace_bindings = {
        str(prefix): str(namespace)
        for prefix, namespace in graph.namespace_manager.namespaces()
        if prefix and str(prefix) in used_prefixes
    }
    document = {
        "prefixes": dict(sorted(namespace_bindings.items())),
        "mappings": mappings,
    }

    def yaml_scalar(value: Any) -> str:
        if isinstance(value, YARRRMLLiteral):
            value = str(value).replace(":", r"\:")
        return json.dumps(str(value), ensure_ascii=False)

    def yaml_value(value: Any, indent: int) -> list[str]:
        padding = " " * indent
        if isinstance(value, dict):
            return yaml_mapping(value, indent)
        if isinstance(value, list):
            lines = []
            for item in value:
                if isinstance(item, dict):
                    lines.extend(yaml_mapping_item(item, indent))
                elif isinstance(item, list):
                    lines.append(padding + "- [" + ", ".join(yaml_scalar(part) for part in item) + "]")
                else:
                    lines.append(padding + "- " + yaml_scalar(item))
            return lines
        return [padding + yaml_scalar(value)]

    def yaml_mapping_item(mapping: dict[str, Any], indent: int) -> list[str]:
        padding = " " * indent
        lines = []
        for index, (key, value) in enumerate(mapping.items()):
            key_padding = padding + ("- " if index == 0 else "  ")
            if isinstance(value, (dict, list)) and value:
                lines.append(key_padding + f"{key}:")
                lines.extend(yaml_value(value, indent + 4))
            elif isinstance(value, dict):
                lines.append(key_padding + f"{key}: {{}}")
            elif isinstance(value, list):
                lines.append(key_padding + f"{key}: []")
            else:
                lines.append(key_padding + f"{key}: {yaml_scalar(value)}")
        return lines

    def yaml_mapping(mapping: dict[str, Any], indent: int = 0) -> list[str]:
        padding = " " * indent
        lines = []
        for key, value in mapping.items():
            if isinstance(value, (dict, list)) and value:
                lines.append(padding + f"{key}:")
                lines.extend(yaml_value(value, indent + 2))
            elif isinstance(value, dict):
                lines.append(padding + f"{key}: {{}}")
            elif isinstance(value, list):
                lines.append(padding + f"{key}: []")
            else:
                lines.append(padding + f"{key}: {yaml_scalar(value)}")
        return lines

    return "\n".join(yaml_mapping(document)) + "\n"


def create_fastapi_app():
    """Create a FastAPI app for RML transformation. Optional adapter; requires FastAPI."""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import JSONResponse
    except ImportError:
        raise ImportError("FastAPI is required for create_fastapi_app. Install with: pip install fastapi")

    app = FastAPI(
        title="RML Transformation API",
        description="Convert soil observation metadata to RML mappings",
        version="0.1.0",
    )

    @app.post("/rml/build")
    async def api_build_rml(payload: dict) -> JSONResponse:
        """Build RML from metadata."""
        try:
            request = RMLExportRequest.from_mapping(payload)
            result = build_rml(
                metadata_by_table=request.metadata_by_table,
                base_uri=request.base_uri,
                namespaces=request.namespaces,
                foi_hierarchy=request.foi_hierarchy,
                dry_run=request.dry_run,
                sources=request.sources,
                data_by_table=request.data_by_table,
            )
            return JSONResponse(result)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    return app
