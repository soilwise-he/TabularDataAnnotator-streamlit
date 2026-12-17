"""Execute generated RML against session tables with RMLMapper."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from util.rml_profile_api import build_rml


_JAR_NAME = "rmlmapper-5.0.0-r362-all.jar"
_JAR_URL = f"https://github.com/RMLio/rmlmapper-java/releases/download/v5.0.0/{_JAR_NAME}"
_JAR_SHA256 = "c2d0951a2b38bd03c93893c42f9e976ce9651779a44aaa31d9f2cfc6e7b40278"
_JAR_SIZE = 107263871


def _jar_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as jar:
        for chunk in iter(lambda: jar.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_rmlmapper_jar() -> Path:
    """Use a configured JAR, or download the verified official release once."""
    configured = os.environ.get("RMLMAPPER_JAR", "").strip()
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"RMLMAPPER_JAR does not point to a file: {path}")
        return path

    cache = Path.home() / ".cache" / "dataannotator" / "rmlmapper"
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = cache / _JAR_NAME
    if path.is_file():
        if _jar_sha256(path) != _JAR_SHA256:
            raise RuntimeError(f"Cached RMLMapper JAR has an incorrect checksum: {path}")
        return path

    request = Request(_JAR_URL, headers={"User-Agent": "DataAnnotator-RMLMapper"})
    with tempfile.NamedTemporaryFile(dir=cache, prefix="rmlmapper-", suffix=".download", delete=False) as file:
        temporary = Path(file.name)
        try:
            digest = hashlib.sha256()
            size = 0
            with urlopen(request, timeout=60) as response:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > _JAR_SIZE:
                        raise RuntimeError("Downloaded RMLMapper JAR exceeds the expected size.")
                    digest.update(chunk)
                    file.write(chunk)
            if size != _JAR_SIZE or digest.hexdigest() != _JAR_SHA256:
                raise RuntimeError("Downloaded RMLMapper JAR failed its size or SHA-256 check.")
        except Exception:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def generate_rdf_from_rml(
    metadata_by_table: dict[str, list[dict]],
    data_by_table: dict[str, pd.DataFrame],
    base_uri: str,
) -> tuple[str, list[dict[str, str]]]:
    """Generate an RML mapping for session data and execute it to Turtle."""
    missing = [key for key in metadata_by_table if key not in data_by_table]
    if missing:
        raise ValueError("Missing source data for: " + ", ".join(missing))

    for table, rows in metadata_by_table.items():
        frame = data_by_table[table]
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"{table}: source data must be a table.")
        if frame.empty:
            raise ValueError(f"{table}: source table has no data rows.")
        if not frame.columns.is_unique:
            raise ValueError(f"{table}: source column names must be unique.")
        required = {
            str(row.get("derived_from") or row.get("name") or "").strip()
            for row in rows
        } - {""}
        missing_columns = required - set(frame.columns)
        if missing_columns:
            raise ValueError(f"{table}: missing source columns: {', '.join(sorted(missing_columns))}")

    sources = {table: f"table_{index}.csv" for index, table in enumerate(metadata_by_table, 1)}
    mapping = build_rml(metadata_by_table, base_uri=base_uri, sources=sources)
    jar = get_rmlmapper_jar()

    with tempfile.TemporaryDirectory(prefix="dataannotator-rml-") as directory:
        work = Path(directory)
        for table, filename in sources.items():
            data_by_table[table].to_csv(work / filename, index=False, encoding="utf-8")
        (work / "mapping.ttl").write_text(mapping["rml"], encoding="utf-8")
        try:
            process = subprocess.run(
                ["java", "-jar", str(jar), "-m", "mapping.ttl", "-o", "output.ttl", "-s", "turtle"],
                cwd=work, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=300, check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("Java is required for RMLMapper. Install a Java runtime and ensure java is on PATH.") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("RMLMapper did not finish within 5 minutes.") from exc

        log = (process.stdout + "\n" + process.stderr).strip()
        if process.returncode or re.search(r"\bERROR\b", log):
            raise RuntimeError(f"RMLMapper failed (exit {process.returncode}):\n{log}")
        output = work / "output.ttl"
        if not output.is_file():
            raise RuntimeError(f"RMLMapper did not produce an RDF output file.\n{log}")
        return output.read_text(encoding="utf-8"), mapping["warnings"]
