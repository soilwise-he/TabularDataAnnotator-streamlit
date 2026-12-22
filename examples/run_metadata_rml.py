"""Generate RML and YARRRML from metadata and execute RML with RMLMapper."""

import argparse
import csv
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from util.rml_profile_api import build_rml, to_yarrrml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--data", required=True, action="append", metavar="[TABLE_KEY=]CSV")
    parser.add_argument("--jar", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--base-uri", default="https://example.com/")
    args = parser.parse_args()

    metadata_path = args.metadata.resolve(strict=True)
    data_paths = {}
    for item in args.data:
        key, separator, filename = item.partition("=")
        path = Path(filename if separator else item).resolve(strict=True)
        key = key if separator else path.stem
        if not key or key in data_paths:
            raise ValueError(f"Empty or duplicate table key: {key!r}")
        data_paths[key] = path
    jar_path = args.jar.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    if not output_dir.is_dir():
        raise ValueError(f"Output directory does not exist: {output_dir}")
    combined = len(data_paths) > 1
    table = next(iter(data_paths))
    sources = {key: f"table_{i}.csv" if combined else f"{path.stem}.csv"
               for i, (key, path) in enumerate(data_paths.items(), 1)}
    stem = "combined" if combined else data_paths[table].stem
    mapping_name, output_name = f"{stem}_mapping.ttl", f"{stem}_output.ttl"
    yarrrml_name = f"{stem}_mapping.yarrrml.yml"
    names = (*sources.values(), mapping_name, yarrrml_name, output_name)
    for name in names:
        if (output_dir / name).exists():
            raise FileExistsError(f"Refusing to overwrite {output_dir / name}")

    with metadata_path.open(encoding="utf-8-sig", newline="") as file:
        metadata = list(csv.DictReader(file))
    metadata_by_table = {}
    for row in metadata:
        key = row.get("table", "") or (table if not combined else "")
        if not key:
            raise ValueError("Combined metadata requires a non-empty table key on every row.")
        metadata_by_table.setdefault(key, []).append(row)
    if set(metadata_by_table) != set(data_paths):
        raise ValueError("Metadata table keys and --data table keys must match exactly.")
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        count = 0
        data_by_table = {}
        for key, data_path in data_paths.items():
            with data_path.open(encoding="utf-8-sig", newline="") as source:
                sample = source.read(8192)
                source.seek(0)
                dialect = (
                    csv.Sniffer().sniff(sample, delimiters=",;\t")
                    if any(delimiter in sample for delimiter in ",;\t")
                    else csv.excel
                )
                reader = csv.reader(source, dialect)
                header = next(reader)
                if len(set(header)) != len(header):
                    raise ValueError(f"{key}: CSV contains duplicate column names.")
                required = {
                    row.get("derived_from") or row["name"]
                    for row in metadata_by_table[key]
                }
                if required - set(header):
                    raise ValueError(f"{key}: missing CSV columns: {sorted(required - set(header))}")
                with (work / sources[key]).open("w", encoding="utf-8", newline="") as normalized:
                    writer = csv.writer(normalized)
                    writer.writerow(header)
                    table_count = 0
                    records = []
                    for row in reader:
                        if len(row) != len(header):
                            raise ValueError(f"{key}: CSV record ending on line {reader.line_num} has {len(row)} fields; expected {len(header)}.")
                        writer.writerow(row)
                        records.append(dict(zip(header, row)))
                        table_count += 1
            if not table_count:
                raise ValueError(f"{key}: source CSV contains no data rows.")
            count += table_count
            data_by_table[key] = records
        mapping = build_rml(metadata_by_table, base_uri=args.base_uri, sources=sources,
                            data_by_table=data_by_table)
        for warning in mapping["warnings"]:
            print(f"{warning['severity']}: {warning['field']}: {warning['message']}", file=sys.stderr)
        for key, stats in mapping["summary"]["table_stats"].items():
            for column, target in stats.get("feature_targets", {}).items():
                print(f"FOI: {key}.{column} -> {target}")
        (work / mapping_name).write_text(mapping["rml"], encoding="utf-8")
        (work / yarrrml_name).write_text(to_yarrrml(mapping["rml"]), encoding="utf-8")
        process = subprocess.run(
            ["java", "-jar", str(jar_path), "-m", mapping_name, "-o", output_name, "-s", "turtle"],
            cwd=work, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        log = process.stdout + process.stderr
        if process.returncode or re.search(r"\bERROR\b", log):
            raise RuntimeError(f"RMLMapper failed (exit {process.returncode}):\n{log}")
        result = work / output_name
        if not result.is_file() or "sosa:FeatureOfInterest" not in result.read_text(encoding="utf-8"):
            raise RuntimeError(f"RMLMapper produced no feature triples:\n{log}")
        for name in names:
            with (output_dir / name).open("xb") as target:
                target.write((work / name).read_bytes())
        print(f"Processed {count} rows. Mapping and RDF written to {output_dir}.")


if __name__ == "__main__":
    main()
