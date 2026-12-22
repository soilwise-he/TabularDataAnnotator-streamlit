"""
Quick start example: Transform metadata CSV to RML

This script demonstrates how to use the RML Profile API to convert
a DataAnnotator metadata export into RML mappings.
"""

import csv
import json
import sys
from pathlib import Path

# Add parent directory to path so we can import util
sys.path.insert(0, str(Path(__file__).parent.parent))

from util.rml_profile_api import build_rml

# Example 1: Load metadata from CSV export (DataAnnotator format)
def load_metadata_from_csv(csv_path: str) -> dict:
    """Parse DataAnnotator metadata export CSV."""
    rows = []
    with open(csv_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return {"soil_samples": rows}


# Example 2: Build RML with validation preview
def generate_rml_with_preview(metadata_by_table: dict, output_file: str = None):
    """Generate RML and show summary."""
    
    result = build_rml(
        metadata_by_table=metadata_by_table,
        base_uri="https://soilwise.eu/data/laos/",
        dry_run=True,  # Preview mode: include warnings and sample triples
    )
    
    # Show summary
    print("=" * 70)
    print("RML GENERATION SUMMARY")
    print("=" * 70)
    print(f"Tables: {result['summary']['tables_count']}")
    print(f"Column mappings: {result['summary']['mappings_count']}")
    print(f"Derived columns (GREL functions): {result['summary']['functions_count']}")
    print(f"Foreign key relationships: {result['summary']['fk_links_count']}")
    
    # Show warnings
    if result["warnings"]:
        print("\n" + "=" * 70)
        print("VALIDATION WARNINGS")
        print("=" * 70)
        for w in result["warnings"]:
            print(f"[{w['severity']}] {w['field']}: {w['message']}")
    else:
        print("\nNo validation warnings!")
    
    # Show sample triples
    if result.get("preview"):
        print("\n" + "=" * 70)
        print("SAMPLE TRIPLES (what RMLMapper will generate)")
        print("=" * 70)
        for line in result["preview"][:10]:
            print(line)
    
    # Save RML to file
    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(result["rml"])
        print(f"\nRML saved to {output_file}")
    
    return result


# Example 3: Custom FOI hierarchy and namespaces
def generate_rml_with_config(metadata_by_table: dict):
    """Generate RML with custom configuration."""
    
    result = build_rml(
        metadata_by_table=metadata_by_table,
        base_uri="https://myorg.org/soil/laos/",
        
        # Extend FOI hierarchy for domain-specific relationships
        foi_hierarchy={
            "sample": "field",
            "field": "site",
        },
        
        # Override/extend namespace prefixes
        namespaces={
            "myorg": "http://myorg.org/ontology/",
            "qudt": "http://qudt.org/2.1/schema/qudt#",
        },
        
        dry_run=True,
    )
    
    return result


# Example 4: Get RML and use with RMLMapper
def export_for_rmlmapper(metadata_by_table: dict, output_dir: str = "output"):
    """Generate RML ready for RMLMapper execution."""
    
    result = build_rml(
        metadata_by_table=metadata_by_table,
        base_uri="https://soilwise.eu/data/laos/",
    )
    
    # Save RML
    rml_path = f"{output_dir}/mappings.ttl"
    with open(rml_path, "w", encoding="utf-8") as f:
        f.write(result["rml"])
    
    # Save metadata report
    report = {
        "summary": result["summary"],
        "warnings": result["warnings"],
        "rml_file": rml_path,
        "usage": "java -jar rmlmapper.jar -m mappings.ttl -i soil_samples.csv -o output.nt",
    }
    
    report_path = f"{output_dir}/metadata.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    
    print(f"RML mappings saved to {rml_path}")
    print(f"Metadata report saved to {report_path}")
    print(f"\nTo generate triples, run:")
    print(f"  java -jar rmlmapper.jar -m {rml_path} -i soil_samples.csv -o output.nt")
    
    return result


if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    # Load sample metadata (adjust path relative to examples/)
    csv_path = Path(__file__).parent.parent / "data" / "2026-12-03T10-13_export.csv"
    
    if not csv_path.exists():
        print(f"❌ Sample metadata file not found: {csv_path}")
        print("   Run this script from the DataAnnotator root directory.")
        sys.exit(1)
    
    print("Loading metadata from:", csv_path)
    metadata_by_table = load_metadata_from_csv(str(csv_path))
    
    # Generate RML
    result = generate_rml_with_preview(
        metadata_by_table=metadata_by_table,
        output_file=str(Path(__file__).parent.parent / "output" / "soil_samples.ttl"),
    )
    
    # Show full RML (first 50 lines)
    rml_lines = result["rml"].split("\n")
    print("\n" + "=" * 70)
    print(f"GENERATED RML (first 50 of {len(rml_lines)} lines)")
    print("=" * 70)
    for line in rml_lines[:50]:
        print(line)
    
    if len(rml_lines) > 50:
        print(f"... ({len(rml_lines) - 50} more lines)")
