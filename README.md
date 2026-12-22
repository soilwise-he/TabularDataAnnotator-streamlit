# DataAnnotator

On the Input page, codelist annotations are stored in the `codespace` metadata
column: either an absolute codelist URI or a JSON array of objects containing
`value`, `description` and `uri`. The same column is passed to later pages and
metadata exports. Older codelist metadata fields are migrated on import.

On the Column Sorting page, when a table has multiple FOIs, use **Deepdive Feature of Interest Associations**
to assign each sorted non-FOI column to an FOI ID column in the same table.
Unsorted columns are excluded; their existing associations are retained until
the columns are sorted again. The
`association_internal` metadata field stores the target column name; an empty
value means unassigned. This is separate from `fk_target` foreign keys. If a
manual or imported target is no longer an FOI, it is retained and flagged for review.
On FOI rows, `association_internal` stores the nearest available parent FOI
column inferred from `hasPart`; roots and ambiguous parents remain empty.
RML exports use these explicit associations before inferring property targets or
FOI parents from class hierarchy and source data.
The initial hierarchy replaces any imported FOI associations. Ambiguous
parents are flagged for review.
With one FOI, sorted columns are assigned to it by default. With multiple FOIs, the
app derives the hierarchy from `hasPart` relationships in
`data/domain_profiles/soil_observation/foi_concepts.json` and tries the
least-specific FOI class first. If the selected classes are not all ordered by
these relationships, it uses CSV column order. A candidate conflicts
when the same identifier has different values for the column, including a
missing value alongside a present value. When
there is no conflict-free candidate with usable data, the column stays
unassigned. Changing FOIs preserves existing assignments and reveals a
**Re-evaluate associations** button. Clicking it replaces sorted-column assignments,
including manual and imported ones, and the FOI hierarchy with new guesses.
The page warns if X, Y and Z coordinate columns are unassigned or linked to
different FOIs.

## Copilot canvas example

The workspace extension at `.github/extensions/soilwise-annotation-review/` provides a
synthetic soil-metadata review canvas. Open the `soilwise-annotation-review` canvas to
inspect example rows, record column review decisions in the page, or ask the agent to
use `record_column_review` or `reset_reviews`. Decisions are kept in memory per canvas
instance and are cleared when that instance closes or the extension reloads; no
repository dataset is read or modified.