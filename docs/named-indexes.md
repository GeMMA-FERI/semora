# Named indexes

Semora accepts an operator-owned JSON index configuration. Each root uses the
same layout as a legacy data root, with source files under corpus/ and
semora.sqlite, semantic artifacts and publication state under indexes/.

~~~json
{
  "default_index": "main",
  "indexes": {
    "main": {"root": "/srv/semora/main"},
    "external-public": {"root": "/srv/semora/external-public"},
    "regional-archive": {"root": "/srv/semora/regional-archive"}
  }
}
~~~

Relative roots resolve next to the configuration file. Names and roots must be
unique, and no configured root can contain another. Configure separate
filesystem permissions for each deployed writer.

~~~shell
semora --index-config indexes.json search bm25 "query"
semora --index-config indexes.json --index-name regional-archive status
semora --index-config indexes.json --index-name regional-archive index bm25
~~~

The four read commands use the configured default when no name is supplied.
Other commands require explicit selection. In named mode, pipeline DB and
artifact overrides must match the selected locations and output and progress
files must be inside the selected root. Existing single-index --root calls
keep their layout and JSON responses.

A stdio request can select one configured reader using index_name. Named
health replies, search hits and source excerpts carry that name. Document
IDs are local to each reader. Deployments decide which readers and operations
their callers may access.

## External collection generations

Set "external_generations": true on a dedicated named root to build immutable
external candidates. That root must have no legacy SQLite corpus. Give the
external builder write access to that root and read access to the staged
package directory. Separate its credentials from the main index writer.

An external build manifest has the following structure. Its input root
contains one directory per collection UUID.

~~~json
{
  "format": "semora.external-build.v1",
  "collections": [
    {
      "collection_id": "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee",
      "collection_sha256": "<SHA-256 of collection.json>",
      "scans_sha256": "<SHA-256 of scans.csv>",
      "issue_ids": ["example_1980-01_1980-02"]
    }
  ]
}
~~~

~~~shell
semora --index-config indexes.json --index-name external-public external-build \
  --manifest external-build.json --input-root /srv/staged/external
~~~

The builder checks selected issues and scans against their byte hashes. It
preserves raw OCR in page-bounded units, retains empty pages for provenance,
and indexes only explicitly selected issues. The resulting generation under
indexes/external-generations/ contains a corpus SQLite database with FTS5,
a FAISS index and a generation manifest. The CLI reports the candidate ID and
the collection revision hashes. Building never activates the candidate.

ExternalReader opens a specific generation, verifies its artifacts and
takes an explicit collection-to-revision scope for lexical, regex, semantic
and catalogue queries. It scores only eligible vectors for semantic search.
The source method requires the exact collection revision and document ID
and returns a page-bounded excerpt with the original Markdown line numbers.
