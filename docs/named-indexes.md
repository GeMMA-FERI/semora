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
