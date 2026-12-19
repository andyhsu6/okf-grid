# okf-grid

English | [简体中文](README.zh-CN.md)

`okf-grid` is a standalone, SQLite-backed engine and MCP server for the
**Open Knowledge Format (OKF) v0.3**. It keeps a vault of structured knowledge
pages, a read-only corpus of raw source documents, and a rebuildable search
index in sync, and exposes the whole thing to CLI tools and AI agents.

> **Independent implementation.** `okf-grid` is an independent, MIT-licensed
> implementation of the Open Knowledge Format v0.3 specification. It is not
> affiliated with or endorsed by the specification's authors, and it ships no
> upstream code.

## Architecture

A vault is deliberately decoupled into three layers, so that source material is
never mutated and the cache can always be rebuilt:

| Layer | Path | Role |
| --- | --- | --- |
| Raw | `raw/` | Read-only source documents plus an append-only `manifest.json` of content hashes |
| Wiki | `wiki/` | OKF v0.3 concept pages with YAML frontmatter |
| Index | `.index/` | Rebuildable SQLite WAL cache (FTS5, optional vectors) |

The engine treats `raw/` as immutable, writes only OKF pages under `wiki/`, and
can discard `.index/` at any time without data loss. Raw sources are referenced
with `raw://project/path` URIs from a page's `sources`.

## Installation

`okf-grid` requires **Python 3.12 or newer**.

```bash
# With uv (recommended)
uv add okf-grid
uv run okf-grid --help

# With pip
pip install okf-grid
okf-grid --help
```

For local development from a checkout:

```bash
uv sync
uv run okf-grid --help
```

**Intel Macs.** Native `onnxruntime` wheels are not published for macOS on
x86_64, so vector/embedding support is optional. `okf-grid` detects this and
falls back to a pure FTS5 keyword index automatically; set
`embedding_enabled: false` in `.okf-grid.yaml` (and optionally configure
per-subdirectory `raw_index_mode` mappings) to make the fallback explicit:

```yaml
embedding_enabled: false
raw_index_mode:
  cold-books: fts_only
```

Every core feature works without embeddings.

## Quickstart (CLI)

```bash
# 1. Scaffold a new vault (creates wiki/, raw/, schemas/, .okf-grid.yaml)
okf-grid init my-vault

# 2. Add pages to wiki/ and raw sources to raw/, then build the index
okf-grid reindex --kb my-vault

# 3. Lint for OKF conformance, or check for upstream OKF spec/tag drift
okf-grid lint --kb my-vault
okf-grid spec-check --kb my-vault

# 4. Sign a page with a human verification event
okf-grid sign "wiki/shared-lore/figures/lin-su.md" --kb my-vault

# 5. Migrate an existing bundle to a target OKF version
okf-grid migrate --to 0.3 --kb my-vault
```

`--kb` is optional: when omitted, the vault root is discovered in this order:

1. the explicit `--kb <path>` argument
2. the `OKF_GRID_KB` environment variable (blank values are ignored)
3. the nearest parent directory containing `.okf-grid.yaml` or `wiki/index.md`
4. `default_vault` in `~/.config/okf-grid/config.yaml` (honours `XDG_CONFIG_HOME`)
5. otherwise the command fails with a clear error listing what was checked

Any vault-scoped command can therefore run from a nested directory without
repeating the vault path. `service status` and `service uninstall` never need a
vault, so they keep working from any working directory.

### Importing an external corpus (`okf-grid ingest`)

`ingest` pulls material from a Git repository or a local directory, assembles it
into `raw/` documents, and indexes the result in batches. It is CLI-only and is
never exposed as an MCP tool.

```bash
okf-grid ingest corpora/example.yaml --dry-run        # preview, write nothing
okf-grid ingest corpora/example.yaml --batch-size 20  # real run
okf-grid ingest corpora/example.yaml --no-reindex     # write files only
okf-grid ingest corpora/example.yaml --json           # machine-readable report
```

A manifest looks like this (replace the placeholders with your own sources):

```yaml
version: 1
project: example-corpus
# subdir: editions                  # optional, relative to raw/<project>/
source:
  type: git_sparse                  # or: local_dir (path: ../my-corpus)
  repo: https://example.com/texts.git
  ref: v1                           # optional branch or tag
  root_path: texts                  # optional subdirectory inside the repo
items:                              # names or glob patterns of top-level entries
  - "*"
exclude:
  - ".DS_Store"
assembler:
  type: merge_subdirs_to_md         # or: copy_as_is
  file_pattern: text.txt
  fallback_pattern: "*.txt"
  ignore_files:
    - "sources.txt"
  metadata_file: "sources.txt"
  sort: natural
  heading_level: 2
indexing:
  mode: auto                        # auto | raw_fts | both | none
  batch_size: 40
```

`ingest` never overwrites an existing file or a path already registered in
`raw/manifest.json`; such files are reported as skipped. Run with `--dry-run`
first to see how many entries match and how much text would be written.

Other commands:

- `okf-grid index-gen` — regenerate the root `wiki/index.md` from the pages on
  disk.
- `okf-grid serve --transport streamable-http|stdio` — run the MCP server (see
  below).
- `okf-grid service render|install|uninstall|status` — manage a long-running
  daemon via LaunchAgent (macOS) or systemd (Linux).

## MCP integration

`okf-grid` is an MCP server. Run it as a long-lived, stateless Streamable HTTP
daemon:

```bash
okf-grid service install --kb my-vault      # LaunchAgent / systemd unit
# or run in the foreground:
okf-grid serve --transport streamable-http --host 127.0.0.1 --port 18765 --stateless
```

or as a per-client `stdio` process:

```bash
okf-grid serve --kb my-vault --transport stdio
```

The server exposes **8 tools**:

| Tool | Purpose |
| --- | --- |
| `wiki_search` | Hybrid (or FTS-only) search over wiki pages |
| `wiki_query_cards` | Query cards using a structured filter DSL over card columns and `attrs.<key>` |
| `wiki_get_page` | Read a single page with frontmatter and body |
| `wiki_search_raw` | Search the read-only raw corpus |
| `wiki_raw_coverage` | Report raw-source coverage across projects |
| `wiki_upsert_page` | Create or update a wiki page |
| `wiki_lint` | Run conformance linting (optionally with the external validator) |
| `wiki_reindex` | Rebuild the index from `wiki/` and `raw/` |

and **3 JSON Schema resources**:

- `schema://list`
- `schema://canonical/{type_name}`
- `schema://domain/{project}/{type_name}`

## Obsidian integration

An Obsidian "Shell commands" plugin template ships at
[`src/okf_grid/templates/obsidian/shell-commands-sign.json`](src/okf_grid/templates/obsidian/shell-commands-sign.json).
It wires a hotkey to:

```bash
okf-grid sign "{{file_path:relative}}" --kb "{{vault_path}}"
```

so pressing the hotkey on an open note appends a `human:` verification event to
that page. Merge the command into your vault's
`.obsidian/plugins/obsidian-shellcommands/data.json` and assign the hotkey in
Obsidian settings.

To preview `raw://` image attachments declared in frontmatter `sources` without
adding out-of-bundle links inside `wiki/`, copy the optional zero-build plugin
at [`integrations/obsidian/okf-raw-assets/`](integrations/obsidian/okf-raw-assets/)
into your vault's `.obsidian/plugins/` directory and enable **OKF Raw Assets
Preview** (requires opening the vault root containing `wiki/` and `raw/`).

## Demo bundle

A fully fictional, desensitized example lives in
[`examples/demo-bundle/`](examples/demo-bundle). Lint it strictly with:

```bash
okf-grid lint --strict --kb examples/demo-bundle
```

It also passes the upstream OKF validator (`validate.py --strict examples/demo-bundle/wiki`)
from the official Open Knowledge Format repository.

## License

[MIT](LICENSE)
