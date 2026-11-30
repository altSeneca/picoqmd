# Changelog

## [0.8.2] - 2026-11-30

### Fixes

- **`deep_search` and `query` now say when they ran without the opt-in
  models.** The reranker and expansion models are only installed by
  `picoqmd model download`, and a search without them used to return results
  with no hint that expansion or re-ranking had been skipped. The MCP
  `deep_search` result now carries a second text item naming the missing
  model and the command that installs it, and `picoqmd query` prints the same
  line to stderr. Nothing is reported for a stage you turned off yourself
  with `noExpand` / `noRerank`.
- **A missing reranker no longer distorts result order.** The engine used to
  hand back a flat 0.5 for every candidate, which the position-aware blend
  turned into made-up scores and could use to move rank 4 above rank 3.
  Without a reranker, results now keep the plain RRF order and RRF scores.

## [0.8.1] - 2026-11-30

### Fixes

- **First-run setup failed on Linux machines with CUDA installed** (including
  WSL laptops with an NVIDIA GPU). When `/usr/local/cuda` existed, PicoQMD
  requested a `ubuntu-x64-cuda` llama.cpp build, which llama.cpp does not
  publish, so the download returned 404 and left the lib directory empty.
  Linux now always downloads the CPU build. For GPU inference on Linux, set
  `PICOQMD_LIB` to your own CUDA or Vulkan build of libllama.
- **linux/arm64 asked for a llama.cpp archive that does not exist** at the
  pinned release (b8121) and got the same 404. It now reports that no
  prebuilt exists and how to supply one through `PICOQMD_LIB`. BM25 search is
  unaffected.
- A failed runtime download now names the URL and the `PICOQMD_LIB`
  workaround.

## [0.8.0] - 2026-11-30

Port round for qmd 2.9.0.

### Sync

- **Unchanged files are skipped by mtime and size.** `sync` no longer reads
  and hashes every file on every run. Measured on an 11,000-document index:
  steady-state `sync --no-embed` 25.6 s to 0.4 s. The first sync after
  upgrading re-reads everything once to record the stat state. A file
  modified within 2 seconds of being scanned is re-read on the next sync
  (git's racy-clean rule). `sync --full` bypasses the skip.
- **Batched scan transactions.** Index writes commit in batches of 500 files
  or 250 ms, whichever comes first, instead of once per document. A sync that
  changes nothing takes no write lock at all.
- A file that was removed and later restored with identical content is now
  reactivated (it used to stay inactive).

### Embedding

- **Embed lock.** One embed run per index at a time. A second `sync`,
  `embed`, `add` or `update` prints "Another embed is already running;
  skipping." and exits 0; `cleanup` and `migrate-vectors` refuse to run during
  an embed. The lock is held through a sidecar `<index>.embed-lock.sqlite`
  and is released by the OS if the process dies.
- **No orphaned embed workers.** The worker subprocess exits when its
  orchestrator dies, so embedding never continues outside the lock.

### Search

- **Query expansion dedupe.** An expansion equal to the original query (the
  parser and the no-model fallback pad with it), or repeating another
  expansion, no longer runs its own search or counts again in fusion.
- **Multi-collection scope runs one query.** `-c a,b` is a single BM25 query
  over both collections, so the order no longer depends on how the
  collections are listed.
- **Deterministic ordering.** Score ties are broken by path in BM25, vector,
  RRF and hybrid results. Unscoped MCP search, which fuses per collection,
  used to return every collection's top hit in random order; ties now go to
  the stronger BM25 match.

### Fixes

- **Notes saved through the HTTP server could be lost.** Concurrent `note`
  saves raced on `observations.json` (377 of 400 lost in a four-client test).
  Saves are now serialized and written atomically, and an unparseable file is
  left alone.

## [0.7.0] - 2026-11-30

### OpenAI-compatible embeddings API

- New `picoqmd serve` command (default `127.0.0.1:8181`) exposes the local
  EmbeddingGemma model as `POST /v1/embeddings` and `GET /v1/models` in the
  OpenAI wire format, next to the existing `POST /mcp` and `GET /health`.
  OpenClaw and other harnesses that accept an OpenAI-compatible embedding
  provider can now use PicoQMD directly. `picoqmd mcp --http` serves the
  same routes.
- Accepts string or string-array `input`, `encoding_format` `float` or
  `base64`, and `dimensions` (Matryoshka truncation, 1 to 768). Vectors are
  full 768-dim and L2-normalized by default, independent of the index's
  `PICOQMD_EMBED_DIM`; `serve --dimensions N` sets a server-side default for
  clients that cannot send the field. The request's `model` is echoed back. An optional
  `input_type` (`query` / `document`) applies EmbeddingGemma's task prefix.
- `PICOQMD_API_KEY` requires a matching bearer token on the `/v1` routes.
- Internals: `Embedder.EmbedText` returns the untruncated vector and token
  count; `Embed` is now a thin wrapper, so stored and query vectors are
  unchanged.

### Fixes

- `--index` is threaded through to the embed worker (#1, thanks Gulluth).
- The stub build for platforms without llama.cpp (32-bit ARM and others)
  compiles again; the `--index` change had left its signatures behind.

## [0.6.2] - 2026-08-29

### Rerank-on-ambiguity

- The cross-encoder pass now runs only when the RRF-fused ranking is
  actually contested: when the top result is at least 2x the rank-3 score
  (the same scale-free test the strong-signal expansion bypass uses), the
  ordering is treated as settled and the rerank stage is skipped. Close
  calls still get the full 30-candidate / 1500-char rerank — nothing about
  rerank quality is trimmed.
- `PICOQMD_RERANK_SKIP_RATIO` tunes the gate (default 2.0; 0 = always
  rerank). Skips are logged with the scores that triggered them.
- Measured on the reference fixture: quality identical to always-rerank
  (hit@10 100%, MRR 1.00, precision 0.32), 2 of 5 queries skipped. Hybrid
  latency per query: ~8s when both LLM stages run, ~3.5s when rerank skips
  (expansion dominates), ~0.4s when the BM25 strong signal also skips
  expansion.

## [0.6.1] - 2026-08-29

### Reranker fixed: hybrid is now the best pipeline

The bench added in v0.5.0 exposed the hybrid pipeline scoring WORSE than
plain vector search (hit@10 60% vs 100%, MRR 0.5 vs 0.9 on the reference
fixture), and `--no-rerank` recovered the correct results, isolating the
reranker stage. Five compounding defects, all fixed:

- **KV-cache contamination.** `Rerank()` never cleared llama's memory
  between candidates, so each candidate's yes/no logits were computed on
  top of every previous candidate's context. Scores were order-dependent
  noise. Now cleared per candidate, as the embed path always did.
- **Out-of-distribution prompt.** Qwen3-Reranker is trained on a strict
  chat-format template (system rule + `<Instruct>/<Query>/<Document>` +
  empty think block); we sent a bare `Query:/Document:/Relevant:` prompt.
  Now uses the model's documented template, with `intent` mapped to
  `<Instruct>`.
- **Input starvation.** Candidates were scored on `title + snippet`, and
  vector-found documents often had thin or empty snippets. New
  `Store.RerankText` feeds the document region the match came from
  (12 lines of leading context, 1500-char cap), falling back to the
  snippet.
- **Scale mismatch in the blend.** Raw RRF scores (~0.02-0.10) were mixed
  with rerank probabilities (0-1), so the reranker dominated every rank and
  the position-aware weights were illusory. RRF is now normalized to [0,1]
  before blending.
- **Batch overflow.** Rerank context NBatch was 512 tokens; real chunk text
  plus the template would not fit in one decode. Raised to 4096 (= NCtx).

Measured on the reference fixture (k=10): hybrid hit@k 60% → **100%**,
MRR 0.50 → **1.00**, recall 0.60 → **1.00** — now the strongest pipeline,
ahead of plain vector (MRR 0.90).

## [0.6.0] - 2026-08-29

### Matryoshka-256 vectors (ROADMAP phase 1, item 1)

- **Embeddings are truncated to 256 dims by default** (EmbeddingGemma's
  native 768 → first 256 + L2-renormalize) at a single point in `Embed()`,
  so document and query vectors always agree. EmbeddingGemma is MRL-trained;
  published cost is ~2.4% MTEB for 3× smaller storage and 3× faster
  brute-force scans.
- **`picoqmd migrate-vectors`**: in-place conversion of an existing index.
  The MRL property means truncate+renormalize is exactly what embedding at
  the lower dimension produces, so a 32K-vector index migrates in seconds
  instead of a 40-minute re-embed. VACUUMs and reports the size change.
- `PICOQMD_EMBED_DIM` env var overrides the target dimension (0 = full
  model dimension, for A/B benching). The dimension is folded into the
  embedding fingerprint (`...|cv1|d256`), so mixed-dimension search is
  structurally impossible and `doctor` flags any mismatch.
- Measured on the 10,800-doc reference corpus: index 853MB → 743MB
  (vectors 66MB smaller, rest was VACUUM reclaiming prior churn), vector
  search 0.5s → 0.3s end-to-end, bench quality within noise of 768-dim
  (hit@10 100% unchanged, MRR 1.0 → 0.9, precision@10 0.30 → 0.32 on the
  5-query fixture).

## [0.5.0] - 2026-08-29

Five features ported from upstream qmd's 2.5.3→2.8.3 run, adapted to
picoqmd's architecture.

### Reliability

- **Model-hash embedding fingerprints.** The fingerprint now includes a
  sha256 of the embedding model's file BYTES (`name@<hash16>|cv1`), not just
  its filename. Motivating incident (2026-08-29): a re-downloaded GGUF with
  the same filename silently invalidated every stored vector — searches
  returned cosine ~0.05 noise while the name-only fingerprint saw no change.
  A sidecar cache (`<model>.sha256`, keyed on size+mtime) avoids re-hashing
  ~300MB per invocation. Migration for an existing healthy index (vectors
  embedded with the model currently on disk):
  `UPDATE content_vectors SET fp='<new fp from doctor>' WHERE fp='embeddinggemma-300M-Q8_0.gguf|cv1';`
  Without the migration the vectors count as pending and re-embed (correct,
  just slower).
- **`picoqmd doctor`** — reports model identity (size + hash), the current
  fingerprint, per-fingerprint vector distribution with STALE flags, dummy /
  pending counts, and orphaned vector rows. Exits 1 when problems are found
  so launchd/CI can gate on it. Would have caught both the v0.4.1
  dummy-vector poisoning and the incident above. (qmd `doctor`, 2.5.x)
- **`picoqmd cleanup [--dry-run]`** — deletes stale-fingerprint and orphaned
  vectors so the next `sync` regenerates them. (qmd 2.8.3)

### Search quality

- **Multi-collection scope.** Everywhere a collection is accepted (MCP
  `collection` param, new CLI `-c/--collection` on `search`/`vsearch`/
  `query`), a comma-separated list now works: each collection is searched
  separately and the ranked lists are RRF-fused (BM25) or score-merged
  (vector, cosine is cross-collection comparable) — so one big collection
  can't crowd a small one out of the top-k. (qmd 2.8.3's multi-collection
  fix, generalized from the existing `SearchBM25Normalized` machinery.)
- **Intent-aware strong-signal bypass.** A dominant BM25 probe hit no longer
  skips LLM query expansion when the caller supplied an `intent` — the
  obvious keyword match may not match the intent. (qmd 2.1)

### Tooling

- **`picoqmd bench <fixture.json>`** — search-quality evaluation (hit@k,
  precision@k, recall@k, MRR) per pipeline (bm25 / vector / research /
  hybrid), with `--pipeline` and `--misses`. Fixture pins queries to
  expected paths/docids; exists to measure the ROADMAP's Matryoshka-256 and
  binary-quantization phases instead of eyeballing them. See
  `example-bench.json`. (qmd `bench`, 2.1)

## [0.4.2] - 2026-07-16

### Performance

- **Hybrid search 96s → ~7s on a 10.8K-doc index** (measured, M-series;
  now ~6× faster than qmd's Node pipeline on the same corpus and models).
  Two independent fixes:
  - **FTS5 prefix explosion.** Every query term used to get a trailing `*`;
    on long natural-language queries (exactly what the query-expansion model
    emits) each `"the"*`-style term enumerated a huge posting range, so one
    14-term BM25 query took 9s and the hybrid fan-out multiplied that.
    Now only the last term is prefix-starred (search-as-you-type semantics;
    porter stemming already covers interior-term morphology) and stopword
    terms are dropped whenever a meaningful term remains (they carry ~zero
    BM25 weight at full doclist-intersection cost). 14-term query: 9s → 0.4s.
  - **Metal/GPU offload was never requested.** llama.cpp's dynamic-backend
    builds default to 0 GPU layers; the Metal backend shipped in the runtime
    bundle sat unused. All three models now load with full offload
    (`PICOQMD_GPU_LAYERS` overrides; `0` forces CPU).

### Added

- `PICOQMD_LLAMA_DEBUG=1` keeps llama.cpp's native logging on stderr
  (device detection, layer offload) for diagnosing GPU issues.

## [0.4.1] - 2026-07-16

### Fixed

- **Scoped embed runs could poison unrelated collections.** When
  `embed -c <collection>` hit a zero-progress worker batch, the skip
  fallback selected the first pending document **globally** instead of
  within the scoped collection — and since both queries were unordered,
  the skip often didn't even target the document the worker was stuck on.
  In the worst case (a crashing worker) the loop silently marked thousands
  of out-of-scope documents as "embedded" with dummy vectors, one per
  iteration. `SkipNextUnembedded` now takes the collection scope, both it
  and `UnembeddedHashes` share a deterministic `ORDER BY hash`, every skip
  is logged with the document hash, and the orchestrator aborts after 10
  consecutive zero-progress batches instead of churning for hours.

  **If you ran v0.4.0 `embed -c` and saw inflated embedded counts**, repair
  the index with:
  `sqlite3 <index> "DELETE FROM content_vectors WHERE text='[skipped]' AND length(vec)=4; UPDATE content_vectors SET vec=NULL WHERE length(vec)=4;"`
  then re-run `picoqmd embed`.

## [0.4.0] - 2026-07-16

Port of the applicable qmd v2.1.0–v2.6.3 fixes, plus repairs to picoqmd's
own retrieval path found while porting. First release with a test suite
(`go test ./...`).

### Fixed

- **FTS5 queries with dots, hyphens, or operator words no longer error.**
  `toFTS5Query` previously emitted raw barewords (`v3.9.7*`), which are FTS5
  syntax errors for any token containing `.`/`-`/`:` and turned words like
  AND/OR/NOT into operators. Every term is now emitted as a quoted string
  (`"v3.9.7"*`) so the tokenizer treats punctuation as separators — version
  strings, hyphenated words, and operator words all match as phrases.
  Punctuation-only queries return no results instead of erroring.
  (qmd #463, #563)
- **`get`/`multi_get` now return document content.** Both previously
  returned only metadata — `Content` was never populated and `multi_get`'s
  `maxBytes` was parsed but unused. Content is read from disk (the index
  stores no full text; FTS is contentless by design).
- **BM25 results now carry real snippets with line citations.** The FTS
  table is contentless, so FTS5's `snippet()` always returned `""` — BM25
  results (and therefore reranker input, which is title+snippet) had no
  body text at all. Snippets are now extracted from the on-disk file for
  the returned page, highlighted `>>>term<<<`, with `Line` set to the first
  match (`path:L<n>` in output). `extractSnippet` now returns the match
  offset rather than the window start, improving vector-result citations
  too.
- **Partially-embedded documents now resume.** A document with a single
  embedded chunk counted as fully embedded and was never revisited —
  `status` lied about pending counts after any interrupted embed run. A
  document is now pending unless every chunk has a current vector.
  `SkipNextUnembedded` handles both pending shapes (no chunks / missing
  vectors) so the skip loop still terminates. (qmd #637)
- **SQLite busy timeout raised to 120s** (from zombiezen's 10s default),
  configurable via `PICOQMD_SQLITE_BUSY_TIMEOUT` (milliseconds, `0` =
  fail-fast). A scheduled sync racing the MCP daemon or an embed worker now
  queues instead of failing with `database is locked`. (qmd #686)

### Added

- **Line-range retrieval.** `get` accepts `:from` and `:from:count` ref
  suffixes (`release.md:120:40`, `#abc123:8:2`), plus `--from`/`--lines`
  flags (CLI) and `fromLine`/`maxLines` params (MCP). Out-of-range values
  clamp. Output is line-numbered by default (`--no-line-numbers` /
  `lineNumbers:false` to disable) with a `qmd://collection/path #docid
  (lines X-Y of Z)` header; `--full-path`/`fullPath` swaps the header to
  the on-disk path for piping into file tools. Refs also accept
  `qmd://collection/path` URIs. (qmd v2.5.3)
- **Embedding fingerprints.** Each vector is stamped with the embed model +
  chunker version (`fp` column, auto-migrated). Changing either marks
  affected documents pending for re-embed instead of silently searching
  stale vectors; existing vectors are adopted under the current fingerprint
  on first open (one-time, no forced re-embed). `status` shows the active
  fingerprint. (qmd v2.5.0)
- **`multi_get` skip reporting.** Files over `maxBytes` (default raised
  10 KB → 64 KB) or unreadable on disk are listed as `[skipped ...]` lines
  instead of being silently dropped. Duplicate matches across
  comma-separated patterns are deduped. (qmd #701, #702)
- **`--no-rerank` / `noRerank`.** Skips the LLM reranking stage and returns
  RRF-fused order — pairs with the existing `--no-expand`. (qmd #370)
- **`picoqmd embed -c <collection>`** embeds one collection's pending
  documents without re-indexing everything — makes huge collections
  (books-*) opt-in instead of all-or-nothing. (qmd v2.5.0 scoped embed)

### Fixed (post-review, found during rollout)

- **llama.cpp runtime extraction produced 0-byte dylibs.** The release
  tarball ships version chains (`libggml.dylib → libggml.0.9.7.dylib`) as
  symlinks; the extractor wrote symlink entries as regular files via
  `os.Create` + `io.Copy` (no body → empty file), so dlopen always failed.
  This is why **no vector had ever been successfully embedded** by picoqmd
  on this machine (all 9,390 chunk rows had NULL vectors). Symlinks are now
  recreated as symlinks; Linux versioned `.so.X.Y` names are matched too.
- **Chronic engine failure no longer poisons the index.** When the engine
  couldn't initialize at all, the orchestrator's skip loop marked every
  pending document as "skipped" with dummy vectors — silently destroying
  the pending queue. The embed worker now probes the engine at startup and
  exits with a distinct code; the orchestrator aborts with a clear error.

### Notes

- Deliberately not ported from qmd v2.1–v2.6.3: CJK trigram FTS (index
  doubling contradicts the small-footprint goal), tree-sitter AST chunking
  (needs cgo or a WASM runtime), `doctor`/`bench` (covered by `status` and
  `compare.sh`), and all Node/launcher/Metal/npm-packaging fixes (no Node
  runtime here).
- picoqmd already stored literal paths and already weighted the original
  query 2× in hybrid RRF, so qmd's #698 and #591 fixes don't apply.

## [0.3.0] - 2026-04-26

Three architectural improvements ported from tobi's qmd v2.0.0. All changes are
additive — empty `--intent` and absent `noExpand` argument reproduce 0.2.2
behavior exactly.

### Added

- **Strong-signal expansion bypass.** The hybrid pipeline now probes BM25
  before invoking the 1.7B query-expansion model. When the top BM25 result is
  at least 2× the score at rank 3 (scale-free, so it works against both raw
  FTS5 BM25 and RRF-normalized scores), the LLM expansion stage is skipped
  entirely. Saves 150–400ms per query on obvious literal matches without
  giving anything up — ambiguous/conceptual queries still flow through the
  full expansion path. The probe's BM25 results are reused as the lex-side
  rank list, so this is also one fewer BM25 call on every hybrid search.
- **`--no-expand` CLI flag** and corresponding `noExpand` argument on the
  `deep_search` MCP tool. Forces the bypass on regardless of probe outcome —
  useful for benchmarking and reproducing pre-bypass behavior.
- **BM25-aware snippets for vector results.** Vector and hybrid results no
  longer ship with empty `Snippet` strings. The winning chunk's text is run
  through a new `extractSnippet` helper that picks a window around the first
  query-term hit and highlights all term occurrences with `>>>...<<<` (the
  same format FTS5 already emits for BM25 paths). New `Line` field on
  `SearchResult` carries a 1-based line number computed from the winning
  chunk's byte position; the text/csv/files/md output formats now print
  `path:L<line>` so editors can jump directly to the citation.
- **`intent` parameter end-to-end.** Optional disambiguation hint threaded
  through query expansion, reranking, and snippet selection. CLI: `--intent`.
  MCP: optional `intent` property on `search`, `vector_search`, `deep_search`,
  and `research`. Empty intent reproduces prior behavior. The expansion
  prompt includes intent when present so generated alternatives stay in the
  user's frame; the rerank prompt includes intent so the cross-encoder scores
  against the intended meaning; snippets union query and intent terms when
  picking the highlight window.

### Changed

- **Public Store API:** `SearchVector` and `SearchVectorInCollection` now take
  the original text query as the first argument. Pass `""` if you only have
  the vector and don't need query-aware snippets. The text is used solely for
  snippet term-extraction; the embedding still drives ranking.
- **Embedder interface:** `ExpandQuery(query, intent)` and
  `Rerank(query, intent, candidates)` now accept an optional intent hint.
  Existing callers that pass `""` get unchanged behavior.
- **Searcher interface:** `Search(ctx, query, intent, collection, limit)`
  gains an intent argument.

### Why these are worth porting

`qmd` v2.0.0 introduced the `intent` parameter, a strong-signal bypass, and
BM25-aware snippets independently of each other; together they remove the
biggest perceived-latency cost on common queries (the LLM expansion call) and
make vector results actually citeable. The SDK split that qmd also did is
deferred here — picoqmd is currently consumed only via CLI and MCP, so
splitting `package main` into `pkg/store` and friends would be speculative
work without a real second consumer.

### Operator notes

- The MCP tool schema gained two new optional properties (`intent` everywhere
  hybrid/vector/research run, `noExpand` on `deep_search`). Existing clients
  that don't send these continue to work.
- The `Line` field on `SearchResult` is `omitempty` in JSON and `0` means
  "unknown" — older consumers that ignore unknown fields are unaffected.
- The chunks table schema is unchanged; no re-indexing required.

## [0.2.2] - 2026-04-26

Two related fixes for unattended operation under launchd, cron, or any
non-interactive harness.

### Fixes

- **Auto-quiet under non-TTY stdout.** When `os.Stdout` is not a terminal,
  picoqmd now suppresses per-document progress lines by default. Previously
  every `embed-worker` invocation printed `[worker] N/M docs` per ten chunks
  plus restart notices and skip notices, all of which were captured verbatim
  by launchd into `StandardOutPath`. A 30-minute cron schedule could grow the
  captured log to 60+ GB given enough document churn or a misbehaving
  document. New `--quiet` / `--verbose` flags override the auto-detect.

- **Worker subprocess no longer inherits parent stdout/stderr in quiet
  mode.** `embedAll` previously wired the worker's pipes to the parent's,
  which meant per-chunk progress kept flowing to the launchd log even after
  the parent went quiet. The worker now writes to `io.Discard` when running
  under `--quiet`, and the parent passes `--quiet` through to its child so
  the worker self-suppresses too.

- **Worker error notices route to `log.Printf` instead of direct stdout.**
  Chronic worker failures previously emitted one direct stdout line per
  retry. They now go through the standard logger, which respects `log`
  package settings and keeps the launchd-captured stdout file bounded even
  when something is genuinely broken.

- **Model-download progress bar is suppressed under non-TTY stdout.** The
  carriage-return based bar in `engine.go` accumulates as garbage when the
  output isn't a real terminal. It now only renders when progress is
  enabled.

### Why

`disabled.<label>.plist` does not actually unload an already-loaded launchd
service — it only prevents auto-load on next boot. Combined with picoqmd's
unbounded stdout output, a "disabled" picoqmd-refresh service ran every 30
minutes for weeks and grew its captured log to 68 GB on one user's system.
Fixing the unbounded output means picoqmd is safe to run under any
unattended scheduler regardless of what the operator did with the plist.

### Operator notes

- If you previously installed picoqmd under launchd / cron and your
  captured-stdout log file is large, truncate it: `: > /path/to/picoqmd.log`.
- If a picoqmd service has accidentally been left running under a renamed
  `disabled.*.plist`, evict it from current launchd memory with
  `launchctl remove com.example.picoqmd-refresh` (the file rename alone is
  not enough).
- Interactive use is unchanged: when run from a real terminal, picoqmd
  prints progress as before.

---

## [0.2.1] - 2026-03-02

- Collection-size normalization via per-collection RRF.
- BM25 column weights: title boosted 5× over content.
- Document length normalization via post-FTS5 b-correction (b=0.55).
- Fix infinite loop in `embedAll` when documents produce zero chunks.

## [0.2.0] - earlier

- Composite `research` tool: BM25 + vector + RRF in one call.
- `maxChars` server-side token budget on search and retrieval.
- Stale document flagging.

## [0.1.0]

- Initial release: BM25 + optional vector search, MCP server, Pure Go SQLite.
