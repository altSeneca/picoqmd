# picoqmd Roadmap — resource-reducing retrieval (research synthesis, 2026-07-16)

Goal: full qmd replacement at a fraction of the resources. picoqmd's hardware
profile inverts fashionable-ANN assumptions — storage is cheap, CPU is scarce,
no GPU. The wins are cutting **bytes touched per query** and **redundant embed
compute**, not graph indexes (LEANN/HNSW) that trade disk for query-time
inference.

Current baseline (v0.4.0): pure-Go SQLite (zombiezen), contentless FTS5 BM25
(title 5×, post-hoc b=0.55), brute-force cosine over full float32 768-dim
vectors, weighted RRF fusion, EmbeddingGemma-300M-Q8 + Qwen3 reranker +
1.7B query expansion via llama.cpp FFI.

## Sequenced plan

### Phase 1 — cheap + fresh
0. ~~**Metal/GPU offload for the LLM stages.**~~ **DONE in v0.4.2** — and the
   investigation found the real bottleneck was FTS5 prefix explosion on
   expansion-generated long queries, not the missing offload. Both fixed:
   hybrid 96s → ~7s (6× faster than qmd), 14-term BM25 9s → 0.4s. Fast paths
   unchanged (BM25 70ms, vsearch 0.5s over ~24K vectors).
1. ~~**Matryoshka truncation 768→256**~~ **DONE in v0.6.0.**
   Truncate+renormalize in `Embed()` (query and doc paths share it), dim in
   the embedding fingerprint (`|d256`), `PICOQMD_EMBED_DIM` override, and
   `migrate-vectors` for instant in-place conversion of existing indexes
   (MRL property: truncation == embedding at the lower dim). Measured:
   index 853MB → 743MB, vsearch 0.5s → 0.3s, bench quality within noise
   (hit@10 100% unchanged, MRR 1.0 → 0.9 on the 5-query fixture).
   This alone makes embedding the 6,400-book corpus tractable.
2. **Flat file-hash incremental reindex.** Only re-chunk/re-embed changed
   files (path→content-hash already exists; extend to chunk-level so a
   one-paragraph edit re-embeds one chunk — ck reports 80–90% cache hits).
   Avoids the expensive llama.cpp FFI on unchanged content.
3. **Recency decay** — blend `exp(-ln2·age/halflife)` into fused score.
   Needs an `mtime` column. No surveyed local tool does this; pure quality
   gain for memory/daily-logs style corpora. (zombiezen `CreateFunction`
   supports pure-Go SQL scalar functions if needed.)
4. **Exact-phrase / NEAR bonus** — second `"quoted phrase"` MATCH, Go-side
   score multiplier. FTS5 bm25() is bag-of-words; SQLite maintainers
   declined native proximity ranking, blend-in-Go is the sanctioned path.

### Phase 2 — scale (books corpus, Pi-class hardware)
5. **Binary quantization + two-phase rescore.** Sign-bit pack each dim;
   phase 1 Hamming scan (`math/bits.OnesCount64(a^b)` — the one place pure
   Go matches SIMD) for a top-k×8 shortlist; phase 2 rescore shortlist with
   full-precision cosine. Published: 96–99% of float32 quality at ~25× scan
   speedup; stacked with Matryoshka-256 ≈ 64× storage reduction at 95–96%
   quality (Vespa). sqlite-vec's C extension can't load in pure-Go SQLite,
   but its binary-quant recipe ports cleanly.

### Phase 3 — code intelligence (differentiators)
6. **Tree-sitter AST chunking** (`smacker/go-tree-sitter`, cgo at compile
   time only). Chunk at function/class boundaries, fall back line-based;
   Roo Code's exact strategy. Fixes the 900-token splitter cutting
   functions mid-body in shared-src/android-src/ios-src.
7. **Aider-style personalized-PageRank repo map.** File graph from
   tree-sitter def/ref tags, PageRank seeded by query-mentioned
   identifiers, token-budgeted output. ~50-line power iteration; expose as
   `repo_map` MCP tool. Strongest edge vs "just grep."
8. **Polish:** fsnotify live watch; `.picoqmdignore`; path-segment +
   H1/H2 FTS columns; EmbeddingGemma QAT q4_0 (278MB) as default download.

## Deferred from the qmd 2.9.0 review (2026-11-30)

- **Move the llama.cpp pin** (b8121) forward together with the yzma
  bindings. Current llama.cpp releases publish `ubuntu-arm64` and
  `ubuntu-cuda-*` archives, which would give Raspberry Pi 64-bit an
  automatic download and Linux NVIDIA machines GPU inference. Needs an ABI
  check against yzma and a bench run before shipping.

- **Remote embedding provider**: embed the index through another machine's
  OpenAI-compatible server (`models.embed: "http://host/v1#model"`). Needs a
  separate vector fingerprint for remote vectors and batch limits. Build when
  a low-power device needs to borrow an embedder; `picoqmd serve` is already
  the server side.
- **Metadata filtering** from frontmatter (large).
- **Vector index partitioned by collection** (large, needs a migration).
- **Doctor memory use** on very large indexes; **document body size cap**.
- **Unscoped BM25 as one global query**: mixed evidence on an 8-query
  fixture (better precision, worse recall); per-collection fusion kept.

## Explicitly rejected
- **LEANN selective recomputation** — saves disk (surplus) by spending
  query-time embed compute (scarce, GPU-less). Inverted economics.
- **sqlite-vec / vectorlite / usearch as engines** — C extensions can't
  dlopen in modernc/zombiezen; ANN unnecessary at single-user scale.
- **Custom FTS5 C aux functions** — no C ABI; multi-MATCH + Go blend instead.
- **Symbol-level call graph** — only if pivoting to code intelligence.

## Positioning
Claude Code and Cody both moved away from embeddings toward agentic grep.
picoqmd's edge is **cheap semantic recall returned as a small, ranked,
token-efficient payload** that beats a Glob→Grep→Read loop — ideas 1–3 keep
it cheap and fresh, 5 makes it scale, 7 makes it structural.

## Sources
LEANN arxiv.org/abs/2506.08276 · github.com/yichuan-w/LEANN ·
sqlite-vec github.com/asg017/sqlite-vec (binary-quant + matryoshka guides) ·
huggingface.co/blog/embedding-quantization · /embeddinggemma ·
blog.vespa.ai/combining-matryoshka-with-binary-quantization-using-embedder ·
github.com/BeaconBay/ck · run-llama/semtools · probelabs/probe ·
smacker/go-tree-sitter · fsnotify/fsnotify · aider.chat/docs/repomap.html ·
cursor.com/blog/secure-codebase-indexing · docs.roocode.com/features/codebase-indexing ·
cline.bot/blog/why-cline-doesnt-index-your-codebase · sqlite.org/fts5.html
