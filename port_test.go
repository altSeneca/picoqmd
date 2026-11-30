package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// ---------------------------------------------------------------------------
// parseScope — collection scope strings
// ---------------------------------------------------------------------------

func TestParseScope(t *testing.T) {
	cases := []struct {
		in   string
		want []string
	}{
		{"", nil},
		{"memory", []string{"memory"}},
		{"shared-src,ios-src", []string{"shared-src", "ios-src"}},
		{" a , b ,", []string{"a", "b"}},
		{",,", nil},
	}
	for _, c := range cases {
		got := parseScope(c.in)
		if len(got) != len(c.want) {
			t.Fatalf("parseScope(%q) = %v, want %v", c.in, got, c.want)
		}
		for i := range got {
			if got[i] != c.want[i] {
				t.Fatalf("parseScope(%q) = %v, want %v", c.in, got, c.want)
			}
		}
	}
}

// ---------------------------------------------------------------------------
// modelFileHash — sidecar caching
// ---------------------------------------------------------------------------

func TestModelFileHashSidecar(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(p, []byte("model bytes v1"), 0o644); err != nil {
		t.Fatal(err)
	}

	h1 := modelFileHash(p)
	if len(h1) != 16 {
		t.Fatalf("hash length = %d, want 16", len(h1))
	}
	// Sidecar written and reused
	if _, err := os.Stat(p + ".sha256"); err != nil {
		t.Fatalf("sidecar not written: %v", err)
	}
	if h2 := modelFileHash(p); h2 != h1 {
		t.Fatalf("cached hash %q != original %q", h2, h1)
	}

	// Changed bytes (same length forces mtime/size check to notice content
	// via mtime) must produce a different hash.
	if err := os.WriteFile(p, []byte("model bytes v2"), 0o644); err != nil {
		t.Fatal(err)
	}
	// Bump mtime explicitly in case the writes land in the same second.
	st, _ := os.Stat(p)
	os.Chtimes(p, st.ModTime().Add(2e9), st.ModTime().Add(2e9))
	if h3 := modelFileHash(p); h3 == h1 {
		t.Fatal("hash unchanged after model bytes changed")
	}

	// Missing file → empty (legacy name-only fingerprint fallback).
	if h := modelFileHash(filepath.Join(dir, "absent.gguf")); h != "" {
		t.Fatalf("missing file hash = %q, want empty", h)
	}
}

// ---------------------------------------------------------------------------
// truncateMRL — Matryoshka truncation
// ---------------------------------------------------------------------------

func TestDedupeExpansions(t *testing.T) {
	got := dedupeExpansions("reset password", []QueryExpansion{
		{Query: "reset password", Type: "lex"},    // equals original: dropped
		{Query: " recover account ", Type: "lex"}, // kept
		{Query: "recover account", Type: "lex"},   // same type + text: dropped
		{Query: "recover account", Type: "vec"},   // other type: kept
		{Query: "reset password", Type: "vec"},    // padding: dropped
		{Query: "  ", Type: "vec"},                // empty: dropped
	})
	if len(got) != 2 || got[0].Type != "lex" || got[1].Type != "vec" {
		t.Fatalf("got %+v, want one lex and one vec 'recover account'", got)
	}
	if out := dedupeExpansions("q", nil); len(out) != 0 {
		t.Errorf("nil input: got %+v", out)
	}
}

func TestTruncateMRL(t *testing.T) {
	vec := []float32{3, 4, 0, 0, 5, 12}
	out := truncateMRL(vec, 2)
	if len(out) != 2 {
		t.Fatalf("len = %d, want 2", len(out))
	}
	// [3,4] has norm 5 → renormalized to [0.6, 0.8]
	if out[0] != 0.6 || out[1] != 0.8 {
		t.Fatalf("got %v, want [0.6 0.8]", out)
	}
	var norm float64
	for _, x := range out {
		norm += float64(x) * float64(x)
	}
	if norm < 0.999 || norm > 1.001 {
		t.Fatalf("norm = %v, want 1", norm)
	}

	// No-op cases: dim 0 and already-small vectors return the input.
	if got := truncateMRL(vec, 0); len(got) != len(vec) {
		t.Fatal("dim 0 should be a no-op")
	}
	if got := truncateMRL(vec, 10); len(got) != len(vec) {
		t.Fatal("dim > len should be a no-op")
	}
	// Zero vector: no NaNs.
	z := truncateMRL([]float32{0, 0, 0, 0}, 2)
	if z[0] != 0 || z[1] != 0 {
		t.Fatalf("zero vector mangled: %v", z)
	}
}

// ---------------------------------------------------------------------------
// bench — matching and metrics
// ---------------------------------------------------------------------------

func TestBenchMatch(t *testing.T) {
	r := SearchResult{DocID: "abc123", Path: "memory/project_picoqmd.md", Title: "picoqmd"}
	if !benchMatch(r, "#abc123") {
		t.Fatal("docid match failed")
	}
	if benchMatch(r, "#zzz") {
		t.Fatal("docid mismatch matched")
	}
	if !benchMatch(r, "project_picoqmd") {
		t.Fatal("path substring failed")
	}
	if benchMatch(r, "nope") {
		t.Fatal("unrelated substring matched")
	}
}

func TestBenchScore(t *testing.T) {
	results := []SearchResult{
		{DocID: "a", Path: "x/alpha.md"},
		{DocID: "b", Path: "x/beta.md"},
		{DocID: "c", Path: "x/gamma.md"},
	}
	s := &benchScore{}
	// First relevant at rank 2 → MRR 0.5; one of two expectations found.
	s.add(results, []string{"beta", "missing-doc"}, 3)
	if s.hits != 1 {
		t.Fatalf("hits = %d, want 1", s.hits)
	}
	if s.mrr != 0.5 {
		t.Fatalf("mrr = %v, want 0.5", s.mrr)
	}
	if s.recall != 0.5 {
		t.Fatalf("recall = %v, want 0.5", s.recall)
	}
	// precision = 1 relevant / k=3
	if diff := s.precision - 1.0/3.0; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("precision = %v, want 1/3", s.precision)
	}

	// Total miss.
	s.add(results, []string{"nothing"}, 3)
	if s.hits != 1 || s.cases != 2 {
		t.Fatalf("after miss: hits=%d cases=%d", s.hits, s.cases)
	}
	if !strings.Contains(s.row("test"), "hit@k  50.0%") {
		t.Fatalf("row output unexpected: %q", s.row("test"))
	}
}

// ---------------------------------------------------------------------------
// scoped BM25 — multi-collection RRF vs single
// ---------------------------------------------------------------------------

func TestSearchBM25Scoped(t *testing.T) {
	dir := t.TempDir()
	store, err := NewStore(filepath.Join(dir, "test.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	mk := func(col, name, body string) {
		colDir := filepath.Join(dir, col)
		os.MkdirAll(colDir, 0o755)
		p := filepath.Join(colDir, name)
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mk("colA", "zebra.md", "# Zebra notes\nthe zebra migration pattern")
	mk("colB", "zebra2.md", "# More zebras\nzebra habitat and zebra stripes and zebra herds")

	for _, col := range []string{"colA", "colB"} {
		if _, err := store.UpsertCollection(col, filepath.Join(dir, col), "**/*.md", ""); err != nil {
			t.Fatal(err)
		}
		if err := indexCollection(store, CollectionConfig{Name: col, Path: filepath.Join(dir, col), Glob: "**/*.md"}, false); err != nil {
			t.Fatal(err)
		}
	}

	single, err := store.SearchBM25Scoped("zebra", "colA", 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(single) != 1 || single[0].Path != "zebra.md" {
		t.Fatalf("single scope: %+v", single)
	}

	multi, err := store.SearchBM25Scoped("zebra", "colA,colB", 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(multi) != 2 {
		t.Fatalf("multi scope returned %d results, want 2", len(multi))
	}

	all, err := store.SearchBM25Scoped("zebra", "", 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(all) != 2 {
		t.Fatalf("empty scope returned %d results, want 2", len(all))
	}
}

// ---------------------------------------------------------------------------
// Deterministic ordering and single-query multi-collection scope
// ---------------------------------------------------------------------------

// newMultiColStore builds a store with the given collections, each a map of
// file name to body.
func newMultiColStore(t *testing.T, cols map[string]map[string]string) *Store {
	t.Helper()
	dir := t.TempDir()
	store, err := NewStore(filepath.Join(dir, "test.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { store.Close() })
	for col, files := range cols {
		colDir := filepath.Join(dir, col)
		if err := os.MkdirAll(colDir, 0o755); err != nil {
			t.Fatal(err)
		}
		for name, body := range files {
			if err := os.WriteFile(filepath.Join(colDir, name), []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := store.UpsertCollection(col, colDir, "**/*.md", ""); err != nil {
			t.Fatal(err)
		}
		if err := indexCollection(store, CollectionConfig{Name: col, Path: colDir, Glob: "**/*.md"}, false); err != nil {
			t.Fatal(err)
		}
	}
	return store
}

func resultPaths(rs []SearchResult) string {
	var p []string
	for _, r := range rs {
		p = append(p, r.Path)
	}
	return strings.Join(p, ",")
}

func TestSearchBM25ScopeOrderIndependent(t *testing.T) {
	store := newMultiColStore(t, map[string]map[string]string{
		"colA": {"a1.md": "# A one\nzebra herd", "a2.md": "# A two\nzebra herd"},
		"colB": {"b1.md": "# B one\nzebra herd", "b2.md": "# B two\nzebra herd"},
	})
	ab, err := store.SearchBM25Scoped("zebra herd", "colA,colB", 10)
	if err != nil {
		t.Fatal(err)
	}
	ba, err := store.SearchBM25Scoped("zebra herd", "colB,colA", 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(ab) != 4 {
		t.Fatalf("got %d results, want 4: %s", len(ab), resultPaths(ab))
	}
	if resultPaths(ab) != resultPaths(ba) {
		t.Fatalf("scope order changed results:\n a,b: %s\n b,a: %s", resultPaths(ab), resultPaths(ba))
	}
}

func TestSearchBM25UnscopedDeterministic(t *testing.T) {
	store := newMultiColStore(t, map[string]map[string]string{
		"colA": {"a1.md": "# A one\nzebra herd", "a2.md": "# A two\nzebra herd"},
		"colB": {"b1.md": "# B one\nzebra herd", "b2.md": "# B two\nzebra herd"},
		"colC": {"c1.md": "# C one\nzebra herd"},
	})
	first, err := store.SearchBM25Scoped("zebra herd", "", 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(first) != 5 {
		t.Fatalf("got %d results, want 5: %s", len(first), resultPaths(first))
	}
	want := resultPaths(first)
	for i := 0; i < 20; i++ {
		rs, err := store.SearchBM25Scoped("zebra herd", "", 10)
		if err != nil {
			t.Fatal(err)
		}
		if got := resultPaths(rs); got != want {
			t.Fatalf("run %d order changed:\n got:  %s\n want: %s", i, got, want)
		}
	}
}

func TestSearchBM25StrongMatchInSmallCollectionWins(t *testing.T) {
	big := map[string]string{}
	for i := 0; i < 40; i++ {
		big[fmt.Sprintf("weak%02d.md", i)] = "# Notes " + fmt.Sprint(i) + "\n" +
			strings.Repeat("filler words about unrelated matters here and there. ", 40) + "one stray mention of zebra."
	}
	store := newMultiColStore(t, map[string]map[string]string{
		"big":   big,
		"small": {"strong.md": "# Zebra zebra\nzebra zebra zebra zebra stripes"},
	})
	for _, scope := range []string{"big,small", "small,big"} {
		rs, err := store.SearchBM25Scoped("zebra", scope, 10)
		if err != nil {
			t.Fatal(err)
		}
		if len(rs) == 0 || rs[0].Path != "strong.md" {
			t.Fatalf("scope %q: strong match not first: %s", scope, resultPaths(rs))
		}
	}
}

func TestSimpleRRFTieOrderedByPath(t *testing.T) {
	// Two documents at rank 0 of different lists have identical fused scores.
	bm25 := []SearchResult{{DocID: "id2", Path: "b.md"}}
	vec := []SearchResult{{DocID: "id1", Path: "a.md"}}
	for i := 0; i < 50; i++ {
		rs := simpleRRF(bm25, vec, 10)
		if len(rs) != 2 || rs[0].Path != "a.md" || rs[1].Path != "b.md" {
			t.Fatalf("run %d: tie not ordered by path: %s", i, resultPaths(rs))
		}
	}
}

func TestHybridModelNotice(t *testing.T) {
	dir := t.TempDir()
	touch := func(i int) {
		if err := os.WriteFile(filepath.Join(dir, defaultModels[i].Filename), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	// Both opt-in models absent: one line naming both and the one command.
	got := hybridModelNotice(dir, false, false)
	for _, want := range []string{"expansion and reranker models", "query expansion or re-ranking", "picoqmd model download all"} {
		if !strings.Contains(got, want) {
			t.Fatalf("notice %q missing %q", got, want)
		}
	}

	// A stage the caller turned off is not reported as missing.
	if got := hybridModelNotice(dir, true, true); got != "" {
		t.Fatalf("stages disabled by caller, want no notice, got %q", got)
	}
	got = hybridModelNotice(dir, true, false)
	if !strings.Contains(got, "reranker model not installed") || !strings.Contains(got, "model download reranker") {
		t.Fatalf("reranker-only notice wrong: %q", got)
	}

	touch(1)
	got = hybridModelNotice(dir, false, false)
	if !strings.Contains(got, "expansion model not installed") || strings.Contains(got, "reranker") {
		t.Fatalf("expansion-only notice wrong: %q", got)
	}

	touch(2)
	if got := hybridModelNotice(dir, false, false); got != "" {
		t.Fatalf("all models present, want no notice, got %q", got)
	}
}
