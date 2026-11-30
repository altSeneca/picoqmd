package main

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

func TestIndexLargeCollectionBatched(t *testing.T) {
	store := newTestStore(t)
	dir := t.TempDir()
	col := CollectionConfig{Name: "big", Path: dir, Glob: "**/*.md"}
	const n = 1200 // spans multiple 500-file batches
	for i := 0; i < n; i++ {
		body := fmt.Sprintf("# Note %d\n\nbatchword%d plus common text\n", i, i)
		if err := os.WriteFile(filepath.Join(dir, fmt.Sprintf("n%04d.md", i)), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := indexCollection(store, col, false); err != nil {
		t.Fatal(err)
	}
	for _, i := range []int{0, 499, 500, 501, 999, 1000, n - 1} {
		res, err := store.SearchBM25(fmt.Sprintf("batchword%d", i), 5)
		if err != nil || len(res) != 1 {
			t.Fatalf("doc %d not searchable: %v %v", i, res, err)
		}
	}
	res, err := store.SearchBM25("common", 2000)
	if err != nil || len(res) != n {
		t.Fatalf("expected %d docs for common term, got %d (%v)", n, len(res), err)
	}

	// Remove files spanning batch boundaries; re-index must deactivate them.
	removed := 0
	for i := 0; i < n; i += 3 {
		if err := os.Remove(filepath.Join(dir, fmt.Sprintf("n%04d.md", i))); err != nil {
			t.Fatal(err)
		}
		removed++
	}
	if err := indexCollection(store, col, false); err != nil {
		t.Fatal(err)
	}
	res, err = store.SearchBM25("common", 2000)
	if err != nil || len(res) != n-removed {
		t.Fatalf("expected %d active docs after removal, got %d (%v)", n-removed, len(res), err)
	}
	// The store must be usable for writes afterwards (no transaction left open).
	colID, err := store.UpsertCollection("big", dir, "**/*.md", "")
	if err != nil {
		t.Fatal(err)
	}
	if err := store.UpsertDocument(colID, "after.md", "After", "after body", -1, -1); err != nil {
		t.Fatalf("write after index failed: %v", err)
	}
}
