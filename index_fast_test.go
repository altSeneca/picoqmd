package main

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"zombiezen.com/go/sqlite"
	"zombiezen.com/go/sqlite/sqlitex"
)

type docState struct {
	active  bool
	hash    string
	mtimeMs int64
	size    int64
}

func getDocState(t *testing.T, store *Store, path string) docState {
	t.Helper()
	conn, err := store.pool.Take(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer store.pool.Put(conn)
	var st docState
	err = sqlitex.Execute(conn,
		`SELECT active, hash, mtime_ms, size FROM documents WHERE path=?`,
		&sqlitex.ExecOptions{
			Args: []any{path},
			ResultFunc: func(stmt *sqlite.Stmt) error {
				st = docState{stmt.ColumnInt64(0) == 1, stmt.ColumnText(1), stmt.ColumnInt64(2), stmt.ColumnInt64(3)}
				return nil
			},
		})
	if err != nil {
		t.Fatal(err)
	}
	return st
}

// oldTime is well outside the racy window.
func oldTime() time.Time { return time.Now().Add(-time.Hour) }

func writeOld(t *testing.T, path, content string, mtime time.Time) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, mtime, mtime); err != nil {
		t.Fatal(err)
	}
}

func fastTestSetup(t *testing.T) (*Store, CollectionConfig, string) {
	t.Helper()
	if os.Geteuid() == 0 {
		t.Skip("chmod-based read detection does not work as root")
	}
	store := newTestStore(t)
	dir := t.TempDir()
	return store, CollectionConfig{Name: "fast", Path: dir, Glob: "**/*.md"}, dir
}

func TestIndexSkipsUnchangedFile(t *testing.T) {
	store, col, dir := fastTestSetup(t)
	p := filepath.Join(dir, "a.md")
	writeOld(t, p, "# Alpha\n\nalpha body\n", oldTime())
	if err := indexCollection(store, col, false); err != nil {
		t.Fatal(err)
	}
	first := getDocState(t, store, "a.md")
	if !first.active || first.mtimeMs == -1 {
		t.Fatalf("expected trusted active row, got %+v", first)
	}
	// An unreadable file that is still skipped proves it was not re-read.
	if err := os.Chmod(p, 0o000); err != nil {
		t.Fatal(err)
	}
	defer os.Chmod(p, 0o644)
	if err := indexCollection(store, col, false); err != nil {
		t.Fatal(err)
	}
	second := getDocState(t, store, "a.md")
	if !second.active || second.hash != first.hash {
		t.Errorf("unchanged file should stay active and untouched: %+v", second)
	}
}

func TestIndexReindexesEditedFile(t *testing.T) {
	store, col, dir := fastTestSetup(t)
	p := filepath.Join(dir, "a.md")
	writeOld(t, p, "# Alpha\n\nalpha body\n", oldTime())
	if err := indexCollection(store, col, false); err != nil {
		t.Fatal(err)
	}
	before := getDocState(t, store, "a.md")
	writeOld(t, p, "# Alpha\n\nbeta body now\n", oldTime().Add(-time.Minute))
	if err := indexCollection(store, col, false); err != nil {
		t.Fatal(err)
	}
	after := getDocState(t, store, "a.md")
	if after.hash == before.hash {
		t.Error("edited file was not re-indexed")
	}
	res, err := store.SearchBM25("beta", 5)
	if err != nil || len(res) != 1 {
		t.Errorf("edited content not searchable: %v %v", res, err)
	}
}

func TestIndexRacyMtimeStoredUntrusted(t *testing.T) {
	store, col, dir := fastTestSetup(t)
	p := filepath.Join(dir, "fresh.md")
	writeOld(t, p, "# Fresh\n\nfresh body\n", time.Now())
	if err := indexCollection(store, col, false); err != nil {
		t.Fatal(err)
	}
	st := getDocState(t, store, "fresh.md")
	if !st.active || st.mtimeMs != -1 {
		t.Fatalf("fresh file should be stored untrusted, got %+v", st)
	}
	// Unreadable now: a re-read attempt deactivates it, proving the second
	// sync did not trust the row.
	if err := os.Chmod(p, 0o000); err != nil {
		t.Fatal(err)
	}
	defer os.Chmod(p, 0o644)
	if err := indexCollection(store, col, false); err != nil {
		t.Fatal(err)
	}
	if getDocState(t, store, "fresh.md").active {
		t.Error("untrusted row was skipped instead of re-read")
	}
}

func TestIndexFullBypassesFastPath(t *testing.T) {
	store, col, dir := fastTestSetup(t)
	p := filepath.Join(dir, "a.md")
	mt := oldTime()
	writeOld(t, p, "# Alpha\n\nalpha body\n", mt)
	if err := indexCollection(store, col, false); err != nil {
		t.Fatal(err)
	}
	before := getDocState(t, store, "a.md")
	// Same size, same mtime, different content: invisible to the fast path.
	writeOld(t, p, "# Alpha\n\nomega body\n", mt)
	if err := indexCollection(store, col, false); err != nil {
		t.Fatal(err)
	}
	if getDocState(t, store, "a.md").hash != before.hash {
		t.Fatal("fast path unexpectedly re-read the file")
	}
	if err := indexCollection(store, col, true); err != nil {
		t.Fatal(err)
	}
	if getDocState(t, store, "a.md").hash == before.hash {
		t.Error("--full did not re-read the file")
	}
}

func TestIndexDeletedFileDeactivated(t *testing.T) {
	store, col, dir := fastTestSetup(t)
	writeOld(t, filepath.Join(dir, "a.md"), "# A\n\nalpha\n", oldTime())
	writeOld(t, filepath.Join(dir, "b.md"), "# B\n\nbravo\n", oldTime())
	if err := indexCollection(store, col, false); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(dir, "b.md")); err != nil {
		t.Fatal(err)
	}
	if err := indexCollection(store, col, false); err != nil {
		t.Fatal(err)
	}
	if getDocState(t, store, "b.md").active || !getDocState(t, store, "a.md").active {
		t.Error("deleted file should be inactive and the other still active")
	}
}

func TestIndexInactiveRowNotTrusted(t *testing.T) {
	store, col, dir := fastTestSetup(t)
	writeOld(t, filepath.Join(dir, "a.md"), "# A\n\nalpha\n", oldTime())
	if err := indexCollection(store, col, false); err != nil {
		t.Fatal(err)
	}
	conn, err := store.pool.Take(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	err = sqlitex.Execute(conn, `UPDATE documents SET active=0 WHERE path='a.md'`, nil)
	store.pool.Put(conn)
	if err != nil {
		t.Fatal(err)
	}
	if st := getDocState(t, store, "a.md"); st.active || st.mtimeMs == -1 {
		t.Fatalf("setup wrong: %+v", st)
	}
	if err := indexCollection(store, col, false); err != nil {
		t.Fatal(err)
	}
	if !getDocState(t, store, "a.md").active {
		t.Error("inactive row with matching mtime/size was trusted and left inactive")
	}
}
