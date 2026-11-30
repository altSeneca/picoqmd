package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"zombiezen.com/go/sqlite"
	"zombiezen.com/go/sqlite/sqlitex"
)

// errEmbedLockBusy is returned by acquireEmbedLock when another process
// already holds the embed lock for the same index.
var errEmbedLockBusy = errors.New("another embed is already running")

// embedParentGoneExit is the embed-worker exit code for "my orchestrator
// died (stdin pipe closed), stopping so no embedding runs outside the lock".
const embedParentGoneExit = 4

// acquireEmbedLock takes the cross-process embed lock for a named index
// ("" = default). The lock is an open BEGIN EXCLUSIVE transaction on a
// sidecar SQLite database next to the index, so the OS drops it if the
// holder dies: no PID file, heartbeat or stale timeout. The sidecar file is
// never deleted. release is safe to call more than once.
func acquireEmbedLock(index string) (release func(), err error) {
	return acquireEmbedLockForDB(dbPath(index))
}

func acquireEmbedLockForDB(indexDB string) (release func(), err error) {
	lockPath := strings.TrimSuffix(indexDB, ".sqlite") + ".embed-lock.sqlite"
	if err := os.MkdirAll(filepath.Dir(lockPath), 0o755); err != nil {
		return nil, fmt.Errorf("open embed lock: %w", err)
	}
	// Rollback-journal mode (no WAL flag) so EXCLUSIVE really is exclusive.
	conn, err := sqlite.OpenConn(lockPath, sqlite.OpenReadWrite|sqlite.OpenCreate)
	if err != nil {
		return nil, fmt.Errorf("open embed lock: %w", err)
	}
	if err := sqlitex.ExecuteTransient(conn, "PRAGMA busy_timeout=250", nil); err != nil {
		conn.Close()
		return nil, fmt.Errorf("embed lock: %w", err)
	}
	if err := sqlitex.ExecuteTransient(conn, "BEGIN EXCLUSIVE", nil); err != nil {
		conn.Close()
		if sqlite.ErrCode(err) == sqlite.ResultBusy {
			return nil, errEmbedLockBusy
		}
		return nil, fmt.Errorf("embed lock: %w", err)
	}
	released := false
	return func() {
		if released {
			return
		}
		released = true
		_ = sqlitex.ExecuteTransient(conn, "ROLLBACK", nil)
		conn.Close()
	}, nil
}

// watchParentPipe reads r to EOF (or error) and then calls onEOF. The
// embed-worker passes its stdin: the orchestrator keeps the write end open
// and never writes, so EOF means the orchestrator is gone.
func watchParentPipe(r io.Reader, onEOF func()) {
	_, _ = io.Copy(io.Discard, r)
	onEOF()
}
