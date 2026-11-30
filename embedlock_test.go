package main

import (
	"errors"
	"io"
	"testing"
	"time"
)

func TestEmbedLockExclusive(t *testing.T) {
	t.Setenv("XDG_CACHE_HOME", t.TempDir())

	release, err := acquireEmbedLock("a")
	if err != nil {
		t.Fatalf("first acquire: %v", err)
	}
	if _, err := acquireEmbedLock("a"); !errors.Is(err, errEmbedLockBusy) {
		t.Fatalf("second acquire while held: got %v, want errEmbedLockBusy", err)
	}
	release()
	release() // idempotent

	release2, err := acquireEmbedLock("a")
	if err != nil {
		t.Fatalf("acquire after release: %v", err)
	}
	release2()
}

func TestEmbedLockIndependentIndexes(t *testing.T) {
	t.Setenv("XDG_CACHE_HOME", t.TempDir())

	ra, err := acquireEmbedLock("a")
	if err != nil {
		t.Fatalf("acquire a: %v", err)
	}
	defer ra()
	rb, err := acquireEmbedLock("b")
	if err != nil {
		t.Fatalf("acquire b while a held: %v", err)
	}
	rb()
}

func TestWatchParentPipe(t *testing.T) {
	pr, pw := io.Pipe()
	fired := make(chan struct{})
	go watchParentPipe(pr, func() { close(fired) })

	select {
	case <-fired:
		t.Fatal("onEOF fired before the pipe closed")
	case <-time.After(100 * time.Millisecond):
	}

	pw.Close()
	select {
	case <-fired:
	case <-time.After(2 * time.Second):
		t.Fatal("onEOF did not fire after the pipe closed")
	}
}
