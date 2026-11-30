//go:build (freebsd || linux || windows || darwin) && (amd64 || arm64)

package main

import (
	"strings"
	"testing"
)

// Every URL must name an asset llama.cpp actually publishes for the pinned
// release. The asset list is fixed here on purpose: a typo or an invented
// variant (the old ubuntu-x64-cuda) fails first-run setup with a 404.
func TestLlamaReleaseURLUsesPublishedAssets(t *testing.T) {
	published := map[string]string{
		"darwin/arm64": "macos-arm64.tar.gz",
		"darwin/amd64": "macos-x64.tar.gz",
		"linux/amd64":  "ubuntu-x64.tar.gz",
	}
	for platform, asset := range published {
		goos, goarch, _ := strings.Cut(platform, "/")
		url, err := llamaReleaseURLFor(goos, goarch)
		if err != nil {
			t.Errorf("%s: %v", platform, err)
			continue
		}
		want := "https://github.com/ggml-org/llama.cpp/releases/download/" + llamaCppRelease + "/llama-" + llamaCppRelease + "-bin-" + asset
		if url != want {
			t.Errorf("%s: got %s, want %s", platform, url, want)
		}
	}
	// No prebuilt exists for these at the pinned release: an explicit error
	// beats a 404 from a guessed file name.
	for _, platform := range []string{"linux/arm64", "plan9/amd64"} {
		goos, goarch, _ := strings.Cut(platform, "/")
		if _, err := llamaReleaseURLFor(goos, goarch); err == nil {
			t.Errorf("%s: want an error, got a URL", platform)
		}
	}
}
