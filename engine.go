package main

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
)

// ---------------------------------------------------------------------------
// Interfaces — platform files (llm.go / llm_stub.go) provide implementations
// ---------------------------------------------------------------------------

// Embedder abstracts the LLM engine for embedding, query expansion, and reranking.
//
// `intent`, where present, is an optional disambiguation hint supplied by the
// caller. Implementations should treat empty `intent` as "no hint" and behave
// exactly as they did before this parameter existed.
type Embedder interface {
	Embed(text string, isQuery bool) ([]float32, error)
	BatchEmbed(texts []string) ([][]float32, error)
	// EmbedText embeds text verbatim (no task prefix) at the model's full
	// dimension (no Matryoshka truncation) and reports the token count.
	// It backs the OpenAI-compatible /v1/embeddings endpoint.
	EmbedText(text string) (vec []float32, tokens int, err error)
	ExpandQuery(query, intent string) ([]QueryExpansion, error)
	Rerank(query, intent string, candidates []string) ([]float64, error)
	Close()
	ModelsDir() string
	EnsureLib() error
}

// Searcher abstracts hybrid/vector search pipelines. `intent` is optional and
// disambiguates the query across expansion, reranking, and snippet selection.
type Searcher interface {
	Search(ctx context.Context, query, intent, collection string, limit int) ([]SearchResult, error)
}

// ---------------------------------------------------------------------------
// Shared types
// ---------------------------------------------------------------------------

type QueryExpansion struct {
	Query string `json:"query"`
	Type  string `json:"type"` // "lex" or "vec"
}

// dedupeExpansions drops expansions that would only repeat work: one whose
// text equals the original query (the original already runs as both a
// keyword and a vector search at 2x weight, and parseExpansions and the
// no-model fallback pad with it), and one that repeats an earlier expansion
// of the same type. Without this a duplicate ran its own search and was
// counted again in RRF fusion. (qmd 2.9.0)
func dedupeExpansions(original string, exps []QueryExpansion) []QueryExpansion {
	original = strings.TrimSpace(original)
	seen := make(map[string]bool, len(exps))
	out := make([]QueryExpansion, 0, len(exps))
	for _, e := range exps {
		q := strings.TrimSpace(e.Query)
		key := e.Type + "\n" + q
		if q == "" || q == original || seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, e)
	}
	return out
}

// combineForSnippet merges the user's query and intent into a single string
// suitable for snippet anchoring (`queryTerms` + highlight). The vector
// embedding is unaffected — only snippet selection sees the combined text.
func combineForSnippet(query, intent string) string {
	if intent == "" {
		return query
	}
	return query + " " + intent
}

type ModelSpec struct {
	Name     string
	Filename string
	URL      string
	Purpose  string
}

var defaultModels = []ModelSpec{
	{
		Name:     "embedding",
		Filename: "embeddinggemma-300M-Q8_0.gguf",
		URL:      "https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/resolve/main/embeddinggemma-300M-Q8_0.gguf",
		Purpose:  "Document and query embeddings",
	},
	{
		Name:     "reranker",
		Filename: "qwen3-reranker-0.6b-q8_0.gguf",
		URL:      "https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/resolve/main/qwen3-reranker-0.6b-q8_0.gguf",
		Purpose:  "Cross-encoder re-ranking",
	},
	{
		Name:     "expansion",
		Filename: "qmd-query-expansion-1.7B-q4_k_m.gguf",
		URL:      "https://huggingface.co/tobil/qmd-query-expansion-1.7B-gguf/resolve/main/qmd-query-expansion-1.7B-q4_k_m.gguf",
		Purpose:  "Fine-tuned query expansion",
	},
}

// ---------------------------------------------------------------------------
// Model management — platform-independent
// ---------------------------------------------------------------------------

func modelExists(modelsDir, filename string) bool {
	_, err := os.Stat(filepath.Join(modelsDir, filename))
	return err == nil
}

// hybridModelNotice explains, in one line, which stages of the hybrid
// pipeline a search ran without because an opt-in model is not installed.
// It returns "" when nothing was silently dropped: the model is present, or
// the caller disabled that stage itself. The reranker and expansion models
// are opt-in by design (they are 1.6GB together), so a missing one is not an
// error, but a search that claims to be "full hybrid" must say so.
func hybridModelNotice(modelsDir string, noExpand, noRerank bool) string {
	var models, stages []string
	if !noExpand && !modelExists(modelsDir, defaultModels[2].Filename) {
		models = append(models, defaultModels[2].Name)
		stages = append(stages, "query expansion")
	}
	if !noRerank && !modelExists(modelsDir, defaultModels[1].Filename) {
		models = append(models, defaultModels[1].Name)
		stages = append(stages, "re-ranking")
	}
	if len(models) == 0 {
		return ""
	}
	noun, target := "model", models[0]
	if len(models) > 1 {
		noun, target = "models", "all"
	}
	return fmt.Sprintf("note: %s %s not installed, so this search ran without %s. Install with: picoqmd model download %s",
		strings.Join(models, " and "), noun, strings.Join(stages, " or "), target)
}

func ensureModel(modelsDir, name string) error {
	for _, spec := range defaultModels {
		if spec.Name != name {
			continue
		}
		dest := filepath.Join(modelsDir, spec.Filename)
		if _, err := os.Stat(dest); err == nil {
			return nil
		}

		os.MkdirAll(modelsDir, 0o755)

		resp, err := http.Get(spec.URL)
		if err != nil {
			return fmt.Errorf("download %s: %w", name, err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != 200 {
			return fmt.Errorf("download %s: HTTP %d", name, resp.StatusCode)
		}

		f, err := os.Create(dest + ".tmp")
		if err != nil {
			return err
		}

		pw := &progressWriter{name: spec.Name + " model", total: resp.ContentLength}
		_, err = io.Copy(f, io.TeeReader(resp.Body, pw))
		f.Close()
		pw.finish()
		if err != nil {
			os.Remove(dest + ".tmp")
			return fmt.Errorf("download %s: %w", name, err)
		}

		return os.Rename(dest+".tmp", dest)
	}
	return fmt.Errorf("unknown model: %s", name)
}

// ---------------------------------------------------------------------------
// Progress writer — terminal progress bar for downloads
// ---------------------------------------------------------------------------

type progressWriter struct {
	name    string
	total   int64
	written int64
}

func (pw *progressWriter) Write(p []byte) (int, error) {
	n := len(p)
	pw.written += int64(n)
	// In non-interactive mode (launchd, cron, pipes) the carriage-return
	// based progress bar accumulates as garbage in the captured log.
	// Skip it entirely; the caller still gets the bytes written via the
	// io.Writer return contract.
	if !progressEnabled() {
		return n, nil
	}
	barLen := 30
	if pw.total > 0 {
		pct := float64(pw.written) / float64(pw.total) * 100
		filled := int(pct / 100 * float64(barLen))
		if filled > barLen {
			filled = barLen
		}
		bar := strings.Repeat("=", filled) + strings.Repeat(" ", barLen-filled)
		fmt.Fprintf(os.Stderr, "\r  Downloading %s (%dMB)... [%s] %.0f%%",
			pw.name, pw.total/1024/1024, bar, pct)
	} else {
		fmt.Fprintf(os.Stderr, "\r  Downloading %s... %dMB",
			pw.name, pw.written/1024/1024)
	}
	return n, nil
}

func (pw *progressWriter) finish() {
	if progressEnabled() {
		fmt.Fprintln(os.Stderr)
	}
}
