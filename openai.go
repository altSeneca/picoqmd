package main

import (
	"bytes"
	"crypto/subtle"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"os"
	"strings"
)

// ---------------------------------------------------------------------------
// OpenAI-compatible embeddings API
//
//	POST /v1/embeddings   (also /embeddings, for clients given a bare base URL)
//	GET  /v1/models       (also /models)
//
// Served next to /mcp by `picoqmd serve` and `picoqmd mcp --http`, so any
// harness that speaks the OpenAI embeddings protocol can use the local
// EmbeddingGemma model as its embedding provider.
// ---------------------------------------------------------------------------

const (
	openAIMaxBody   = 8 << 20 // request body cap
	openAIMaxInputs = 2048    // same per-request input cap as OpenAI
)

// Task prefixes EmbeddingGemma was trained with. Applied only when the client
// opts in through the `input_type` extension; plain OpenAI requests are
// embedded verbatim so clients that add their own prefixes are not doubled.
const (
	embedQueryPrefix    = "task: search result | query: "
	embedDocumentPrefix = "title: none | text: "
)

// embedModelID is the model name reported by /v1/models and used in
// responses when the request does not name one.
func embedModelID() string {
	return strings.TrimSuffix(defaultModels[0].Filename, ".gguf")
}

type openAIEmbeddingRequest struct {
	Input          json.RawMessage `json:"input"`
	Model          string          `json:"model"`
	EncodingFormat string          `json:"encoding_format"`
	Dimensions     *int            `json:"dimensions"`
	InputType      string          `json:"input_type"` // extension: "query" | "document"
}

type openAIEmbedding struct {
	Object    string `json:"object"`
	Index     int    `json:"index"`
	Embedding any    `json:"embedding"` // []float32, or base64 string
}

type openAIUsage struct {
	PromptTokens int `json:"prompt_tokens"`
	TotalTokens  int `json:"total_tokens"`
}

type openAIEmbeddingResponse struct {
	Object string            `json:"object"`
	Data   []openAIEmbedding `json:"data"`
	Model  string            `json:"model"`
	Usage  openAIUsage       `json:"usage"`
}

func writeOpenAIError(w http.ResponseWriter, status int, errType, param, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	var p any
	if param != "" {
		p = param
	}
	json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    errType,
			"param":   p,
			"code":    nil,
		},
	})
}

// requireAPIKey enforces `Authorization: Bearer <PICOQMD_API_KEY>` when that
// variable is set. When it is unset any (or no) key is accepted, which is the
// usual contract for local OpenAI-compatible servers.
func requireAPIKey(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if want := os.Getenv("PICOQMD_API_KEY"); want != "" {
			got := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
			if subtle.ConstantTimeCompare([]byte(got), []byte(want)) != 1 {
				writeOpenAIError(w, http.StatusUnauthorized, "invalid_request_error", "", "invalid or missing API key")
				return
			}
		}
		next(w, r)
	}
}

// parseEmbeddingInput accepts the two text forms of OpenAI's `input`: a
// string or an array of strings. Pre-tokenized input (arrays of integers) is
// rejected because OpenAI token ids mean nothing to a different tokenizer.
func parseEmbeddingInput(raw json.RawMessage) ([]string, error) {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || string(raw) == "null" {
		return nil, errors.New("'input' is required")
	}
	var inputs []string
	switch raw[0] {
	case '"':
		var s string
		if err := json.Unmarshal(raw, &s); err != nil {
			return nil, errors.New("'input' is not a valid string")
		}
		inputs = []string{s}
	case '[':
		if err := json.Unmarshal(raw, &inputs); err != nil {
			return nil, errors.New("'input' must be a string or an array of strings; token arrays are not supported")
		}
	default:
		return nil, errors.New("'input' must be a string or an array of strings")
	}
	if len(inputs) == 0 {
		return nil, errors.New("'input' must not be empty")
	}
	if len(inputs) > openAIMaxInputs {
		return nil, fmt.Errorf("'input' has %d items; the maximum is %d", len(inputs), openAIMaxInputs)
	}
	for i, s := range inputs {
		if s == "" {
			return nil, fmt.Errorf("'input[%d]' is an empty string", i)
		}
	}
	return inputs, nil
}

// encodeEmbeddingBase64 packs a vector the way OpenAI's base64
// encoding_format does: little-endian float32, base64 (std, padded).
func encodeEmbeddingBase64(vec []float32) string {
	buf := make([]byte, 4*len(vec))
	for i, f := range vec {
		binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(f))
	}
	return base64.StdEncoding.EncodeToString(buf)
}

// unitVector returns an L2-normalized copy of vec, matching OpenAI's
// unit-length embeddings so clients can use dot product as cosine.
func unitVector(vec []float32) []float32 {
	out := make([]float32, len(vec))
	var norm float64
	for _, f := range vec {
		norm += float64(f) * float64(f)
	}
	if norm == 0 {
		copy(out, vec)
		return out
	}
	inv := float32(1 / math.Sqrt(norm))
	for i, f := range vec {
		out[i] = f * inv
	}
	return out
}

func (m *MCPServer) handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, openAIMaxBody)
	var req openAIEmbeddingRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		var tooBig *http.MaxBytesError
		if errors.As(err, &tooBig) {
			writeOpenAIError(w, http.StatusRequestEntityTooLarge, "invalid_request_error", "", fmt.Sprintf("request body exceeds %d bytes", openAIMaxBody))
			return
		}
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "", "request body is not valid JSON: "+err.Error())
		return
	}

	inputs, err := parseEmbeddingInput(req.Input)
	if err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "input", err.Error())
		return
	}

	asBase64 := false
	switch req.EncodingFormat {
	case "", "float":
	case "base64":
		asBase64 = true
	default:
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "encoding_format", "'encoding_format' must be \"float\" or \"base64\"")
		return
	}

	prefix := ""
	switch req.InputType {
	case "":
	case "query", "search_query":
		prefix = embedQueryPrefix
	case "document", "passage", "search_document":
		prefix = embedDocumentPrefix
	default:
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "input_type", "'input_type' must be \"query\" or \"document\"")
		return
	}

	if req.Dimensions != nil && *req.Dimensions < 1 {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "dimensions", "'dimensions' must be a positive integer")
		return
	}

	// Echo the requested model name: strict clients (upstream qmd's remote
	// embedder among them) reject a response whose model differs from the
	// one they asked for. There is only one embedding model to serve.
	model := req.Model
	if model == "" {
		model = embedModelID()
	}

	resp := openAIEmbeddingResponse{Object: "list", Model: model, Data: make([]openAIEmbedding, 0, len(inputs))}
	for i, text := range inputs {
		if r.Context().Err() != nil {
			return // client went away; stop burning CPU on its batch
		}
		vec, tokens, err := m.engine.EmbedText(prefix + text)
		if err != nil {
			writeOpenAIError(w, http.StatusInternalServerError, "server_error", "", fmt.Sprintf("embedding input[%d] failed: %v", i, err))
			return
		}
		dim := len(vec)
		if m.embedDim > 0 && m.embedDim < dim {
			dim = m.embedDim // server default from `serve --dimensions`
		}
		if req.Dimensions != nil {
			if *req.Dimensions > len(vec) {
				writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "dimensions", fmt.Sprintf("'dimensions' must be at most %d for this model", len(vec)))
				return
			}
			dim = *req.Dimensions
		}
		// EmbeddingGemma is Matryoshka-trained, so the leading `dim`
		// components renormalized are a valid lower-dimension embedding.
		vec = unitVector(vec[:dim])
		item := openAIEmbedding{Object: "embedding", Index: i}
		if asBase64 {
			item.Embedding = encodeEmbeddingBase64(vec)
		} else {
			item.Embedding = vec
		}
		resp.Data = append(resp.Data, item)
		resp.Usage.PromptTokens += tokens
	}
	resp.Usage.TotalTokens = resp.Usage.PromptTokens

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

func (m *MCPServer) handleModels(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data": []map[string]any{{
			"id":       embedModelID(),
			"object":   "model",
			"created":  0,
			"owned_by": "picoqmd",
		}},
	})
}

// registerOpenAIRoutes mounts the OpenAI-compatible routes on mux.
func (m *MCPServer) registerOpenAIRoutes(mux *http.ServeMux) {
	for _, base := range []string{"/v1", ""} {
		mux.HandleFunc("POST "+base+"/embeddings", requireAPIKey(m.handleEmbeddings))
		mux.HandleFunc("GET "+base+"/models", requireAPIKey(m.handleModels))
	}
}
