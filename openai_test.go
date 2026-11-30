package main

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// fakeEmbedder returns a fixed 4-dim vector and records what it was asked
// to embed. Only EmbedText matters to the OpenAI routes.
type fakeEmbedder struct {
	stubSeen []string
}

func (f *fakeEmbedder) EmbedText(text string) ([]float32, int, error) {
	f.stubSeen = append(f.stubSeen, text)
	return []float32{3, 4, 0, 12}, len(strings.Fields(text)), nil
}
func (f *fakeEmbedder) Embed(string, bool) ([]float32, error)    { return nil, nil }
func (f *fakeEmbedder) BatchEmbed([]string) ([][]float32, error) { return nil, nil }
func (f *fakeEmbedder) ExpandQuery(string, string) ([]QueryExpansion, error) {
	return nil, nil
}
func (f *fakeEmbedder) Rerank(string, string, []string) ([]float64, error) { return nil, nil }
func (f *fakeEmbedder) Close()                                             {}
func (f *fakeEmbedder) ModelsDir() string                                  { return "" }
func (f *fakeEmbedder) EnsureLib() error                                   { return nil }

func newOpenAITestServer(t *testing.T) (*httptest.Server, *fakeEmbedder) {
	t.Helper()
	fake := &fakeEmbedder{}
	mux := http.NewServeMux()
	(&MCPServer{engine: fake}).registerOpenAIRoutes(mux)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv, fake
}

func postJSON(t *testing.T, url, body string, headers ...string) (int, map[string]any) {
	t.Helper()
	req, _ := http.NewRequest("POST", url, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	for i := 0; i+1 < len(headers); i += 2 {
		req.Header.Set(headers[i], headers[i+1])
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var out map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatalf("response is not JSON: %v", err)
	}
	return resp.StatusCode, out
}

func TestEmbeddingsStringAndArray(t *testing.T) {
	srv, fake := newOpenAITestServer(t)

	code, out := postJSON(t, srv.URL+"/v1/embeddings", `{"input":"hello world","model":"text-embedding-3-small"}`)
	if code != 200 {
		t.Fatalf("status %d: %v", code, out)
	}
	if out["object"] != "list" || out["model"] != "text-embedding-3-small" {
		t.Errorf("object/model = %v/%v; model must echo the request", out["object"], out["model"])
	}
	data := out["data"].([]any)
	first := data[0].(map[string]any)
	if first["object"] != "embedding" || first["index"].(float64) != 0 {
		t.Errorf("bad item: %v", first)
	}
	// [3,4,0,12] has norm 13; output must be unit length.
	emb := first["embedding"].([]any)
	if len(emb) != 4 || math.Abs(emb[0].(float64)-3.0/13) > 1e-6 || math.Abs(emb[3].(float64)-12.0/13) > 1e-6 {
		t.Errorf("embedding not L2-normalized: %v", emb)
	}
	usage := out["usage"].(map[string]any)
	if usage["prompt_tokens"].(float64) != 2 || usage["total_tokens"].(float64) != 2 {
		t.Errorf("usage = %v", usage)
	}

	// Array input on the bare /embeddings alias, default model name.
	code, out = postJSON(t, srv.URL+"/embeddings", `{"input":["a","b","c"]}`)
	if code != 200 {
		t.Fatalf("status %d: %v", code, out)
	}
	data = out["data"].([]any)
	if len(data) != 3 || data[2].(map[string]any)["index"].(float64) != 2 {
		t.Errorf("want 3 indexed items, got %v", data)
	}
	if out["model"] != embedModelID() {
		t.Errorf("default model = %v", out["model"])
	}
	if got := strings.Join(fake.stubSeen, "|"); got != "hello world|a|b|c" {
		t.Errorf("inputs must be embedded verbatim, got %q", got)
	}
}

func TestEmbeddingsDimensionsBase64AndInputType(t *testing.T) {
	srv, fake := newOpenAITestServer(t)

	code, out := postJSON(t, srv.URL+"/v1/embeddings",
		`{"input":"q","dimensions":2,"encoding_format":"base64","input_type":"query"}`)
	if code != 200 {
		t.Fatalf("status %d: %v", code, out)
	}
	b64 := out["data"].([]any)[0].(map[string]any)["embedding"].(string)
	raw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil || len(raw) != 8 {
		t.Fatalf("want 2 little-endian float32s, got %d bytes (%v)", len(raw), err)
	}
	// First two dims [3,4] renormalized -> [0.6, 0.8].
	a := math.Float32frombits(binary.LittleEndian.Uint32(raw[0:]))
	b := math.Float32frombits(binary.LittleEndian.Uint32(raw[4:]))
	if math.Abs(float64(a)-0.6) > 1e-6 || math.Abs(float64(b)-0.8) > 1e-6 {
		t.Errorf("truncated embedding = [%v %v], want [0.6 0.8]", a, b)
	}
	if fake.stubSeen[0] != embedQueryPrefix+"q" {
		t.Errorf("input_type=query must add the query prefix, got %q", fake.stubSeen[0])
	}
}

func TestEmbeddingsServerDefaultDimension(t *testing.T) {
	fake := &fakeEmbedder{}
	mux := http.NewServeMux()
	(&MCPServer{engine: fake, embedDim: 2}).registerOpenAIRoutes(mux)
	srv := httptest.NewServer(mux)
	defer srv.Close()

	// No `dimensions` in the request: the server default applies.
	_, out := postJSON(t, srv.URL+"/v1/embeddings", `{"input":"a"}`)
	if n := len(out["data"].([]any)[0].(map[string]any)["embedding"].([]any)); n != 2 {
		t.Errorf("server default: got %d dims, want 2", n)
	}
	// The request's own `dimensions` wins over the server default.
	_, out = postJSON(t, srv.URL+"/v1/embeddings", `{"input":"a","dimensions":3}`)
	if n := len(out["data"].([]any)[0].(map[string]any)["embedding"].([]any)); n != 3 {
		t.Errorf("request override: got %d dims, want 3", n)
	}
}

func TestEmbeddingsRejectsBadRequests(t *testing.T) {
	srv, _ := newOpenAITestServer(t)
	cases := map[string]string{
		"missing input":  `{"model":"x"}`,
		"empty array":    `{"input":[]}`,
		"empty string":   `{"input":["ok",""]}`,
		"token array":    `{"input":[1,2,3]}`,
		"number":         `{"input":7}`,
		"bad format":     `{"input":"a","encoding_format":"hex"}`,
		"dims too large": `{"input":"a","dimensions":5}`,
		"dims zero":      `{"input":"a","dimensions":0}`,
		"bad input_type": `{"input":"a","input_type":"nope"}`,
		"not json":       `{`,
	}
	for name, body := range cases {
		code, out := postJSON(t, srv.URL+"/v1/embeddings", body)
		errObj, _ := out["error"].(map[string]any)
		if code != 400 || errObj == nil || errObj["type"] != "invalid_request_error" || errObj["message"] == "" {
			t.Errorf("%s: status %d body %v, want 400 OpenAI-shaped error", name, code, out)
		}
	}
}

func TestOpenAIRoutesAPIKey(t *testing.T) {
	srv, _ := newOpenAITestServer(t)
	body := `{"input":"a"}`

	// No key configured: any or no Authorization header is accepted.
	if code, _ := postJSON(t, srv.URL+"/v1/embeddings", body, "Authorization", "Bearer whatever"); code != 200 {
		t.Errorf("unset key: status %d, want 200", code)
	}

	t.Setenv("PICOQMD_API_KEY", "s3cret")
	if code, _ := postJSON(t, srv.URL+"/v1/embeddings", body); code != 401 {
		t.Errorf("missing key: status %d, want 401", code)
	}
	if code, _ := postJSON(t, srv.URL+"/v1/embeddings", body, "Authorization", "Bearer wrong"); code != 401 {
		t.Errorf("wrong key: status %d, want 401", code)
	}
	if code, _ := postJSON(t, srv.URL+"/v1/embeddings", body, "Authorization", "Bearer s3cret"); code != 200 {
		t.Errorf("right key: status %d, want 200", code)
	}
	resp, err := http.Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 401 {
		t.Errorf("/v1/models without key: status %d, want 401", resp.StatusCode)
	}
}

func TestModelsList(t *testing.T) {
	srv, _ := newOpenAITestServer(t)
	resp, err := http.Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var out struct {
		Object string
		Data   []struct{ ID, Object string }
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	if out.Object != "list" || len(out.Data) != 1 || out.Data[0].ID != embedModelID() || out.Data[0].Object != "model" {
		t.Errorf("models = %+v", out)
	}
}
