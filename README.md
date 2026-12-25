# neo4j-cypher-proxy

**FastAPI proxy and graph recommendation service backed by Neo4j Aura and optional Gemini explanations.**

Provides an authenticated `/cypher` proxy endpoint alongside track search, metadata lookup, time-decayed co-occurrence recommendations (`InSameSession` + `RecIndex` + album fallback), system health snapshots, and co-occurrence analytics. Deployed via `Procfile` (`uvicorn`).

---

## API Endpoints

| Method & Path | Description |
| --- | --- |
| `GET /` | Health check (`{"ok": true}`) |
| `POST /cypher` | Authenticated Cypher batch execution (`statements: [{statement, parameters}]`) with transient retry |
| `GET /tracks/search?q=...&limit=20` | Case-insensitive `Track` search by `name` or `trackId` |
| `GET /tracks/{track_id}` | Fetch `Track` metadata with `Album`, `Artist`, `Subgenre`, and `Genre` hierarchy |
| `GET /tracks/{track_id}/recommendations?k=8` | Time-decayed recommendations (`recindex+decay` → `edges+decay` → `album` fallback, `DECAY_RATE = 0.98`) + optional Gemini plain-text explanation |
| `GET /system/health` | Neo4j graph health snapshot (`total_tracks`, `cooccur_edges`, `coverage_ge5_pct`, `edges_24h`, `recindex_days_ago`, `train_sessions`, `test_sessions`) |
| `GET /analytics/cooccur/top?limit=50` | Top co-occurring `(Track)-[:InSameSession]-(Track)` pairs by `popularity` |

---

## Configuration

Set the following environment variables (loaded from `.env` locally when `RENDER` is unset):

| Variable | Required | Default | Purpose |
| --- | :---: | --- | --- |
| `NEO4J_URI` | Yes | — | Neo4j connection URI |
| `NEO4J_USER` | Yes | — | Neo4j username |
| `NEO4J_PASS` | Yes | — | Neo4j password |
| `NEO4J_DB` | No | `neo4j` | Target Neo4j database name |
| `API_TOKEN` | Yes (protected routes) | — | Bearer token checked on `Authorization: Bearer <token>` |
| `GEMINI_API_KEY` | No | `""` | Enables 3–5 sentence LLM recommendation explanations when set |
| `GEMINI_MODEL` | No | `gemini-2.5-flash-lite` | Gemini model ID for explanations |

---

## Local Development

```bash
git clone https://github.com/nathnael-desta/neo4j-cypher-proxy.git
cd neo4j-cypher-proxy

pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Production start command (`Procfile`):

```text
web: uvicorn app:app --host 0.0.0.0 --port $PORT
```

## License

Released under the [MIT License](LICENSE).
