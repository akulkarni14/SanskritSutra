# Local Ollama model

SanskritSutra can use a locally installed Ollama model for optional, evidence-grounded explanations. The model is not used for retrieval and is not fine-tuned by this project.

## Frontend connection mode

After a search, the Research page includes **Connect your Ollama**. It can call a user's local Ollama server directly at `http://localhost:11434`, test the installed models, and send only the displayed retrieved passages to the selected model. The URL and model name are saved only in the browser's local storage.

This direct browser mode works most reliably when the frontend is running locally over HTTP. A hosted HTTPS page may block calls to an HTTP localhost endpoint as mixed content, and Ollama must allow browser-origin requests. When that happens, run the SanskritSutra frontend and backend locally; retrieval on the hosted deployment remains available without generation.

## Free Vercel + Render deployment

The repository includes `apps/web/vercel.json` and a root `render.yaml`. Deploy `apps/web` as a Vercel project and configure `VITE_API_BASE_URL` to the Render API URL. Deploy the Render blueprint; set `CROSSLINGUAL_CORS_ORIGINS` to the exact Vercel production URL. The free Render service uses the tracked Itihasa BM25 fallback when the trained checkpoint is absent, and does not run Ollama. Its local filesystem is ephemeral, so local SQLite progress and uploaded documents are not durable there. Dense/hybrid Itihasa retrieval remains available in the local deployment with the full checkpoint.

Start Ollama and confirm the model:

```powershell
ollama serve
ollama list
```

Configure `.env`:

```env
CROSSLINGUAL_GENERATION_ENABLED=true
CROSSLINGUAL_LLM_PROVIDER=ollama
CROSSLINGUAL_LLM_MODEL=mistral:latest
CROSSLINGUAL_OLLAMA_URL=http://127.0.0.1:11434
```

The backend verifies that the configured model is installed, retrieves evidence first, sends only the query and a small evidence set, and validates returned citation IDs. The result is labelled a tentative interpretation. A valid citation ID does not prove semantic faithfulness. If Ollama is unavailable, retrieval remains usable.
