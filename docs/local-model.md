# Local Ollama model

SanskritSutra can use a locally installed Ollama model for optional, evidence-grounded explanations. The model is not used for retrieval and is not fine-tuned by this project.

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
