# Local Ollama generation

The installed runtime is Ollama. The downloaded models found on this machine are
`mistral:latest`, `phi3:latest`, and `gemma:2b`. No Llama checkpoint was found.
The local `.env` selects Mistral; no model was downloaded during this integration.

```dotenv
CROSSLINGUAL_GENERATION_ENABLED=true
CROSSLINGUAL_LLM_PROVIDER=ollama
CROSSLINGUAL_OLLAMA_URL=http://127.0.0.1:11434
CROSSLINGUAL_LLM_MODEL=mistral:latest
```

No API key is required. Run `ollama list` to check the installed models. If the
Ollama app is not running, run `ollama serve` in a terminal. Restart the FastAPI
backend after changing `.env`, then open the Retrieval homepage at `/`. Search
first and click **Explain retrieved evidence**. The active interface is dedicated
to the Option 2 trained retrieval model.

The model receives only the question and a limited set of retrieved passages.
For Option 2 this includes Sanskrit and attributed English translation. The
adapter uses Ollama's local `/api/chat` endpoint with structured JSON output,
temperature zero, 4,096 context tokens and at most 350 generated tokens. It checks
the installed model list and does not pull missing models or fall back to a cloud
provider. The endpoint must use loopback HTTP; environment proxy settings are
disabled for these requests. Model names containing `cloud` are rejected.
See [Ollama chat API](https://docs.ollama.com/api/chat).

Local generation can take up to three minutes on CPU; the backend times out at
180 seconds. Invalid JSON, timeouts and unavailable models produce an explicit
unavailable state while retaining retrieved sources. At least two non-stopword
query tokens must match a passage before Option 2 generation proceeds. This gate
is deliberately conservative and can reject valid paraphrases; it is not a
calibrated confidence score. The model may also abstain.

Citation IDs must refer to supplied real passage records. This does not prove
semantic faithfulness. Original source text and translations remain separately
displayed. Generated output is labelled as AI interpretation. Llama/Mistral is
not used to train the embedding model or to calculate retrieval metrics.

Tests without live model calls:
`python -m pytest backend/tests -q` and `npm test` in `apps/web`.
Explicit live integration test: `python scripts/test_local_llm.py`.
This uses public corpus evidence, exercises the trained retrieval API and local
Mistral, checks citations and verifies an unsupported question abstains.

Switching `CROSSLINGUAL_LLM_PROVIDER` to `compatible` restores the existing hosted adapter;
that mode sends evidence to its configured external endpoint. Local-only privacy
statements apply to the Ollama configuration above, not hosted mode.

## Verified on this machine

49 backend tests, 9 frontend tests, and the TypeScript/Vite production build passed.
The explicit live test returned a generated interpretation with the real citation
`itihasa-test-9438`; the unsupported Kubernetes query abstained. Ollama recorded
approximately 13 seconds for the successful generation request, including loading.
Timings vary with hardware, model state and prompt length.

The installed Ollama initially crashed when its grammar parser received the
schema's `maxLength=8000` constraint. The adapter now omits bounded repetition
constraints from the model-facing schema while retaining strict Pydantic output
limits and deterministic citation validation. GPU offloading was tested as a
possible cause, but the successful final run uses Ollama's normal automatic GPU
selection. `CROSSLINGUAL_OLLAMA_NUM_GPU=0` remains an optional CPU fallback, not the default.
No runtime upgrade, new model download or embedding retraining was necessary.
