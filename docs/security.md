# Security and privacy

Run development services on 127.0.0.1 only. This is a local single-user assignment demo, not a hardened public service.
CORS permits the local frontend; mutation origin checks reject foreign browser origins.
Declared request bodies are limited to 64 KiB. Public hosting would require streaming limits, authentication and quotas.

Secrets stay in backend environment variables and are excluded from the submission.
Local checkpoints, caches and raw downloads are not bundled. Do not commit private queries or credentials.

Ollama integration accepts only loopback HTTP endpoints and installed local models.
It does not pull models automatically or silently fall back to a hosted service.
A separately configured compatible hosted provider receives the query and selected evidence.
Do not claim hosted generation remains on-device.

Model output is untrusted. Invalid or unprovided citation IDs cause abstention.
Valid IDs do not prove factual support, and prompt injection or hallucination remains possible.
Automated tests mock generation and require no paid calls.
