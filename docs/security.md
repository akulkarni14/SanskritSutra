# Security and privacy

- Provider credentials are backend-only and never sent to the frontend.
- `.env`, checkpoints, SQLite data, and local storage are ignored by Git.
- Uploads are checked for type, signature, size, page count, and extracted length.
- PDF extraction is local and temporary; OCR output is not treated as verified text.
- Document deletion removes the temporary SQLite record.
- Cross-origin mutations are restricted to local development origins.
- Ollama mode requires a local HTTP endpoint and sends only the query/evidence context.
- Do not commit private documents, API keys, or credentials.
