"""SanskritSutra local API: source-grounded research, learning, and documents."""
from __future__ import annotations

import hashlib
import json
from datetime import date

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import DATA, VERSION, setting
from .document_text import extract_pdf
from .errors import RetrievalUnavailable
from .generation import GroundedOutput, INSUFFICIENT, configured_provider
from .local_store import LocalStore
from .research import ResearchCorpus, ResearchService
from .option2_demo import AssignmentDemo
from .itihasa_fallback import ItihasaLexicalFallback
from .schemas import AssignmentSearchRequest, ChallengeAttempt, DocumentAnalysisRequest, ResearchSearchRequest
from .config import ASSIGNMENT_RUN, ROOT


def _daily_identifier(identifiers: list[str]) -> str | None:
    if not identifiers:
        return None
    return identifiers[int(hashlib.sha256(date.today().isoformat().encode()).hexdigest(), 16) % len(identifiers)]


def create_app() -> FastAPI:
    app = FastAPI(title="SanskritSutra", version=VERSION)
    configured_origins = setting("CORS_ORIGINS", "")
    allowed_origins = [origin.strip() for origin in configured_origins.split(",") if origin.strip()]
    allowed_origins.extend(["http://localhost:5173", "http://127.0.0.1:5173"])
    app.add_middleware(CORSMiddleware, allow_origins=list(dict.fromkeys(allowed_origins)),
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"])
    corpus = ResearchCorpus()
    research = ResearchService(corpus)
    itihasa = AssignmentDemo(ASSIGNMENT_RUN)
    itihasa_fallback = ItihasaLexicalFallback()
    store = LocalStore()
    daily = json.loads((DATA / "sanskrit" / "learn" / "daily.json").read_text(encoding="utf-8"))
    challenges = {item["challenge_id"]: item for item in json.loads((DATA / "sanskrit" / "learn" / "challenges.json").read_text(encoding="utf-8"))}

    @app.middleware("http")
    async def local_mutations(request: Request, call_next):
        if request.method in {"POST", "DELETE", "PUT", "PATCH"}:
            origin = request.headers.get("origin")
            if origin and origin not in set(allowed_origins) | {"http://localhost:8000", "http://127.0.0.1:8000"}:
                return JSONResponse(status_code=403, content={"detail": "Cross-origin mutation denied"})
        limit = 8 * 1024 * 1024 + 4096 if request.url.path == "/api/documents/extract" else 65536
        length = request.headers.get("content-length", "0")
        if not length.isdigit() or int(length) > limit:
            return JSONResponse(status_code=413, content={"detail": "Request exceeds size limit"})
        return await call_next(request)

    @app.exception_handler(RetrievalUnavailable)
    async def unavailable(_: Request, exc: RetrievalUnavailable):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def internal_error(_: Request, exc: Exception):
        return JSONResponse(status_code=500, content={"detail": "An internal error occurred. Check local server diagnostics."})

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "version": VERSION, "corpus_version": corpus.version,
                "generation_enabled": setting("GENERATION_ENABLED", "false").lower() == "true"}

    @app.get("/api/corpus/texts")
    def texts() -> dict:
        return {"texts": [{"text_id": "dcs-52", "title": "Yogasūtra", "passage_count": len(corpus.passages),
                            "source_id": "dcs", "licence_id": "CC-BY-4.0"}]}

    @app.get("/api/corpus/passages/{passage_id}")
    def passage(passage_id: str) -> dict:
        item = corpus.by_id.get(passage_id)
        if not item:
            raise HTTPException(404, "Passage not found")
        return corpus.public(item)

    @app.get("/api/corpus/sources/{source_id}")
    def source(source_id: str) -> dict:
        item = corpus.sources.get(source_id)
        if not item:
            raise HTTPException(404, "Source not found")
        return item

    @app.post("/api/research/search")
    def search(body: ResearchSearchRequest) -> dict:
        if body.collection == "itihasa":
            if not (ASSIGNMENT_RUN / "results.json").exists():
                return itihasa_fallback.search(body.query, body.limit, body.method)
            mode = "bilingual" if body.method == "hybrid" else "chunked"
            response = itihasa.search(body.query, body.limit, "auto", mode)
            return {**response, "collection": "itihasa", "method": body.method,
                    "corpus_version": "itihasa-aligned-v1"}
        return research.search(body.query, body.method, body.limit)

    @app.get("/api/research/related/{passage_id}")
    def related(passage_id: str) -> dict:
        try:
            return research.related(passage_id)
        except KeyError:
            raise HTTPException(404, "Passage not found") from None

    @app.post("/api/research/answer")
    def answer(body: ResearchSearchRequest) -> dict:
        if body.collection == "itihasa":
            if not (ASSIGNMENT_RUN / "results.json").exists():
                evidence = itihasa_fallback.search(body.query, body.limit, body.method)
                return {"evidence": evidence, "interpretation": None, "citations": [],
                        "provided_passage_ids": [], "status": "disabled",
                        "warning": "The trained checkpoint is unavailable on this deployment. Retrieval-only BM25 evidence is available; Ollama remains local."}
            return itihasa.answer(body.query, input_script="auto", passage_mode="bilingual" if body.method == "hybrid" else "chunked")
        evidence = research.search(body.query, body.method, min(body.limit, 5))
        base = {"evidence": evidence, "interpretation": None, "citations": [], "provided_passage_ids": []}
        if not evidence["results"]:
            return {**base, "status": "abstained", "warning": INSUFFICIENT}
        if setting("GENERATION_ENABLED", "false").lower() != "true":
            return {**base, "status": "disabled", "warning": "Generation is disabled. Retrieved source evidence remains available."}
        payload = [{"passage_id": item["passage_id"], "sanskrit": item["sanskrit_text"],
                    "transliteration": item["transliteration"], "verse_ref": item["verse_ref"],
                    "source_url": item["source_url"]} for item in evidence["results"][:3]]
        allowed = {item["passage_id"] for item in payload}
        try:
            generated = GroundedOutput.model_validate(configured_provider().generate(body.query, payload))
            if generated.abstain or not generated.interpretation.strip() or not set(generated.citations).issubset(allowed):
                return {**base, "status": "abstained", "warning": INSUFFICIENT}
            return {**base, "status": "generated", "interpretation": generated.interpretation,
                    "citations": list(dict.fromkeys(generated.citations)), "provided_passage_ids": list(allowed),
                    "warning": "AI interpretation, not a verified translation. Citation identifiers were checked against supplied evidence."}
        except Exception:
            return {**base, "status": "unavailable", "warning": "The local generation provider is unavailable. Retrieved source evidence remains available."}

    @app.get("/api/learn/daily-passage")
    def daily_passage() -> dict:
        identifier = _daily_identifier(daily)
        if not identifier or identifier not in corpus.by_id:
            return {"status": "empty", "message": "No curated daily passage is available."}
        return {"status": "ok", "date": date.today().isoformat(), "passage": corpus.public(corpus.by_id[identifier])}

    @app.get("/api/learn/challenges")
    def challenge_list() -> dict:
        return {"challenges": [{"challenge_id": key, "prompt": value["prompt"]} for key, value in challenges.items()]}

    @app.get("/api/learn/challenges/{challenge_id}")
    def challenge(challenge_id: str) -> dict:
        item = challenges.get(challenge_id)
        if not item:
            raise HTTPException(404, "Challenge not found")
        return {"challenge_id": challenge_id, "prompt": item["prompt"], "options": item["options"],
                "passage": corpus.public(corpus.by_id[item["passage_id"]])}

    @app.post("/api/learn/challenges/{challenge_id}/attempt")
    def attempt(challenge_id: str, body: ChallengeAttempt) -> dict:
        item = challenges.get(challenge_id)
        if not item:
            raise HTTPException(404, "Challenge not found")
        if body.option_id not in {option["id"] for option in item["options"]}:
            raise HTTPException(422, "Choose one of the available options")
        correct = body.option_id == item["correct_option_id"]
        store.record_attempt(challenge_id, correct)
        return {"correct": correct, "explanation": item["explanation"], "validation": item["validation"],
                "passage": corpus.public(corpus.by_id[item["passage_id"]])}

    @app.post("/api/learn/progress/{passage_id}")
    def mark_read(passage_id: str) -> dict:
        if passage_id not in corpus.by_id:
            raise HTTPException(404, "Passage not found")
        store.mark_read(passage_id)
        return {"marked": True}

    @app.get("/api/learn/progress")
    def progress() -> dict:
        return {"read": store.progress(), "challenges": store.attempts()}

    @app.delete("/api/learn/progress")
    def reset_progress() -> dict:
        store.reset_progress()
        return {"reset": True}

    @app.post("/api/documents/extract")
    async def document_extract(text: str | None = Form(default=None), file: UploadFile | None = File(default=None)) -> dict:
        if bool(text and text.strip()) == bool(file):
            raise HTTPException(422, "Provide either pasted text or one PDF file")
        if text and text.strip():
            if len(text) > 100_000:
                raise HTTPException(422, "Pasted text exceeds 100,000 characters")
            pages = [{"page": 1, "text": text.strip()}]
        else:
            raw = await file.read() if file else b""
            try:
                pages = extract_pdf(raw, file.filename or "upload.pdf", file.content_type or "")
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        identifier = store.save_document(pages)
        return {"document_id": identifier, "pages": pages, "temporary": True}

    @app.get("/api/documents")
    def documents() -> dict:
        return {"documents": store.list_documents()}

    @app.get("/api/documents/{document_id}")
    def document(document_id: str) -> dict:
        item = store.get_document(document_id)
        if not item:
            raise HTTPException(404, "Temporary document not found")
        return item

    @app.post("/api/documents/analyze")
    def analyze_document(body: DocumentAnalysisRequest) -> dict:
        if not store.get_document(body.document_id):
            raise HTTPException(404, "Temporary document not found")
        response = research.search(body.text, body.method, 8)
        return {"document_id": body.document_id, **response,
                "warning": response["warning"] if response["results"] else INSUFFICIENT}

    # Retained stable routes for the trained Itihasa experiment and existing notebooks.
    @app.get("/api/option2/summary")
    def itihasa_summary() -> dict:
        path = ASSIGNMENT_RUN / "results.json"
        if not path.exists():
            return {"status": "not_trained", "message": "Local Itihasa checkpoint is unavailable."}
        result = json.loads(path.read_text(encoding="utf-8"))
        return {"status": "trained", "base_model": result["base_model"], "training": result["training"],
                "selected_epoch": result["selected_epoch"], "dataset": result["dataset"],
                "results": {key: value["metrics"] for key, value in result["results"].items()},
                "timestamp": result["timestamp"], "generation": {"enabled": setting("GENERATION_ENABLED", "false").lower() == "true",
                "provider": setting("LLM_PROVIDER", "compatible"), "model": setting("LLM_MODEL", "")}}

    @app.get("/api/option2/semantic")
    def semantic_summary() -> dict:
        path = ROOT / "research" / "semantic" / "results.json"
        if not path.exists():
            return {"status": "not_run", "message": "No saved conceptual-search evaluation is available."}
        result = json.loads(path.read_text(encoding="utf-8"))
        questions = json.loads((ROOT / "data" / "semantic" / "questions.json").read_text(encoding="utf-8"))
        return {"status": "completed", **result, "authorship": questions.get("authorship"),
                "split_counts": {split: sum(question.get("split") == split for question in questions["questions"])
                                 for split in ("dev", "test", "unsupported")}}

    @app.get("/api/option2/study")
    def study_summary() -> dict:
        path = ROOT / "research" / "option2-study" / "results.json"
        if not path.exists():
            return {"status": "not_run", "message": "No saved optional study is available."}
        result = json.loads(path.read_text(encoding="utf-8"))
        return {"status": "completed", "selected": result["selected"], "aggregate": result["aggregate"],
                "seeds": result["protocol"]["seeds"], "candidate_count": result["candidate_count"],
                "evaluated_queries": result["evaluated_queries"], "arms": result["protocol"]["arms"],
                "base": result["base"]["metrics"], "original_projection": result["original_projection"]["metrics"],
                "runs": [{key: row[key] for key in ("name", "arm", "seed", "selected_epoch", "best_dev_mrr", "metrics")} for row in result["runs"]]}

    @app.post("/api/option2/study/search")
    def study_search(body: AssignmentSearchRequest) -> dict:
        from .option2_demo import AssignmentDemo
        directory = ROOT / "storage" / "option2-study"
        if not (directory / "model").is_dir():
            raise HTTPException(503, "The optional local study checkpoint is unavailable")
        return AssignmentDemo(directory).search(body.query, body.limit, body.input_script, body.passage_mode)

    @app.post("/api/option2/search")
    def itihasa_search(body: AssignmentSearchRequest) -> dict:
        if not (ASSIGNMENT_RUN / "results.json").exists():
            return itihasa_fallback.search(body.query, body.limit, body.passage_mode)
        return itihasa.search(body.query, body.limit, body.input_script, body.passage_mode)

    @app.post("/api/option2/answer")
    def itihasa_answer(body: AssignmentSearchRequest) -> dict:
        if not (ASSIGNMENT_RUN / "results.json").exists():
            evidence = itihasa_fallback.search(body.query, body.limit, body.passage_mode)
            return {"evidence": evidence, "interpretation": None, "citations": [],
                    "provided_passage_ids": [], "status": "disabled",
                    "warning": "The trained checkpoint is unavailable; BM25 fallback evidence is available."}
        return itihasa.answer(body.query, input_script=body.input_script, passage_mode=body.passage_mode)

    @app.delete("/api/documents/{document_id}")
    def delete_document(document_id: str) -> dict:
        if not store.delete_document(document_id):
            raise HTTPException(404, "Temporary document not found")
        return {"deleted": True}

    return app


app = create_app()
