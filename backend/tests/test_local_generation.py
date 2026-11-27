import json
import httpx
import pytest
from app.generation import OllamaProvider
from app.option2_demo import AssignmentDemo


def test_ollama_payload(monkeypatch):
    monkeypatch.setenv("CROSSLINGUAL_LLM_MODEL", "mistral:latest")
    monkeypatch.setenv("CROSSLINGUAL_OLLAMA_URL", "http://127.0.0.1:11434")
    requests = []
    def handler(request):
        requests.append(request)
        if request.url.path == '/api/tags':
            return httpx.Response(200, json={"models": [{"name": "mistral:latest"}]})
        payload = json.loads(request.content)
        assert payload['stream'] is False
        assert payload['format']['type'] == 'object'
        assert 'maxLength' not in payload['format']['properties']['interpretation']
        assert 'maxItems' not in payload['format']['properties']['citations']
        assert 'authorization' not in request.headers
        return httpx.Response(200, json={"message": {"content": json.dumps({"interpretation": "Tentative", "citations": ["p1"], "abstain": False})}})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr('app.generation.httpx.Client', lambda **kwargs: client)
    assert OllamaProvider().generate('king brothers', [])['citations'] == ['p1']
    assert len(requests) == 2


def test_reject_remote_ollama(monkeypatch):
    monkeypatch.setenv("CROSSLINGUAL_OLLAMA_URL", "https://example.com")
    with pytest.raises(ValueError, match="local"):
        OllamaProvider().generate('test', [])


@pytest.mark.parametrize('citations,status', [(['p1'], 'generated'), (['invented'], 'abstained')])
def test_assignment_citations(monkeypatch, tmp_path, citations, status):
    demo = AssignmentDemo(tmp_path)
    monkeypatch.setattr(demo, 'search', lambda query: {"results": [{"id": "p1", "english": "The king stood with his brothers", "sanskrit": "", "source_url": "https://example.org"}]})
    class Fake:
        def generate(self, query, passages):
            assert passages[0]['passage_id'] == 'p1'
            return {"interpretation": "Tentative interpretation", "citations": citations, "abstain": False}
    response = demo.answer('king brothers', Fake())
    assert response['status'] == status
    assert response['provided_passage_ids'] == ['p1']


def test_unsupported_never_calls_model(monkeypatch, tmp_path):
    demo = AssignmentDemo(tmp_path)
    monkeypatch.setattr(demo, 'search', lambda query: {"results": []})
    class Never:
        def generate(self, *args):
            raise AssertionError('Must abstain before provider')
    assert demo.answer('quantum processor', Never())['status'] == 'abstained'


def test_provider_failure_preserves_evidence(monkeypatch, tmp_path):
    demo = AssignmentDemo(tmp_path)
    monkeypatch.setattr(demo, 'search', lambda query: {"results": [{"id": "p1", "english": "king brothers", "sanskrit": "", "source_url": "https://example.org"}]})
    class Broken:
        def generate(self, *args):
            raise RuntimeError('offline')
    result = demo.answer('king brothers', Broken())
    assert result['status'] == 'unavailable'
    assert result['evidence']['results'][0]['id'] == 'p1'
