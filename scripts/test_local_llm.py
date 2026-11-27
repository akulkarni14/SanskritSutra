"""Explicit opt-in live test of installed local Ollama and the real retrieval API."""
import json
from pathlib import Path
import torch
from fastapi.testclient import TestClient
from app.main import create_app

if __name__ == "__main__":
    torch.set_num_threads(4)
    with TestClient(create_app()) as client:
        response = client.post('/api/option2/answer', json={"query": "How did the king look surrounded by his four brothers?"})
        response.raise_for_status()
        result = response.json()
        print(json.dumps({k: v for k, v in result.items() if k != 'evidence'}, ensure_ascii=False, indent=2), flush=True)
        assert result['status'] == 'generated', result['warning']
        assert set(result['citations']).issubset(result['provided_passage_ids'])
        response = client.post('/api/option2/answer', json={"query": "Configure a Kubernetes GPU deployment"})
        assert response.json()['status'] == 'abstained'
        print('Live local model answer, citation check and unsupported-query abstention passed.')
