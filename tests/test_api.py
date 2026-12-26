from fastapi.testclient import TestClient

from local_llm_api.main import app


def test_health_and_model_info():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["device"] == "cpu"

        info = client.get("/model-info")
        assert info.status_code == 200
        info_body = info.json()
        assert info_body["model_id"] == "distilgpt2"
        assert info_body["parameters"] > 80_000_000
        assert info_body["max_context_tokens"] == 1024
        assert "python_version" in info_body["environment"]
        assert "torch_version" in info_body["environment"]
        assert "transformers_version" in info_body["environment"]


def test_generate_reproducible_and_completion_only():
    with TestClient(app) as client:
        payload = {
            "prompt": "Software engineers who learn AI will",
            "max_new_tokens": 15,
            "do_sample": True,
            "seed": 42,
            "return_full_text": False,
            "stop_at_newline": True,
        }
        r1 = client.post("/generate", json=payload)
        r2 = client.post("/generate", json=payload)

        assert r1.status_code == 200
        assert r2.status_code == 200
        d1 = r1.json()
        d2 = r2.json()

        assert d1["outputs"] == d2["outputs"]
        assert d1["prompt_tokens"] > 0
        assert d1["generated_tokens"] > 0
        assert d1["tokens_per_second"] > 0
        assert not d1["outputs"][0].startswith(payload["prompt"])


def test_generate_greedy_validation_and_context_limit():
    with TestClient(app) as client:
        # Greedy mode cannot return multiple sequences
        bad_greedy = client.post(
            "/generate",
            json={
                "prompt": "Hello world",
                "do_sample": False,
                "num_return_sequences": 2,
            },
        )
        assert bad_greedy.status_code == 422

        # Prompt + max_new_tokens exceeding 1024 context window returns 422
        too_long = client.post(
            "/generate",
            json={
                "prompt": "hello " * 1000,
                "max_new_tokens": 100,
            },
        )
        assert too_long.status_code == 422


def test_next_tokens():
    with TestClient(app) as client:
        resp = client.post(
            "/next-tokens",
            json={"prompt": "Software engineers who learn AI will", "top_k": 5},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["model"] == "distilgpt2"
        assert len(data["candidates"]) == 5
        probs = [c["probability"] for c in data["candidates"]]
        assert probs == sorted(probs, reverse=True)
