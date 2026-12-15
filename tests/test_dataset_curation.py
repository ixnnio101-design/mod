import json

import pytest

from nexus.dataset_curation import DatasetCuration


def source():
    return [{"title": "Python docs", "url": "https://docs.python.org/3/", "evidence": "Python is a programming language."}]


def test_candidate_requires_source_and_deduplicates(tmp_path):
    store = DatasetCuration(tmp_path / "curation.sqlite3")
    with pytest.raises(ValueError):
        store.add("What is Python?", "A language.", [])
    first = store.add("What is Python?", "A programming language.", source())
    second = store.add("What is Python?", "A programming language.", source())
    assert first["added"] is True
    assert second["added"] is False
    assert first["candidate"]["sources"][0]["url"] == source()[0]["url"]


def test_candidate_edit_and_review_are_one_way(tmp_path):
    store = DatasetCuration(tmp_path / "curation.sqlite3")
    candidate = store.add("Explain loops", "A loop repeats work.", source())["candidate"]
    edited = store.edit(candidate["id"], "Explain a for loop", "It iterates over items.")
    assert edited["answer"] == "It iterates over items."
    approved = store.set_status(candidate["id"], "approved")
    assert approved["status"] == "approved"
    with pytest.raises(ValueError):
        store.edit(candidate["id"], "New prompt", "New answer")
    with pytest.raises(KeyError):
        store.set_status(candidate["id"], "rejected")
    assert store.stats() == {"pending": 0, "approved": 1, "rejected": 0}


def test_candidate_json_sources_survive_reopen(tmp_path):
    path = tmp_path / "curation.sqlite3"
    DatasetCuration(path).add("What is a variable?", "A named value.", source())
    reopened = DatasetCuration(path)
    item = reopened.list()[0]
    assert item["sources"][0]["evidence"] == "Python is a programming language."

def test_dataset_api_keeps_generated_examples_pending_until_approval(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from nexus import api
    from nexus.dataset_curation import DatasetCuration

    store = DatasetCuration(tmp_path / "curation.sqlite3")
    monkeypatch.setattr(api, "curation", store)
    monkeypatch.setattr(api, "knowledge", SimpleNamespace(search=lambda *args, **kwargs: [
        {"title": "Python intro", "source_url": "https://docs.example/python", "content": "Python is a programming language."},
        {"title": "Python loops", "source_url": "https://docs.example/loops", "content": "A for loop iterates over items."},
    ]))
    monkeypatch.setattr(api, "local_model", SimpleNamespace(
        ready=True,
        reply=lambda messages: "Result: " + json.dumps({"items": [
            {
                "prompt": "What does a for loop do?",
                "answer": "It iterates over items in an iterable.",
                "source_ids": ["S2"],
            },
            {
                "prompt": "Malformed source reference",
                "answer": "This must be skipped.",
                "source_ids": [{}],
            },
        ]}) + " end",
    ))
    approved = []
    def fake_add(prompt, answer):
        approved.append((prompt, answer))
        return {"added": True, "examples": len(approved)}
    monkeypatch.setattr(api, "add_example", fake_add)

    client = TestClient(api.app)
    response = client.post("/api/dataset/prepare", json={"topic": "Python", "max_candidates": 2})
    assert response.status_code == 200, response.text
    assert response.json()["created"] == 1
    assert response.json()["skipped"] == 1
    pending = client.get("/api/dataset/candidates?status=pending").json()
    assert len(pending["candidates"]) == 1
    assert pending["candidates"][0]["status"] == "pending"
    assert approved == []

    candidate_id = pending["candidates"][0]["id"]
    result = client.post(f"/api/dataset/candidates/{candidate_id}/approve")
    assert result.status_code == 200, result.text
    assert result.json()["candidate"]["status"] == "approved"
    assert len(approved) == 1



def test_approval_retry_marks_existing_dataset_example_approved(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from types import SimpleNamespace
    from nexus import api
    from nexus.dataset_curation import DatasetCuration

    store = DatasetCuration(tmp_path / "curation.sqlite3")
    candidate = store.add("Explain gravity", "Gravity attracts masses.", source())["candidate"]
    monkeypatch.setattr(api, "curation", store)
    monkeypatch.setattr(api, "add_example", lambda prompt, answer: {
        "added": False, "reason": "duplicate", "examples": 1
    })
    response = TestClient(api.app).post(
        f"/api/dataset/candidates/{candidate['id']}/approve"
    )
    assert response.status_code == 200, response.text
    assert response.json()["candidate"]["status"] == "approved"
    assert response.json()["already_in_dataset"] is True


def test_concurrent_example_adds_do_not_duplicate_jsonl(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from nexus import finetune_manager

    monkeypatch.setattr(finetune_manager, "DATA_DIR", tmp_path)
    monkeypatch.setattr(finetune_manager, "DATASET", tmp_path / "approved.jsonl")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(
            lambda _: finetune_manager.add_example("Explain a variable", "A named value."),
            range(16),
        ))
    assert sum(bool(item["added"]) for item in results) == 1
    rows = (tmp_path / "approved.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1



def test_approve_and_reject_are_serialized(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from fastapi.testclient import TestClient
    from nexus import api
    from nexus.dataset_curation import DatasetCuration

    store = DatasetCuration(tmp_path / "curation.sqlite3")
    candidate = store.add("Explain gravity", "Gravity attracts masses.", source())["candidate"]
    monkeypatch.setattr(api, "curation", store)
    entered = Event()
    release = Event()
    appended = []

    def slow_add(prompt, answer):
        appended.append((prompt, answer))
        entered.set()
        assert release.wait(timeout=5)
        return {"added": True, "examples": 1}

    monkeypatch.setattr(api, "add_example", slow_add)
    approve_client = TestClient(api.app)
    reject_client = TestClient(api.app)

    with ThreadPoolExecutor(max_workers=2) as pool:
        approval = pool.submit(
            approve_client.post,
            f"/api/dataset/candidates/{candidate['id']}/approve",
        )
        assert entered.wait(timeout=5)
        rejection = pool.submit(
            reject_client.post,
            f"/api/dataset/candidates/{candidate['id']}/reject",
        )
        release.set()
        approved_response = approval.result(timeout=5)
        rejected_response = rejection.result(timeout=5)

    assert approved_response.status_code == 200
    assert rejected_response.status_code == 404
    assert store.get(candidate["id"])["status"] == "approved"
    assert len(appended) == 1
