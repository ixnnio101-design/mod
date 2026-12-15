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
