from __future__ import annotations

from nexus.local_model import LocalModel

model = LocalModel()


def status() -> dict:
    return model.status()


def install() -> dict:
    return model.start_install()
