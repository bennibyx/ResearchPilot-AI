"""Shared pytest fixtures for resource cleanup."""

import chromadb
import pytest


@pytest.fixture(autouse=True)
def close_chroma_clients(monkeypatch):
    """Close every ChromaDB client created during a test."""
    clients = []
    original_persistent_client = chromadb.PersistentClient

    def tracked_persistent_client(*args, **kwargs):
        client = original_persistent_client(*args, **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(
        chromadb,
        "PersistentClient",
        tracked_persistent_client,
    )

    yield

    for client in reversed(clients):
        client.close()
