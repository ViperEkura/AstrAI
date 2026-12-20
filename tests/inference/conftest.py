"""Shared fixtures for inference tests."""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from astrai.inference import create_app


@pytest.fixture
def app():
    """Fresh FastAPI app instance per test with no shared global state."""
    return create_app()


@pytest.fixture
def client(app):
    """Provide a test client bound to a fresh FastAPI app."""
    return TestClient(app)


@pytest.fixture
def mock_engine():
    engine = MagicMock()
    engine.tokenizer.apply_chat_template.return_value = "mock prompt"
    return engine


@pytest.fixture
def loaded_model(app, mock_engine):
    """Attach a mock engine to the test app instance."""
    app.state.engine = mock_engine
    return mock_engine
