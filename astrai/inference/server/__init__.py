"""Inference API: protocol handler, stop checker, tool parsers, and FastAPI server.

``app`` is no longer a module-level global. Use :func:`get_app` to access the
lazy singleton FastAPI instance.
"""

from astrai.inference.server.app import get_app, run_server
from astrai.inference.server.sse import ProtocolHandler

__all__ = [
    "ProtocolHandler",
    "get_app",
    "run_server",
]
