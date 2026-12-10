"""ASGI entrypoint for Vercel (Zero-Config FastAPI) and uvicorn."""

from api import app

__all__ = ["app"]
