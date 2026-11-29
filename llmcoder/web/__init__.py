"""Local web UI package for llmcoder (`cheaptalk-coder serve`)."""
from llmcoder.web.app import create_app, serve

__all__ = ["create_app", "serve"]
