"""Keep the hosted runtime root scoped to an individual rendering context."""

from contextvars import ContextVar

runtime_root = ContextVar("crickpredict_runtime_root", default=None)
