"""Readers in order: when one cannot answer, the next one does.

REA_VLM_FALLBACK names the readers after the main one, in order: ``agy``, ``claude``, ``gemini`` (Gemini's own API)
or ``endpoint`` (the REA_VLM_* gateway). A call the current reader fails (after its own retries) is asked of the
next one at once; a reader that fails twice in a row is passed over for the rest of the run: out of quota or logged
out, it would only fail again and slow every call down.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from .util import LOG

DOWN_AFTER = 2
_DOWN: set[str] = set()  # readers found down in this run, by describe(): every client of the run skips them
_DOWN_LOCK = threading.Lock()


def make_named(name: str, cache_dir: Path | None):
    """One reader by name, or None when it is not set up on this machine."""
    from . import gemini
    from .vlm import VLMClient, VLMConfig

    try:
        if name == "agy":
            from .agy import AgyClient

            return AgyClient(cache_dir)
        if name == "claude":
            from .claude_reader import ClaudeClient

            return ClaudeClient(cache_dir)
        if name == "gemini":
            return gemini.GeminiClient() if gemini.configured() else None
        if name == "endpoint":
            cfg = VLMConfig.from_env()
            return VLMClient(cfg, cache_dir) if cfg is not None else None
    except Exception as exc:  # noqa: BLE001 - a reader that is not installed is skipped
        LOG.warning("fallback reader %s not available: %s", name, str(exc)[:160])
        return None
    LOG.warning("unknown fallback reader %r", name)
    return None


class FallbackClient:
    """ask_json like any reader; media / hears_sound / describe follow the reader in use now."""

    def __init__(self, readers: list):
        self.readers = readers
        self._fails = [0] * len(readers)
        self._used: set[int] = set()
        self._lock = threading.Lock()

    def _is_down(self, i: int) -> bool:
        return self.readers[i].describe() in _DOWN

    def _current(self) -> int:
        for i in range(len(self.readers)):
            if not self._is_down(i):
                return i
        return len(self.readers) - 1

    @property
    def media(self) -> str:
        return self.readers[self._current()].media

    @property
    def hears_sound(self) -> bool:
        return getattr(self.readers[self._current()], "hears_sound", True)

    def describe(self) -> str:
        used = sorted(self._used) or [self._current()]
        return ", ".join(self.readers[i].describe() for i in used)

    def ask_json(self, prompt: str, media: list, **kwargs) -> dict:
        last: Exception | None = None
        start = self._current()
        for i in range(start, len(self.readers)):
            if self._is_down(i) and i != len(self.readers) - 1:
                continue
            try:
                got = self.readers[i].ask_json(prompt, media, **kwargs)
            except Exception as exc:  # noqa: BLE001 - the next reader takes this call
                last = exc
                with self._lock:
                    self._fails[i] += 1
                    if self._fails[i] >= DOWN_AFTER and not self._is_down(i) and i < len(self.readers) - 1:
                        with _DOWN_LOCK:
                            _DOWN.add(self.readers[i].describe())
                        LOG.warning("%s failed %d times in a row; %s reads from here on: %s", self.readers[i].describe(),
                                    self._fails[i], self.readers[i + 1].describe(), str(exc)[:160])
                continue
            with self._lock:
                self._fails[i] = 0
                self._used.add(i)
            return got
        raise last or RuntimeError("no reader answered")


# A gateway may pass its model a still for a clip: it does not stand in where the clip itself must be watched.
WATCHERS = {"agy", "claude", "gemini"}


def with_fallback(client, cache_dir: Path | None, watch: bool = False):
    """``client`` followed by the readers REA_VLM_FALLBACK names (each once, never the main one again); ``watch``:
    only readers that really see a clip move."""
    if client is None:
        return None
    names = [n.strip().lower() for n in os.getenv("REA_VLM_FALLBACK", "").split(",") if n.strip()]
    if watch:
        names = [n for n in names if n in WATCHERS]
    readers = [client]
    for name in names:
        reader = make_named(name, cache_dir)
        if reader is not None and not any(type(r) is type(reader) for r in readers):
            readers.append(reader)
    return readers[0] if len(readers) == 1 else FallbackClient(readers)
