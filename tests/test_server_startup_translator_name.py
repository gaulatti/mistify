"""Unit tests for the translator name the server reports after model startup.

The server keeps `translator_model_name` from `initialize_models` on its app
state, and the MCP `list_helpers` tool reports it (null when it is "none",
src/mcpserver/tools.py). Every load path in
`src/helpers/models.py` assigns it, and a final guard turns a name that is still
unset into "none" so the server never reports None. The guard is defensive: no
current load path reaches it. These tests pin both paths without changing the
loader: the current one (the name each load path sets passes the guard
unchanged) and the defensive one (fault injection clears the name just before
the guard, and the guard reports "none").

Every external loader (fastText, transformers pipelines, SentenceTransformer,
spaCy, the filesystem check and torch device probes) is a mock, so no model,
network or GPU is touched.
"""

from __future__ import annotations

import ctypes
import sys
from types import SimpleNamespace

import pytest

from src.helpers import models as models_module

CONFIG = {
    "FASTTEXT_MODEL_PATH": "/nonexistent/lid.176.bin",
    "FASTTEXT_MODEL_URL": "https://example.test/lid.176.bin",
    "HF_CACHE": "/nonexistent/hf-cache",
}
GUARDED_LOCAL = "translator_model_name"


def _fake_pipeline(failures=()):
    def pipeline(task, model=None, **_kwargs):
        if any(marker in model for marker in failures):
            raise RuntimeError(f"{model} unavailable")
        return SimpleNamespace(task=task, name=model)

    return pipeline


@pytest.fixture
def loaders(monkeypatch):
    """Mocks every external loader; `state.spacy_hook` runs inside spacy.load."""

    state = SimpleNamespace(pipeline=_fake_pipeline(), spacy_hook=None, nlp=object())
    fasttext_model = SimpleNamespace(predict=lambda *_a, **_k: (["__label__en"], [0.9]))

    def fake_spacy_load(_name, disable=None):
        if state.spacy_hook is not None:
            state.spacy_hook()
        return state.nlp

    monkeypatch.setattr(models_module.fasttext, "load_model", lambda _path: fasttext_model)
    monkeypatch.setattr(models_module, "download_fasttext_model", lambda _p, _u: True)
    monkeypatch.setattr(models_module, "SentenceTransformer", lambda *_a, **_k: object())
    monkeypatch.setattr(models_module.spacy, "load", fake_spacy_load)
    monkeypatch.setattr(models_module.os.path, "exists", lambda _p: True)
    monkeypatch.setattr(models_module, "pipeline", lambda *a, **k: state.pipeline(*a, **k))
    monkeypatch.setattr(models_module.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(models_module.torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(models_module.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setenv("TRANSLATION_ENABLED", "true")
    return state


def _initialize_models_frame():
    frame = sys._getframe(1)
    while frame is not None and frame.f_code is not models_module.initialize_models.__code__:
        frame = frame.f_back
    assert frame is not None, "spacy.load was not called from initialize_models"
    return frame


def _clear_guarded_local(observed):
    """Unset the translator name in the running initialize_models frame."""

    frame = _initialize_models_frame()
    frame_locals = frame.f_locals
    observed.append(frame_locals[GUARDED_LOCAL])
    frame_locals[GUARDED_LOCAL] = None
    if sys.version_info < (3, 13):
        # Before PEP 667, f_locals is a snapshot; write it back to the frame.
        ctypes.pythonapi.PyFrame_LocalsToFast(ctypes.py_object(frame), ctypes.c_int(0))
    assert frame.f_locals[GUARDED_LOCAL] is None


@pytest.mark.parametrize(
    ("failures", "translation_enabled", "expected"),
    [
        ((), "true", "seamless-m4t-v2"),
        (("seamless",), "true", "helsinki-nlp"),
        (("seamless", "opus-mt"), "true", "none"),
        ((), "false", "none"),
    ],
)
def test_the_name_each_load_path_sets_passes_the_guard_unchanged(
    loaders, monkeypatch, failures, translation_enabled, expected
):
    loaders.pipeline = _fake_pipeline(failures)
    monkeypatch.setenv("TRANSLATION_ENABLED", translation_enabled)
    observed = []
    loaders.spacy_hook = lambda: observed.append(_initialize_models_frame().f_locals[GUARDED_LOCAL])

    *_, name = models_module.initialize_models(CONFIG)

    assert observed == [expected]
    assert name == expected


def test_the_guard_reports_none_when_a_load_path_leaves_the_name_unset(loaders):
    observed = []
    loaders.spacy_hook = lambda: _clear_guarded_local(observed)

    fasttext_model, classifier, translator, embedder, nlp, name = models_module.initialize_models(CONFIG)

    # The fault was injected after the Seamless path had set its name.
    assert observed == ["seamless-m4t-v2"]
    assert name == "none"
    # Only the name is guarded: the loaded translator and the other models are kept.
    assert translator.name == "facebook/seamless-m4t-v2-large"
    assert nlp is loaders.nlp
    assert fasttext_model is not None
    assert classifier is not None
    assert embedder is not None
