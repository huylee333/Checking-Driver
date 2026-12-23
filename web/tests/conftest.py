"""Shared test setup.

Tests must never depend on the model weights (1.1 GB) or on the network, so the app is pointed at an empty
folder and HF_TOKEN is removed BEFORE `app` is imported (app.py downloads weights at import time).
"""
import os
import sys
import tempfile

WEB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WEB_DIR not in sys.path:
    sys.path.insert(0, WEB_DIR)

os.environ['WEIGHTS_DIR'] = os.path.join(tempfile.mkdtemp(prefix='vd_test_'), 'weights')
os.environ.pop('HF_TOKEN', None)

import pytest  # noqa: E402  (chỉ pytest: bước test hệ thống trên CI không cài numpy/torch)


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    import app as app_module
    return TestClient(app_module.app)


@pytest.fixture
def fake_model(monkeypatch):
    """Pretend the model is loaded. Only the neural network is replaced (analyze returns what summarize() would
    produce from the probabilities in `fake.p`); upload checks, queue, limits and the API run for real."""
    import numpy as np

    import app as app_module
    import inference

    class Fake:
        p = 0.9
        calls = 0

    fake = Fake()

    def analyze(self, path, progress=lambda m: None, gpu_fn=None):
        fake.calls += 1
        assert os.path.isfile(path)
        probs = {k: np.array([[1 - fake.p, 0.0, fake.p]]) for k in ('fusion', 'video', 'audio')}
        return inference.summarize([0.0], 5.0, probs, True)

    monkeypatch.setattr(inference.Detector, 'ready', property(lambda self: True))
    monkeypatch.setattr(inference.Detector, 'analyze', analyze)
    app_module.JOBS.clear()
    yield fake
    app_module.JOBS.clear()


@pytest.fixture(autouse=True)
def clean_jobs():
    import app as app_module
    yield
    app_module.JOBS.clear()
