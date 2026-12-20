"""At most MAX_PENDING requests waiting or running; the next one gets 429 right away."""
import threading

import synthetic


def test_flood_gets_429(client, fake_model, monkeypatch):
    import app as app_module
    import inference

    gate = threading.Event()

    def slow(self, path, progress=lambda m: None, gpu_fn=None):
        gate.wait(10)
        return {'duration': 5, 'windows': [], 'segments': []}

    monkeypatch.setattr(inference.Detector, 'analyze', slow)
    video = synthetic.make_video()
    codes = [client.post('/api/analyze', files={'video': ('a.mp4', video, 'video/mp4')}).status_code
             for _ in range(app_module.MAX_PENDING + 2)]
    gate.set()
    assert codes[:app_module.MAX_PENDING] == [200] * app_module.MAX_PENDING
    assert codes[app_module.MAX_PENDING:] == [429, 429]


def test_upload_slots_are_released_after_errors(client, fake_model):
    import app as app_module
    for _ in range(app_module.MAX_PENDING + 3):
        r = client.post('/api/analyze', files={'video': ('a.exe', b'x', 'application/octet-stream')})
        assert r.status_code == 400          # never 429: a rejected upload must free its slot
