"""Upload, queue and job lifecycle with a fake model but real validation."""
import time

import synthetic


def wait(client, jid, timeout=20):
    t = time.time()
    while time.time() - t < timeout:
        s = client.get(f'/api/job/{jid}').json()
        if s['status'] in ('done', 'error'):
            return s
        time.sleep(0.05)
    raise AssertionError('job did not finish')


def test_valid_upload_runs_and_returns_segments(client, fake_model):
    r = client.post('/api/analyze', files={'video': ('cam.mp4', synthetic.make_video(), 'video/mp4')})
    assert r.status_code == 200
    s = wait(client, r.json()['job_id'])
    assert s['status'] == 'done'
    assert s['result']['segments'][0]['level'] == 'RẤT CAO'
    assert fake_model.calls == 1


def test_video_is_deleted_after_analysis(client, fake_model):
    import os

    import app as app_module
    r = client.post('/api/analyze', files={'video': ('cam.mp4', synthetic.make_video(), 'video/mp4')})
    jid = r.json()['job_id']
    path = app_module.JOBS[jid]['path']
    wait(client, jid)
    time.sleep(0.2)
    assert not os.path.exists(path)


def test_wrong_extension_is_400(client, fake_model):
    r = client.post('/api/analyze', files={'video': ('evil.exe', b'MZ', 'application/octet-stream')})
    assert r.status_code == 400 and 'không được hỗ trợ' in r.json()['detail']


def test_empty_file_is_400(client, fake_model):
    r = client.post('/api/analyze', files={'video': ('a.mp4', b'', 'video/mp4')})
    assert r.status_code == 400


def test_not_a_video_is_400(client, fake_model):
    r = client.post('/api/analyze', files={'video': ('a.mp4', b'this is plain text, not a video' * 50, 'video/mp4')})
    assert r.status_code == 400


def test_too_long_video_is_400(client, fake_model, monkeypatch):
    import inference
    monkeypatch.setattr(inference, 'MAX_DURATION_SEC', 1.0)
    r = client.post('/api/analyze', files={'video': ('a.mp4', synthetic.make_video(seconds=3), 'video/mp4')})
    assert r.status_code == 400 and 'tối đa' in r.json()['detail']


def test_declared_size_over_limit_is_413(client, fake_model):
    r = client.post('/api/analyze', files={'video': ('a.mp4', b'x', 'video/mp4')},
                    headers={'content-length': str(500 * 1024 * 1024)})
    assert r.status_code == 413


def test_streamed_size_over_limit_is_413(client, fake_model, monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, 'VIDEO_MAX_MB', 0.001)
    r = client.post('/api/analyze', files={'video': ('a.mp4', b'x' * 5000, 'video/mp4')})
    assert r.status_code == 413


def test_unknown_job_is_404(client):
    assert client.get('/api/job/nope').status_code == 404


def test_failure_inside_the_model_is_reported_generically(client, fake_model, monkeypatch):
    import inference

    def boom(self, path, progress=None, gpu_fn=None):
        raise RuntimeError('secret internal path /home/user/x')

    monkeypatch.setattr(inference.Detector, 'analyze', boom)
    r = client.post('/api/analyze', files={'video': ('a.mp4', synthetic.make_video(), 'video/mp4')})
    s = wait(client, r.json()['job_id'])
    assert s['status'] == 'error' and 'secret' not in s['error'] and '/home' not in s['error']
