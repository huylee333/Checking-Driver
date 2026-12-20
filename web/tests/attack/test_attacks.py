"""Hostile input: path traversal, XSS, information leaks, decompression-style abuse."""
import os

import synthetic


def test_filename_traversal_never_leaves_temp_dir(client, fake_model):
    import app as app_module
    r = client.post('/api/analyze', files={'video': ('../../../../evil.mp4', synthetic.make_video(), 'video/mp4')})
    assert r.status_code == 200
    path = app_module.JOBS[r.json()['job_id']]['path']
    assert os.path.basename(path).startswith('video.') and '..' not in path


def test_user_filename_is_never_reflected(client, fake_model):
    name = '<script>alert(1)</script>.mp4'
    r = client.post('/api/analyze', files={'video': (name, synthetic.make_video(), 'video/mp4')})
    assert '<script>' not in r.text
    bad = client.post('/api/analyze', files={'video': ('<script>x</script>.exe', b'x', 'application/octet-stream')})
    assert '<script>' not in bad.text


def test_page_escapes_user_text():
    """The only user-controlled strings in the page are file names; every innerHTML use must go through esc()."""
    html = open(os.path.join(os.path.dirname(__file__), '..', '..', 'static', 'index.html'), encoding='utf-8').read()
    assert 'const esc =' in html
    assert 'esc(cn)' in html and 'esc(a)' in html           # camera name and labels in the side panel
    # names shown on tiles/cards/titles are assigned with textContent, not innerHTML
    assert "nm.textContent = 'CAM '" in html and "t.textContent = (inc.state" in html


def test_error_messages_do_not_leak_paths_or_stack(client, fake_model):
    for body, name in [(b'garbage' * 100, 'a.mp4'), (b'', 'a.mp4'), (b'x', 'a.exe')]:
        r = client.post('/api/analyze', files={'video': (name, body, 'video/mp4')})
        text = r.json()['detail']
        assert 'Traceback' not in text and '/tmp' not in text and 'site-packages' not in text and '\\' not in text


def test_no_route_serves_uploaded_video_back(client, fake_model):
    r = client.post('/api/analyze', files={'video': ('a.mp4', synthetic.make_video(), 'video/mp4')})
    jid = r.json()['job_id']
    for path in (f'/video/{jid}', f'/api/video/{jid}', f'/uploads/{jid}', '/weights/fold0.pt', '/static/../app.py'):
        assert client.get(path).status_code in (404, 405)


def test_head_and_method_abuse(client):
    assert client.get('/api/analyze').status_code == 405
    assert client.put('/api/status').status_code == 405


def test_truncated_video_does_not_crash_the_server(client, fake_model):
    data = synthetic.make_video()
    r = client.post('/api/analyze', files={'video': ('a.mp4', data[:len(data) // 3], 'video/mp4')})
    assert r.status_code in (200, 400)
    assert client.get('/api/status').status_code == 200
