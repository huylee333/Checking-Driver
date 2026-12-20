"""Contract the CI docker job relies on: page served, status says "not ready" without weights."""


def test_index_served(client):
    r = client.get('/')
    assert r.status_code == 200
    assert 'Giám sát an ninh' in r.text


def test_status_without_weights(client):
    r = client.get('/api/status')
    assert r.status_code == 200
    s = r.json()
    assert s['ready'] is False and s['models'] == 0
    assert s['limits']['video_mb'] == 100 and s['limits']['max_seconds'] == 300
    assert '"ready":false' in r.text.replace(' ', '')


def test_docs_endpoints_are_off(client):
    for path in ('/docs', '/redoc', '/openapi.json'):
        assert client.get(path).status_code == 404


def test_analyze_without_model_is_503(client):
    r = client.post('/api/analyze', files={'video': ('a.mp4', b'x', 'video/mp4')})
    assert r.status_code == 503


def test_camera_photos_are_served_with_credits(client):
    for i in range(1, 7):
        r = client.get(f'/cam/cam{i}.jpg')
        assert r.status_code == 200 and r.headers['content-type'] == 'image/jpeg'
    assert 'Wikimedia' in client.get('/cam/CREDITS.md').text


def test_only_camera_folder_is_public(client):
    for path in ('/cam/../app.py', '/cam/%2e%2e/app.py', '/static/index.html', '/static/cam/cam1.jpg'):
        assert client.get(path).status_code == 404
