"""The built image, started with no token and no weights (exactly what CI has)."""
import json
import urllib.error
import urllib.request


def test_starts_and_reports_not_ready(start_container):
    c = start_container()
    c.wait_ready()
    s = c.get_json('/api/status')
    assert s['ready'] is False and s['models'] == 0


def test_analyze_is_refused_without_model(start_container):
    c = start_container()
    c.wait_ready()
    req = urllib.request.Request(c.url + '/api/analyze', data=b'', method='POST')
    try:
        urllib.request.urlopen(req, timeout=10)
        raise AssertionError('expected an HTTP error')
    except urllib.error.HTTPError as e:
        assert e.code in (422, 503)
        assert 'Traceback' not in e.read().decode()


def test_runs_as_normal_user_and_has_no_private_files(start_container):
    c = start_container()
    c.wait_ready()
    assert c.exec('id -u').strip() == '1000'
    assert c.exec("find / -xdev \\( -name '*.pt' -o -name '*.pth' -o -name '.env*' \\) -not -path '*/site-packages/*' "
                  "-not -path '/proc/*' 2>/dev/null; true").strip() == ''


def test_status_json_is_valid(start_container):
    c = start_container()
    c.wait_ready()
    json.dumps(c.get_json('/api/status'))
