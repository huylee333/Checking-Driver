"""Thin wrappers around the docker CLI used by the system tests."""
import json
import os
import subprocess
import time
import urllib.request

IMAGE = os.environ.get('CD_IMAGE', '')


def docker(*args, check=True):
    return subprocess.run(['docker', *args], capture_output=True, text=True, check=check)


class Container:
    def __init__(self, name):
        self.name = name

    @property
    def url(self):
        out = docker('port', self.name, '7860/tcp').stdout.strip().splitlines()[0]
        return 'http://127.0.0.1:' + out.rsplit(':', 1)[1]

    def wait_ready(self, timeout=90):
        t = time.time()
        while time.time() - t < timeout:
            try:
                with urllib.request.urlopen(self.url + '/', timeout=3) as r:
                    if r.status == 200:
                        return
            except OSError:
                time.sleep(1)
        raise AssertionError('container did not answer: ' + docker('logs', self.name, check=False).stdout[-800:])

    def get_json(self, path):
        with urllib.request.urlopen(self.url + path, timeout=10) as r:
            return json.loads(r.read())

    def exec(self, cmd):
        return docker('exec', self.name, 'sh', '-c', cmd, check=False).stdout
