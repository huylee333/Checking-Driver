"""Weights are fetched from the private Hugging Face repo at start-up; here the download is faked."""
import os
import sys
import types


def test_downloads_only_checkpoint_files_with_token(tmp_path, monkeypatch):
    import app as app_module
    calls = {}

    def snapshot_download(**kw):
        calls.update(kw)

    monkeypatch.setitem(sys.modules, 'huggingface_hub', types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setattr(app_module, 'CKPT_DIR', str(tmp_path / 'w' / 'violence'))
    monkeypatch.setenv('HF_TOKEN', 'hf_fake')
    app_module._fetch_weights()
    assert calls['repo_type'] == 'model' and calls['token'] == 'hf_fake'
    assert calls['allow_patterns'] == [f'violence/{n}' for n in app_module.CKPT_NAMES]


def test_no_token_means_no_network(tmp_path, monkeypatch):
    import app as app_module

    def fail(**kw):
        raise AssertionError('must not download without a token')

    monkeypatch.setitem(sys.modules, 'huggingface_hub', types.SimpleNamespace(snapshot_download=fail))
    monkeypatch.setattr(app_module, 'CKPT_DIR', str(tmp_path / 'w' / 'violence'))
    monkeypatch.delenv('HF_TOKEN', raising=False)
    app_module._fetch_weights()


def test_download_error_does_not_crash_and_does_not_print_token(tmp_path, monkeypatch, capsys):
    import app as app_module

    def fail(**kw):
        raise OSError('401 for token hf_fake')

    monkeypatch.setitem(sys.modules, 'huggingface_hub', types.SimpleNamespace(snapshot_download=fail))
    monkeypatch.setattr(app_module, 'CKPT_DIR', str(tmp_path / 'w' / 'violence'))
    monkeypatch.setenv('HF_TOKEN', 'hf_fake')
    app_module._fetch_weights()
    assert 'hf_fake' not in capsys.readouterr().out


def test_existing_weights_skip_download(tmp_path, monkeypatch):
    import app as app_module
    (tmp_path / 'fold0.pt').write_bytes(b'x')

    def fail(**kw):
        raise AssertionError('already there')

    monkeypatch.setitem(sys.modules, 'huggingface_hub', types.SimpleNamespace(snapshot_download=fail))
    monkeypatch.setattr(app_module, 'CKPT_DIR', str(tmp_path))
    monkeypatch.setenv('HF_TOKEN', 'hf_fake')
    app_module._fetch_weights()
    assert os.path.isfile(tmp_path / 'fold0.pt')


def test_corrupt_checkpoint_gives_not_ready_and_generic_error(tmp_path):
    import inference
    (tmp_path / 'fold0.pt').write_bytes(b'not a checkpoint')
    d = inference.Detector(str(tmp_path))
    assert d.ready is False and 'hỏng' in d.error and str(tmp_path) not in d.error
