"""The network, built without weights (random init): shapes and checkpoint safety checks."""
import pytest

torch = pytest.importorskip('torch')
import vdcore  # noqa: E402


def test_logmel_shape():
    out = vdcore.LogMel()(torch.randn(2, vdcore.WIN_SAMPLES))
    assert out.shape == (2, vdcore.N_MELS, vdcore.N_TIME)
    assert torch.isfinite(out).all()


def test_dualswin_outputs():
    m = vdcore.DualSwin().eval()
    with torch.no_grad():
        o = m(torch.randn(1, 3, 16, 224, 224), torch.randn(1, vdcore.WIN_SAMPLES) * 0.1)
    assert set(o) == {'fusion', 'video', 'audio'}
    assert all(v.shape == (1, 3) for v in o.values())


def test_checkpoint_roundtrip_and_rejects_other_audio_branch(tmp_path):
    m = vdcore.DualSwin()
    good = tmp_path / 'good.pt'
    torch.save({'model': m.state_dict(), 'audio': 'swin2d', 'frames': 16, 'epoch': 1}, good)
    model, frames = vdcore.load_checkpoint(str(good))
    assert frames == 16 and not model.training
    bad = tmp_path / 'bad.pt'
    torch.save({'model': m.state_dict(), 'audio': 'ast', 'frames': 16, 'epoch': 1}, bad)
    with pytest.raises(ValueError):
        vdcore.load_checkpoint(str(bad))


def test_checkpoint_loading_refuses_pickled_code(tmp_path):
    """weights_only=True: a malicious pickle in a .pt file must not run."""
    import pickle

    class Evil:
        def __reduce__(self):
            return (exit, (1,))

    p = tmp_path / 'evil.pt'
    p.write_bytes(pickle.dumps({'model': Evil(), 'audio': 'swin2d', 'frames': 16}))
    with pytest.raises(Exception):
        vdcore.load_checkpoint(str(p))
