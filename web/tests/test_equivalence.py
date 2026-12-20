"""So lõi rút gọn (vdcore) với package gốc `vd` của project huấn luyện. Bỏ qua nếu máy không có `vd`,
checkpoint hoặc torchaudio (CI không có)."""
import os
import sys

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('torchaudio')
VD_ROOT = os.environ.get('VD_PROJECT', r'e:\Chuyên đề\DUST\violence_detection')
CKPT = os.environ.get('VD_CKPT', r'e:\Chuyên đề\DUST\vd_runs\dual_swin2d\fold0\best.pt')
if not (os.path.isdir(VD_ROOT) and os.path.isfile(CKPT)):
    pytest.skip('không có project gốc hoặc checkpoint', allow_module_level=True)
sys.path.insert(0, VD_ROOT)

import numpy as np  # noqa: E402
import vdcore  # noqa: E402


def test_logmel_same_as_torchaudio():
    from vd.model import LogMel as Ref
    wav = torch.randn(3, 80000)
    ref = Ref()
    mine = vdcore.LogMel()
    ref_state = {k: v for k, v in ref.state_dict().items()}
    mine.load_state_dict(ref_state)
    assert torch.allclose(ref(wav), mine(wav), atol=1e-4)
    # buffer tự tính phải trùng buffer của torchaudio, phòng khi checkpoint không mang theo
    assert torch.allclose(vdcore._MelScale._fbanks(), ref.mel.mel_scale.fb, atol=1e-6)


def test_full_model_same_probabilities():
    from vd.model import DualSwin as Ref
    state = torch.load(CKPT, map_location='cpu', weights_only=True)
    ref = Ref('swin2d', pretrained=False)
    ref.load_state_dict(state['model'])
    ref.eval()
    mine, frames = vdcore.load_checkpoint(CKPT)
    assert frames == state['frames']
    g = torch.Generator().manual_seed(0)
    video = torch.randn(2, 3, frames, 224, 224, generator=g)
    wav = torch.randn(2, 80000, generator=g) * 0.1
    with torch.no_grad():
        a, b = ref(video, wav), mine(video, wav)
    for k in ('fusion', 'video', 'audio'):
        assert np.allclose(a[k].numpy(), b[k].numpy(), atol=1e-3), k
