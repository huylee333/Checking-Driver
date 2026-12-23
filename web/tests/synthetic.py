"""Tiny synthetic videos for tests (no real footage in the repo)."""
import io
import os
import tempfile

import av
import numpy as np


def make_video(seconds=2, fps=8, size=64, audio=False):
    """Returns the bytes of a small .mp4 with moving noise (and optionally a tone)."""
    path = os.path.join(tempfile.mkdtemp(prefix='vd_syn_'), 'v.mp4')
    with av.open(path, 'w') as c:
        v = c.add_stream('mpeg4', rate=fps)
        v.width = v.height = size
        v.pix_fmt = 'yuv420p'
        a = None
        if audio:
            a = c.add_stream('aac', rate=16000)
            a.layout = 'mono'
        rng = np.random.default_rng(0)
        for _ in range(seconds * fps):
            fr = av.VideoFrame.from_ndarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8), format='rgb24')
            for p in v.encode(fr):
                c.mux(p)
        for p in v.encode():
            c.mux(p)
        if a is not None:
            t = np.sin(np.arange(16000 * seconds) * 0.05).astype(np.float32)
            fr = av.AudioFrame.from_ndarray(t.reshape(1, -1), format='flt', layout='mono')
            fr.sample_rate = 16000
            for p in a.encode(fr):
                c.mux(p)
            for p in a.encode():
                c.mux(p)
    with open(path, 'rb') as f:
        return io.BytesIO(f.read()).getvalue()
