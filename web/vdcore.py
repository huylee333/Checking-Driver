"""Lõi suy luận của mô hình Dual Swin phát hiện xô xát (video + âm thanh).

Bản rút gọn từ package `vd` của project huấn luyện (violence_detection/vd), chỉ giữ phần cần để chạy mô hình:
đọc video, cắt cửa sổ 5 giây, dựng đầu vào và mạng. Tiền xử lý GIỐNG HỆT lúc huấn luyện (test_equivalence.py
đối chiếu với bản gốc nếu máy có package `vd`).

Khác bản gốc đúng một chỗ: phổ log-mel được tính bằng torch thuần thay vì torchaudio. Lý do: torch 2.12 (bản
ZeroGPU chấp nhận) không có torchaudio tương ứng. Các buffer `window` và `fb` giữ nguyên tên để nạp được
checkpoint; giá trị lấy từ checkpoint nên kết quả không đổi.
"""
import math

import av
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

CLASS_VI = ['BÌNH THƯỜNG', 'CÃI VÃ', 'XÔ XÁT']
VIOLENCE = 2                     # chỉ số lớp XÔ XÁT

AUDIO_SR = 16000
CACHE_FPS = 8
CACHE_SHORT_SIDE = 256
WINDOW_SEC = 5.0
IMAGE_SIZE = 224
N_MELS = 128
N_TIME = 512
WIN_SAMPLES = int(WINDOW_SEC * AUDIO_SR)

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ----------------------------------------------------------------------------
# Đọc video / âm thanh (PyAV, đã kèm ffmpeg)
# ----------------------------------------------------------------------------
def probe(path):
    """Thông tin cơ bản. Ném ValueError nếu không phải video đọc được."""
    try:
        with av.open(str(path)) as c:
            if not c.streams.video:
                raise ValueError('File không có hình ảnh.')
            v = c.streams.video[0]
            if c.duration:
                duration = c.duration / av.time_base
            elif v.duration:
                duration = float(v.duration * v.time_base)
            else:
                raise ValueError('Không xác định được độ dài video.')
            return {'duration': round(float(duration), 3), 'width': v.codec_context.width,
                    'height': v.codec_context.height, 'has_audio': bool(c.streams.audio)}
    except av.error.FFmpegError as e:
        raise ValueError('Không đọc được file này như một video.') from e


def _resize_short(img, short):
    h, w = img.shape[:2]
    s = short / min(h, w)
    nw, nh = max(2, round(w * s / 2) * 2), max(2, round(h * s / 2) * 2)
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def iter_frames(path, fps=CACHE_FPS, short=CACHE_SHORT_SIDE):
    """Sinh lần lượt khung RGB uint8, lấy mẫu đều theo thời gian ở tốc độ fps."""
    next_t, t0 = 0.0, None
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        stream.thread_type = 'AUTO'
        for i, frame in enumerate(c.decode(stream)):
            t = frame.time if frame.time is not None else i / float(stream.average_rate or 30)
            if t0 is None:
                t0 = t
            t -= t0
            if t + 1e-6 < next_t:
                continue
            img = frame.to_ndarray(format='rgb24')
            rot = getattr(frame, 'rotation', 0) or 0
            if rot % 360:
                img = np.ascontiguousarray(np.rot90(img, k=(rot // 90) % 4))
            img = _resize_short(img, short)
            while next_t <= t + 1e-6:        # video fps thấp: lặp khung để trục thời gian không co lại
                yield img
                next_t += 1.0 / fps


def read_frames(path, fps=CACHE_FPS, short=CACHE_SHORT_SIDE):
    frames = list(iter_frames(path, fps, short))
    if not frames:
        raise ValueError('Không giải mã được khung hình nào.')
    return np.stack(frames)


def detect_borders(frames):
    """Tìm viền đen cố định. Trả về (top, bottom, left, right) theo tỷ lệ 0..1 của phần CÓ nội dung."""
    luma = frames[::max(1, len(frames) // 24)].astype(np.float32).mean(axis=3)

    def content_span(axes, size):
        dark = (luma.mean(axis=axes) < 10) & (np.percentile(luma, 97, axis=axes) < 28)
        lit = np.flatnonzero(~dark)
        if lit.size == 0:
            return 0, size
        return int(lit[0]), int(lit[-1]) + 1

    h, w = luma.shape[1:]
    top, bottom = content_span((0, 2), h)
    left, right = content_span((0, 1), w)
    if (bottom - top) < 0.2 * h:
        top, bottom = 0, h
    if (right - left) < 0.2 * w:
        left, right = 0, w
    top, bottom = (0 if top < 0.02 * h else top), (h if bottom > 0.98 * h else bottom)
    left, right = (0 if left < 0.02 * w else left), (w if right > 0.98 * w else right)
    return top / h, bottom / h, left / w, right / w


def apply_borders(frames, box, short=CACHE_SHORT_SIDE):
    h, w = frames.shape[1:3]
    t, b, l, r = box
    cut = frames[:, round(t * h):round(b * h), round(l * w):round(r * w)]
    return np.stack([_resize_short(f, short) for f in cut])


def read_audio(path, sr=AUDIO_SR):
    """Sóng âm mono float32 ở tần số sr. Mảng rỗng nếu video không có tiếng."""
    chunks = []
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return np.zeros(0, dtype=np.float32)
        resampler = av.AudioResampler(format='flt', layout='mono', rate=sr)
        for frame in c.decode(c.streams.audio[0]):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


def load_video(path):
    """-> (frames (T,H,W,3) uint8 ở 8 khung/giây, sóng âm int16)."""
    frames = read_frames(path, short=576)
    frames = apply_borders(frames, detect_borders(frames))
    wav = (np.clip(read_audio(path), -1, 1) * 32767).astype(np.int16)
    return frames, wav


# ----------------------------------------------------------------------------
# Cắt cửa sổ và dựng đầu vào
# ----------------------------------------------------------------------------
def window_starts(start, end, max_windows):
    """Các mốc bắt đầu cửa sổ rải đều trong [start, end]."""
    span = end - start
    if span <= WINDOW_SEC:
        return [start]
    n = min(max_windows, math.ceil(span / WINDOW_SEC - 1e-6))
    return np.linspace(start, end - WINDOW_SEC, n).tolist()


def frame_indices(t0, end, n_frames, clip_frames):
    offs = (np.arange(clip_frames) + 0.5) * WINDOW_SEC / clip_frames
    last = min(n_frames, int(end * CACHE_FPS + 0.5)) - 1
    return np.clip(((t0 + offs) * CACHE_FPS).astype(int), 0, max(0, last))


def slice_audio(wav, t0, end):
    a = int(t0 * AUDIO_SR)
    b = min(a + WIN_SAMPLES, int(end * AUDIO_SR))
    seg = wav[a:b].astype(np.float32) / 32767
    return np.pad(seg, (0, max(0, WIN_SAMPLES - len(seg))))[:WIN_SAMPLES]


def to_clip(frames):
    """List khung RGB -> tensor (3, T, 224, 224) chuẩn hoá ImageNet. Ép về hình vuông, không cắt, không đệm."""
    out = np.empty((len(frames), IMAGE_SIZE, IMAGE_SIZE, 3), np.float32)
    for i, f in enumerate(frames):
        img = cv2.resize(np.ascontiguousarray(f), (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        out[i] = img.astype(np.float32) / 255
    out = (out - MEAN) / STD
    return torch.from_numpy(out).permute(3, 0, 1, 2).contiguous()


def build_inputs(frames, wav, clip_frames, max_windows):
    """-> (starts, video (N,3,T,224,224) float32, audio (N,80000) float32, duration)."""
    duration = len(frames) / CACHE_FPS
    starts = window_starts(0.0, duration, max_windows)
    clips, auds = [], []
    for t0 in starts:
        idx = frame_indices(t0, duration, len(frames), clip_frames)
        clips.append(to_clip([frames[i] for i in idx]))
        auds.append(torch.from_numpy(slice_audio(wav, t0, duration)))
    return starts, torch.stack(clips), torch.stack(auds), duration


# ----------------------------------------------------------------------------
# Mạng
# ----------------------------------------------------------------------------
class _Spectrogram(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(400))

    def forward(self, wav):
        spec = torch.stft(wav, n_fft=1024, hop_length=160, win_length=400, window=self.window, center=True,
                          pad_mode='reflect', normalized=False, onesided=True, return_complex=True)
        return spec.abs().pow(2)


class _MelScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('fb', self._fbanks())

    @staticmethod
    def _fbanks(n_freqs=513, f_min=50.0, f_max=8000.0, n_mels=N_MELS, sr=AUDIO_SR):
        def hz2mel(f):
            return 2595.0 * math.log10(1.0 + f / 700.0)

        freqs = torch.linspace(0, sr // 2, n_freqs)
        m = torch.linspace(hz2mel(f_min), hz2mel(f_max), n_mels + 2)
        f_pts = 700.0 * (10.0 ** (m / 2595.0) - 1.0)
        diff = f_pts[1:] - f_pts[:-1]
        slopes = f_pts.unsqueeze(0) - freqs.unsqueeze(1)
        down = -slopes[:, :-2] / diff[:-1]
        up = slopes[:, 2:] / diff[1:]
        return torch.clamp(torch.minimum(down, up), min=0.0)

    def forward(self, spec):
        return torch.matmul(spec.transpose(-1, -2), self.fb).transpose(-1, -2)


class _Mel(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectrogram = _Spectrogram()
        self.mel_scale = _MelScale()

    def forward(self, wav):
        return self.mel_scale(self.spectrogram(wav))


class LogMel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel = _Mel()

    def forward(self, wav):
        with torch.autocast(wav.device.type, enabled=False):
            spec = torch.log(self.mel(wav.float()) + 1e-6)
            spec = F.interpolate(spec[:, None], size=(N_MELS, N_TIME), mode='bilinear', align_corners=False)[:, 0]
            mean = spec.mean(dim=(1, 2), keepdim=True)
            std = spec.std(dim=(1, 2), keepdim=True)
            return (spec - mean) / (std + 1e-5)


class VideoBranch(nn.Module):
    dim = 768

    def __init__(self):
        super().__init__()
        self.net = torchvision.models.video.swin3d_t(weights=None)
        self.net.head = nn.Identity()

    def forward(self, x):
        return self.net(x)


class AudioSwin2D(nn.Module):
    dim = 768

    def __init__(self):
        super().__init__()
        self.net = torchvision.models.swin_t(weights=None)
        self.net.head = nn.Identity()

    def forward(self, spec):
        return self.net(spec[:, None].expand(-1, 3, -1, -1))


class Head(nn.Module):
    def __init__(self, dim, hidden=256, drop=0.5):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(drop), nn.Linear(dim, hidden),
                                 nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, len(CLASS_VI)))

    def forward(self, x):
        return self.net(x)


class DualSwin(nn.Module):
    def __init__(self):
        super().__init__()
        self.logmel = LogMel()
        self.video = VideoBranch()
        self.audio = AudioSwin2D()
        self.video_norm = nn.LayerNorm(self.video.dim)
        self.audio_norm = nn.LayerNorm(self.audio.dim)
        self.head_video = Head(self.video.dim)
        self.head_audio = Head(self.audio.dim)
        self.head_fusion = Head(self.video.dim + self.audio.dim)

    def forward(self, video, wav):
        v = self.video(video)
        a = self.audio(self.logmel(wav))
        fused = torch.cat([self.video_norm(v), self.audio_norm(a)], dim=1)
        return {'fusion': self.head_fusion(fused), 'video': self.head_video(v), 'audio': self.head_audio(a)}


def load_checkpoint(path):
    """-> (model ở chế độ eval trên CPU, số khung hình mỗi cửa sổ). Chỉ nhận checkpoint nhánh âm thanh swin2d."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('audio') != 'swin2d':
        raise ValueError(f'{path}: nhánh âm thanh "{state.get("audio")}" không được hỗ trợ (cần swin2d).')
    model = DualSwin()
    model.load_state_dict(state['model'])
    return model.eval(), int(state['frames'])


@torch.no_grad()
def run_models(models, video, audio, device, batch=4):
    """Trung bình xác suất của các model. -> dict {fusion, video, audio}: mảng (N, 3)."""
    outs = {k: [] for k in ('fusion', 'video', 'audio')}
    for m in models:
        m.to(device)
        per = {k: [] for k in outs}
        for i in range(0, len(video), batch):
            v = video[i:i + batch].to(device)
            a = audio[i:i + batch].to(device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == 'cuda'):
                o = m(v, a)
            for k in per:
                per[k].append(o[k].float().softmax(1).cpu())
        for k in outs:
            outs[k].append(torch.cat(per[k]))
        if device != 'cpu':
            m.to('cpu')
    return {k: torch.stack(v).mean(0).numpy() for k, v in outs.items()}
