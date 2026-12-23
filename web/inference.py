"""Phát hiện xô xát trong một video: nạp 5 model, chạy theo từng cửa sổ 5 giây, gộp thành các đoạn nghi ngờ (>= WATCH) và báo động (>= ALARM)."""
import os
import time

import numpy as np

import vdcore

ALARM = 0.5                 # P(xô xát) từ mức này trở lên thì cửa sổ bị báo động (đặt tay, chưa hiệu chỉnh)
WATCH = 0.2                 # từ mức này trở lên thì cửa sổ được ghi nhận là 'nghi ngờ' (chưa báo động) để nhân viên tự xem
LEVELS = [(0.85, 'RẤT CAO'), (0.65, 'CAO'), (ALARM, 'TRUNG BÌNH'), (WATCH, 'THẤP')]
MIN_DURATION_SEC = 1.0
MAX_DURATION_SEC = 300.0    # đọc hết khung hình vào RAM nên phải giới hạn
MAX_WINDOWS_GPU = 60
MAX_WINDOWS_CPU = 8         # CPU chậm: chỉ lấy 8 cửa sổ rải đều
CKPT_NAMES = [f'fold{k}.pt' for k in range(5)]


class InputError(ValueError):
    """Lỗi do người dùng (file sai/hỏng), hiện nguyên văn cho họ."""


def level_of(p):
    for thr, name in LEVELS:
        if p >= thr:
            return name
    return None


def summarize(starts, duration, probs, has_audio, alarm=ALARM, watch=WATCH):
    """probs: dict fusion/video/audio -> mảng (N,3). Trả về dict kết quả gửi cho giao diện."""
    fusion, video, audio = (np.asarray(probs[k]) for k in ('fusion', 'video', 'audio'))
    windows = []
    for i, t0 in enumerate(starts):
        windows.append({
            't0': round(float(t0), 2), 't1': round(min(float(t0) + vdcore.WINDOW_SEC, duration), 2),
            'p': round(float(fusion[i, vdcore.VIOLENCE]), 3),
            'video': round(float(video[i, vdcore.VIOLENCE]), 3),
            'audio': round(float(audio[i, vdcore.VIOLENCE]), 3),
            'probs': [round(float(x), 3) for x in fusion[i]],
        })
    segments = []
    for w in windows:
        if w['p'] < watch:
            continue
        if segments and w['t0'] <= segments[-1]['end'] + 1e-6:
            s = segments[-1]
            s['end'] = max(s['end'], w['t1'])
            if w['p'] > s['peak']:
                s.update(peak=w['p'], video=w['video'], audio=w['audio'])
        else:
            segments.append({'start': w['t0'], 'end': w['t1'], 'peak': w['p'], 'video': w['video'],
                             'audio': w['audio']})
    for s in segments:
        s['level'] = level_of(s['peak'])
    warnings = []
    if not has_audio:
        warnings.append('Video không có âm thanh. Nhánh âm thanh không có tín hiệu nên kết luận kém tin cậy hơn.')
    peak = max((w['p'] for w in windows), default=0.0)
    return {'duration': round(float(duration), 2), 'has_audio': has_audio, 'alarm': alarm,
            'windows': windows, 'segments': segments, 'peak': round(peak, 3), 'level': level_of(peak),
            'watch': watch, 'violence': peak >= alarm, 'warnings': warnings}


class Detector:
    def __init__(self, weights_dir, files=CKPT_NAMES):
        self.models, self.error, self.clip_frames = [], None, None
        found = [os.path.join(weights_dir, f) for f in files if os.path.isfile(os.path.join(weights_dir, f))]
        if not found:
            self.error = 'Chưa có file model (cần HF_TOKEN để tải từ Hugging Face).'
            return
        try:
            for p in found:
                m, frames = vdcore.load_checkpoint(p)
                self.models.append(m)
                self.clip_frames = frames
        except Exception as e:  # file hỏng/không đúng: báo gọn cho người dùng, chi tiết ra log
            print(f'[model] không nạp được {p}: {e!r}')
            self.models, self.error = [], 'File model bị hỏng hoặc không đúng định dạng.'

    @property
    def ready(self):
        return bool(self.models)

    def status(self):
        return {'ready': self.ready, 'models': len(self.models), 'error': self.error,
                'limits': {'max_seconds': int(MAX_DURATION_SEC)}}

    def check_video(self, path):
        """Kiểm tra nhanh trước khi xếp hàng. Ném InputError."""
        try:
            info = vdcore.probe(path)
        except ValueError as e:
            raise InputError(str(e))
        if info['duration'] < MIN_DURATION_SEC:
            raise InputError('Video quá ngắn (dưới 1 giây).')
        if info['duration'] > MAX_DURATION_SEC:
            raise InputError(f'Video dài {info["duration"]:.0f} giây. Bản thử nghiệm chỉ nhận tối đa '
                             f'{int(MAX_DURATION_SEC)} giây, hãy cắt ngắn lại.')
        return info

    def analyze(self, path, progress=lambda m: None, gpu_fn=None):
        if not self.ready:
            raise InputError('Hệ thống chưa có model.')
        progress('Đang đọc video…')
        try:
            frames, wav = vdcore.load_video(path)
        except (ValueError, OSError) as e:
            raise InputError(str(e) or 'Không đọc được video.')
        except Exception as e:
            raise InputError('Không giải mã được video này.') from e
        has_audio = bool(wav.size and np.abs(wav).max() > 0)
        progress('Đang cắt thành các đoạn 5 giây…')
        starts, video, audio, duration = vdcore.build_inputs(
            frames, wav, self.clip_frames, MAX_WINDOWS_GPU if gpu_fn else MAX_WINDOWS_CPU)
        del frames
        probs, device = None, 'cpu'
        if gpu_fn is not None:
            progress('AI đang phân tích (GPU)…')
            try:
                probs, device = gpu_fn(video, audio), 'cuda'
            except Exception as e:  # hết hạn mức GPU hoặc lỗi GPU: chuyển sang CPU với ít cửa sổ hơn
                print(f'[gpu] lỗi, chuyển sang CPU: {e!r}')
        if probs is None:
            if len(starts) > MAX_WINDOWS_CPU:
                keep = sorted(set(np.linspace(0, len(starts) - 1, MAX_WINDOWS_CPU).round().astype(int)))
                starts = [starts[i] for i in keep]
                video, audio = video[keep], audio[keep]
            progress('AI đang phân tích (CPU, chậm hơn)…')
            t = time.time()
            probs = vdcore.run_models(self.models, video, audio, 'cpu')
            print(f'[cpu] {len(starts)} cửa sổ × {len(self.models)} model: {time.time() - t:.1f}s')
        out = summarize(starts, duration, probs, has_audio)
        out.update(models=len(self.models), device=device,
                   sampled=len(starts) < max(1, int(np.ceil(duration / vdcore.WINDOW_SEC - 1e-6))))
        return out
