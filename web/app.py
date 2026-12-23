"""
Giám sát an ninh bằng AI: phát hiện xô xát trong video camera (Dual Swin: hình ảnh + âm thanh).

Chạy trên máy:   python app.py              (mở http://localhost:7860)
Deploy:          Hugging Face Spaces (SDK Gradio, ZeroGPU), xem README.md

  POST /api/analyze  (multipart: video) -> kiểm tra file ngay, hợp lệ thì xếp hàng, trả job_id
  GET  /api/job/{id} -> trạng thái, vị trí hàng đợi, kết quả
  GET  /api/status   -> model đã sẵn sàng chưa
Video chỉ nằm trong thư mục tạm lúc phân tích, xong là xoá. Máy chủ không có đường nào trả video về.
Mỗi lúc chỉ xử lý 1 video (1 luồng worker), tối đa MAX_PENDING yêu cầu đang chờ.
"""
import os

# Trên Space ZeroGPU, `spaces` phải được import trước mọi thứ có thể khởi tạo CUDA.
try:
    import spaces
except ImportError:
    spaces = None

import queue
import shutil
import tempfile
import threading
import time
import uuid

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import vdcore
from inference import CKPT_NAMES, Detector, InputError

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.environ.get('WEIGHTS_DIR', os.path.join(HERE, 'weights'))
# Model nằm ở model repo PRIVATE (Space chỉ chứa code, và không chứa nổi 1,1 GB)
# (dùng chung kho với model lái xe cũ để token HF_TOKEN sẵn có đọc được; checkpoint nằm ở thư mục con violence/)
WEIGHTS_REPO = os.environ.get('WEIGHTS_REPO', 'huy-le/checking-driver-weights')
WEIGHTS_SUBDIR = os.environ.get('WEIGHTS_SUBDIR', 'violence')
CKPT_DIR = os.path.join(WEIGHTS_DIR, WEIGHTS_SUBDIR)

VIDEO_MAX_MB = 100
VIDEO_EXT = {'.mp4', '.mov', '.m4v', '.mkv', '.avi', '.webm'}
MAX_PENDING = 4          # số yêu cầu tối đa đang chờ + đang chạy
JOB_TTL_SEC = 1800       # kết quả giữ trong 30 phút
TOTAL_MAX_BYTES = (VIDEO_MAX_MB + 1) * 1024 * 1024

# Việc ghi video xuống đĩa xảy ra TRƯỚC khi vào hàng đợi, nên cần chặn số yêu cầu đang tải lên cùng lúc
# (nếu không, gửi hàng loạt file gần giới hạn có thể làm đầy đĩa/RAM). Semaphore không chờ: hết chỗ là 429 ngay.
UPLOAD_SLOTS = threading.Semaphore(MAX_PENDING)


def _fetch_weights():
    """Tải model từ model repo private nếu thiếu (cần secret HF_TOKEN). Lỗi thì web vẫn chạy, báo "chưa có model"."""
    if any(os.path.isfile(os.path.join(CKPT_DIR, f)) for f in CKPT_NAMES):
        return
    token = os.environ.get('HF_TOKEN')
    if not token:
        print('[weights] thiếu file model và không có HF_TOKEN để tải')
        return
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=WEIGHTS_REPO, repo_type='model', local_dir=WEIGHTS_DIR, token=token,
                          allow_patterns=[f'{WEIGHTS_SUBDIR}/{n}' for n in CKPT_NAMES])
    except Exception as e:
        print(f'[weights] không tải được model: {type(e).__name__}')


_fetch_weights()
app = FastAPI(title='Giám sát an ninh bằng AI', docs_url=None, redoc_url=None, openapi_url=None)
detector = Detector(CKPT_DIR)

# ZeroGPU: chạy mạng trên GPU. Space ZeroGPU cũng bắt buộc có ít nhất 1 hàm @spaces.GPU.
GPU_FN = None
if spaces is not None:
    @spaces.GPU(duration=150)
    def _gpu_run(video, audio):
        return vdcore.run_models(detector.models, video, audio, 'cuda')

    if detector.ready:
        GPU_FN = _gpu_run

# ----------------------------------------------------------------------------
# Hàng đợi xử lý
# ----------------------------------------------------------------------------
JOBS = {}
LOCK = threading.Lock()
QUEUE = queue.Queue()


def _cleanup():
    now = time.time()
    with LOCK:
        for jid in [j for j, v in JOBS.items() if v['status'] in ('done', 'error') and now - v['created'] > JOB_TTL_SEC]:
            JOBS.pop(jid, None)


def _worker():
    while True:
        jid = QUEUE.get()
        job = JOBS.get(jid)
        if job is None:
            continue
        job['status'] = 'running'
        try:
            job['result'] = detector.analyze(job['path'], progress=lambda m: job.__setitem__('progress', m),
                                             gpu_fn=GPU_FN)
            job['status'], job['progress'] = 'done', 'Xong'
        except InputError as e:
            job.update(status='error', error=str(e))
        except Exception as e:  # lỗi bất ngờ: báo chung, ghi chi tiết ra log của máy chủ
            print(f'[job {jid}] lỗi: {e!r}')
            job.update(status='error', error='Có lỗi khi phân tích video này. Hãy thử lại hoặc chọn video khác.')
        finally:
            shutil.rmtree(job.pop('tmp', ''), ignore_errors=True)   # xoá video ngay khi xong
            job['created'] = time.time()
            QUEUE.task_done()


threading.Thread(target=_worker, daemon=True).start()


def _submit(path, tmp):
    _cleanup()
    with LOCK:
        pending = sum(1 for v in JOBS.values() if v['status'] in ('queued', 'running'))
        if pending >= MAX_PENDING:
            raise HTTPException(429, 'Hệ thống đang bận phân tích các video khác. Vui lòng thử lại sau vài phút.')
        jid = uuid.uuid4().hex
        JOBS[jid] = dict(status='queued', progress='Đang chờ đến lượt…', created=time.time(), path=path, tmp=tmp)
    QUEUE.put(jid)
    return {'job_id': jid}


# ----------------------------------------------------------------------------
# Giới hạn dung lượng
# ----------------------------------------------------------------------------
@app.middleware('http')
async def limit_body(request: Request, call_next):
    if request.method == 'POST':
        cl = request.headers.get('content-length')
        if cl and cl.isdigit() and int(cl) > TOTAL_MAX_BYTES:
            return JSONResponse(status_code=413, content={
                'detail': f'Video quá lớn. Giới hạn {VIDEO_MAX_MB} MB.'})
    return await call_next(request)


async def _save_video(f, folder):
    ext = os.path.splitext(f.filename or '')[1].lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, f'Định dạng "{ext or "không rõ"}" không được hỗ trợ. Hãy chọn video .mp4.')
    path = os.path.join(folder, 'video' + ext)     # tên do máy chủ đặt: không dùng tên file của người dùng
    size = 0
    with open(path, 'wb') as out:
        while chunk := await f.read(1 << 20):
            size += len(chunk)
            if size > VIDEO_MAX_MB * 1024 * 1024:
                raise HTTPException(413, f'Video quá lớn (tối đa {VIDEO_MAX_MB} MB).')
            out.write(chunk)
    if size == 0:
        raise HTTPException(400, 'Video trống.')
    return path


# ----------------------------------------------------------------------------
# API
# ----------------------------------------------------------------------------
# Chỉ thư mục ảnh camera mô phỏng được phục vụ công khai (không phải cả static/)
app.mount('/cam', StaticFiles(directory=os.path.join(HERE, 'static', 'cam')), name='cam')


@app.get('/')
def index():
    return FileResponse(os.path.join(HERE, 'static', 'index.html'), headers={'Cache-Control': 'no-cache'})


@app.get('/favicon.ico', include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get('/api/status')
def status():
    s = detector.status()
    s.update(gpu=GPU_FN is not None, limits=dict(s['limits'], video_mb=VIDEO_MAX_MB))
    return s


@app.post('/api/analyze')
async def analyze(video: UploadFile = File(...)):
    if not detector.ready:
        raise HTTPException(503, 'Hệ thống chưa có model. ' + (detector.error or ''))
    if not UPLOAD_SLOTS.acquire(blocking=False):
        raise HTTPException(429, 'Hệ thống đang bận phân tích các video khác. Vui lòng thử lại sau vài phút.')
    tmp = tempfile.mkdtemp(prefix='vd_')
    try:
        path = await _save_video(video, tmp)
        try:
            await run_in_threadpool(detector.check_video, path)
        except InputError as e:
            raise HTTPException(400, str(e))
        return _submit(path, tmp)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    finally:
        UPLOAD_SLOTS.release()


@app.get('/api/job/{jid}')
def job_status(jid: str):
    job = JOBS.get(jid)
    if job is None:
        raise HTTPException(404, 'Không tìm thấy yêu cầu phân tích (có thể đã hết hạn). Hãy phân tích lại.')
    out = dict(status=job['status'], progress=job.get('progress', ''))
    if job['status'] == 'queued':
        with LOCK:
            out['queue_position'] = sum(1 for v in JOBS.values()
                                        if v['status'] in ('queued', 'running') and v['created'] < job['created'])
    elif job['status'] == 'done':
        out['result'] = job['result']
    elif job['status'] == 'error':
        out['error'] = job.get('error')
    return out


if __name__ == '__main__':
    # Space SDK Gradio khởi động bằng `python app.py` và chờ web ở cổng 7860.
    import uvicorn

    # ZeroGPU chỉ "báo cáo khởi động" bên trong gr.Blocks.launch(); web này không gọi launch()
    # nên gọi trực tiếp bước khởi động của spaces trước khi chạy uvicorn.
    if spaces is not None:
        try:
            import spaces.zero as _zero
            if hasattr(_zero, 'startup'):
                _zero.startup()
        except ImportError:
            pass

    uvicorn.run(app, host='0.0.0.0', port=int(os.environ.get('PORT', 7860)))
