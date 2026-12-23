from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
FRONTEND_DIR = BASE_DIR / "frontend"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

app = FastAPI(title="Video Resolution Enhancer")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job store (single-user local app)
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


def _set_job(job_id: str, **updates: Any) -> None:
    with JOBS_LOCK:
        JOBS.setdefault(job_id, {})
        JOBS[job_id].update(updates)


def _get_job(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise KeyError(job_id)
        return dict(job)


def _probe_video(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Could not open video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps else 0
    cap.release()
    return {
        "width": width,
        "height": height,
        "fps": round(float(fps), 3),
        "frame_count": frame_count,
        "duration": round(float(duration), 2),
    }


def _unsharp_mask(frame: np.ndarray, amount: float = 1.0, radius: int = 3) -> np.ndarray:
    if amount <= 0:
        return frame
    k = radius if radius % 2 == 1 else radius + 1
    k = max(3, k)
    blurred = cv2.GaussianBlur(frame, (k, k), 0)
    # Unsharp: original + amount * (original - blurred)
    sharpened = cv2.addWeighted(frame, 1.0 + amount, blurred, -amount, 0)
    return sharpened


def _enhance_frame(
    frame: np.ndarray,
    out_w: int,
    out_h: int,
    method: str,
    denoise: bool,
    sharpen: float,
) -> np.ndarray:
    interp = cv2.INTER_LANCZOS4 if method == "lanczos" else cv2.INTER_CUBIC
    up = cv2.resize(frame, (out_w, out_h), interpolation=interp)

    if denoise:
        # Light denoise to avoid plastic look / slowdowns
        up = cv2.fastNlMeansDenoisingColored(up, None, 4, 4, 5, 11)

    if sharpen > 0:
        up = _unsharp_mask(up, amount=sharpen, radius=3)

    # Gentle contrast/clarity via CLAHE on L channel
    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    merged = cv2.merge((l2, a, b))
    up = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return up


def _run_ffmpeg_mux(silent_video: Path, original_with_audio: Path, output: Path) -> None:
    """Mux enhanced (silent) video with original audio into H.264 mp4."""
    # First try: copy audio from original
    cmd = [
        FFMPEG,
        "-y",
        "-i",
        str(silent_video),
        "-i",
        str(original_with_audio),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        # Fallback: no audio / mux issue, just encode video
        cmd2 = [
            FFMPEG,
            "-y",
            "-i",
            str(silent_video),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ]
        proc2 = subprocess.run(cmd2, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc2.returncode != 0:
            raise RuntimeError(
                "FFmpeg encoding failed: " + (proc2.stderr[-1200:] if proc2.stderr else "unknown error")
            )


def _process_job(job_id: str) -> None:
    try:
        job = _get_job(job_id)
        source = Path(job["source_path"])
        scale = float(job["scale"])
        method = job["method"]
        denoise = bool(job["denoise"])
        sharpen = float(job["sharpen"])

        info = _probe_video(source)
        in_w, in_h = info["width"], info["height"]
        out_w = int(in_w * scale)
        out_h = int(in_h * scale)
        # ensure even dimensions for H.264
        out_w += out_w % 2
        out_h += out_h % 2

        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise RuntimeError("Could not open source video.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        temp_silent = OUTPUT_DIR / f"{job_id}_silent.mp4"
        final_out = OUTPUT_DIR / f"{job_id}_enhanced.mp4"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(temp_silent), fourcc, fps, (out_w, out_h))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Could not create video writer.")

        _set_job(
            job_id,
            status="processing",
            progress=0.0,
            stage="Enhancing frames",
            output_width=out_w,
            output_height=out_h,
            total_frames=total,
            processed_frames=0,
        )

        processed = 0
        t0 = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            enhanced = _enhance_frame(frame, out_w, out_h, method, denoise, sharpen)
            writer.write(enhanced)
            processed += 1
            if total > 0 and (processed % 3 == 0 or processed == total):
                elapsed = time.time() - t0
                fps_proc = processed / elapsed if elapsed > 0 else 0
                eta = (total - processed) / fps_proc if fps_proc > 0 else None
                _set_job(
                    job_id,
                    progress=round((processed / total) * 100, 2),
                    processed_frames=processed,
                    fps_processing=round(fps_proc, 2),
                    eta_seconds=round(eta, 1) if eta is not None else None,
                )

        cap.release()
        writer.release()

        _set_job(job_id, stage="Encoding output", progress=99.0)
        _run_ffmpeg_mux(temp_silent, source, final_out)

        try:
            temp_silent.unlink(missing_ok=True)
        except Exception:
            pass

        _set_job(
            job_id,
            status="completed",
            progress=100.0,
            stage="Done",
            output_path=str(final_out),
            output_filename=final_out.name,
            download_url=f"/api/download/{job_id}",
            completed_at=time.time(),
        )
    except Exception as e:
        _set_job(job_id, status="failed", error=str(e), stage="Failed")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>Frontend not found</h1>", status_code=500)
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "ffmpeg": FFMPEG}


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")
    suffix = Path(file.filename).suffix.lower() or ".mp4"
    allowed = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".wmv"}
    if suffix not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    job_id = uuid.uuid4().hex[:12]
    safe_name = f"{job_id}{suffix}"
    dest = UPLOAD_DIR / safe_name

    size = 0
    with dest.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            # 1.5 GB safety limit for local app
            if size > 1_5_00_000_000:
                f.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="File too large (limit 1.5GB).")
            f.write(chunk)

    try:
        info = _probe_video(dest)
    except Exception as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid video: {e}")

    _set_job(
        job_id,
        status="uploaded",
        stage="Uploaded",
        progress=0.0,
        source_path=str(dest),
        original_filename=file.filename,
        size_bytes=size,
        **info,
        created_at=time.time(),
    )

    return JSONResponse({"job_id": job_id, "info": info, "filename": file.filename, "size_bytes": size})


@app.post("/api/enhance")
async def enhance_video(
    job_id: str = Form(...),
    scale: float = Form(2.0),
    method: str = Form("lanczos"),
    denoise: bool = Form(False),
    sharpen: float = Form(0.6),
) -> JSONResponse:
    try:
        job = _get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found.")

    if job.get("status") == "processing":
        raise HTTPException(status_code=409, detail="Job is already processing.")

    if scale not in (1.5, 2.0, 3.0, 4.0):
        # allow arbitrary but clamp
        if scale < 1.0 or scale > 4.0:
            raise HTTPException(status_code=400, detail="Scale must be between 1.0 and 4.0.")
    if method not in ("lanczos", "bicubic"):
        raise HTTPException(status_code=400, detail="Invalid method.")
    sharpen = max(0.0, min(2.0, float(sharpen)))

    # Guard against absurd output sizes
    in_w = int(job["width"])
    in_h = int(job["height"])
    out_w = int(in_w * scale)
    out_h = int(in_h * scale)
    if out_w * out_h > 3840 * 2160 * 1.5:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Requested output {out_w}x{out_h} is too large. "
                "Choose a smaller scale for this input."
            ),
        )

    _set_job(
        job_id,
        status="queued",
        stage="Queued",
        progress=0.0,
        scale=scale,
        method=method,
        denoise=bool(denoise),
        sharpen=sharpen,
        error=None,
    )

    thread = threading.Thread(target=_process_job, args=(job_id,), daemon=True)
    thread.start()

    return JSONResponse({"ok": True, "job_id": job_id})


@app.get("/api/status/{job_id}")
def job_status(job_id: str) -> JSONResponse:
    try:
        job = _get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found.")
    # don't leak internal paths
    public = {k: v for k, v in job.items() if k not in ("source_path", "output_path")}
    return JSONResponse(public)


@app.get("/api/download/{job_id}")
def download(job_id: str) -> FileResponse:
    try:
        job = _get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Job not completed yet.")
    out = Path(job["output_path"])
    if not out.exists():
        raise HTTPException(status_code=404, detail="Output file missing.")
    stem = Path(job.get("original_filename", "video")).stem
    download_name = f"{stem}_enhanced_{job.get('output_width')}x{job.get('output_height')}.mp4"
    return FileResponse(str(out), media_type="video/mp4", filename=download_name)


# Serve frontend static assets if any are added later
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
