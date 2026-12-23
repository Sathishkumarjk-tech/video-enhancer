# VividScale - Video Resolution Enhancer

A local web app for upscaling videos with a clean UI. It enhances resolution using OpenCV (Lanczos/bicubic) plus optional denoise and sharpening, then re-encodes the result with FFmpeg (H.264) while preserving audio.

![VividScale UI](screenshots/ui.png)

## Features
- Drag-and-drop video upload (MP4/MOV/MKV/WEBM/AVI)
- Presets: Fast 1080p, Quality 1080p, 2x Upscale, 4K Upscale
- Controls: target resolution or scale, denoise, sharpen, output quality (CRF)
- Live job progress and in-browser preview
- FastAPI backend + vanilla HTML/CSS/JS frontend

## Setup (Windows)

```powershell
cd "video-enhancer"
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn backend.main:app --reload --port 8001
```

Then open: http://127.0.0.1:8001

## Notes
- This is classical upscaling + enhancement (not a generative AI model). It runs fully offline.
- Audio is copied through when compatible; otherwise it is re-encoded to AAC.
- Larger videos / 4K upscales can take a while on CPU.

## Project structure
```
video-enhancer/
  backend/
    main.py
  frontend/
    index.html
  screenshots/
    ui.png
  uploads/
  outputs/
  requirements.txt
  run.bat
  README.md
```
