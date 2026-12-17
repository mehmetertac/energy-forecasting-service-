"""Record Streamlit dashboard demo (Playwright video + ffmpeg GIF)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_MP4 = ROOT / "docs" / "_rec_forecast.mp4"
OUT_GIF = ROOT / "docs" / "dashboard.gif"
OUT_PNG = ROOT / "docs" / "dashboard.png"
URL = "http://127.0.0.1:8501"


def _require_playwright():
    try:
        from playwright.sync_api import sync_playwright  # noqa: PLC0415
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "playwright", "-q"])
        subprocess.check_call([sys.executable, "-m", "playwright", "install", "chromium"])
        from playwright.sync_api import sync_playwright  # noqa: PLC0415
    return sync_playwright


def _scrub_slider(page, passes: int = 2) -> None:
    slider = page.locator('[data-testid="stSlider"] input[type="range"]').first
    if slider.count() == 0:
        slider = page.get_by_role("slider").first
    box = slider.bounding_box()
    if not box:
        raise RuntimeError("Could not locate horizon slider")
    y = box["y"] + box["height"] / 2
    xs = [box["x"] + box["width"] * t for t in [i / 14 for i in range(15)]]
    for _ in range(passes):
        for x in xs:
            page.mouse.click(x, y)
            page.wait_for_timeout(1200)
        for x in reversed(xs):
            page.mouse.click(x, y)
            page.wait_for_timeout(1200)


def capture() -> None:
    sync_playwright = _require_playwright()
    video_dir = ROOT / "docs" / "_video"
    if video_dir.exists():
        shutil.rmtree(video_dir)
    video_dir.mkdir(parents=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1400, "height": 900},
            record_video_dir=str(video_dir),
            record_video_size={"width": 1400, "height": 900},
        )
        page = context.new_page()
        page.goto(URL, wait_until="networkidle", timeout=120_000)
        page.wait_for_timeout(2500)
        _scrub_slider(page, passes=2)
        page.wait_for_timeout(800)
        page.screenshot(path=str(OUT_PNG), full_page=False)
        context.close()
        browser.close()

    webm = next(video_dir.glob("*.webm"))
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(webm), "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p", str(OUT_MP4)]
    )


def mp4_to_gif() -> None:
    script = ROOT / "scripts" / "mp4_to_gif.ps1"
    subprocess.check_call(
        [
            "powershell",
            "-NoProfile",
            "-File",
            str(script),
            "-InputMp4",
            str(OUT_MP4),
            "-OutputGif",
            str(OUT_GIF),
            "-Fps",
            "12",
        ],
    )


def main() -> int:
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not on PATH", file=sys.stderr)
        return 1
    capture()
    mp4_to_gif()
    print(f"wrote {OUT_MP4} ({OUT_MP4.stat().st_size} bytes), {OUT_GIF} ({OUT_GIF.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
