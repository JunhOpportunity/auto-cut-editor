"""Read sampled frames from FFmpeg with a bounded memory footprint."""

import json
import struct
import subprocess
from contextlib import contextmanager, suppress
from pathlib import Path

from config import FRAME_WIDTH


def video_duration(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=duration:format=duration", "-of", "json", str(path.resolve())],
        capture_output=True, text=True, check=True,
    )
    metadata = json.loads(result.stdout)
    streams = metadata.get("streams", [])
    if not streams:
        raise ValueError("동영상 스트림을 찾을 수 없습니다.")
    duration = streams[0].get("duration")
    if duration in (None, "N/A"):
        duration = metadata.get("format", {}).get("duration")
    if duration in (None, "N/A") or float(duration) <= 0:
        raise ValueError("영상 길이를 확인할 수 없습니다.")
    return float(duration)


@contextmanager
def frames(path: Path, fps: float, start: float, end: float, *, raw_crop=None):
    filters = f"fps={fps}:start_time=0"
    if raw_crop is None:
        filters += f",scale=w='min(iw,{FRAME_WIDTH})':h=-1"
        pixel_format, codec, muxer = "bgr24", "bmp", "image2pipe"
        raw_size = None
    else:
        x, y, width, height = raw_crop
        filters += f",scale=1920:1080,crop={width}:{height}:{x}:{y}"
        pixel_format, codec, muxer = "rgb24", "rawvideo", "rawvideo"
        raw_size = width * height * 3
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-ss", str(start),
        "-i", str(path.resolve()), "-t", str(end - start), "-map", "0:v:0",
        "-vf", filters, "-pix_fmt", pixel_format, "-c:v", codec, "-threads", "1",
        "-f", muxer, "pipe:1",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            yield _read_frames(process, fps, start, end, raw_size)
        finally:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    process.terminate()


def _read_bmp(stream):
    while header := stream.read(14):
        if len(header) != 14 or header[:2] != b"BM":
            raise ValueError("FFmpeg 프레임 헤더가 손상되었습니다.")
        size = struct.unpack_from("<I", header, 2)[0]
        if size < 54 or size > 100_000_000:
            raise ValueError("FFmpeg 프레임 크기가 올바르지 않습니다.")
        body = stream.read(size - 14)
        if len(body) != size - 14:
            raise ValueError("FFmpeg 프레임을 끝까지 읽지 못했습니다.")
        yield header + body


def _read_raw(stream, size):
    while frame := stream.read(size):
        if len(frame) != size:
            raise ValueError("FFmpeg RGB 프레임을 끝까지 읽지 못했습니다.")
        yield frame


def _read_frames(process, fps, start, end, raw_size):
    images = _read_raw(process.stdout, raw_size) if raw_size else _read_bmp(process.stdout)
    count = 0
    for index, image in enumerate(images):
        time = start + index / fps
        if time < end:
            yield time, image
        count += 1
    if process.wait():
        raise ValueError("FFmpeg가 영상을 읽는 중 오류가 발생했습니다.")
    if count == 0:
        raise ValueError("선택한 범위에서 샘플 프레임을 읽지 못했습니다.")
