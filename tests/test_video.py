"""Video (M2): probing, frame decode, whole-clip rendering with audio (SPEC §5.4)."""

import subprocess

import numpy as np
import pytest

from filmsim import video
from filmsim.pipeline import Settings


def _ffmpeg(*args):
    subprocess.run([video.ffmpeg_exe(), "-v", "error", "-y", *args], check=True)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """2 s, 25 fps, 320×240 test pattern with PCM audio (like a camera MOV)."""
    d = tmp_path_factory.mktemp("video")
    p = d / "clip.mov"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
            "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", str(p))  # fmt: skip
    return p


@pytest.fixture(scope="module")
def rotated(clip):
    """The same clip flagged for 90° display rotation, like a phone held upright."""
    p = clip.with_name("rotated.mov")
    _ffmpeg("-display_rotation:v:0", "90", "-i", str(clip), "-c", "copy", str(p))
    return p


def test_probe(clip):
    info = video.probe(clip)
    assert (info.width, info.height) == (320, 240)
    assert info.rate == "25" and info.frames == 50
    assert info.audio_codec == "pcm_s16le" and info.bit_depth == 8 and not info.hdr


def test_exact_ntsc_rates():
    assert video._exact_rate(59.94) == "60000/1001"
    assert video._exact_rate(23.976) == "24000/1001"
    assert video._exact_rate(30.0) == "30"


def test_rotated_clip_is_upright(rotated):
    info = video.probe(rotated)
    assert info.rotation in (90, 270)
    assert (info.width, info.height) == (240, 320)
    assert video.read_frame(rotated, 0.5, info).shape == (320, 240, 3)


def test_frame_decode_and_thumbnail(clip):
    dec = video.decode_frame(clip, 1.0)
    assert dec.xyz.shape == (3, 240, 320) and not dec.is_raw
    assert any("Video" in n for n in dec.notes)
    assert video.thumbnail(clip).shape == (240, 320, 3)


def _streams(path):
    r = subprocess.run([video.ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    return [ln.strip() for ln in r.stderr.splitlines() if "Stream #" in ln]


@pytest.mark.parametrize("codec,vname,aname", [("h264", "h264", "aac"), ("prores", "prores", "pcm_s16le")])
def test_render_keeps_size_rate_frames_and_audio(clip, tmp_path, codec, vname, aname):
    out = video.output_path(clip, tmp_path, "cinestill800t", codec)
    seen = []
    video.render(clip, Settings(stock="cinestill800t"), out, codec=codec, progress=lambda i, n: seen.append(i))
    streams = _streams(out)
    assert any(f"Video: {vname}" in s and "320x240" in s and "25 fps" in s for s in streams)
    # MP4 can't hold PCM, so it becomes AAC; MOV keeps the original audio.
    assert any(f"Audio: {aname}" in s for s in streams)
    assert seen[-1] == 50
    frames = subprocess.run([video.ffmpeg_exe(), "-v", "error", "-i", str(out), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                            capture_output=True, check=True).stdout  # fmt: skip
    assert len(frames) == 50 * 320 * 240 * 3


def test_grain_is_fresh_every_frame(tmp_path):
    """A static scene: consecutive developed frames differ only by grain."""
    src = tmp_path / "still.mp4"
    _ffmpeg("-f", "lavfi", "-i", "color=c=0x777777:size=1280x720:rate=10", "-t", "0.3", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src))
    out = tmp_path / "still_out.mp4"
    video.render(src, Settings(stock="portra400"), out, crf=0)
    a, b = video.read_frame(out, 0.1, bits=8), video.read_frame(out, 0.2, bits=8)
    assert 0.002 < float(np.abs(a - b).mean()) < 0.05
    assert abs(float(a.mean()) - float(b.mean())) < 0.01  # no flicker


def test_cancel_removes_partial_output(clip, tmp_path):
    out = tmp_path / "cancelled.mp4"
    calls = []
    with pytest.raises(video.Cancelled):
        video.render(clip, Settings(), out, progress=lambda i, n: calls.append(i), should_cancel=lambda: len(calls) >= 5)
    assert not out.exists()


def test_gate_weave_moves_a_static_scene(tmp_path):
    src = tmp_path / "pattern.mp4"
    _ffmpeg("-f", "lavfi", "-i", "smptebars=size=640x360:rate=24", "-t", "0.5", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src))

    def frame_diffs(weave):
        out = tmp_path / f"w{weave}.mp4"
        s = Settings(stock="portra400", film_format="super8", grain="off", gate_weave=weave)
        video.render(src, s, out, grain="off", crf=0)
        frames = [video.read_frame(out, t, bits=8).astype(np.float32) for t in (0.1, 0.15, 0.2)]
        return [float(np.abs(a - b).mean()) for a, b in zip(frames, frames[1:])]

    still, moving = frame_diffs(0.0), frame_diffs(1.5)
    assert max(still) < 0.002  # a static scene stays put
    assert min(moving) > 0.005  # the frame visibly shifts every frame


def test_camera_frame_rate_keeps_duration_and_audio(clip, tmp_path):
    out = tmp_path / "s8.mp4"
    video.render(clip, Settings(stock="portra400", video_fps=18.0), out, grain="off")
    info = video.probe(out)
    src = video.probe(clip)
    assert info.fps == pytest.approx(18.0, abs=0.01)
    assert info.duration == pytest.approx(src.duration, abs=0.1)
    assert info.frames == pytest.approx(src.duration * 18.0, abs=2)
    assert info.audio_codec


def test_flicker_changes_brightness_between_frames(tmp_path):
    src = tmp_path / "grey.mp4"
    _ffmpeg("-f", "lavfi", "-i", "color=c=0x777777:size=320x180:rate=24", "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src))

    def means(flicker):
        out = tmp_path / f"f{flicker}.mp4"
        video.render(src, Settings(stock="portra400", grain="off", flicker=flicker), out, grain="off", crf=0)
        return np.array([video.read_frame(out, t, bits=8).mean() for t in np.arange(0.1, 0.9, 1 / 24)])

    steady, flick = means(0.0), means(2.0)
    assert steady.std() < 0.001
    assert flick.std() > 0.004  # about ±0.1 stop of exposure, through the film's curve


def test_editing_a_video_only_decodes_the_clip_once(clip, monkeypatch):
    """Changing a setting re-measures the clip from cached frames: no new ffmpeg decodes
    beyond the previewed frame; motion settings don't re-measure at all."""
    from filmsim.darkroom import Darkroom

    calls = []
    real = video.clip_samples
    monkeypatch.setattr(video, "clip_samples", lambda *a, **k: calls.append(1) or real(*a, **k))
    room = Darkroom()
    first = room.stats(str(clip), Settings())
    brighter = room.stats(str(clip), Settings(exposure_ev=1.0))
    moving = room.stats(str(clip), Settings(gate_weave=1.0, flicker=1.0, video_fps=18.0))
    assert len(calls) == 1
    assert brighter is not first  # re-measured for the new exposure...
    assert moving is first  # ...but motion never changes the measurements
    # And the cached measurement equals a fresh one (preview matches render).
    fresh = video.clip_stats(clip, Settings(exposure_ev=1.0))
    assert fresh.scan.exposure_gain == pytest.approx(brighter.scan.exposure_gain, rel=1e-5)
