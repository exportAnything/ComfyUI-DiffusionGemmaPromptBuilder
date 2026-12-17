"""Inspect the exact queue history and decode its delivered media."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from urllib.request import urlopen

import av
import numpy as np
from PIL import Image, ImageDraw
import soundfile as sf
from scipy.signal import resample_poly


APP = Path(__file__).resolve().parents[3]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def references(value):
    if isinstance(value, dict):
        if "filename" in value and "type" in value:
            yield value
        else:
            for child in value.values():
                yield from references(child)
    elif isinstance(value, list):
        for child in value:
            yield from references(child)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt_id")
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    parser.add_argument("--replay-source-prompt-id", help="Identify the original DiffusionGemma run when validating saved-input replay media")
    args = parser.parse_args()
    destination = args.output_directory
    with urlopen(f"{args.comfy_url}/history/{args.prompt_id}", timeout=30) as response:
        history = json.load(response)[args.prompt_id]
    (destination / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    files = []
    for node_id, result in history.get("outputs", {}).items():
        for ref in references(result):
            path = APP / ref["type"] / ref.get("subfolder", "") / ref["filename"]
            files.append((node_id, path))
    videos = [path for _, path in files if path.suffix.lower() == ".mp4"]
    if len(set(videos)) != 1:
        raise ValueError(f"Expected one delivered video, received {videos}")
    source_video = videos[0]
    video_path = destination / "rooftop_performance.mp4"
    shutil.copy2(source_video, video_path)
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate)
        frames = list(container.decode(video=0))
        raster = [stream.width, stream.height]
    selected_indices = np.linspace(0, len(frames) - 1, 8).astype(int)
    contact = Image.new("RGB", (768, 1008), "#172329")
    draw = ImageDraw.Draw(contact)
    for tile, index in enumerate(selected_indices):
        x, y = (tile % 2) * 384, (tile // 2) * 252
        still = frames[index].to_image()
        still.thumbnail((384, 224))
        contact.paste(still, (x, y))
        draw.text((x + 8, y + 228), f"{index / fps:.2f} s", fill="white")
    contact.save(destination / "video_contact_sheet.jpg", quality=94)
    with av.open(str(video_path)) as container:
        stream = container.streams.audio[0]
        audio_rate = stream.sample_rate
        audio_duration = float(stream.duration * stream.time_base)
        decoded_audio = np.concatenate([frame.to_ndarray() for frame in container.decode(audio=0)], axis=1)
    decoded_audio = decoded_audio[:, :round(audio_duration * audio_rate)]
    audio_files = []
    for node_id, path in files:
        if path.suffix.lower() in {".flac", ".wav", ".mp3"}:
            data, rate = sf.read(path, always_2d=True)
            audio_files.append((node_id, path, data, rate))
    excerpts = [item for item in audio_files if item[0] == "613" and abs(len(item[2]) / item[3] - 8) < .05]
    full_songs = [item for item in audio_files if item[0] == "568"]
    if full_songs:
        shutil.copy2(full_songs[0][1], destination / "soundtrack_full.flac")
    soundtrack_match = None
    channel_matches, gain_ratios = [], []
    if excerpts:
        chosen = excerpts[0]
        _, source_audio, pristine, rate = chosen
        soundtrack_path = destination / "soundtrack_excerpt.flac"
        shutil.copy2(source_audio, soundtrack_path)
        original = pristine
        if rate != audio_rate:
            divisor = math.gcd(rate, audio_rate)
            original = resample_poly(original, audio_rate // divisor, rate // divisor, axis=0)
        rendered = decoded_audio.T
        length = min(len(original), len(rendered))
        if original.shape[1] == rendered.shape[1]:
            for channel in range(original.shape[1]):
                channel_matches.append(float(np.corrcoef(original[:length, channel], rendered[:length, channel])[0, 1]))
                gain_ratios.append(float(np.sqrt(np.mean(rendered[:length, channel] ** 2) / np.mean(original[:length, channel] ** 2))))
            soundtrack_match = min(channel_matches)
    image_files = [path for _, path in files if path.suffix.lower() == ".png"]
    if image_files:
        shutil.copy2(image_files[0], destination / "opening_image.png")
    delivered = [path for path in destination.iterdir() if path.name in {"rooftop_performance.mp4", "soundtrack_excerpt.flac", "soundtrack_full.flac", "opening_image.png", "video_contact_sheet.jpg"}]
    checks = {"queue_completed": history["status"].get("status_str") == "success", "retained_frames": len(frames) == 192,
              "frame_rate": fps == 24, "dimensions": raster == [832, 448], "duration": abs(len(frames) / fps - 8) < 1e-6,
              "audio_duration": abs(audio_duration - 8) < .025, "audio_non_silent": float(np.std(decoded_audio)) > .001,
              "pristine_excerpt_match": soundtrack_match is not None and soundtrack_match > .98 and all(.98 < value < 1.02 for value in gain_ratios),
              "generated_opening_image": bool(image_files)}
    if args.replay_source_prompt_id:
        checks["saved_opening_image_available"] = checks.pop("generated_opening_image")
    report = {"prompt_id": args.prompt_id, "checks": checks, "technical_pass": all(checks.values()),
              "execution_mode": "saved_input_replay" if args.replay_source_prompt_id else "dynamic_sequence",
              "replay_source_prompt_id": args.replay_source_prompt_id,
              "video": {"path": str(video_path), "source": str(source_video), "frames": len(frames), "fps": fps,
                        "dimensions": raster, "duration_seconds": len(frames) / fps},
              "audio": {"sample_rate": audio_rate, "duration_seconds": audio_duration, "channels": len(decoded_audio),
                        "decoded_rms": float(np.sqrt(np.mean(decoded_audio ** 2))), "correlation_with_pristine_excerpt": soundtrack_match,
                        "per_channel_correlations": channel_matches, "per_channel_rms_gain_ratios": gain_ratios,
                        "comparison": "Corresponding channels of the selected pristine excerpt and lossy AAC delivery; no bitwise waveform claim"},
              "files": [{"path": str(path), "sha256": file_hash(path)} for path in delivered],
              "creative_review": "Sampled frames are available for visual inspection. Listening, full-motion quality and strict musical sync require review."}
    (destination / "media_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    if not report["technical_pass"]:
        raise RuntimeError("Delivered media failed one or more declared technical checks")


if __name__ == "__main__":
    main()
