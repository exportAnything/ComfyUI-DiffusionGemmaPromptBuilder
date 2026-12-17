"""Local full-song production and file-backed soundtrack contracts for Video Studio."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import time
from fractions import Fraction
import uuid

import folder_paths
import torch

try:
    from . import audio_production_nodes as audio_tools
    from . import timed_lyrics_nodes as lyric_tools
except ImportError:
    import audio_production_nodes as audio_tools
    import timed_lyrics_nodes as lyric_tools


CATEGORY = "prompt/diffusiongemma/video-studio"
VERSION = 1
RATE = 48000
CONTENT_MODES = ("Instrumental", "Vocal", "Mixed sections")
PERFORMANCE_MODES = ("Natural", "Dance", "Lyrics + lip sync", "On-screen dialogue")
MODELS = {
    "ace15": {
        "diffusion_models": ["acestep_v1.5_turbo.safetensors"],
        "text_encoders": ["qwen_0.6b_ace15.safetensors", "qwen_4b_ace15.safetensors"],
        "vae": ["ace_1.5_vae.safetensors"],
    },
    "music3": {
        "diffusion_models": ["minimax_music3_dit_fp16.safetensors"],
        "text_encoders": ["minimax_music3_text_encoder_pruned_int8_convrot.safetensors"],
        "vae": ["minimax_music3_dav.safetensors"],
    },
}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _root():
    return Path(folder_paths.get_output_directory()).resolve() / "video_studio" / "audio"


def _local_path(value):
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = Path(folder_paths.get_input_directory()) / path
    path = path.resolve(strict=True)
    roots = [Path(folder_paths.get_input_directory()).resolve(), Path(folder_paths.get_output_directory()).resolve()]
    if not path.is_file() or not any(path.is_relative_to(root) for root in roots):
        raise ValueError("Audio and descriptor files must be inside ComfyUI input or output.")
    return path


def _read_json(value):
    path = _local_path(value)
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("The audio descriptor exceeds 8 MB.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("The audio descriptor must contain a JSON object.")
    return data


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(_json(value), encoding="utf-8")
    os.replace(temporary, path)
    return str(path)


def _ffmpeg(args, data=None):
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("FFmpeg is required for local audio mastering.")
    result = subprocess.run(
        [executable, "-nostdin", "-hide_banner", "-y", *args], input=data,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    if result.returncode:
        raise RuntimeError("FFmpeg audio processing failed: " + result.stderr.decode("utf-8", errors="replace")[-1600:])
    return result


def _audio_info(path):
    executable = shutil.which("ffprobe")
    if executable is None:
        raise RuntimeError("FFprobe is required to verify the audio sample clock.")
    result = subprocess.run([executable, "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(_local_path(path)),
        "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels,duration_ts,time_base", "-of", "json"],
        capture_output=True, timeout=60, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    if result.returncode:
        raise ValueError("The audio file could not be inspected.")
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise ValueError("The file has no audio stream.")
    stream = streams[0]
    rate, channels = int(stream["sample_rate"]), int(stream["channels"])
    samples = Fraction(int(stream["duration_ts"])) * Fraction(stream["time_base"]) * rate
    if samples.denominator != 1 or rate <= 0 or channels not in (1, 2):
        raise ValueError("The canonical audio must have an exact mono/stereo sample clock.")
    return {"sample_rate": rate, "channels": channels, "sample_count": int(samples), "duration_seconds": int(samples) / rate}


def _read_audio(path, start_sample=0, end_sample=None, allow_silence=False):
    info = _audio_info(path)
    filters = f"atrim=start_sample={int(start_sample)}"
    if end_sample is not None:
        filters += f":end_sample={int(end_sample)}"
    result = _ffmpeg(["-protocol_whitelist", "file,pipe", "-i", str(_local_path(path)), "-af", filters,
                      "-f", "f32le", "-c:a", "pcm_f32le", "pipe:1"])
    waveform = torch.frombuffer(bytearray(result.stdout), dtype=torch.float32).reshape(-1, info["channels"]).t().contiguous()
    audio = {"waveform": waveform.unsqueeze(0), "sample_rate": info["sample_rate"]}
    if not allow_silence:
        _technical_qc(audio)
    elif not bool(torch.isfinite(waveform).all()):
        raise ValueError("Audio contains NaN or infinite samples.")
    return audio


def _describe_audio(path):
    info = _audio_info(path)
    executable = shutil.which("ffmpeg")
    digest = hashlib.sha256(b"video-studio-interleaved-f32le@1\0")
    digest.update(struct.pack("<IIQ", info["sample_rate"], info["channels"], info["sample_count"]))
    count, clipped, peak, energy = 0, 0, 0.0, 0.0
    with subprocess.Popen([executable, "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(path),
                           "-f", "f32le", "-c:a", "pcm_f32le", "pipe:1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0) as process:
        while chunk := process.stdout.read(1024 * 1024):
            digest.update(chunk)
            values = torch.frombuffer(bytearray(chunk), dtype=torch.float32)
            if not bool(torch.isfinite(values).all()):
                process.kill()
                raise ValueError("Audio contains NaN or infinite samples.")
            count += values.numel()
            peak = max(peak, float(values.abs().max()))
            clipped += int((values.abs() >= 1.0).sum())
            energy += float(values.double().square().sum())
        error = process.stderr.read()
        if process.wait():
            raise ValueError("Audio decoding failed: " + error.decode("utf-8", errors="replace")[-800:])
    if count != info["sample_count"] * info["channels"]:
        raise ValueError("Decoded audio does not match its declared sample count.")
    if count == 0 or peak < 1.0e-7:
        raise ValueError("Audio is empty or silent.")
    return {**info, "waveform_sha256": digest.hexdigest(), "hash_format": "video-studio-interleaved-f32le@1",
            "sample_peak": peak, "rms": math.sqrt(energy / count), "clipped_fraction": clipped / count,
            "advisories": ["Source reaches full scale; inspect distortion."] if peak >= 1.0 else []}


def _technical_qc(audio):
    waveform, rate = audio_tools._audio_parts(audio)
    if waveform.shape[0] != 1 or waveform.shape[1] not in (1, 2):
        raise ValueError("Video Studio audio must be one mono or stereo track.")
    if not bool(torch.isfinite(waveform).all()):
        raise ValueError("Audio contains NaN or infinite samples.")
    if waveform.shape[-1] == 0 or float(waveform.abs().max()) < 1.0e-7:
        raise ValueError("Audio is empty or silent.")
    peak = float(waveform.abs().max())
    return {"finite": True, "sample_peak": peak, "clipped_fraction": float((waveform.abs() >= 1.0).float().mean()),
            "sample_rate": rate, "sample_count": waveform.shape[-1], "duration_seconds": waveform.shape[-1] / rate,
            "advisories": ["Source reaches full scale; inspect distortion."] if peak >= 1.0 else []}


def _write_audio(path, audio):
    waveform, rate = audio_tools._audio_parts(audio)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = waveform[0].detach().to(device="cpu", dtype=torch.float32).transpose(0, 1).contiguous().numpy().tobytes()
    _ffmpeg(["-f", "f32le", "-ar", str(rate), "-ac", str(waveform.shape[1]), "-i", "pipe:0",
             "-c:a", "pcm_f32le", "-rf64", "auto", str(path)], pcm)
    return str(path)


def _convert_audio(path, destination, canonical=True):
    options = ["-ar", str(RATE), "-ac", "2"] if canonical else []
    _ffmpeg(["-protocol_whitelist", "file,pipe", "-i", str(_local_path(path)), "-vn", "-map", "0:a:0",
             *options, "-c:a", "pcm_f32le", "-rf64", "auto", str(destination)])
    return str(destination)


def _loudness(path, target=-14.0, ceiling=-1.0):
    result = _ffmpeg(["-protocol_whitelist", "file,pipe", "-i", str(path), "-af",
                      f"loudnorm=I={target}:TP={ceiling}:LRA=11:print_format=json", "-f", "null", "-"])
    blocks = re.findall(r"\{[^{}]+\}", result.stderr.decode("utf-8", errors="replace"))
    if not blocks:
        raise RuntimeError("FFmpeg did not return its loudness measurement.")
    measured = json.loads(blocks[-1])
    for name in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
        if not math.isfinite(float(measured[name])):
            raise ValueError("Audio is too quiet or short for an integrated-loudness measurement.")
    return measured


def _master(path, destination, target=-14.0, ceiling=-1.0):
    first = _loudness(path, target, ceiling)
    filters = (
        f"loudnorm=I={target}:TP={ceiling}:LRA=11:measured_I={first['input_i']}:"
        f"measured_TP={first['input_tp']}:measured_LRA={first['input_lra']}:"
        f"measured_thresh={first['input_thresh']}:offset={first['target_offset']}:linear=true"
    )
    _ffmpeg(["-protocol_whitelist", "file,pipe", "-i", str(path), "-af", filters,
             "-ar", str(RATE), "-ac", "2", "-c:a", "pcm_f32le", "-rf64", "auto", str(destination)])
    final = _loudness(destination, target, ceiling)
    final, attenuation = _enforce_peak(destination, final, target, ceiling)
    return {"target_lufs": target, "ceiling_dbtp": ceiling, "before": first, "after": final,
            "measured_lufs": float(final["input_i"]), "measured_dbtp": float(final["input_tp"]), "post_attenuation_db": attenuation}


def _enforce_peak(path, measurement, target, ceiling):
    attenuation = 0.0
    for _ in range(2):
        peak = float(measurement["input_tp"])
        if peak <= ceiling:
            return measurement, attenuation
        gain = ceiling - peak - 0.02
        temporary = Path(path).with_name(Path(path).stem + ".peak_limited.wav")
        try:
            _ffmpeg(["-protocol_whitelist", "file,pipe", "-i", str(path), "-af", f"volume={gain}dB",
                     "-ar", str(RATE), "-ac", "2", "-c:a", "pcm_f32le", "-rf64", "auto", str(temporary)])
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        attenuation += gain
        measurement = _loudness(path, target, ceiling)
    if float(measurement["input_tp"]) > ceiling:
        raise ValueError("Mastered audio exceeds the measured true-peak ceiling.")
    return measurement, attenuation


def _native(name, **inputs):
    # Import the running registry only when invoking an installed native node.
    registry = importlib.import_module("nodes")
    io = importlib.import_module("comfy_api.latest").io
    node = registry.NODE_CLASS_MAPPINGS[name]
    if issubclass(node, io.ComfyNode):
        return node.execute(**inputs).result
    instance = node()
    return getattr(instance, instance.FUNCTION)(**inputs)


def _model_signature(engine):
    signature = []
    for folder, names in MODELS[engine].items():
        for name in names:
            path = Path(folder_paths.get_full_path_or_raise(folder, name))
            stat = path.stat()
            signature.append({"folder": folder, "name": name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    return signature


def _prompts(brief, lyrics, content_mode, seconds, bpm, key, meter, language):
    if content_mode not in CONTENT_MODES:
        raise ValueError("Unsupported soundtrack content mode.")
    if not str(brief).strip():
        raise ValueError("Enter the musical brief before generating a song.")
    if content_mode == "Instrumental" and str(lyrics).strip():
        raise ValueError("Instrumental mode requires an empty lyric field.")
    if content_mode != "Instrumental" and not str(lyrics).strip():
        raise ValueError("Vocal and mixed-section songs require the intended lyrics.")
    lyric_text = str(lyrics) if str(lyrics).strip() else "[Intro]\n\n[Instrumental]\n\n[Bridge]\n\n[Instrumental]\n\n[Outro]"
    vocal = "Instrumental; no sung or spoken words." if content_mode == "Instrumental" else f"{content_mode}; sing only the supplied words in {language}."
    caption = (f"Global Metadata: {brief}\nRequested full-song duration: {seconds:g} seconds; tempo {bpm} BPM; "
               f"key {key}; meter {meter}/4.\nVocal Details: {vocal}\nArrangement: "
               "Follow the supplied section tags as a complete song, with musical development and a resolved ending.")
    return {"ace_tags": str(brief) + "\n" + vocal, "music3_caption": caption, "lyrics": lyric_text}


def _generate(engine, request, seed):
    timings = {}

    def call(stage, name, **inputs):
        started = time.perf_counter()
        result = _native(name, **inputs)
        timings[stage] = time.perf_counter() - started
        return result

    model = call("load_model", "UNETLoader", unet_name=MODELS[engine]["diffusion_models"][0], weight_dtype="default")[0]
    vae = call("load_vae", "VAELoader", vae_name=MODELS[engine]["vae"][0])[0]
    if engine == "ace15":
        clip = call("load_encoder", "DualCLIPLoader", clip_name1=MODELS[engine]["text_encoders"][0],
                    clip_name2=MODELS[engine]["text_encoders"][1], type="ace", device="default")[0]
        positive = call("composition", "TextEncodeAceStepAudio1.5", clip=clip, tags=request["prompts"]["ace_tags"],
                        lyrics=request["prompts"]["lyrics"], seed=seed, bpm=request["bpm"], duration=request["song_seconds"],
                        timesignature=request["meter"], language=request["language"], keyscale=request["key"],
                        generate_audio_codes=True, cfg_scale=2.0, temperature=0.72, top_p=0.9, top_k=0, min_p=0.0)[0]
        model = call("sampling_model", "ModelSamplingAuraFlow", model=model, shift=3.0)[0]
        latent = call("latent", "EmptyAceStep1.5LatentAudio", seconds=request["song_seconds"], batch_size=1)[0]
        steps, cfg = 8, 1.0
    else:
        clip = call("load_encoder", "CLIPLoader", clip_name=MODELS[engine]["text_encoders"][0], type="minimax", device="default")[0]
        positive, actual_seconds = call("composition", "MiniMaxMusic3TextEncode", clip=clip,
                                        caption=request["prompts"]["music3_caption"], lyrics=request["prompts"]["lyrics"],
                                        seed=seed, max_duration=request["song_seconds"], cfg_scale=1.7, top_k=50)
        latent = call("latent", "EmptyMiniMaxMusic3LatentAudio", seconds=actual_seconds, batch_size=1)[0]
        steps, cfg = 30, 1.7
    negative = call("negative", "ConditioningZeroOut", conditioning=positive)[0]
    samples = call("diffusion", "KSampler", model=model, seed=seed, steps=steps, cfg=cfg,
                   sampler_name="euler", scheduler="simple", positive=positive, negative=negative, latent_image=latent, denoise=1.0)[0]
    if engine == "music3":
        audio = call("decode", "VAEDecodeAudioTiled", samples=samples, vae=vae, tile_size=512, overlap=64)[0]
    else:
        audio = call("decode", "VAEDecodeAudio", samples=samples, vae=vae)[0]
    # Native loaders and sampling own model placement/offloading; this node retains no model handles.
    return audio, timings


def _candidate_files_valid(candidate):
    saved_path = Path(candidate["preview_path"]).parent / "candidate.json"
    if saved_path.is_file() and _file_hash(_local_path(candidate["preview_path"])) != candidate["file_hashes"]["preview_path"]:
        latest = _read_json(saved_path)
        if latest.get("preview_mastering_version") == 2 and all(latest["file_hashes"][key] == candidate["file_hashes"][key] for key in ("original_path", "master_path")):
            candidate.update(latest)
    for key in ("master_path", "preview_path", "original_path"):
        path = _local_path(candidate[key])
        if _file_hash(path) != candidate["file_hashes"][key]:
            raise ValueError("Saved audio changed. Re-import the source or regenerate this candidate.")
    loudness = candidate["loudness"]
    if loudness["measured_dbtp"] > loudness["ceiling_dbtp"]:
        final, attenuation = _enforce_peak(candidate["preview_path"], loudness["after"], loudness["target_lufs"], loudness["ceiling_dbtp"])
        candidate["loudness"] = {**loudness, "after": final, "measured_lufs": float(final["input_i"]),
                                  "measured_dbtp": float(final["input_tp"]), "post_attenuation_db": attenuation}
        candidate["file_hashes"]["preview_path"] = _file_hash(candidate["preview_path"])
        candidate["preview_mastering_version"] = 2
        _write_json(saved_path, candidate)


def _persist_candidate(directory, original, provenance):
    started = time.perf_counter()
    directory.mkdir(parents=True, exist_ok=True)
    original_path = directory / "original.wav"
    if isinstance(original, (str, Path)):
        _convert_audio(original, original_path, canonical=False)
    else:
        _write_audio(original_path, original)
    canonical_path = directory / "master_48k.wav"
    _convert_audio(original_path, canonical_path)
    qc = _describe_audio(canonical_path)
    preview_path = directory / "preview.wav"
    loudness = _master(canonical_path, preview_path)
    qc["musical_completion"] = "Requires audition; measured duration does not establish song structure."
    candidate = {**provenance, "original_path": str(original_path), "master_path": str(canonical_path),
                 "preview_path": str(preview_path), "waveform_sha256": qc["waveform_sha256"], "hash_format": qc["hash_format"],
                 "sample_rate": RATE, "sample_count": qc["sample_count"], "duration_seconds": qc["duration_seconds"],
                 "original_audio": _audio_info(original_path), "qc": qc, "loudness": loudness}
    candidate["timing"] = {**candidate.get("timing", {}), "serialization_and_preview": time.perf_counter() - started}
    candidate["timing"]["total_candidate_seconds"] = sum(candidate["timing"].values())
    candidate["timing_scope"] = "Native node wall times plus serialization and mastering; not isolated CUDA kernel benchmarks."
    candidate["file_hashes"] = {key: _file_hash(candidate[key]) for key in ("original_path", "master_path", "preview_path")}
    _write_json(directory / "candidate.json", candidate)
    return candidate


def _ui_result(path, key):
    return {"ui": {"text": [path], "video_studio": [{key: path}]}, "result": (path,)}


class _SongAudition:
    ENGINE = ""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source_mode": (["Generate", "Upload/reuse"], {"default": "Generate"}),
            "brief": ("STRING", {"default": "Expressive modern pop with a complete verse, chorus, bridge and resolved outro.", "multiline": True}),
            "lyrics": ("STRING", {"default": "", "multiline": True}),
            "content_mode": (list(CONTENT_MODES), {"default": "Instrumental"}),
            "song_seconds": ("FLOAT", {"default": 180.0, "min": 90.0, "max": 300.0, "step": 1.0}),
            "candidate_count": ("INT", {"default": 2, "min": 1, "max": 4}),
            "seed": ("INT", {"default": 26073001, "min": 0, "max": 0xffffffffffffffff}),
            "bpm": ("INT", {"default": 120, "min": 30, "max": 300}),
            "key": ("STRING", {"default": "C major"}),
            "meter": (["2", "3", "4", "6"], {"default": "4"}),
            "language": ("STRING", {"default": "en"}),
            "source_path": ("STRING", {"default": "", "tooltip": "Input/output audio file, or a saved audition/audio descriptor."}),
            "regenerate": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("audition_descriptor_path",)
    FUNCTION = "audition"
    CATEGORY = CATEGORY
    OUTPUT_NODE = False

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Recheck file-backed cache integrity even after a Comfy cache hit or server restart.
        return float("nan")

    def audition(self, source_mode, brief, lyrics, content_mode, song_seconds, candidate_count,
                 seed, bpm, key, meter, language, source_path="", regenerate=False):
        started = time.perf_counter()
        if content_mode not in CONTENT_MODES:
            raise ValueError("Unsupported soundtrack content mode.")
        if source_mode == "Upload/reuse":
            path = _local_path(source_path)
            if path.suffix.lower() == ".json":
                saved = _read_json(path)
                if saved.get("schema") == "video_studio.audition.v1":
                    for candidate in saved["candidates"]:
                        _candidate_files_valid(candidate)
                    _write_json(path, saved)
                    return _ui_result(str(path), "audition_descriptor_path")
                if saved.get("schema") != "video_studio.audio.v1":
                    raise ValueError("Choose an audio file or a Video Studio audio descriptor.")
                path = _local_path(saved["master_path"])
                if _describe_audio(path)["waveform_sha256"] != saved["waveform_sha256"]:
                    raise ValueError("The saved master waveform no longer matches its descriptor.")
            if not 30 <= int(bpm) <= 300 or meter not in ("2", "3", "4", "6"):
                raise ValueError("Song BPM or meter is invalid.")
            source_hash = _file_hash(path)
            directory = _root() / "uploads" / source_hash
            cached = directory / "candidate.json"
            if cached.is_file():
                candidate = _read_json(cached)
                _candidate_files_valid(candidate)
            else:
                candidate = _persist_candidate(directory, path, {"index": 1, "seed": None,
                    "source": "upload", "source_path": str(path), "source_file_sha256": source_hash, "timing": {}})
            request = {"brief": str(brief), "lyrics": str(lyrics), "content_mode": content_mode, "source": "upload",
                       "bpm": int(bpm), "key": str(key), "meter": str(meter), "language": str(language)}
            candidates = [candidate]
        elif source_mode == "Generate":
            seconds = float(song_seconds)
            if not math.isfinite(seconds) or not 90 <= seconds <= 300:
                raise ValueError("Generate a full 90–300 second song before selecting a video excerpt.")
            count = int(candidate_count)
            if not 1 <= count <= 4:
                raise ValueError("Choose one to four complete-song candidates.")
            if not 30 <= int(bpm) <= 300 or meter not in ("2", "3", "4", "6"):
                raise ValueError("Song BPM or meter is invalid.")
            prompts = _prompts(brief, lyrics, content_mode, seconds, bpm, key, meter, language)
            request = {"version": VERSION, "engine": self.ENGINE, "brief": str(brief), "lyrics": str(lyrics),
                       "content_mode": content_mode, "song_seconds": seconds, "bpm": int(bpm), "key": str(key),
                       "meter": str(meter), "language": str(language), "prompts": prompts,
                       "models": _model_signature(self.ENGINE), "recipe": "ace15_4b_8step_cfg1" if self.ENGINE == "ace15" else "music3_30step_cfg1.7"}
            request["sampler"] = {"steps": 8 if self.ENGINE == "ace15" else 30,
                                  "cfg": 1.0 if self.ENGINE == "ace15" else 1.7,
                                  "sampler": "euler", "scheduler": "simple", "denoise": 1.0}
            request["composition"] = ({"cfg": 2.0, "temperature": 0.72, "top_p": 0.9, "top_k": 0,
                                       "min_p": 0.0, "generate_audio_codes": True, "sampling_shift": 3.0}
                                      if self.ENGINE == "ace15" else {"cfg": 1.7, "top_k": 50})
            candidates = []
            for index in range(count):
                candidate_seed = (int(seed) + index * 1009) % (1 << 64)
                signature = {**request, "seed": candidate_seed}
                if regenerate:
                    signature["regeneration"] = uuid.uuid4().hex
                directory = _root() / self.ENGINE / _digest(signature)
                cached = directory / "candidate.json"
                if cached.is_file():
                    candidate = _read_json(cached)
                    _candidate_files_valid(candidate)
                else:
                    audio, timings = _generate(self.ENGINE, request, candidate_seed)
                    candidate = _persist_candidate(directory, audio, {"seed": candidate_seed,
                        "source": self.ENGINE, "settings": signature, "timing": timings})
                    del audio
                candidates.append({**candidate, "index": index + 1})
        else:
            raise ValueError("Choose Generate or Upload/reuse.")
        manifest = {"schema": "video_studio.audition.v1", "version": VERSION, "engine": request.get("engine", "upload"),
                    "brief": str(brief), "lyrics": str(lyrics), "content_mode": content_mode, "request": request,
                    "candidates": candidates, "preview_target_lufs": -14.0, "elapsed_seconds": time.perf_counter() - started,
                    "approved": False, "status": "Audition full songs; select a candidate before approving picture generation."}
        path = _root() / "auditions" / (_digest({"request": request, "candidates": [c["master_path"] for c in candidates]}) + ".json")
        return _ui_result(_write_json(path, manifest), "audition_descriptor_path")


class DiffusionGemmaVideoStudioACE15Song(_SongAudition):
    ENGINE = "ace15"
    DESCRIPTION = "Generate complete ACE-Step 1.5 Turbo songs locally, or reuse uploaded/saved audio without loading the music models."


class DiffusionGemmaVideoStudioMusic3Song(_SongAudition):
    ENGINE = "music3"
    DESCRIPTION = "Generate complete MiniMax Music 3 songs locally. Duration is a ceiling; audition the actual ending before selecting a video excerpt."


def _samples_for_frames(frames, fps, rate=RATE):
    clock = Fraction(str(fps))
    if int(frames) <= 0 or clock <= 0:
        raise ValueError("The video frame count and frame rate must be positive.")
    samples = Fraction(int(frames) * rate, 1) / clock
    return (samples.numerator * 2 + samples.denominator) // (2 * samples.denominator)


def _cue_samples(info, count, start_seconds, gain_db, label):
    if not math.isfinite(float(start_seconds)):
        raise ValueError(f"{label} start must be finite.")
    offset = round(float(start_seconds) * RATE)
    if offset < 0 or offset >= count:
        raise ValueError(f"{label} start must fall inside the selected excerpt.")
    if info["sample_rate"] != RATE or info["channels"] != 2:
        raise ValueError(f"{label} must first be converted to the canonical stereo 48 kHz format.")
    if info["sample_count"] + offset > count:
        raise ValueError(f"{label} extends beyond the selected excerpt; trim it deliberately before mixing.")
    if not math.isfinite(float(gain_db)) or not -60 <= float(gain_db) <= 24:
        raise ValueError(f"{label} gain must be between -60 and 24 dB.")
    return offset


def _alignment(value, mode, source_hash, start, end, supplied_hash=None, lyrics_hash=None, *, preview=False):
    if mode not in ("Lyrics + lip sync", "On-screen dialogue"):
        return {"status": "not_required", "events": [], "mode": mode}
    if not str(value).strip():
        if preview:
            return {"status": "needs_review", "events": [], "mode": mode,
                    "warnings": ["A verified alignment report is required before approving this performance."]}
        raise ValueError(f"{mode} requires a verified alignment report for this exact soundtrack.")
    report = _read_json(value)
    if report.get("sample_rate") != RATE:
        raise ValueError("Alignment must use the canonical 48 kHz sample clock.")
    expected_hash = supplied_hash if mode == "On-screen dialogue" else source_hash
    if report.get("waveform_sha256", report.get("master_audio_sha256")) != expected_hash:
        raise ValueError("Alignment belongs to a different audio waveform.")
    if report.get("mode", report.get("performance_mode")) != mode or report.get("status") not in ("verified", "aligned", "needs_review"):
        raise ValueError("Alignment must explicitly verify this performance mode; dialogue must not become singing.")
    if mode == "Lyrics + lip sync" and report.get("lyrics_sha256") != lyrics_hash:
        raise ValueError("Alignment belongs to different lyrics.")
    warnings = list(report.get("warnings", [])) if report.get("status") == "needs_review" else []
    if report.get("status") == "needs_review":
        warnings.append("Timing needs review before approving this performance.")
    events = []
    for event in report.get("events", []):
        a, b = int(event["start_sample"]), int(event["end_sample"])
        confidence = float(event.get("confidence", 0.0))
        if a < 0 or b <= a or not math.isfinite(confidence) or not 0 <= confidence <= 1 or not str(event.get("text", "")).strip():
            raise ValueError("Alignment contains invalid vocal events.")
        if confidence < 0.55:
            warnings.append("Alignment contains low-confidence vocal events.")
        if mode == "On-screen dialogue" and b > end:
            raise ValueError("Dialogue alignment extends beyond the supplied recording.")
        if a < end and b > start:
            if a < start or b > end:
                warnings.append("The selected excerpt cuts through a vocal event; move the excerpt boundary.")
            events.append(event)
    if not events:
        warnings.append("The selected excerpt contains no verified vocal events.")
    if warnings:
        if not preview:
            raise ValueError(" ".join(dict.fromkeys(warnings)))
        return {**report, "events": events, "status": "needs_review", "mode": mode,
                "warnings": list(dict.fromkeys(warnings))}
    return {**report, "events": events, "status": "verified", "mode": mode}


def _music_observations(audio, frames, beats_per_bar):
    node = importlib.import_module("nodes").NODE_CLASS_MAPPINGS["SplatStageTimelineDirector"]
    analyzer = importlib.import_module(node.__module__).analyze_splatstage_audio
    timeline, _, _, report = analyzer(audio, frames, 24.0, tempo_mode="auto", beats_per_bar=int(beats_per_bar), min_bpm=30, max_bpm=300)
    if report["tempo_source"] == "manual":
        raise ValueError("Automatic music observations cannot use a manual beat grid.")
    tracked = set(report["tracked_beat_frames"])
    events = []
    for event in timeline["events"]:
        if event["kind"] not in ("beat", "downbeat") or event["frame"] not in tracked:
            continue
        kind = event["kind"]
        events.append({"kind": kind, "frame": event["frame"], "sample": event["frame"] * 2000,
                       "confidence": report[kind + "_confidence"], "strength": event["parameters"]["strength"],
                       "basis": "librosa_beat_track" if kind == "beat" else "accent_phase_estimate"})
    return {"schema": "video_studio.music_observations.v1", "sample_rate": RATE, "fps": 24, "time_origin": "window_samples",
            "tempo_source": report["tempo_source"], "tempo_bpm_raw": report["raw_tempo_bpm"], "tempo_bpm": report["tempo_bpm"],
            "beat_confidence": report["beat_confidence"], "downbeat_confidence": report["downbeat_confidence"],
            "beats_per_bar": int(beats_per_bar), "meter_basis": "supplied/assumed; not detected", "manual_grid_used": False,
            "events": events, "discarded_extrapolated_head_frames": report["extrapolated_beat_frames"], "native_report": report,
            "note": "Positions are quantized to the 24fps clock. Confidence is a signal heuristic, not a calibrated probability. Downbeats are estimates; these observations do not approve cuts."}


def _analyze(master_path, source_hash, start, end, bpm, beats_per_bar=4):
    key = {"version": audio_tools.ANALYSIS_VERSION, "envelope_version": 1, "music_observations_version": 1,
           "beats_per_bar": int(beats_per_bar), "waveform_sha256": source_hash,
           "excerpt_start_sample": start, "excerpt_end_sample": end, "expected_bpm": bpm}
    path = _root() / "analysis" / (_digest(key) + ".json")
    if path.is_file():
        return _read_json(path)
    windows = []
    for offset in range(start, end, 30 * RATE):
        stop = min(end, offset + 30 * RATE)
        window_path = _root() / "analysis" / (_digest({**key, "excerpt_start_sample": offset, "excerpt_end_sample": stop}) + ".window.json")
        if window_path.is_file():
            window_report = _read_json(window_path)
        else:
            audio = _read_audio(master_path, offset, stop, allow_silence=True)
            if float(audio["waveform"].abs().max()) < 1.0e-7:
                window_report = {"detected_bpm": 0.0, "status": "Silent window; no timing events inferred."}
            else:
                window_report = audio_tools.analyze_decoded_audio(audio, expected_bpm=bpm,
                    excerpt_duration_seconds=(stop - offset) / RATE, locked_start_seconds=0)
            envelope = _native("SplatStageAudioEnvelope", audio=audio, enabled=True,
                target_frames=math.ceil((stop - offset) * 24 / RATE), fps=24.0,
                low_end_hz=180.0, mid_end_hz=2200.0, smoothing=0.68, gain=1.0)
            window_report["video_studio_envelope"] = json.loads(envelope[0])
            window_report["video_studio_music_observations"] = _music_observations(audio, math.ceil((stop - offset) * 24 / RATE), beats_per_bar)
            _write_json(window_path, window_report)
        windows.append({"start_sample": offset, "end_sample": stop, "report_path": str(window_path),
                        "detected_bpm": window_report.get("detected_bpm"), "time_origin": "master_samples"})
    report = {"schema": "video_studio.audio_analysis.v1", **key, "windows": windows,
              "status": "Measured in bounded 30-second windows; per-window reports retain signal evidence."}
    _write_json(path, report)
    return report


def _analysis_models(kind):
    if kind == "stems":
        paths = [Path(torch.hub.get_dir()) / "torchaudio" / "models" / "hdemucs_high_trained.pt"]
    else:
        directory = Path(folder_paths.models_dir) / "whisper" / "whisper-large-v3-turbo"
        paths = [directory / name for name in ("model.safetensors", "config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json")]
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Local {kind} model is missing: {path}. Automatic downloads are disabled.")
    return [{"path": str(path), "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns} for path in paths]


def _auto_stems(master_path, source_hash):
    models = _analysis_models("stems")
    directory = _root() / "stems" / _digest({"source": source_hash, "models": models, "version": 1})
    report_path = directory / "stems.json"
    if report_path.is_file():
        report = _read_json(report_path)
        if all(_file_hash(_local_path(value["path"])) == value["file_sha256"] for value in report["stems"].values()):
            return report
        raise ValueError("Cached stems changed; remove the changed stem descriptor before recomputing.")
    directory.mkdir(parents=True, exist_ok=True)
    count = _audio_info(master_path)["sample_count"]
    names = ("bass", "drums", "other", "vocals")
    processes, partials, handles = {}, {}, {}
    started = time.perf_counter()
    try:
        for name in names:
            partials[name] = directory / (name + ".partial.wav")
            handles[name] = (directory / (name + ".log")).open("wb")
            processes[name] = subprocess.Popen([shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", "pipe:0",
                "-c:a", "pcm_f32le", "-rf64", "auto", str(partials[name])], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=handles[name],
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        for start in range(0, count, RATE * 30):
            importlib.import_module("comfy.model_management").throw_exception_if_processing_interrupted()
            end = min(count, start + RATE * 30)
            context_start, context_end = max(0, start - RATE * 2), min(count, end + RATE * 2)
            mix = _read_audio(master_path, context_start, context_end, allow_silence=True)
            if float(mix["waveform"].abs().max()) < 1e-7:
                separated = (mix,) * 4
            else:
                separated = _native("FL_Audio_Separation", audio=mix, chunk_length=10.0, chunk_overlap=0.5, chunk_fade_shape="half_sine")
                stem, original, _, _ = lyric_tools._stem_aligned_to_mix(separated[3], mix)
                if lyric_tools._stem_full_mix_similarity(stem, original)["near_identical_full_mix"]:
                    raise ValueError("The local separator returned the unchanged mix; automatic stems are unavailable for this recording.")
            for name, audio in zip(names, separated):
                path = directory / (name + "_window.wav")
                _write_audio(path, audio)
                canonical = _convert_audio(path, directory / (name + "_canonical_window.wav"))
                value = _read_audio(canonical, start - context_start, end - context_start, allow_silence=True)["waveform"][0]
                if value.shape != (2, end - start):
                    raise ValueError("Stem separation changed the sample clock.")
                processes[name].stdin.write(value.t().contiguous().numpy().tobytes())
                Path(canonical).unlink()
                path.unlink()
            del mix, separated
        for name, process in processes.items():
            process.stdin.close()
            if process.wait() != 0:
                raise ValueError(f"Writing the {name} stem failed.")
        stems = {}
        for name in names:
            destination = directory / (name + ".wav")
            os.replace(partials[name], destination)
            info = _audio_info(destination)
            if info["sample_count"] != count or info["sample_rate"] != RATE:
                raise ValueError("Separated stem does not match the full master clock.")
            stems[name] = {"path": str(destination), "file_sha256": _file_hash(destination), **info}
        report = {"schema": "video_studio.stems.v1", "waveform_sha256": source_hash, "stems": stems,
                  "models": models, "seconds": time.perf_counter() - started, "window_seconds": 30, "context_seconds": 2}
        _write_json(report_path, report)
        return report
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.kill()
                process.wait()
            if not process.stdin.closed:
                process.stdin.close()
        for handle in handles.values():
            handle.close()
        for path in partials.values():
            path.unlink(missing_ok=True)


def _auto_alignment(source_path, source_hash, text, mode, start, end, *, stem_path="", language="en"):
    if not lyric_tools._authored_lines(text):
        raise ValueError("Automatic timing requires the exact intended lyrics or dialogue text.")
    models = _analysis_models("alignment")
    settings = {"waveform_sha256": source_hash, "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "mode": mode, "start": start, "end": end, "language": language, "models": models,
                "stem_sha256": _file_hash(stem_path) if stem_path else None, "version": 2 if mode == "Lyrics + lip sync" else 1}
    report_path = _root() / "alignment" / _digest(settings) / "alignment.json"
    if report_path.is_file():
        return str(report_path)
    if mode == "Lyrics + lip sync" and not stem_path:
        raise ValueError("Automatic lyric timing needs a supplied vocal stem or Auto local stems.")
    pipeline = _native("Load Whisper (mtb)", model_size="large-v3-turbo", download_missing=False)[0]
    events, reports, warnings = [], [], []
    started = time.perf_counter()
    source_count = _audio_info(source_path)["sample_count"]
    try:
        for window_start in range(start, end, RATE * 30):
            importlib.import_module("comfy.model_management").throw_exception_if_processing_interrupted()
            window_end = min(end, window_start + RATE * 30)
            context_start, context_end = max(0, window_start - RATE * 2), min(source_count, window_end + RATE * 2)
            mix = _read_audio(source_path, context_start, context_end, allow_silence=True)
            duration = (context_end - context_start) / RATE
            if float(mix["waveform"].abs().max()) < 1e-7:
                continue
            diagnostics = {}
            if mode == "Lyrics + lip sync":
                stem = _read_audio(stem_path, context_start, context_end, allow_silence=True)
                mono, original, _, diagnostics["audio_alignment"] = lyric_tools._stem_aligned_to_mix(stem, mix)
                diagnostics["stem_full_mix_comparison"] = lyric_tools._stem_full_mix_similarity(mono, original)
                if diagnostics["stem_full_mix_comparison"]["near_identical_full_mix"]:
                    raise ValueError("The supplied vocal stem matches the unchanged mix; provide an isolated vocal stem.")
                intervals, _, diagnostics["vocal_activity"] = lyric_tools._vocal_activity(mono, original, RATE, 0, duration)
                del stem, original
            else:
                mono = mix["waveform"][0].mean(0)
                intervals = [{"start_seconds": 0, "end_seconds": duration}]
            window = {"start_sample": window_start, "context_start_sample": context_start,
                      "status": "aligned", "warnings": [], "diagnostics": diagnostics,
                      "time_origin": "context_seconds", "observed_phrases": []}
            reports.append(window)
            if not intervals:
                window["status"] = "no_vocal_activity_detected"
                del mix, mono
                continue
            lyric_tools._prepare_model(pipeline)
            phrases, diagnostics["transcription"] = lyric_tools._transcribe_active_intervals(pipeline, mono, RATE, 0, intervals, language)
            window["observed_phrases"] = phrases
            try:
                local_events, diagnostics["alignment"] = lyric_tools._align_phrases(
                    phrases, lyric_tools._authored_lines(text), context_start / RATE, source_count / RATE, 0.55)
            except ValueError as error:
                reason = str(error)
                if not (reason.startswith("alignment_confidence_below_threshold") or reason.startswith("whisper_returned_no_timestamped")):
                    raise
                window.update(status="needs_review", warnings=[reason])
                warnings.append(reason)
                local_events = []
                if reason.startswith("alignment_confidence_below_threshold"):
                    local_events, diagnostics["candidate_alignment"] = lyric_tools._align_phrases(
                        phrases, lyric_tools._authored_lines(text), context_start / RATE, source_count / RATE, 0.0)
            for event in local_events:
                a, b = context_start + round(event["start_seconds"] * RATE), context_start + round(event["end_seconds"] * RATE)
                midpoint = (a + b) / 2
                crosses_excerpt_edge = (window_start == start and a < start < b) or (window_end == end and a < end < b)
                if not window_start <= midpoint < window_end and not crosses_excerpt_edge:
                    continue
                events.append({"start_sample": a, "end_sample": b,
                               "text": event["text"], "authored_lines": event.get("authored_lines", []), "confidence": event["confidence"]})
            del mix, mono
    finally:
        lyric_tools._offload_model(pipeline)
    if not events:
        warnings.append("Automatic alignment found no confident audible performance events.")
    return _write_json(report_path, {"schema": "video_studio.alignment.v1", "status": "needs_review" if warnings else "aligned", "mode": mode,
        "sample_rate": RATE, "waveform_sha256": source_hash, "lyrics_sha256": settings["text_sha256"],
        "events": events, "warnings": list(dict.fromkeys(warnings)), "settings": settings, "window_reports": reports, "seconds": time.perf_counter() - started,
        "method": "Local Whisper timestamp phrases matched to authored text; review timing before approving picture."})


class DiffusionGemmaVideoStudioSoundtrack:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audition_descriptor_path": ("STRING", {"forceInput": True}),
            "candidate_index": ("INT", {"default": 1, "min": 1, "max": 4}),
            "excerpt_start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.01}),
            "video_frames": ("INT", {"default": 1440, "min": 1, "max": 5184000}),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 60.0}),
            "performance_mode": (list(PERFORMANCE_MODES), {"default": "Natural"}),
            "approved": ("BOOLEAN", {"default": False}),
        }, "optional": {
            "voice_over_path": ("STRING", {"default": ""}),
            "voice_over_start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0}),
            "voice_over_gain_db": ("FLOAT", {"default": 0.0, "min": -60.0, "max": 24.0}),
            "dialogue_path": ("STRING", {"default": ""}),
            "dialogue_start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0}),
            "dialogue_gain_db": ("FLOAT", {"default": 0.0, "min": -60.0, "max": 24.0}),
            "sfx_json": ("STRING", {"default": "[]", "multiline": True, "tooltip": "List of local {path,start_seconds,gain_db} cues."}),
            "alignment_path": ("STRING", {"default": ""}),
            "vocal_stem_path": ("STRING", {"default": ""}),
            "separation_mode": (["Off", "Auto local stems"], {"default": "Off"}),
            "alignment_mode": (["Supplied report", "Auto local alignment"], {"default": "Supplied report"}),
            "dialogue_text": ("STRING", {"default": "", "multiline": True}),
            "dialogue_language": (list(lyric_tools.LANGUAGES), {"default": "auto"}),
            "music_gain_db": ("FLOAT", {"default": 0.0, "min": -60.0, "max": 12.0}),
            "ducking_db": ("FLOAT", {"default": -9.0, "min": -30.0, "max": 0.0}),
            "target_lufs": ("FLOAT", {"default": -14.0, "min": -24.0, "max": -9.0}),
            "true_peak_dbtp": ("FLOAT", {"default": -1.0, "min": -6.0, "max": -0.5}),
            "ducking_attack_ms": ("FLOAT", {"default": 80.0, "min": 0.01, "max": 2000.0}),
            "ducking_release_ms": ("FLOAT", {"default": 250.0, "min": 0.01, "max": 9000.0}),
            "reviewed_delivery_sha256": ("STRING", {"default": "", "tooltip": "Optional exact delivery file hash from the reviewed mix; approval fails if that mix changed."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("audio_descriptor_path",)
    FUNCTION = "prepare"
    CATEGORY = CATEGORY
    OUTPUT_NODE = False

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def prepare(self, audition_descriptor_path, candidate_index, excerpt_start_seconds, video_frames, fps,
                performance_mode, approved, voice_over_path="", voice_over_start_seconds=0.0, voice_over_gain_db=0.0,
                dialogue_path="", dialogue_start_seconds=0.0, dialogue_gain_db=0.0, sfx_json="[]", alignment_path="",
                vocal_stem_path="", music_gain_db=0.0, ducking_db=-9.0, target_lufs=-14.0, true_peak_dbtp=-1.0,
                separation_mode="Off", alignment_mode="Supplied report", dialogue_text="", dialogue_language="auto",
                ducking_attack_ms=80.0, ducking_release_ms=250.0, reviewed_delivery_sha256=""):
        manifest = _read_json(audition_descriptor_path)
        reviewed_delivery_sha256 = str(reviewed_delivery_sha256).strip().lower()
        if reviewed_delivery_sha256 and not re.fullmatch(r"[0-9a-f]{64}", reviewed_delivery_sha256):
            raise ValueError("The reviewed delivery hash must be a SHA-256 file hash.")
        for name, value, low, high in (("music gain", music_gain_db, -60, 12), ("ducking", ducking_db, -30, 0),
                                      ("loudness target", target_lufs, -24, -9), ("true peak", true_peak_dbtp, -6, -0.5),
                                      ("ducking attack", ducking_attack_ms, 0.01, 2000), ("ducking release", ducking_release_ms, 0.01, 9000)):
            if not math.isfinite(float(value)) or not low <= float(value) <= high:
                raise ValueError(f"{name} must be between {low} and {high}.")
        if manifest.get("schema") != "video_studio.audition.v1":
            raise ValueError("Connect a Video Studio full-song audition descriptor.")
        if performance_mode not in PERFORMANCE_MODES:
            raise ValueError("Choose a supported performance mode.")
        if separation_mode not in ("Off", "Auto local stems") or alignment_mode not in ("Supplied report", "Auto local alignment"):
            raise ValueError("Choose a supported local stem and alignment mode.")
        if dialogue_language not in lyric_tools.LANGUAGES:
            raise ValueError("Choose a supported dialogue language or auto detection.")
        index = int(candidate_index) - 1
        if not 0 <= index < len(manifest["candidates"]):
            raise ValueError("That song candidate is not present in the audition.")
        candidate = manifest["candidates"][index]
        _candidate_files_valid(candidate)
        _write_json(_local_path(audition_descriptor_path), manifest)
        sample_count = _samples_for_frames(video_frames, fps)
        if not math.isfinite(float(excerpt_start_seconds)) or float(excerpt_start_seconds) < 0:
            raise ValueError("Excerpt start must be a non-negative finite time.")
        start = round(float(excerpt_start_seconds) * RATE)
        end = start + sample_count
        if end > candidate["sample_count"]:
            raise ValueError("The full song is too short for this excerpt. Choose another song or move the start.")
        cues = json.loads(sfx_json)
        if not isinstance(cues, list) or len(cues) > 64:
            raise ValueError("SFX must be a list of at most 64 local cues.")
        files = {}
        for label, value in (("voice_over", voice_over_path), ("dialogue", dialogue_path), ("alignment", alignment_path), ("vocal_stem", vocal_stem_path)):
            if str(value).strip():
                path = _local_path(value)
                files[label] = {"path": str(path), "sha256": _file_hash(path)}
        for number, cue in enumerate(cues):
            path = _local_path(cue["path"])
            files[f"sfx_{number}"] = {"path": str(path), "sha256": _file_hash(path)}
        if performance_mode == "On-screen dialogue" and "dialogue" not in files:
            raise ValueError("On-screen dialogue requires the supplied dialogue recording.")
        if "dialogue" in files and performance_mode != "On-screen dialogue":
            raise ValueError("Select On-screen dialogue when supplying dialogue that should drive mouth movement.")
        if performance_mode == "Lyrics + lip sync" and not manifest.get("lyrics", "").strip():
            raise ValueError("Singing requires the intended lyrics; ordinary dialogue is a separate mode.")
        stems = None
        if separation_mode == "Auto local stems" and "vocal_stem" not in files:
            stems = _auto_stems(candidate["master_path"], candidate["waveform_sha256"])
            stem = stems["stems"]["vocals"]
            files["vocal_stem"] = {"path": stem["path"], "sha256": stem["file_sha256"]}
        automatic_alignment = alignment_mode == "Auto local alignment" and "alignment" not in files and performance_mode in ("Lyrics + lip sync", "On-screen dialogue")
        settings = {"version": VERSION, "master_hash": candidate["waveform_sha256"], "start": start, "end": end,
                    "frames": int(video_frames), "fps": str(fps), "performance_mode": performance_mode,
                    "files": files, "cues": cues, "voice_over_start": voice_over_start_seconds, "voice_over_gain": voice_over_gain_db,
                    "dialogue_start": dialogue_start_seconds, "dialogue_gain": dialogue_gain_db, "music_gain_db": music_gain_db,
                    "ducking_db": ducking_db, "target_lufs": target_lufs, "true_peak_dbtp": true_peak_dbtp,
                    "lyrics_sha256": hashlib.sha256(manifest.get("lyrics", "").encode("utf-8")).hexdigest(),
                    "alignment_models": _analysis_models("alignment") if automatic_alignment else None,
                    "dialogue_text": dialogue_text if automatic_alignment and performance_mode == "On-screen dialogue" else "",
                    "content_mode": manifest.get("content_mode", "Mixed sections")}
        if automatic_alignment and performance_mode == "On-screen dialogue":
            settings["dialogue_language"] = dialogue_language
        if automatic_alignment and performance_mode == "Lyrics + lip sync":
            settings["lyric_alignment_version"] = 2
        if performance_mode == "On-screen dialogue":
            settings["dialogue_alignment_version"] = 2
        if float(ducking_attack_ms) != 80.0 or float(ducking_release_ms) != 250.0:
            settings.update(ducking_attack_ms=float(ducking_attack_ms), ducking_release_ms=float(ducking_release_ms))
        directory = _root() / "soundtracks" / _digest(settings)
        descriptor_path = directory / ("approved.json" if approved else "review.json")
        existing = descriptor_path if descriptor_path.is_file() else directory / ("review.json" if approved else "approved.json")
        if approved and automatic_alignment and not existing.is_file():
            raise ValueError("Prepare and review automatic timing before approving this soundtrack.")
        if existing.is_file():
            saved = _read_json(existing)
            if saved.get("alignment_path") and saved.get("alignment_file_sha256") != _file_hash(_local_path(saved["alignment_path"])):
                raise ValueError("The alignment report changed after review; prepare and review its timing again.")
            if approved and performance_mode in ("Lyrics + lip sync", "On-screen dialogue"):
                if performance_mode == "On-screen dialogue":
                    dialogue_info = _describe_audio(directory / "dialogue.wav")
                    _alignment(saved.get("alignment_path", ""), performance_mode, candidate["waveform_sha256"],
                               0, dialogue_info["sample_count"], supplied_hash=dialogue_info["waveform_sha256"])
                else:
                    _alignment(saved.get("alignment_path", ""), performance_mode, candidate["waveform_sha256"],
                               start, end, lyrics_hash=settings["lyrics_sha256"])
            for label in ("guide", "delivery"):
                if _file_hash(_local_path(saved[label + "_path"])) != saved[label + "_file_sha256"]:
                    raise ValueError("Prepared soundtrack files changed; restore them before continuing.")
            if saved["loudness"]["measured_dbtp"] > float(true_peak_dbtp):
                previous_delivery_hash = saved["delivery_file_sha256"]
                measurement, attenuation = _enforce_peak(saved["delivery_path"], saved["loudness"]["after"], float(target_lufs), float(true_peak_dbtp))
                saved["loudness"] = {**saved["loudness"], "after": measurement, "measured_lufs": float(measurement["input_i"]),
                                     "measured_dbtp": float(measurement["input_tp"]), "post_attenuation_db": attenuation}
                repaired = _describe_audio(saved["delivery_path"])
                saved["delivery_waveform_sha256"] = repaired["waveform_sha256"]
                saved["delivery_file_sha256"] = _file_hash(saved["delivery_path"])
                changed_delivery = saved["delivery_file_sha256"] != previous_delivery_hash
                for sibling in (directory / "approved.json", directory / "review.json"):
                    if sibling.is_file():
                        previous = _read_json(sibling)
                        alternate = {**saved, "approved": False if changed_delivery else previous["approved"],
                                     "reviewed_delivery_sha256": "" if changed_delivery else previous.get("reviewed_delivery_sha256", "")}
                        _write_json(sibling, alternate)
            if approved and reviewed_delivery_sha256 and saved["delivery_file_sha256"] != reviewed_delivery_sha256:
                raise ValueError("The delivery mix changed since review; preview it again before approval.")
            saved["approved"] = bool(approved)
            saved["reviewed_delivery_sha256"] = reviewed_delivery_sha256 if approved else ""
            saved["ducking"] = {"depth_db": float(ducking_db), "attack_ms": float(ducking_attack_ms), "release_ms": float(ducking_release_ms)}
            saved_analysis = saved.get("analysis", {})
            if (saved_analysis.get("envelope_version") != 1 or saved_analysis.get("music_observations_version") != 1
                    or saved_analysis.get("beats_per_bar") != int(manifest.get("request", {}).get("meter", 4))
                    or saved_analysis.get("expected_bpm") != float(manifest.get("request", {}).get("bpm", 0))):
                saved["analysis"] = _analyze(candidate["master_path"], candidate["waveform_sha256"], start, end,
                    float(manifest.get("request", {}).get("bpm", 0)), int(manifest.get("request", {}).get("meter", 4)))
            saved["status"] = "Approved soundtrack." if approved else (
                "Preview ready. Timing needs review before approval." if saved["alignment"]["status"] == "needs_review"
                else "Review the selected soundtrack before approving picture generation.")
            return _ui_result(_write_json(descriptor_path, saved), "audio_descriptor_path")
        directory.mkdir(parents=True, exist_ok=True)
        master_info = _describe_audio(candidate["master_path"])
        if master_info["waveform_sha256"] != candidate["waveform_sha256"]:
            raise ValueError("Canonical master hash mismatch.")
        prepared_cues = []
        dialogue_hash = None
        for label, seconds, gain in (("voice_over", voice_over_start_seconds, voice_over_gain_db), ("dialogue", dialogue_start_seconds, dialogue_gain_db)):
            if label in files:
                source_path = _convert_audio(files[label]["path"], directory / (label + ".wav"))
                info = _describe_audio(source_path)
                offset = _cue_samples(info, sample_count, seconds, gain, label)
                prepared_cues.append({"label": label, "path": source_path, "offset": offset, "gain": float(gain), "info": info})
                if label == "dialogue":
                    dialogue_hash = info["waveform_sha256"]
        if "vocal_stem" in files:
            guide_source = _convert_audio(files["vocal_stem"]["path"], directory / "vocal_stem.wav")
            if _audio_info(guide_source)["sample_count"] != master_info["sample_count"]:
                raise ValueError("The supplied vocal stem must match the full canonical song clock.")
        else:
            guide_source = candidate["master_path"]
        if automatic_alignment:
            language = manifest.get("request", {}).get("language", "en")
            if performance_mode == "On-screen dialogue":
                dialogue = next(cue for cue in prepared_cues if cue["label"] == "dialogue")
                alignment_path = _auto_alignment(dialogue["path"], dialogue_hash, dialogue_text, performance_mode,
                    0, dialogue["info"]["sample_count"], language=dialogue_language)
            else:
                alignment_path = _auto_alignment(candidate["master_path"], candidate["waveform_sha256"], manifest["lyrics"],
                    performance_mode, start, end, stem_path=guide_source if "vocal_stem" in files else "", language=language)
        if performance_mode == "On-screen dialogue":
            offset = round(float(dialogue_start_seconds) * RATE)
            dialogue = next(cue for cue in prepared_cues if cue["label"] == "dialogue")
            alignment = _alignment(alignment_path, performance_mode, candidate["waveform_sha256"], 0,
                                   dialogue["info"]["sample_count"], supplied_hash=dialogue_hash, preview=not approved)
            alignment["events"] = [{**event, "start_sample": start + offset + event["start_sample"],
                                    "end_sample": start + offset + event["end_sample"]} for event in alignment["events"]]
        else:
            alignment = _alignment(alignment_path, performance_mode, candidate["waveform_sha256"], start, end,
                                   lyrics_hash=settings["lyrics_sha256"], preview=not approved)
        analysis = _analyze(candidate["master_path"], candidate["waveform_sha256"], start, end,
            float(manifest.get("request", {}).get("bpm", 0)), int(manifest.get("request", {}).get("meter", 4)))
        advisories = list(candidate["qc"]["advisories"])
        if settings["content_mode"] == "Instrumental":
            advisories.append("Instrumental content does not require a vocal proxy.")
        elif settings["content_mode"] == "Mixed sections":
            advisories.append("Instrumental passages are valid; only verified performance events drive singing.")
        else:
            advisories.append("Vocal proxies are advisory; verified alignment is required for lip sync.")
        guide_path = str(directory / "guide.wav")
        dialogue = next((cue for cue in prepared_cues if cue["label"] == "dialogue"), None)
        if dialogue is None:
            shutil.copyfile(guide_source, guide_path)
        else:
            filters = (f"volume={dialogue['gain']}dB,adelay={start + dialogue['offset']}S:all=1,"
                       f"apad,atrim=end_sample={master_info['sample_count']}")
            _ffmpeg(["-protocol_whitelist", "file,pipe", "-i", dialogue["path"], "-af", filters,
                     "-c:a", "pcm_f32le", "-rf64", "auto", guide_path])
        guide_info = _describe_audio(guide_path)
        for number, cue in enumerate(cues):
            source_path = _convert_audio(files[f"sfx_{number}"]["path"], directory / f"sfx_{number}.wav")
            info = _describe_audio(source_path)
            offset = _cue_samples(info, sample_count, cue.get("start_seconds", 0), cue.get("gain_db", 0), f"SFX {number + 1}")
            prepared_cues.append({"label": f"sfx_{number}", "path": source_path, "offset": offset,
                                  "gain": float(cue.get("gain_db", 0)), "info": info})
        inputs = ["-protocol_whitelist", "file,pipe", "-i", candidate["master_path"]]
        filters = [f"[0:a]atrim=start_sample={start}:end_sample={end},asetpts=PTS-STARTPTS,volume={float(music_gain_db)}dB[music]"]
        voices, effects = [], []
        for number, cue in enumerate(prepared_cues, 1):
            inputs += ["-protocol_whitelist", "file,pipe", "-i", cue["path"]]
            filters.append(f"[{number}:a]volume={cue['gain']}dB,adelay={cue['offset']}S:all=1,apad,atrim=end_sample={sample_count}[cue{number}]")
            (effects if cue["label"].startswith("sfx_") else voices).append(f"[cue{number}]")
        music_label = "[music]"
        mix_labels = []
        if voices:
            filters.append("".join(voices) + f"amix=inputs={len(voices)}:normalize=0[speech]")
            if float(ducking_db) < 0:
                wet = 1.0 - 10 ** (float(ducking_db) / 20)
                filters.append("[speech]asplit=2[sidechain][voice]")
                filters.append(f"[music][sidechain]sidechaincompress=threshold=0.005623:ratio=20:attack={float(ducking_attack_ms)}:release={float(ducking_release_ms)}:mix={wet}[ducked]")
                music_label = "[ducked]"
                mix_labels.append("[voice]")
            else:
                mix_labels.append("[speech]")
        mix_labels = [music_label, *mix_labels, *effects]
        filters.append("".join(mix_labels) + f"amix=inputs={len(mix_labels)}:duration=first:normalize=0,atrim=end_sample={sample_count}[out]")
        premaster_path = str(directory / "premaster.wav")
        _ffmpeg([*inputs, "-filter_complex", ";".join(filters), "-map", "[out]", "-ar", str(RATE),
                 "-ac", "2", "-c:a", "pcm_f32le", "-rf64", "auto", premaster_path])
        delivery_path = directory / "delivery.wav"
        loudness = _master(premaster_path, delivery_path, float(target_lufs), float(true_peak_dbtp))
        delivered = _describe_audio(delivery_path)
        if delivered["sample_count"] != sample_count:
            raise ValueError("Mastering changed the exact sample clock; the soundtrack cannot be approved.")
        if loudness["measured_dbtp"] > float(true_peak_dbtp):
            raise ValueError("The mastered soundtrack exceeds its true-peak ceiling.")
        delivery_file_hash = _file_hash(delivery_path)
        if approved and reviewed_delivery_sha256 and delivery_file_hash != reviewed_delivery_sha256:
            raise ValueError("The delivery mix changed since review; preview it again before approval.")
        if abs(loudness["measured_lufs"] - float(target_lufs)) > 1.0:
            advisories.append("Integrated loudness differs from target by more than 1 LU; inspect the mastering report.")
        descriptor = {"schema": "video_studio.audio.v1", "version": VERSION,
            "master_path": candidate["master_path"], "waveform_sha256": candidate["waveform_sha256"],
            "hash_format": candidate["hash_format"],
            "sample_rate": RATE, "sample_count": candidate["sample_count"], "duration_seconds": candidate["duration_seconds"],
            "excerpt_start_sample": start, "excerpt_end_sample": end, "video_frames": int(video_frames), "fps": float(fps),
            "guide_path": guide_path, "guide_sample_rate": RATE, "guide_sample_count": guide_info["sample_count"],
            "guide_waveform_sha256": guide_info["waveform_sha256"],
            "guide_file_sha256": _file_hash(guide_path), "delivery_path": str(delivery_path),
            "delivery_sample_count": sample_count, "delivery_duration_seconds": sample_count / RATE,
            "delivery_waveform_sha256": delivered["waveform_sha256"], "delivery_file_sha256": delivery_file_hash,
            "reviewed_delivery_sha256": reviewed_delivery_sha256 if approved else "",
            "performance_mode": performance_mode, "alignment": alignment, "approved": bool(approved),
            "candidate_index": index + 1, "lyrics": manifest.get("lyrics", ""), "content_mode": settings["content_mode"],
            "analysis": analysis, "advisories": advisories, "loudness": loudness, "settings": settings,
            "ducking": {"depth_db": float(ducking_db), "attack_ms": float(ducking_attack_ms), "release_ms": float(ducking_release_ms)},
            "stems": stems, "alignment_path": str(alignment_path),
            "alignment_file_sha256": _file_hash(alignment_path) if str(alignment_path).strip() else None,
            "status": "Approved soundtrack." if approved else (
                "Preview ready. Timing needs review before approval." if alignment["status"] == "needs_review"
                else "Review the selected soundtrack before approving picture generation.")}
        return _ui_result(_write_json(descriptor_path, descriptor), "audio_descriptor_path")


NODE_CLASS_MAPPINGS = {
    "DiffusionGemmaVideoStudioACE15Song": DiffusionGemmaVideoStudioACE15Song,
    "DiffusionGemmaVideoStudioMusic3Song": DiffusionGemmaVideoStudioMusic3Song,
    "DiffusionGemmaVideoStudioSoundtrack": DiffusionGemmaVideoStudioSoundtrack,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DiffusionGemmaVideoStudioACE15Song": "Video Studio · ACE-Step 1.5 Full Songs",
    "DiffusionGemmaVideoStudioMusic3Song": "Video Studio · MiniMax Music 3 Full Songs",
    "DiffusionGemmaVideoStudioSoundtrack": "Video Studio · Select and Master Soundtrack",
}
