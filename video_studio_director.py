"""Image-grounded songwriting and native H3 screenplays for Video Studio."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as torch_functional

from . import nodes as director
from . import production_planning_nodes as planning
from . import video_studio_audio as audio_tools
from . import video_studio_sequence as sequence


CATEGORY = "prompt/diffusiongemma/video-studio"
VERSION = 1
CHAPTER_FRAMES = 32 * 24


def _director_canvas(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Fit one reference frame inside the director canvas without cropping."""
    source_height = int(image.shape[1])
    source_width = int(image.shape[2])
    scale = min(width / float(source_width), height / float(source_height))
    target_width = max(1, min(width, int(round(source_width * scale))))
    target_height = max(1, min(height, int(round(source_height * scale))))
    resized = torch_functional.interpolate(
        image.permute(0, 3, 1, 2),
        size=(target_height, target_width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).permute(0, 2, 3, 1)
    canvas = torch.full((1, height, width, 3), 0.5, dtype=torch.float32)
    left = (width - target_width) // 2
    top = (height - target_height) // 2
    canvas[:, top : top + target_height, left : left + target_width, :] = resized
    return canvas.contiguous()


def _project(value):
    project = json.loads(value)
    if not isinstance(project, dict):
        raise ValueError("Director needs a Video Studio project object.")
    treatment = project.get("treatment", {})
    brief = str(project.get("creative_brief") or treatment.get("brief") or project.get("brief", "")).strip()
    if not brief:
        raise ValueError("Give Director a short creative brief before writing the song or screenplay.")
    return project, brief


def _references(project):
    values = project.get("references", [])
    if not isinstance(values, list) or len(values) > 8:
        raise ValueError("Director accepts up to eight ordered reference pictures.")
    references = []
    for index, value in enumerate(values):
        value = {"path": value} if isinstance(value, str) else value
        path = audio_tools._local_path(value["path"])
        digest = audio_tools._file_hash(path)
        if value.get("sha256") and value["sha256"] != digest:
            raise ValueError(f"Reference image changed: {path.name}")
        roles = value.get("roles", [str(value.get("role", "visual identity and appearance"))])
        if not isinstance(roles, list) or not roles or any(not isinstance(role, str) or not role.strip() for role in roles):
            raise ValueError("Reference roles must be a nonempty list of role labels.")
        references.append({"path": str(path), "sha256": digest, "role": "; ".join(roles), "roles": roles, "picture": index + 1})
    return sequence.normalize_references(references)[0]


def _reference_media(references):
    frames = []
    for reference in references:
        with Image.open(reference["path"]) as source:
            pixels = np.asarray(ImageOps.exif_transpose(source).convert("RGB"), dtype=np.float32).copy() / 255.0
        frames.append(_director_canvas(torch.from_numpy(pixels).unsqueeze(0), 768, 768))
    return torch.cat(frames, dim=0) if frames else None


def _manifest(references, with_audio=False, authority=None):
    if authority is None:
        lines = [f"<Picture {item['picture']}>: {item['role']}. Preserve the depicted identity and assigned role; this picture is visual evidence, not a first-frame lock." for item in references]
    else:
        lines = []
        for reference in references:
            scopes = [f"For {item['role']}, retain {item['traits']}" + (f"; exclude {item['exclude']}" if item["exclude"] else "")
                      for item in authority if item["picture"] == reference["picture"]]
            lines.append(f"<Picture {reference['picture']}>: " + ". ".join(scopes)
                         + ". Other depicted people, creatures or props have no authority for this role. Source framing, pose and illumination are not carried forward; the current shot state owns them.")
    if with_audio:
        lines.append("<Audio 1>: approved soundtrack excerpt; exact performance timing and audible content authority.")
    return "\n".join(lines)


def _reference_roles(value, roles):
    if not isinstance(value, dict) or set(value) != {"roles"} or not isinstance(value["roles"], list) or len(value["roles"]) != len(roles):
        raise ValueError("Return one roles array covering the assigned role labels exactly once, in order.")
    accepted = []
    for item, role in zip(value["roles"], roles):
        if not isinstance(item, dict) or set(item) != {"role", "traits", "exclude"} or item["role"] != role:
            raise ValueError("Each assigned role needs exactly role, traits and exclude; preserve its supplied label and order.")
        if not isinstance(item["traits"], str) or not item["traits"].strip() or not isinstance(item["exclude"], str):
            raise ValueError(f"Describe visible appearance traits for {role}; exclude must be a string, empty if nothing needs exclusion.")
        if any(re.search(r"[<\[]\s*Picture\s+\d+", item[key], re.IGNORECASE) for key in ("traits", "exclude")):
            raise ValueError("Describe only the attached image; do not invent Picture identifiers or cite other sources.")
        accepted.append({"role": role, "traits": item["traits"].strip(), "exclude": item["exclude"].strip()})
    return accepted


def _reference_authority(runtime, references, images, seed, output_directory, provenance):
    if references and (images is None or len(images) != len(references)):
        raise ValueError("Reference appearance inspection needs one prepared image per ordered source.")
    authority = []
    for index, reference in enumerate(references):
        sequence.mm.throw_exception_if_processing_interrupted()
        roles = reference["roles"]
        source_seed = (int(seed) + int(reference["sha256"][:16], 16)) & ((1 << 64) - 1)
        request = {"version": VERSION, "source_sha256": reference["sha256"], "roles": roles,
                   "runtime": provenance, "seed": source_seed}
        identity = audio_tools._digest(request)
        path = _directory(output_directory) / "references" / (identity + ".json")
        saved = _saved(path, identity)
        if saved is None:
            started = time.perf_counter()
            skeleton = {"roles": [{"role": role, "traits": "", "exclude": ""} for role in roles]}
            prompt = (
                "Inspect this single attached reference image. Describe only the assigned roles in the JSON below, in the exact supplied order. "
                "Fill traits with concise, concrete visible identity and appearance: face, hair, clothing, body proportions, colors, and distinctive markings. "
                "For an animal, inspect its actual fur pattern, ear markings, muzzle and accessories; do not substitute a familiar animal design or invent hidden details. "
                "For an environment role, record only static setting features, materials and geometry. Do not include sunlight, time of day, illumination or character pose in any retained traits; shots will direct those separately. "
                "Fill exclude with incidental people, creatures, props or alternate designs visible in this same image that must not supply this role's identity. "
                "Use an empty exclude string if none are visible. Distinguish assigned roles from incidental content. "
                "Do not write a story, actions, camera instructions or Picture identifiers. Return only the completed JSON object, with no extra fields.\n"
                + audio_tools._json(skeleton)
            )
            values = _json_response(runtime, prompt, images[index:index + 1], source_seed,
                f"reference appearance {index + 1}/{len(references)}", lambda value: _reference_roles(value, roles),
                min(1536, 512 + 256 * len(roles)), path.with_name(path.stem + ".failure.json"))
            saved = _save(path, {"schema": "video_studio.reference_authority.v1", "roles": values,
                "source_reference": copy.deepcopy(reference), "seed": source_seed, "provenance": provenance,
                "timings": {"director_seconds": time.perf_counter() - started}}, identity)
        authority.extend({"picture": reference["picture"], **item} for item in saved["roles"])
    return authority


def _runtime():
    runtime, _ = director.DiffusionGemmaModelLoader().load(
        model_path=director.DEFAULT_ADVANCED_MODEL_PATH, backend="transformers_inprocess",
        dtype="auto", quantization="modelopt_nvfp4", local_files_only=True,
        unload_policy="unload_after_run", max_memory_gb=director.MEMORY_PRESET_SAFE_20,
    )
    return runtime


def _runtime_identity(runtime=None):
    model_path = runtime.model_path if runtime is not None else director.DEFAULT_ADVANCED_MODEL_PATH
    model = Path(model_path).resolve(strict=True)
    files = [{"name": str(path.relative_to(model)), "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
             for path in sorted(model.rglob("*")) if path.is_file() and path.suffix in {".json", ".safetensors"}]
    return {"model_path": str(model), "model_files": files,
            "backend": runtime.backend if runtime is not None else "transformers_inprocess",
            "quantization": runtime.quantization if runtime is not None else "modelopt_nvfp4",
            "max_memory_gb": runtime.max_memory_gb if runtime is not None else director._memory_preset_to_gb(director.MEMORY_PRESET_SAFE_20),
            "local_files_only": True,
            "director_contract": director.DIRECTOR_EXECUTION_CONTRACT_REVISION,
            "implementation_sha256": audio_tools._file_hash(__file__)}


def _saved(path, request_identity):
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(value, dict) or value.get("request_identity") != request_identity:
        return None
    content = {key: child for key, child in value.items() if key != "identity"}
    return value if value.get("identity") == audio_tools._digest(content) else None


def _save(path, value, request_identity):
    value = {**value, "request_identity": request_identity}
    value["identity"] = audio_tools._digest(value)
    audio_tools._write_json(path, value)
    return value


def _directory(value):
    path = Path(value).resolve()
    root = Path(audio_tools.folder_paths.get_output_directory()).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Director artifacts must be saved inside ComfyUI output.")
    path.mkdir(parents=True, exist_ok=True)
    return path / "director"


def _json_response(runtime, prompt, images, seed, stage, validate, max_tokens=2048, failure_path=None,
                   repair_instruction="Preserve supplied lyric text exactly.", attempts_out=None):
    media = director.MediaContext(images=images, source="image" if images is not None else "text",
                                  metadata={"reference_image_count": len(images) if images is not None else 0})
    options = director.BackendRunOptions(thinking_mode="off", seed=int(seed), enable_telemetry=False,
        require_transport=images is not None, visual_first=True,
        asset_registry={"expected_image_count": len(images) if images is not None else 0}, stage=stage)
    initial_prompt = prompt
    failures = []
    try:
        for attempt in range(2):
            if isinstance(attempts_out, list):
                attempts_out[:] = [attempt + 1]
            sequence.mm.throw_exception_if_processing_interrupted()
            options.seed = (int(seed) + attempt) & ((1 << 64) - 1)
            raw = director._run_backend_detailed(runtime, prompt, media, max_tokens, options).decoded_text
            try:
                value = director._extract_json_object(raw)
                if value is None:
                    raise ValueError("Director returned invalid JSON; return one complete JSON object with quoted keys and values.")
                return validate(value)
            except ValueError as exc:
                if failure_path is not None:
                    failures.append({"attempt": attempt + 1, "seed": options.seed, "error": str(exc)[:4000],
                                     "raw_response": str(raw)[:24000], "raw_response_chars": len(raw)})
                    audio_tools._write_json(failure_path, {"schema": "video_studio.director_failure.v1", "stage": stage, "attempts": failures})
                if attempt:
                    diagnostic = f". Diagnostic saved to {failure_path}" if failure_path is not None else ""
                    raise ValueError(f"Director could not complete {stage}: {exc}{diagnostic}") from exc
                prompt = (initial_prompt + "\n\nThe previous draft needs correction: " + str(exc)
                          + "\nPrevious draft:\n" + raw + "\nReturn one corrected JSON object. " + repair_instruction)
    finally:
        director._maybe_unload(runtime)


def _song_draft(value, project):
    if not isinstance(value, dict):
        raise ValueError("The song draft must be a JSON object.")
    required = ("brief", "lyrics", "concept", "section_outline")
    if any(key not in value for key in required) or not all(isinstance(value[key], str) for key in ("brief", "lyrics", "concept")):
        raise ValueError("The song draft needs brief, lyrics, concept and section_outline.")
    if not value["brief"].strip() or not value["concept"].strip() or not isinstance(value["section_outline"], list) or not value["section_outline"]:
        raise ValueError("Write a complete musical concept and section outline.")
    mode = project.get("content_mode", "Vocal")
    supplied = str(project.get("lyrics", ""))
    if mode == "Instrumental" and value["lyrics"].strip():
        raise ValueError("Instrumental music must contain no lyrics.")
    if mode != "Instrumental" and not value["lyrics"].strip():
        raise ValueError("A vocal song requires complete lyrics.")
    if supplied.strip() and value["lyrics"] != supplied:
        raise ValueError("Keep the supplied lyric text exactly, including section tags and line breaks.")
    if any(not isinstance(item, str) or not item.strip() for item in value["section_outline"]):
        raise ValueError('section_outline must be an array of nonempty strings, for example ["Intro: quiet guitar", "Theme: piano melody", "Outro: resolved chord"]. Do not use objects.')
    draft = {key: value[key] for key in required}
    outline = "\n\nSection outline:\n" + "\n".join(draft["section_outline"])
    if not draft["brief"].endswith(outline):
        draft["brief"] = draft["brief"].rstrip() + outline
    return draft


class VideoStudioSongDraft:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"project_json": ("STRING", {"multiline": True}), "output_directory": ("STRING", {"default": "output/video_studio"})}}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("song_draft_descriptor_path", "song_draft_json")
    FUNCTION = "draft"
    CATEGORY = CATEGORY

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def draft(self, project_json, output_directory):
        project, brief = _project(project_json)
        references = _references(project)
        runtime = _runtime()
        settings = {key: project.get(key, default) for key, default in (("song_seconds", 180), ("content_mode", "Vocal"), ("bpm", 120), ("key", "C major"), ("meter", "4"), ("language", "en"), ("seed", 42))}
        if settings["content_mode"] not in audio_tools.CONTENT_MODES or not math.isfinite(float(settings["song_seconds"])) or float(settings["song_seconds"]) <= 0:
            raise ValueError("Choose a supported content mode and a positive full-song duration.")
        provenance = _runtime_identity(runtime)
        request = {"version": VERSION, "creative_brief": brief, "references": references, "settings": settings, "lyrics": project.get("lyrics", ""), "runtime": provenance}
        identity = audio_tools._digest(request)
        path = _directory(output_directory) / "songs" / (identity + ".json")
        draft = _saved(path, identity)
        if draft is None:
            started = time.perf_counter()
            prompt = (
                "You are the image-grounded music-video Director. Develop the user's short creative brief into one coherent, original full-song concept. "
                "Inspect the attached pictures in their declared order. Named ensemble members, creatures, products and props remain distinct; preserve the visual relationships. "
                "Write an engine-neutral musical brief covering genre, vocal character, instrumentation, arrangement, energy development and a resolved ending. "
                "Write complete original lyrics with explicit section tags and enough verses, chorus returns, instrumental breathing room, bridge and outro for the full requested duration. "
                "Before returning, proofread your original lyrics for spelling, accent marks and natural grammar; never change supplied lyric text. "
                "Never shorten the song to match the video excerpt. For instrumental mode lyrics must be an empty string. Any supplied lyrics are immutable: copy every character exactly. "
                "Use the requested language, tempo, key and meter. Return only JSON with four fields: brief (string), lyrics (string), concept (string describing the music/video relationship), "
                'section_outline (array of strings, each combining a section name and its arrangement intention, for example ["Intro: quiet guitar", "Theme: piano melody", "Outro: resolved chord"]). '
                "Do not put objects inside section_outline. These are creative intentions, not measured timings; keep the arrangement suitable for the requested duration.\n"
                + "Creative brief:\n" + brief + "\nReference roles:\n" + _manifest(references)
                + "\nFull-song settings:\n" + audio_tools._json(settings)
                + "\nSupplied exact lyrics:\n" + audio_tools._json(str(project.get("lyrics", "")))
            )
            value = _json_response(runtime, prompt, _reference_media(references), settings["seed"], "song draft", lambda result: _song_draft(result, project), 3072,
                                   path.with_name(path.stem + ".failure.json"))
            draft = _save(path, {"schema": "video_studio.song_draft.v1", **value, **settings, "creative_brief": brief,
                "references": references, "approved": False, "provenance": provenance,
                "timings": {"director_seconds": time.perf_counter() - started}}, identity)
        return {"ui": {"video_studio": [{"song_draft_descriptor_path": str(path)}]}, "result": (str(path), audio_tools._json(draft))}


def _audio_evidence(audio, audio_path, start_frame, end_frame):
    sr = int(audio["sample_rate"])
    excerpt_start = int(audio["excerpt_start_sample"])
    observations = sequence._cut_observations(audio, audio_path, end_frame)
    candidates = [item for item in observations if start_frame < item["frame"] < end_frame]
    candidates = sorted(sorted(candidates, key=lambda item: (item["priority"], item["strength"]), reverse=True)[:24], key=lambda item: item["frame"])
    report = {"waveform_sha256": audio["waveform_sha256"], "time_origin": "chapter_seconds",
              "chapter_start_seconds": start_frame / 24, "chapter_end_seconds": end_frame / 24,
              "source_start_sample": excerpt_start + round(start_frame * sr / 24), "source_end_sample": excerpt_start + round(end_frame * sr / 24),
              "performance_mode": audio.get("performance_mode", "Natural"), "content_mode": audio.get("content_mode", "Mixed sections"),
              "musical_events": [{"seconds": (item["frame"] - start_frame) / 24, "basis": item["reasons"], "strength": item["strength"]} for item in candidates]}
    spans = []
    for window in (audio.get("analysis") or {}).get("windows", []):
        if int(window["start_sample"]) >= report["source_end_sample"] or int(window["end_sample"]) <= report["source_start_sample"]:
            continue
        measured = sequence._read(sequence._source_path(window["report_path"], audio_path))
        for entry in measured.get("suggested_excerpt", {}).get("selected_excerpt_timeline", {}).get("entries", []):
            start = int(window["start_sample"]) + round(float(entry["relative_start_seconds"]) * sr)
            end = int(window["start_sample"]) + round(float(entry["relative_end_seconds"]) * sr)
            if start >= report["source_end_sample"] or end <= report["source_start_sample"]:
                continue
            spans.append({"start_seconds": max(0, start - report["source_start_sample"]) / sr,
                          "end_seconds": (min(end, report["source_end_sample"]) - report["source_start_sample"]) / sr,
                          **{key: entry[key] for key in ("rms_dbfs", "onset_density_per_second", "tonal_change_proxy", "mid_band_vocal_presence_proxy", "low_density_visual_recovery_proxy") if key in entry}})
    report["signal_spans"] = spans[::max(1, math.ceil(len(spans) / 24))]
    report["signal_spans_note"] = "Measured energy and onset density; tonal/vocal fields are signal proxies, not musical sections, words or permission to sing."
    alignment = audio.get("alignment") or {}
    events = []
    if alignment.get("status") == "verified" and alignment.get("sample_rate") == sr:
        for item in alignment.get("events", []):
            if item["start_sample"] < report["source_end_sample"] and item["end_sample"] > report["source_start_sample"]:
                events.append({"start_seconds": max(0, item["start_sample"] - report["source_start_sample"]) / sr,
                               "end_seconds": (min(item["end_sample"], report["source_end_sample"]) - report["source_start_sample"]) / sr,
                               "text": str(item["text"])})
        report["verified_words"] = events
    report["lyric_timing"] = "verified events only" if alignment.get("status") == "verified" else "unavailable; full lyrics provide theme only, never invent a word schedule"
    return report


def _story_slots(total, max_seconds, observations, *, target_seconds=8, shot_count=None):
    if not math.isfinite(max_seconds) or not 5 <= max_seconds <= 15:
        raise ValueError("Maximum H3 generation duration must be between five and fifteen seconds.")
    if shot_count is None and (not math.isfinite(target_seconds) or not 1 <= target_seconds <= 15):
        raise ValueError("Target shot length must be between one and fifteen seconds.")
    if not isinstance(total, int) or total < 24:
        raise ValueError("The video must be at least one second long.")
    limit = math.floor(max_seconds * 24)
    minimum, maximum = math.ceil(total / limit), total // 24
    if shot_count is None:
        count = max(minimum, min(maximum, math.ceil(total / round(min(target_seconds, max_seconds) * 24))))
    elif isinstance(shot_count, bool) or not isinstance(shot_count, int) or not minimum <= shot_count <= maximum:
        raise ValueError(f"Choose between {minimum} and {maximum} shots for this video length and generation window.")
    else:
        count = shot_count
    slots = []
    cursor = 0
    for index in range(count):
        remaining = count - index - 1
        ideal = round(total * (index + 1) / count)
        lower, upper = max(cursor + 24, total - remaining * limit), min(cursor + limit, total - remaining * 24)
        candidates = [item for item in observations if remaining and lower <= item["frame"] <= upper and abs(item["frame"] - ideal) <= 12]
        stop = max(candidates, key=lambda item: (item["priority"], item["strength"], -abs(item["frame"] - ideal)))["frame"] if candidates else min(upper, max(lower, ideal))
        slots.append({"id": f"shot_{cursor:09d}", "start_frame": cursor, "end_frame": stop})
        cursor = stop
    chapter_count = max(math.ceil(total / CHAPTER_FRAMES), math.ceil(count / 4))
    while True:
        groups = [slots[round(count * chapter / chapter_count):round(count * (chapter + 1) / chapter_count)] for chapter in range(chapter_count)]
        if all(len(group) <= 4 and group[-1]["end_frame"] - group[0]["start_frame"] <= CHAPTER_FRAMES for group in groups):
            break
        chapter_count += 1
    for chapter, group in enumerate(groups, 1):
        for slot in group:
            slot["chapter"] = chapter
    return slots


def _state(value):
    if not isinstance(value, dict) or set(value) != {"subjects", "location", "lighting"} or any(not isinstance(item, str) or not item.strip() for item in value.values()):
        raise ValueError("Each story state needs subjects, location and lighting strings.")
    return {key: value[key].strip() for key in ("subjects", "location", "lighting")}


def _state_sentence(value):
    location, lighting, subjects = (value[key].rstrip(".") for key in ("location", "lighting", "subjects"))
    return f"The scene has {location} with {lighting}; {subjects}."


def _arc(value, slots, authority):
    if not isinstance(value, dict) or any(not isinstance(value.get(key), str) or not value[key].strip() for key in ("concept", "visual_motifs")):
        raise ValueError("The screenplay plan needs concept and visual_motifs strings.")
    initial = _state(value.get("initial_state"))
    beats = value.get("beats")
    if not isinstance(beats, list) or len(beats) != len(slots):
        raise ValueError(f"Write exactly {len(slots)} ordered story beats, one for each supplied slot.")
    accepted, actions = [], set()
    for index, (beat, slot) in enumerate(zip(beats, slots)):
        supplied_id = beat.get("id") if isinstance(beat, dict) else None
        frame_id = re.fullmatch(r"shot_([0-9]+)", supplied_id) if isinstance(supplied_id, str) else None
        if frame_id is None or int(frame_id[1]) != slot["start_frame"]:
            raise ValueError("Story beat IDs must match the supplied slots exactly, in order without gaps or repeats.")
        if not isinstance(beat.get("action"), str) or not beat["action"].strip():
            raise ValueError(f"{slot['id']} needs a nonempty action string with visible physical evidence.")
        ending = _state(beat.get("exit_state"))
        boundary = beat.get("boundary", "continue" if index else "cut")
        reason = beat.get("cut_reason", "")
        if boundary not in ("cut", "continue") or (index == 0 and boundary != "cut"):
            raise ValueError("The first beat must be a cut; later beats use continue or a deliberate cut.")
        if index and boundary == "cut" and (not isinstance(reason, str) or not reason.strip()):
            raise ValueError(f"Explain the deliberate edit in cut_reason for {slot['id']}; otherwise use continue.")
        if index and boundary == "cut":
            entry = _state(beat.get("opening_state"))
        else:
            if "opening_state" in beat:
                raise ValueError(f"{slot['id']} opening_state is only for a later deliberate cut; continuous entry state is carried automatically.")
            entry = copy.deepcopy(accepted[-1]["exit_state"] if index else initial)
        action = " ".join(beat["action"].split()).casefold()
        if action in actions:
            raise ValueError(f"{slot['id']} repeats an earlier action; advance the story instead of replaying its opening.")
        actions.add(action)
        accepted.append({**slot, "entry_state": entry, "exit_state": ending,
                         "action": beat["action"].strip(), "handoff": "",
                         "boundary": boundary, "cut_reason": reason.strip() if isinstance(reason, str) else ""})
    for current, following in zip(accepted, accepted[1:]):
        if following["boundary"] == "continue":
            current["handoff"] = (f"End on a readable view of this outgoing state: {current['exit_state']['subjects'].rstrip('.')}. "
                                  "Keep the subjects and objects needed for the next action visible in that state, with room for their next movement.")
    return {"concept": value["concept"].strip(), "visual_motifs": value["visual_motifs"].strip(),
            "reference_authority": authority, "initial_state": initial, "beats": accepted}


def _chapter_shots(prompt, start_frame, end_frame, beats=None, authority=None):
    sections = director._minimax_h3_ref_sections(prompt)
    if sections is None or any(not value.strip() for value in sections.values()):
        raise ValueError("Director did not produce the complete six-section H3 Ref2VA screenplay.")
    prefix, blocks = planning._shot_blocks(sections["detailed_description"])
    duration = (end_frame - start_frame) / 24
    planning._validate_source_timestamps(blocks, duration)
    starts = [planning._leading_shot_timestamp_seconds(block) for block in blocks]
    if starts[0] not in (None, 0.0) or any(value is None for value in starts[1:]):
        raise ValueError("Director shot cuts need an opening at zero and explicit At MM:SS.mmm timestamps thereafter.")
    frames = [start_frame] + [start_frame + round(value * 24) for value in starts[1:]] + [end_frame]
    if any(end <= start for start, end in zip(frames, frames[1:])):
        raise ValueError("Director cuts must increase on the 24 fps clock.")
    if beats is not None and (len(beats) != len(blocks) or frames != [beat["start_frame"] for beat in beats] + [beats[-1]["end_frame"]]):
        raise ValueError("Director shot timestamps must match the assigned story slots exactly; do not merge or repeat their actions.")
    shots = []
    for index, block in enumerate(blocks):
        start, end = frames[index:index + 2]
        local = (start - start_frame) / 24
        selected = copy.deepcopy(sections)
        opening = planning._rebase_embedded_timestamps(block, local, (end - start) / 24)
        opening = planning._remove_leading_timestamp(opening)
        beat = beats[index] if beats is not None else None
        boundary = beat["boundary"] if beat else "cut"
        if beat:
            task_prefix = selected["summary"].split("]", 1)[0] + "]"
            selected["summary"] = f"{task_prefix} {_state_sentence(beat['entry_state'])} {beat['action']} {_state_sentence(beat['exit_state'])}"
            if boundary == "continue":
                opening = re.sub(r"^the\s+(?:shot|camera|scene)\s+(?:hard\s+)?cuts\s+to\s*[:,]?\s*", "", opening, flags=re.IGNORECASE)
            opening = f"{_state_sentence(beat['entry_state'])} {opening} By the end, {_state_sentence(beat['exit_state'])}"
            if beat["handoff"]:
                opening += " " + beat["handoff"]
        selected["detailed_description"] = (prefix + "\n[Shot 1] " + opening).strip()
        if authority is not None:
            scoped = [f"For {item['role']}, <Picture {item['picture']}> supplies {item['traits']}" + (f"; exclude {item['exclude']}" if item["exclude"] else "") + "." for item in authority]
            selected["retention_analysis"] += "\n\nRole authority. " + " ".join(scoped) + " Source pose, framing and illumination are not retained; the shot's stated location and lighting control the scene."
        if beats is not None:
            selected["overall_soundscape"] = "Preserve the audible content and timing of the supplied <Audio 1> excerpt for this interval. Add no unprovided ambience, sound effects or vocal words."
            selected["non_diegetic_music"] = "Add no new or replacement score. Retain music only where it is audible in the supplied <Audio 1>; a voice-only reference does not request background music."
        else:
            for key in ("overall_soundscape", "non_diegetic_music"):
                selected[key] = planning._rebase_embedded_timestamps(selected[key], local, (end - start) / 24)
        native = director._rebuild_minimax_h3_ref_prompt(selected)
        shots.append({"id": f"shot_{start:09d}", "start_frame": start, "end_frame": end, "boundary": boundary,
                      "brief": beat["action"] if beat else planning._remove_leading_timestamp(block), "prompt_format": "minimax_h3_ref2va",
                      "prompt": native, "authored_prompt": native})
    return shots


def _validated_chapter_prompt(packet, duration, brief, manifest, count, dialogue_mode):
    native = str(packet.get("minimax_h3_prompt", ""))
    errors = director._minimax_h3_prompt_validation_reasons(native, duration, user_prompt=brief, minimax_h3_mode="ref2va",
        reference_manifest=manifest, minimax_h3_shot_count=str(count), minimax_h3_dialogue_mode=dialogue_mode)
    metadata = packet.get("metadata", {})
    if metadata.get("ready_for_generation") is not True:
        errors.append("Director did not approve its native prompt")
    if metadata.get("used_template_fallback") is not False or metadata.get("fallback_reason"):
        errors.append("a model-authored screenplay is required; template fallback is blocked")
    if metadata.get("json_parse_valid") is not True or metadata.get("salvage_warning") or metadata.get("plain_text_salvage"):
        errors.append("the Director response must be complete strict JSON")
    if errors:
        raise ValueError("Director screenplay needs correction before rendering: " + "; ".join(errors))
    return native


_FILM_DIRECTOR_SKILL = Path(__file__).parent / "skills" / "minimax_h3_film_director" / "SKILL.md"


def _film_director_skill():
    try:
        recipe = _FILM_DIRECTOR_SKILL.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ValueError(f"The bundled MiniMax H3 Film Director recipe is unavailable: {exc}") from exc
    if not recipe:
        raise ValueError("The bundled MiniMax H3 Film Director recipe is empty.")
    return recipe


def _film_director_slots(total_frames, shot_count=3):
    if not isinstance(total_frames, int) or not 15 * 24 <= total_frames <= 30 * 24:
        raise ValueError("The Film Director pilot must be between 15 and 30 seconds.")
    boundaries = [round(total_frames * index / shot_count) for index in range(shot_count + 1)]
    slots = []
    for index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        if end - start < 5 * 24 or end - start > 15 * 24:
            raise ValueError("Each Film Director shot must fit MiniMax H3's five-to-fifteen-second window.")
        slots.append({"id": f"shot_{start:09d}", "start_frame": start, "end_frame": end,
                      "duration_seconds": (end - start) / 24})
    return slots


def _film_native_ref2va_prompt(direction, references, concept, visual_motifs):
    if not isinstance(direction, str) or not direction.strip():
        raise ValueError("Every Film Director shot needs one concise visual direction.")
    if re.search(
        r"(?im)^\s*(?:subject_definitions|summary|retention_analysis|detailed_description|overall_soundscape|non_diegetic_music)\s*:",
        direction,
    ):
        raise ValueError(
            "Film Director directions must not contain native H3 section headings; the host compiles those fields."
        )
    direction = " ".join(direction.split())
    if len(direction) > 1400 or re.search(r"\[Shot\s+\d+\]|<Picture\s+\d+\s*>|<Subject\s+\d+\s*>", direction, flags=re.IGNORECASE):
        raise ValueError("Shot directions must be concise prose without native H3 labels; the host adds those labels deterministically.")

    definitions = [
        f"<Picture {item['picture']}>: {item['role']}. Use this source only for its assigned visual role; its pose and composition are not frame locks."
        for item in references
    ]
    definitions.append("<Audio 1>: approved soundtrack excerpt; audible content and timing authority.")
    retention = [
        f"<Picture {item['picture']}>: fully_preserved - retain the visible traits assigned to this reference role without importing unrelated source content."
        for item in references
    ]
    retention.append("<Audio 1>: fully_copy - retain the approved excerpt without inventing lyrics, dialogue, or replacement source audio.")
    sections = {
        "subject_definitions": "\n".join(definitions),
        "summary": f"[reference generation + audio reference] {concept.strip()} Visual continuity motif: {visual_motifs.strip()}.",
        "retention_analysis": "\n".join(retention),
        "detailed_description": f"[Shot 1] {direction}",
        "overall_soundscape": "Keep synchronized sounds attached to visible causes. Use <Audio 1> as the only approved source for audible content; add no dialogue or unrelated source audio.",
        "non_diegetic_music": "Retain only music already present in the approved <Audio 1>; add no replacement or invented score.",
    }
    prompt = director._rebuild_minimax_h3_ref_prompt(sections)
    parsed = director._minimax_h3_ref_sections(prompt)
    if parsed is None or any(not text.strip() for text in parsed.values()):
        raise ValueError("The Film Director host could not compile a complete native H3 prompt.")
    shot_numbers = re.findall(r"\[Shot\s+(\d+)\]", parsed["detailed_description"])
    declared = {int(item["picture"]) for item in references}
    defined = {int(number) for number in re.findall(r"<Picture\s+(\d+)\s*>", parsed["subject_definitions"], flags=re.IGNORECASE)}
    used = {int(number) for number in re.findall(r"<Picture\s+(\d+)\s*>", prompt, flags=re.IGNORECASE)}
    if shot_numbers != ["1"] or defined != declared or used - declared:
        raise ValueError("The compiled shot must contain one opening and every ordered reference exactly.")
    return prompt


def _film_director_plan(value, slots, references):
    if not isinstance(value, dict) or not isinstance(value.get("concept"), str) or not value["concept"].strip():
        raise ValueError("Film Director needs a concise concept string.")
    if not isinstance(value.get("visual_motifs"), str) or not value["visual_motifs"].strip():
        raise ValueError("Film Director needs a visual_motifs string for continuity across the three shots.")
    shots = value.get("shots")
    if not isinstance(shots, list) or len(shots) != len(slots):
        raise ValueError(f"Return exactly {len(slots)} ordered Film Director shots.")
    planned = []
    for index, (shot, slot) in enumerate(zip(shots, slots)):
        if not isinstance(shot, dict) or shot.get("slot_id") != slot["id"]:
            raise ValueError("Film Director shot IDs must match the supplied ordered slots exactly.")
        boundary = shot.get("boundary", "cut" if index == 0 else "continue")
        if boundary not in {"cut", "continue"} or (index == 0 and boundary != "cut"):
            raise ValueError("The first Film Director shot must be a cut; later shots must use cut or continue.")
        brief = shot.get("brief")
        if not isinstance(brief, str) or not brief.strip():
            raise ValueError(f"{slot['id']} needs one concise visible action for review.")
        prompt = _film_native_ref2va_prompt(shot.get("direction"), references, value["concept"], value["visual_motifs"])
        planned.append({"id": slot["id"], "start_frame": slot["start_frame"], "end_frame": slot["end_frame"],
                        "boundary": boundary, "brief": brief.strip(), "prompt_format": "minimax_h3_ref2va",
                        "prompt": prompt, "authored_prompt": prompt})
    return {"concept": value["concept"].strip(), "visual_motifs": value["visual_motifs"].strip(), "shots": planned}


class VideoStudioScreenplay:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"project_json": ("STRING", {"multiline": True}), "audio_descriptor_path": ("STRING", {"forceInput": True}),
                             "output_directory": ("STRING", {"default": "output/video_studio"})}}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("screenplay_descriptor_path", "treatment_json")
    FUNCTION = "write"
    CATEGORY = CATEGORY

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def write(self, project_json, audio_descriptor_path, output_directory):
        project, brief = _project(project_json)
        audio_path = audio_tools._local_path(audio_descriptor_path)
        audio = sequence._audio_descriptor(audio_path, require_approved=True)
        references = _references(project)
        if not references:
            raise ValueError("Add your reference pictures before Director writes the H3 screenplay.")
        total = round(float(project.get("duration_seconds", 60)) * 24)
        if total == 0:
            total = (audio["excerpt_end_sample"] - audio["excerpt_start_sample"]) * 24 // audio["sample_rate"]
        if total <= 0 or audio["excerpt_start_sample"] + round(total * audio["sample_rate"] / 24) > audio["excerpt_end_sample"]:
            raise ValueError("The screenplay duration must fit the approved soundtrack excerpt.")
        sequence._performance_prompt("", audio, audio["excerpt_start_sample"], audio["excerpt_start_sample"] + round(total * audio["sample_rate"] / 24))
        mode = project.get("shot_count_mode", "auto")
        if mode not in ("auto", "custom"):
            raise ValueError("Choose automatic pacing or a custom shot count.")
        if mode == "custom" and project.get("shot_count") is None:
            raise ValueError("Enter a whole-number custom shot count.")
        slots = _story_slots(total, float(project.get("max_shot_seconds", 8)), sequence._cut_observations(audio, audio_path, total),
                             target_seconds=float(project.get("target_shot_seconds", 8)) if mode == "auto" else 8,
                             shot_count=project.get("shot_count") if mode == "custom" else None)
        runtime = _runtime()
        provenance = _runtime_identity(runtime)
        provenance["screenplay_recipe"] = {"grounding_guard": "off", "thinking_instruction": "off", "max_new_tokens": 2048,
                                           "seed_scope": "execution-local CPU/CUDA RNG; original native runtime sampling"}
        seed = int(project.get("seed", 42))
        request = {"version": VERSION, "brief": brief, "references": references, "seed": seed, "total_frames": total,
                   "orientation": project.get("orientation", "9:16"), "max_shot_seconds": project.get("max_shot_seconds", 8),
                   "planning": {"version": 2, "slots": slots}, "audio": audio, "runtime": provenance}
        identity = audio_tools._digest(request)
        directory = _directory(output_directory) / "screenplays" / identity
        path = directory / "screenplay.json"
        saved = _saved(path, identity)
        if saved is not None:
            return {"ui": {"video_studio": [{"screenplay_descriptor_path": str(path)}]}, "result": (str(path), audio_tools._json(saved["treatment"]))}
        started = time.perf_counter()
        images = _reference_media(references)
        evidence = _audio_evidence(audio, audio_path, 0, total)
        arc_path = directory / "arc.json"
        arc = _saved(arc_path, identity)
        if arc is None:
            authority = _reference_authority(runtime, references, images, seed, output_directory, provenance)
            response = {"concept": "story idea", "visual_motifs": "recurring visual designs",
                        "initial_state": {"subjects": "named subjects and current pose", "location": "opening setting", "lighting": "chosen story lighting"},
                        "beats": [{"id": slot["id"], "boundary": "continue" if index else "cut", "cut_reason": "",
                                   "action": "one advancing action with visible physical evidence",
                                   "exit_state": {"subjects": "named subjects and resulting pose", "location": "resulting setting", "lighting": "resulting lighting"}}
                                  for index, slot in enumerate(slots)]}
            prompt = (f"Direct ONE evolving music-video story in exactly {len(slots)} ordered beats, ending at project frame {total}. "
                      "Use the creative brief, supplied reference descriptions and approved song as inspiration. Develop one opening, progression and ending across the entire excerpt; only the final beat resolves it. "
                      "Chapter boundaries are production batches, never story restarts.\n"
                      "Use each fixed reference role's described identity/design and exclusions. Source pose, opening composition and illumination do not constrain the story. "
                      "Choose location and lighting for the narrative; keep them through continuing actions unless the action explicitly causes a visible transition.\n"
                      "Each action describes one new event with concrete physical evidence: who moves, the path/contact, and any effect visibly present through that movement. "
                      "For example, a hovering object stays clear of the hand throughout its turn; a light trail remains visible behind its path. Do not copy example events into this story. "
                      "exit_state describes the resulting subject poses, location and lighting; do not hide subjects or handled objects needed by the next action.\n"
                      "The first beat starts at initial_state. Later beats default to continue and start automatically at the preceding exit_state; do not supply entry_state or repeat the opening. "
                      "A later deliberate cut requires cut_reason and an additional opening_state object of the same three-field shape. Otherwise omit opening_state. "
                      "Camera handoffs are prepared automatically. Do not write handoff or visible_requirements fields.\n"
                      "Measured audio events are evidence. Unaligned lyrics provide theme only, not word positions. Do not rewrite or generate audio. "
                      f"Return only valid JSON with exactly {len(slots)} beats. Keep every supplied slot ID and its order, including the final slot {slots[-1]['id']}. "
                      "Complete all descriptive fields below with concise original content; the values show the shape, not a story to copy.\nCreative brief:\n" + brief
                      + "\nFixed reference descriptions:\n" + audio_tools._json(authority)
                      + "\nApproved lyrics (thematic unless aligned):\n" + str(audio.get("lyrics", ""))
                      + "\nOrdered slots on the authoritative 24 fps project clock:\n" + audio_tools._json(slots)
                      + "\nMeasured excerpt:\n" + audio_tools._json(evidence)
                      + "\nRequired JSON shape:\n" + json.dumps(response, ensure_ascii=False, separators=(",", ":")))
            arc = _save(arc_path, _json_response(runtime, prompt, None, seed, "screenplay arc", lambda value: _arc(value, slots, authority), max(2048, 320 * len(slots)),
                                              directory / "failed_arc.json"), identity)
        manifest = _manifest(references, True, arc["reference_authority"])
        chapter_count = slots[-1]["chapter"]
        shots, chapters = [], []
        definitions = "Use the supplied reference roles and establish stable Subject tags."
        for index in range(chapter_count):
            sequence.mm.throw_exception_if_processing_interrupted()
            beats = [beat for beat in arc["beats"] if beat["chapter"] == index + 1]
            start, end = beats[0]["start_frame"], beats[-1]["end_frame"]
            chapter_path = directory / f"chapter_{index + 1:04d}.json"
            chapter_identity = audio_tools._digest({"screenplay": identity, "arc": arc["identity"], "start_frame": start,
                                                   "preceding_chapter": chapters[-1]["identity"] if chapters else None})
            chapter = _saved(chapter_path, chapter_identity)
            if chapter is None:
                report = _audio_evidence(audio, audio_path, start, end)
                count = len(beats)
                allotted = []
                for beat in beats:
                    milliseconds = round((beat["start_frame"] - start) * 1000 / 24)
                    stamp = f"{milliseconds // 60000:02d}:{milliseconds // 1000 % 60:02d}.{milliseconds % 1000:03d}"
                    allotted.append({**beat, "local_start": stamp, "duration_seconds": (beat["end_frame"] - beat["start_frame"]) / 24})
                next_actions = []
                for current, following in zip(arc["beats"], arc["beats"][1:]):
                    if current["chapter"] == index + 1 and following["boundary"] == "continue":
                        next_actions.append({"outgoing_shot": current["id"], "next_entry_state": following["entry_state"], "next_action": following["action"]})
                prompt = (brief + "\n\nDirect chapter " + str(index + 1) + " of " + str(chapter_count)
                          + f", project seconds {start / 24:g} to {end / 24:g}; its LOCAL clock starts at zero. "
                          + f"Author exactly {count} native camera shots. Shot 1 opens without a timestamp; every later cut has an explicit At MM:SS.mmm start instant on this chapter's local clock. "
                          + "Use the exact supplied local_start for each later Shot marker. Each native shot corresponds to ONE allotted beat, with that beat's entry state, new action and exit state. "
                          + "These slots are bounded generation windows: continue preserves the same evolving action across the boundary, while cut is an intentional edit. "
                          + "Do not re-establish an opening pose, replay a transformation or introduce a camera cut inside a continued beat. "
                          + "Describe the assigned action with a specific camera, setting, lighting and composition. Preserve identity while allowing pose, framing and setting to advance. "
                          + "Use the exact per-role source and concrete traits in the supplied reference authority; never import an alternate actor or creature from an image assigned to another role. "
                          + "Reference illumination, source camera staging and incidental cast are excluded. Carry the allotted location and lighting across Continue; change them only through the allotted action. "
                          + "Write the action's physical evidence into the staging and obey handoff framing in the final view. A camera move must leave the needed subjects/props readable for the next continued action. "
                          + "Do not add earlier events, future events or a chapter-level opening and resolution. The allotted exit state is the endpoint. "
                          + "Keep subject_definitions identity-only and retention_analysis about reference attributes, never the plot. The detailed_description prefix describes visual style only. "
                          + "Keep summary concise and limited to these allotted events; put timed actions only in detailed_description. "
                          + "The supplied Audio1 is the audible authority. Do not invent ambient effects, a replacement score, dialogue or singing words; a supplied voice-only guide is not music. Keep instrumental spans non-vocal. "
                          + "Any next-action context below is for OUTGOING FRAMING ONLY: keep its needed subjects and props visible in their current state, never perform that later action early.\nPersistent visual motifs:\n" + arc["visual_motifs"]
                          + "\nStable per-role reference authority:\n" + audio_tools._json(arc["reference_authority"])
                          + "\nEstablished subject definitions:\n" + definitions
                          + "\nAllotted story beats (the complete action authority for this chapter):\n" + audio_tools._json(allotted)
                          + "\nNext-action context FOR FRAMING ONLY:\n" + audio_tools._json(next_actions))
                context = director.DiffusionGemmaH3ReferenceContext().build(prompt, manifest, reference_images=images)[0]
                target = director.TargetProfileConfig(target_profile="minimax_h3", minimax_h3_mode="ref2va", target_duration_seconds=(end - start) / 24,
                    minimax_h3_shot_count=str(count), audio_mode="explicit_sound_design", audio_guidance="Follow the approved <Audio 1> excerpt and the verified performance mode. Do not create replacement music or extra dialogue.",
                    minimax_h3_dialogue_mode="auto" if audio.get("performance_mode") == "On-screen dialogue" else "off")
                chapter_seed = (seed + index) & ((1 << 64) - 1)
                cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
                with torch.random.fork_rng(devices=cuda_devices, enabled=True):
                    torch.manual_seed(chapter_seed)
                    if cuda_devices:
                        torch.cuda.manual_seed_all(chapter_seed)
                    result = director.DiffusionGemmaCoTGenerator().generate(runtime, context, target, 0.45, "cinematic", 1.0, "off", 2048,
                        director_cache_mode="reuse", grounding_guard_mode="off", grounding_guard_config={"mode": "off", "seed": chapter_seed},
                        measured_audio_report_json=audio_tools._json(report))
                packet = json.loads(result[0])
                try:
                    native = _validated_chapter_prompt(packet, (end - start) / 24, prompt, manifest, count, target.minimax_h3_dialogue_mode)
                    chapter_shots = _chapter_shots(native, start, end, beats, arc["reference_authority"])
                    for shot in chapter_shots:
                        shot["references"] = references
                except ValueError as exc:
                    failure_path = directory / f"failed_chapter_{index + 1:04d}.json"
                    metadata = packet.get("metadata", {})
                    audio_tools._write_json(failure_path, {"schema": "video_studio.director_failure.v1", "request_identity": chapter_identity,
                        "start_frame": start, "end_frame": end, "error": str(exc)[:4000],
                        "native_prompt": str(packet.get("minimax_h3_prompt", ""))[:16000],
                        "raw_response": str(result[2])[:24000] if len(result) > 2 else "",
                        "metadata": {key: metadata.get(key) for key in ("ready_for_generation", "used_template_fallback", "json_parse_valid", "salvage_warning", "blocked_reasons", "grounding_status")}})
                    raise ValueError(f"{exc}. Diagnostic saved to {failure_path}") from exc
                chapter = _save(chapter_path, {"start_frame": start, "end_frame": end, "prompt": native,
                    "shots": chapter_shots, "measured_audio": report, "director_metadata": packet.get("metadata", {})}, chapter_identity)
            shots.extend(chapter["shots"])
            chapters.append({"start_frame": start, "end_frame": end, "path": str(chapter_path), "identity": chapter["identity"]})
            definitions = director._minimax_h3_ref_sections(chapter["prompt"])["subject_definitions"]
        treatment = {"brief": brief, "shots": shots, "director": {"schema": "video_studio.screenplay.v1", "screenplay_descriptor_path": str(path),
            "request_identity": identity, "concept": arc["concept"], "story_arc": {key: arc[key] for key in ("concept", "visual_motifs", "reference_authority", "beats")}, "chapters": chapters, "provenance": provenance}}
        saved = _save(path, {"schema": "video_studio.screenplay.v1", "approved": False, "treatment": treatment,
            "audio_waveform_sha256": audio["waveform_sha256"], "excerpt_start_sample": audio["excerpt_start_sample"], "excerpt_end_sample": audio["excerpt_end_sample"],
            "provenance": provenance, "timings": {"director_seconds": time.perf_counter() - started}}, identity)
        return {"ui": {"video_studio": [{"screenplay_descriptor_path": str(path)}]}, "result": (str(path), audio_tools._json(saved["treatment"]))}


class VideoStudioFilmDirector:
    """One-call, review-first three-shot film plan for the existing H3 sequence renderer."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "project_json": ("STRING", {"multiline": True}),
            "audio_descriptor_path": ("STRING", {"forceInput": True}),
            "duration_seconds": ("FLOAT", {"default": 24.0, "min": 15.0, "max": 30.0, "step": 0.5}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}),
            "output_directory": ("STRING", {"default": "output/video_studio"}),
        }}

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "FLOAT")
    RETURN_NAMES = ("film_plan_descriptor_path", "treatment_json", "references_json", "report_json", "duration_seconds")
    FUNCTION = "direct"
    CATEGORY = CATEGORY
    DESCRIPTION = "Create a reviewable three-shot MiniMax H3 Ref2VA film plan with one planning call and at most one focused repair, then pass it to Video Studio — Plan H3 Sequence."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def direct(self, project_json, audio_descriptor_path, duration_seconds=24.0, seed=42,
               output_directory="output/video_studio"):
        project, brief = _project(project_json)
        audio_path = audio_tools._local_path(audio_descriptor_path)
        audio = sequence._audio_descriptor(audio_path, require_approved=True)
        references = _references(project)
        if not references:
            raise ValueError("Add at least one ordered picture reference before directing the film pilot.")
        duration = float(duration_seconds)
        if not math.isfinite(duration) or not 15 <= duration <= 30:
            raise ValueError("The Film Director pilot must be between 15 and 30 seconds.")
        total_frames = round(duration * 24)
        audio_samples = round(total_frames * int(audio["sample_rate"]) / 24)
        if int(audio["excerpt_start_sample"]) + audio_samples > int(audio["excerpt_end_sample"]):
            raise ValueError("The Film Director duration must fit the approved soundtrack excerpt.")
        sequence._performance_prompt("", audio, int(audio["excerpt_start_sample"]), int(audio["excerpt_start_sample"]) + audio_samples)
        slots = _film_director_slots(total_frames, 3)
        recipe = _film_director_skill()
        recipe_digest = audio_tools._digest(recipe)
        provenance = _runtime_identity()
        provenance["film_director_recipe_sha256"] = recipe_digest
        provenance["film_director_recipe"] = {"planning_calls": 1, "max_focused_repairs": 1,
                                               "grounding_guard": "off", "thinking_instruction": "off"}
        audio_identity = {key: audio.get(key) for key in ("waveform_sha256", "excerpt_start_sample", "excerpt_end_sample", "sample_rate", "performance_mode", "alignment")}
        request = {"schema": "video_studio.film_director.request.v1", "brief": brief, "references": references,
                   "audio": audio_identity, "duration_frames": total_frames, "slots": slots, "seed": int(seed),
                   "recipe_sha256": recipe_digest, "runtime": provenance}
        identity = audio_tools._digest(request)
        directory = _directory(output_directory) / "film_directors" / identity
        path = directory / "film_plan.json"
        saved = _saved(path, identity)
        if saved is not None:
            report = {"schema": "video_studio.film_director.report.v1", "approved": False,
                      "shots": len(saved["treatment"]["shots"]), "duration_seconds": total_frames / 24,
                      "director_calls": 0, "director_calls_max": 2, "cache_hit": True}
            return {"ui": {"video_studio": [{"film_plan_descriptor_path": str(path)}]},
                    "result": (str(path), audio_tools._json(saved["treatment"]), audio_tools._json(references), audio_tools._json(report), total_frames / 24)}

        runtime = _runtime()
        comparable_provenance = {key: value for key, value in provenance.items()
                                 if key not in {"film_director_recipe_sha256", "film_director_recipe"}}
        if _runtime_identity(runtime) != comparable_provenance:
            director._maybe_unload(runtime)
            raise ValueError("The in-process DiffusionGemma model changed during Film Director setup. Queue the plan again.")
        images = _reference_media(references)
        manifest = _manifest(references, with_audio=True)
        evidence = _audio_evidence(audio, audio_path, 0, total_frames)
        skeleton = {"concept": "One sentence describing the film's central visual idea.",
                    "visual_motifs": "A compact continuity motif carried across all three shots.",
                    "shots": [{"slot_id": slot["id"], "boundary": "cut" if index == 0 else "continue",
                               "brief": "One visible action that advances the story in this shot.",
                               "direction": "A concise prose direction with the starting state, visible action and result, camera, setting, lighting, and synchronized sound."}
                              for index, slot in enumerate(slots)]}
        prompt = (
            "You are directing a short, coherent film for MiniMax H3. Make exactly three ordered shots covering the supplied frame slots from first frame to last. "
            "Author the story and cinematic action only. The host will add reference/audio definitions, retention policy, and the exact native H3 section structure. "
            "For each shot, write a concise plain-prose direction; do not return H3 headings, Picture/Subject/Audio tags, timestamps, Shot labels, Markdown, or code fences. "
            "The first shot begins at the film opening. Later shots marked continue carry the prior shot's subject positions and scene state forward; use cut only for a deliberate editorial change. "
            "Resolve the final action and finish on a clear visual state. Keep each direction to one or two direct sentences, with a physical action and result, readable camera framing/movement, location and lighting. "
            "Use only the supplied visual roles; do not invent dialogue, lyrics, additional music, or new source audio. Put any synchronized sound only where its visible cause is described. "
            "Return one JSON object with exactly concept, visual_motifs, and shots. Each shot has exactly slot_id, boundary, brief, and direction. Do not change IDs, ordering, or shot count.\n\n"
            "DIRECTOR RECIPE:\n" + recipe + "\n\n"
            "Creative brief:\n" + brief + "\n\n"
            "Ordered reference roles:\n" + manifest + "\n\n"
            "Approved soundtrack evidence (the audio waveform itself is applied later by the sequence renderer):\n" + audio_tools._json(evidence) + "\n\n"
            "Fixed 24 fps slots:\n" + audio_tools._json(slots) + "\n\n"
            "Required JSON shape:\n" + audio_tools._json(skeleton)
        )
        started = time.perf_counter()
        calls_used = []
        validated = _json_response(runtime, prompt, images, int(seed), "film director shot plan",
            lambda value: _film_director_plan(value, slots, references), 2048,
            directory / "failed_film_plan.json",
            "Return exactly one corrected JSON object. Keep the original concept, ordered slots, and every valid creative choice; fix only the schema or native H3 contract errors named above.",
            calls_used)
        treatment = {"brief": brief, "duration_seconds": total_frames / 24, "shots": validated["shots"],
                     "director": {"schema": "video_studio.film_director.v1", "descriptor_path": str(path),
                                  "request_identity": identity, "concept": validated["concept"],
                                  "visual_motifs": validated["visual_motifs"], "approved": False,
                                  "slots": slots, "model_calls": calls_used[0], "provenance": provenance}}
        timings = {"director_seconds": time.perf_counter() - started}
        saved = _save(path, {"schema": "video_studio.film_director.v1", "approved": False,
            "treatment": treatment, "references": references, "audio": audio_identity,
            "provenance": provenance, "timings": timings}, identity)
        report = {"schema": "video_studio.film_director.report.v1", "approved": False,
                  "shots": len(treatment["shots"]), "duration_seconds": total_frames / 24,
                  "director_calls": calls_used[0],
                  "director_calls_max": 2, "cache_hit": False, "timings": timings}
        return {"ui": {"video_studio": [{"film_plan_descriptor_path": str(path)}]},
                "result": (str(path), audio_tools._json(saved["treatment"]), audio_tools._json(references), audio_tools._json(report), total_frames / 24)}


NODE_CLASS_MAPPINGS = {"VideoStudioSongDraft": VideoStudioSongDraft, "VideoStudioScreenplay": VideoStudioScreenplay,
                       "VideoStudioFilmDirector": VideoStudioFilmDirector}
NODE_DISPLAY_NAME_MAPPINGS = {"VideoStudioSongDraft": "Video Studio — Draft Song", "VideoStudioScreenplay": "Video Studio — Write H3 Screenplay",
                              "VideoStudioFilmDirector": "Video Studio — Direct H3 Film (3 Shot Pilot)"}
