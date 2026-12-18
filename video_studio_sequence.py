"""File-backed MiniMax H3 sequences; decoded frames never become graph outputs."""

from __future__ import annotations

from contextlib import contextmanager
import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path
from fractions import Fraction
import time
import threading
import uuid

import av
import numpy as np
from PIL import Image, ImageOps
import psutil
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

import comfy.model_management as mm
import folder_paths
import nodes as core_nodes
from comfy_extras.nodes_custom_sampler import BasicGuider, BasicScheduler, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo, MiniMaxH3SigmaShift, align_frame_count

if __package__:
    from .production_planning_nodes import _section_map, _render_sections, _rebase_embedded_timestamps, _validate_source_timestamps
else:
    from production_planning_nodes import _section_map, _render_sections, _rebase_embedded_timestamps, _validate_source_timestamps


CATEGORY = "prompt/diffusiongemma/video_studio"
VERSION = 1


def _resolve_comfy_core_nodes(imported_module):
    """Resolve ComfyUI's loader classes when this custom node shadows `nodes`.

    ComfyUI normally imports its top-level ``nodes`` module before custom
    nodes. Unit discovery can import this package first, however, and then the
    same bare name resolves to this package's prompt-builder ``nodes.py``.
    Reuse the already loaded host module in ComfyUI; only load the host file
    explicitly when the imported module came from elsewhere.
    """
    folder_paths_path = getattr(folder_paths, "__file__", None)
    if not isinstance(folder_paths_path, str) or not folder_paths_path:
        return imported_module
    host_nodes_path = Path(folder_paths_path).resolve().parent / "nodes.py"
    try:
        imported_path = Path(imported_module.__file__).resolve()
    except (AttributeError, OSError, TypeError):
        imported_path = None
    if imported_path == host_nodes_path or not host_nodes_path.is_file():
        return imported_module

    cached = sys.modules.get("_diffusiongemma_comfy_core_nodes")
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location("nodes", host_nodes_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load ComfyUI core nodes from {host_nodes_path}")
    host_module = importlib.util.module_from_spec(spec)
    previous_nodes = sys.modules.get("nodes")
    sys.modules["nodes"] = host_module
    try:
        spec.loader.exec_module(host_module)
    finally:
        if previous_nodes is None:
            sys.modules.pop("nodes", None)
        else:
            sys.modules["nodes"] = previous_nodes
    execution_module = sys.modules.get("execution")
    if execution_module is not None and getattr(execution_module, "nodes", None) is previous_nodes:
        # If discovery imported Comfy's validator before loading core nodes,
        # make its registry point at the same real host module as this Studio.
        execution_module.nodes = host_module
    sys.modules["_diffusiongemma_comfy_core_nodes"] = host_module
    return host_module


core_nodes = _resolve_comfy_core_nodes(core_nodes)

# ResolutionSelector at 2 MP, rounded to H3's 32-pixel grid.
GENERATION_SIZES = {
    "16:9": (1920, 1088),
    "9:16": (1088, 1920),
    "1:1": (1440, 1440),
    "4:3": (1664, 1248),
    "3:4": (1248, 1664),
    "3:2": (1760, 1184),
    "2:3": (1184, 1760),
    "21:9": (2208, 960),
}
RECIPES = {
    "Baseline 7-step": {"steps": 7, "sampler": "euler_ancestral", "scheduler": "simple", "denoise": 1.0, "video_shift": 12.0, "audio_shift": 3.0, "lora_strength": 0.75, "ref_image_size": "match", "easycache": False, "qualification": "existing baseline; 2MP sequence qualification pending"},
    "Turbo 4-step (unqualified)": {"steps": 4, "sampler": "euler", "scheduler": "simple", "denoise": 1.0, "video_shift": 12.0, "audio_shift": 3.0, "lora_strength": 1.0, "ref_image_size": "match", "easycache": False, "source": "https://github.com/ModelTC/Minimax-H3-Turbo/blob/main/example_workflows/video_minimax_h3_ref2v_lightx2v_turbo.json", "qualification": "official 544p recipe; 2MP sequence quality and speed unqualified"},
}
REF2VA_LORA = "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
_MODEL_FILE_HASHES = {}
SAMPLING_DEPENDENCIES = (
    "comfy_extras/nodes_minimax_h3.py", "comfy_extras/nodes_custom_sampler.py",
    "comfy/ldm/minimax/model.py", "comfy/ldm/minimax/vae.py", "comfy/ldm/minimax/audio_vae.py",
    "comfy/text_encoders/minimax.py", "comfy/samplers.py", "comfy/sample.py", "comfy/sampler_helpers.py",
    "comfy/model_sampling.py", "comfy/k_diffusion/sampling.py", "comfy/ldm/modules/attention.py",
    "comfy/quant_ops.py", "comfy/ops.py", "nodes.py", "custom_nodes/comfyui-kjnodes/nodes/model_optimization_nodes.py",
)


def _sampling_implementation(source_path=None):
    source = Path(source_path or __file__).read_text(encoding="utf-8")
    names = {"_read_audio_slice", "_resize_reference", "_load_references", "_sample_shot"}
    functions = {node.name: hashlib.sha256(ast.get_source_segment(source, node).encode()).hexdigest() for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name in names}
    if functions.keys() != names:
        raise ValueError("Sampling source is missing a required implementation function.")
    app = Path(__file__).resolve().parents[2]
    return {"schema": "video_studio.sampling_implementation.v1", "functions": functions, "dependencies": {path: _file_hash(app / path) for path in SAMPLING_DEPENDENCIES}, "versions": {"torch": torch.__version__, "av": av.__version__}}


@contextmanager
def _measure_stage(measurements, name):
    process = psutil.Process()
    initial_rss = process.memory_info().rss
    peak_rss = initial_rss
    stop = threading.Event()
    cuda_started = torch.cuda.is_initialized()
    if cuda_started:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    def sample_rss():
        nonlocal peak_rss
        while not stop.wait(0.05):
            peak_rss = max(peak_rss, process.memory_info().rss)

    monitor = threading.Thread(target=sample_rss, daemon=True)
    monitor.start()
    started = time.perf_counter()
    try:
        yield
    finally:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        stop.set()
        monitor.join()
        final_rss = process.memory_info().rss
        measurements[name] = {"wall_seconds": elapsed, "rss_start_bytes": initial_rss, "rss_end_bytes": final_rss, "peak_sampled_rss_bytes": max(peak_rss, final_rss), "rss_poll_seconds": 0.05}
        if torch.cuda.is_initialized():
            measurements[name].update({"peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(), "cuda_peak_scope": "stage" if cuda_started else "CUDA context initialization through stage end"})


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _model_file_hash(path):
    path = Path(path).resolve(strict=True)
    before = path.stat()
    signature = (before.st_size, before.st_mtime_ns)
    cached = _MODEL_FILE_HASHES.get(str(path))
    if cached and cached[:2] == signature:
        return cached[2]
    digest = _file_hash(path)
    after = path.stat()
    if (after.st_size, after.st_mtime_ns) != signature:
        raise ValueError(f"Model file changed while fingerprinting: {path.name}")
    _MODEL_FILE_HASHES[str(path)] = (*signature, digest)
    return digest


def _read(path, schema=None):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or (schema and value.get("schema") != schema):
        raise ValueError(f"Expected {schema or 'a JSON object'}: {path}")
    return value


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        temporary.write_text(_json(value), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class _ProcessingProgress:
    def __init__(self, directory, source_path):
        self.path = Path(directory) / "progress.json"
        self.state = {"schema": "video_studio.processing_progress.v1", "source_path": str(Path(source_path).resolve()), "started_at": time.time()}
        self.last_write = 0.0

    def update(self, phase, label, current=None, total=None, **details):
        now = time.monotonic()
        changed = (phase, label) != (self.state.get("phase"), self.state.get("label"))
        if not changed and current != total and now - self.last_write < 0.25:
            return
        self.state.update(phase=phase, label=label, current=current, total=total,
            percent=round(100 * current / total, 1) if current is not None and total else None,
            updated_at=time.time(), **details)
        try:
            _atomic_json(self.path, self.state)
        except PermissionError as error:
            # Windows progress readers can briefly block replacement; the next update catches up.
            if getattr(error, "winerror", None) not in (5, 32, 33):
                raise
        self.last_write = now


def _artifact_path(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Video Studio artifact path escapes its output directory.")
    return path


def _source_path(value, owner):
    path = Path(value)
    return (path if path.is_absolute() else Path(owner).parent / path).resolve(strict=True)


def _audio_descriptor(path, require_approved=False):
    audio = _read(path, "video_studio.audio.v1")
    if require_approved and audio.get("approved") is not True:
        raise ValueError("Approve the selected soundtrack before rendering.")
    sr = int(audio["sample_rate"])
    count = int(audio["sample_count"])
    start, end = int(audio["excerpt_start_sample"]), int(audio["excerpt_end_sample"])
    if sr <= 0 or not 0 <= start < end <= count:
        raise ValueError("The soundtrack sample clock or excerpt is invalid.")
    for key in ("master_path", "guide_path", "delivery_path"):
        _source_path(audio[key], path)
    return audio


def _references(value, owner):
    refs = json.loads(value) if isinstance(value, str) else value
    if not isinstance(refs, list) or not 1 <= len(refs) <= 8:
        raise ValueError("Provide one to eight clean identity/product reference images.")
    result = []
    for index, ref in enumerate(refs):
        ref = {"path": ref} if isinstance(ref, str) else dict(ref)
        path = _source_path(ref["path"], owner)
        digest = _file_hash(path)
        if ref.get("sha256") and ref["sha256"] != digest:
            raise ValueError(f"Reference image changed: {path.name}")
        roles = ref.get("roles", [str(ref.get("role", "clean identity and appearance authority"))])
        if not isinstance(roles, list) or not roles or any(not isinstance(role, str) or not role.strip() for role in roles):
            raise ValueError("Reference roles must be a nonempty list of role labels.")
        roles = list(dict.fromkeys(roles))
        result.append({"path": str(path), "sha256": digest, "role": "; ".join(roles), "roles": roles, "picture": index + 1})
    return result


def normalize_references(refs):
    """Merge repeated files without merging the subjects or roles they depict."""
    normalized, picture_map, positions = [], {}, {}
    roles = []
    for ordinal, ref in enumerate(refs, 1):
        digest = ref["sha256"]
        if digest not in positions:
            positions[digest] = len(normalized)
            normalized.append(dict(ref, picture=len(normalized) + 1))
            roles.append([])
        index = positions[digest]
        for role in ref.get("roles", [ref["role"]]):
            if role not in roles[index]:
                roles[index].append(role)
        normalized[index]["role"] = "; ".join(roles[index])
        normalized[index]["roles"] = list(roles[index])
        picture_map[ordinal] = index + 1
    return normalized, picture_map


def remap_picture_tags(prompt, picture_map):
    def picture(match):
        ordinal = int(match.group(1))
        if ordinal not in picture_map:
            raise ValueError(f"The Director scene uses <Picture {ordinal}>. Restore that reference or remove its use from the H3 scene script.")
        return f"<Picture {picture_map[ordinal]}>"
    return re.sub(r"<Picture (\d+)>", picture, prompt)


def _reference_order(refs, layout="clean"):
    clean = [{"sha256": ref["sha256"], "role": ref["role"]} for ref in refs]
    return [{"continuity_tail": True}] + clean if layout == "tail_first" else clean


def _reference_tag_map(item, references):
    current = _reference_order(references, item.get("reference_layout", "clean"))
    bindings = item.get("director_reference_order", _reference_order(references))
    identities = [ref.get("sha256", "continuity_tail") for ref in current]
    return {index + 1: identities.index(ref.get("sha256", "continuity_tail")) + 1 for index, ref in enumerate(bindings) if ref.get("sha256", "continuity_tail") in identities}


def _reference_direction(refs, offset=0):
    return " ".join(f"<Picture {index + 1 + offset}>: {ref['role']}; preserve the depicted identity, appearance and identifying details for this role." for index, ref in enumerate(refs)) + " Keep distinct people, products, props and locations separate unless their assigned roles explicitly describe the same subject. The clean pictures define appearance, not the shot's starting pose, framing or camera position; follow the authored scene for those."


def _boundary_direction(boundary):
    if boundary == "continue":
        return "<Picture 1> is the preceding shot's retained tail: begin from its evolved scene state, pose and spatial relation, then advance the authored action. Do not restart from a clean reference composition; clean references remain the identity and appearance authorities."
    return "Begin a deliberate new editorial shot using the authored action, setting and camera composition, while preserving the identities and appearance assigned to the clean references. Do not recreate the clean reference's staging unless the authored scene requests it."


def _prompt(item, brief, index, duration, audio, references, boundary):
    if item.get("prompt_format") == "minimax_h3_ref2va" or str(item.get("prompt", "")).lstrip().startswith("subject_definitions:"):
        return _director_prompt(item, duration, audio, references, boundary)
    context = str(item.get("brief", brief)).strip()
    source = str(item.get("prompt", context)).strip()
    if context and context not in source:
        source = context + " " + source.removeprefix("[Shot 1] ").strip()
    if not source:
        raise ValueError("Every shot needs a creative brief or an explicit prompt.")
    cameras = (
        "Wide establishing composition, slow physically coherent dolly toward the subject.",
        "Medium three-quarter composition, smooth lateral tracking with natural parallax.",
        "Close detail composition, restrained camera motion and clearly readable subject detail.",
        "Wide composition, gentle arc around the subject with coherent perspective.",
    )
    action = str(item.get("action", "Develop the described action clearly, with natural coherent motion timed to the audible phrasing.")).strip()
    camera = str(item.get("camera", cameras[index % len(cameras)])).strip()
    sound = str(item.get("audio_direction", "Use <Audio 1> as the exact performance timing reference; follow its rhythm, dynamics and audible speech.")).strip()
    mode = str(audio.get("performance_mode", "Natural / audio-led sync"))
    if "Dance" in mode:
        sound += " Concentrate on whole-body choreography; do not invent singing or lip-sync."
    elif "Lyrics" in mode:
        sound += " Articulate only audible words; instrumental intervals remain non-vocal."
    picture_map = _reference_tag_map(item, references)
    source, action, camera, sound = [remap_picture_tags(value, picture_map) for value in (source, action, camera, sound)]
    refs = _reference_direction(references, int(boundary == "continue"))
    continuity = _boundary_direction(boundary)
    body = source if "[Shot " in source else "[Shot 1] " + source
    return f"{body}\nAction: {action}\nCamera: {camera}\nAudio direction: {sound}\nReferences: {refs}\nBoundary: {continuity}\nThis generation covers {duration:.6f} seconds at 24 fps. No unrequested captions, text, logos or watermarks."


_DIRECTOR_GUIDANCE = {
    "subject_definitions": "\n\nReference assignments. ",
    "retention_analysis": "\n\nOpening continuity guidance. ",
    "detailed_description": "\n\nGeneration window. ",
    "overall_soundscape": "\n\nApproved performance guidance. ",
}


def _director_sections(prompt):
    mode, fields, sections = _section_map(prompt)
    if mode != "ref2va" or any(not sections[field] for field in fields):
        raise ValueError("Director scene scripts require all six nonempty H3 Ref2VA sections.")
    return fields, sections


def _director_authored_prompt(prompt):
    fields, sections = _director_sections(prompt)
    for field, marker in _DIRECTOR_GUIDANCE.items():
        sections[field] = sections[field].split(marker, 1)[0].strip()
    return _render_sections(fields, sections)


def _director_prompt(item, duration, audio, references, boundary):
    if any(str(item.get(key, "")).strip() for key in ("action", "camera", "audio_direction")):
        raise ValueError("Edit action, camera and audio direction inside the Director's H3 scene script.")
    authored = _director_authored_prompt(item["prompt"])
    authored = remap_picture_tags(authored, _reference_tag_map(item, references))
    fields, sections = _director_sections(authored)
    sections["detailed_description"] = re.sub(r"(\[Shot 1\])\s+At\s+00:00\.000,?\s*", r"\1 ", sections["detailed_description"], count=1)
    _validate_source_timestamps([sections[field] for field in ("detailed_description", "overall_soundscape", "non_diegetic_music")], duration)
    sections["subject_definitions"] += _DIRECTOR_GUIDANCE["subject_definitions"] + _reference_direction(references, int(boundary == "continue"))
    sections["retention_analysis"] += _DIRECTOR_GUIDANCE["retention_analysis"] + _boundary_direction(boundary)
    if boundary == "continue":
        tail = "<Picture 1>"
        sections["subject_definitions"] += f"\n{tail}: [reference] exact retained final frame of the preceding clean take, used only as soft opening pose and spatial guidance."
        sections["retention_analysis"] += f"\n{tail}: weak_reference - Guide the opening pose and spatial relation; clean references retain identity authority. This does not lock the first frame or preserve motion velocity."
    context_only = [tag for tag in re.findall(r"(?m)^\s*(<Subject \d+>)", sections["subject_definitions"]) if tag not in sections["detailed_description"]]
    sections["detailed_description"] += _DIRECTOR_GUIDANCE["detailed_description"] + f"This generation covers {duration:.6f} seconds at 24 fps. No unrequested captions, text, logos or watermarks."
    if boundary == "continue":
        sections["detailed_description"] += " Continue ongoing action from the retained opening state without repeating its beginning; follow the remaining authored action cues."
    if context_only:
        sections["detailed_description"] += " Reference context for " + ", ".join(context_only) + " is retained only where the authored scene uses it. These definitions do not request extra subjects or a wider view; preserve the authored framing and subject visibility."
    sound = "Use <Audio 1> as the exact performance timing reference; follow the approved audible excerpt without inventing new words."
    mode = str(audio.get("performance_mode", "Natural / audio-led sync"))
    if "Dance" in mode:
        sound += " Concentrate on whole-body choreography; do not invent singing or lip-sync."
    elif "Lyrics" in mode or mode == "On-screen dialogue":
        sound += " Articulate only verified audible words; instrumental and silent intervals remain non-vocal."
    sections["overall_soundscape"] += _DIRECTOR_GUIDANCE["overall_soundscape"] + sound
    return _render_sections(fields, sections)


def _append_performance_guidance(prompt, guidance):
    if prompt.lstrip().startswith("subject_definitions:"):
        fields, sections = _director_sections(prompt)
        sections["overall_soundscape"] += "\n" + guidance.replace("Verified audio timing:", "Verified audio timing.", 1)
        return _render_sections(fields, sections)
    return prompt + "\n" + guidance


def _performance_prompt(prompt, audio, start_sample, end_sample, authored_dialogue=""):
    mode = str(audio.get("performance_mode", ""))
    if "Lyrics" not in mode and mode != "On-screen dialogue":
        if authored_dialogue:
            raise ValueError("Supplied on-screen dialogue requires a verified recording and dialogue performance mode.")
        return prompt
    alignment = audio.get("alignment")
    if not isinstance(alignment, dict) or alignment.get("status") != "verified":
        raise ValueError("Lyrics/dialogue performance requires verified audio alignment before shot planning.")
    sr = int(audio["sample_rate"])
    if int(alignment.get("sample_rate", 0)) != sr:
        raise ValueError("Verified alignment and soundtrack sample rates differ.")
    events = []
    for event in alignment.get("events", []):
        start, end = int(event["start_sample"]), int(event["end_sample"])
        if start < end_sample and end > start_sample:
            events.append({"start_seconds": max(0, start - start_sample) / sr, "end_seconds": (min(end_sample, end) - start_sample) / sr, "text": str(event["text"]), "partial_event": start < start_sample or end > end_sample})
    if authored_dialogue and " ".join(str(authored_dialogue).split()).casefold() not in " ".join(event["text"] for event in events).casefold():
        raise ValueError("Shot dialogue text does not match the verified recording in its time window.")
    if not events:
        return _append_performance_guidance(prompt, "Verified audio timing: this interval has no audible aligned words. Keep the mouth naturally non-vocal.")
    return _append_performance_guidance(prompt, "Verified audible events, local seconds: " + _json(events) + ". Follow <Audio 1>; do not restart a partially overlapping line or invent words in the gaps.")


def _authored_shot_fields(prompt, mode):
    if str(prompt).lstrip().startswith("subject_definitions:"):
        return {"authored_prompt": _director_authored_prompt(prompt), "prompt_format": "minimax_h3_ref2va"}
    markers = (("Action:", "action"), ("Camera:", "camera"), ("Audio direction:", "audio_direction"), ("References:", None), ("Boundary:", None), ("This generation covers ", None), ("Verified audible events, local seconds:", None), ("Verified audio timing:", None))
    lines = str(prompt).splitlines()
    generated = all(any(line.startswith(marker) for line in lines) for marker in ("Action:", "Camera:", "Audio direction:"))
    if not generated:
        if any(line.startswith(marker) for line in lines for marker, field in markers):
            raise ValueError("Put scene text in authored_prompt and edit camera, action and audio direction in their separate fields.")
        return {"authored_prompt": str(prompt).strip()}
    sections = {"authored_prompt": []}
    current = "authored_prompt"
    for line in lines:
        match = next(((marker, field) for marker, field in markers if line.startswith(marker)), None)
        if match:
            marker, current = match
            if current is not None:
                sections[current] = [line[len(marker):].strip()]
        elif current is not None:
            sections[current].append(line)
    fields = {key: "\n".join(values).strip() for key, values in sections.items()}
    if "Dance" in mode:
        fields["audio_direction"] = fields["audio_direction"].removesuffix(" Concentrate on whole-body choreography; do not invent singing or lip-sync.")
    elif "Lyrics" in mode:
        fields["audio_direction"] = fields["audio_direction"].removesuffix(" Articulate only audible words; instrumental intervals remain non-vocal.")
    return fields


def compile_reviewed_shots(sequence, audio_descriptor_path):
    """Resolve editable shot instructions for CPU preview; the caller owns identity and approval."""
    plan = copy.deepcopy(sequence)
    audio_path = Path(audio_descriptor_path).resolve(strict=True)
    audio = _audio_descriptor(audio_path, require_approved=True)
    mode = str(audio.get("performance_mode", ""))
    sr, excerpt_start = int(audio["sample_rate"]), int(audio["excerpt_start_sample"])
    if not plan.get("shots"):
        raise ValueError("Build or add a shot plan before previewing instructions.")
    for index, shot in enumerate(plan["shots"]):
        fields = _authored_shot_fields(shot["prompt"], mode) if "authored_prompt" not in shot else {}
        for key in ("authored_prompt", "action", "camera", "audio_direction", "dialogue", "prompt_format"):
            if key in shot:
                fields[key] = str(shot[key]).strip()
        authored = str(fields.get("authored_prompt", "")).strip()
        parsed = _authored_shot_fields(authored, mode)
        if set(parsed) - {"authored_prompt", "prompt_format"}:
            raise ValueError("authored_prompt contains compiled sections; edit the separate action, camera and audio fields.")
        for key in ("action", "camera", "audio_direction"):
            if fields.get(key) == "":
                fields.pop(key)
        source_refs = _references(shot["references"], audio_path)
        references, _ = normalize_references(source_refs)
        start, end = int(shot["start_frame"]), int(shot["end_frame"])
        audio_start, audio_end = excerpt_start + round(start * sr / 24), excerpt_start + round(end * sr / 24)
        layout = "tail_first" if shot["boundary"] == "continue" else "clean"
        item = {**fields, "prompt": authored, "reference_layout": layout, "director_reference_order": shot.get("director_reference_order", _reference_order(source_refs))}
        prompt = _prompt(item, "", index, (end - start) / 24, audio, references, shot["boundary"])
        prompt = _performance_prompt(prompt, audio, audio_start, audio_end, fields.get("dialogue", ""))
        resolved = _authored_shot_fields(prompt, mode)
        shot.update(resolved, dialogue=fields.get("dialogue", ""), prompt=prompt, references=references, reference_layout=layout, director_reference_order=_reference_order(references, layout), audio_start_sample=audio_start, audio_end_sample=audio_end)
    plan.update(audio_descriptor_path=str(audio_path), audio_waveform_sha256=audio["waveform_sha256"], performance_mode=audio.get("performance_mode", "Natural / audio-led sync"), alignment=audio.get("alignment"), total_frames=int(plan["shots"][-1]["end_frame"]), duration_seconds=int(plan["shots"][-1]["end_frame"]) / 24, actual_cut_frames=[shot["start_frame"] for shot in plan["shots"] if shot["boundary"] == "cut"], approved=True)
    _validate_sequence(plan, audio)
    plan["approved"] = False
    plan.pop("identity", None)
    return plan


def _cut_observations(audio, audio_path, total_frames):
    observations = {}
    sr = int(audio["sample_rate"])
    alignment = audio.get("alignment") or {}
    if alignment.get("status") == "verified" and alignment.get("sample_rate") == sr:
        events = sorted(alignment.get("events", []), key=lambda event: event["start_sample"])
        for index, event in enumerate(events):
            sample = int(event["end_sample"])
            next_start = int(events[index + 1]["start_sample"]) if index + 1 < len(events) else audio["excerpt_end_sample"]
            frame = round((sample - audio["excerpt_start_sample"]) * 24 / sr)
            if next_start - sample >= sr // 4 and 0 < frame < total_frames:
                observations[frame] = {"frame": frame, "sample": sample, "strength": 1.0, "priority": 3, "reasons": ["verified vocal event ends before an audible gap"], "status": "aligned vocal edit proposal; review required"}
    analysis = audio.get("analysis")
    if not isinstance(analysis, dict) or analysis.get("schema") != "video_studio.audio_analysis.v1":
        return sorted(observations.values(), key=lambda item: item["frame"])
    if analysis.get("waveform_sha256") != audio["waveform_sha256"]:
        raise ValueError("Musical cut observations belong to a different soundtrack.")
    for window in analysis.get("windows", []):
        report_path = _source_path(window["report_path"], audio_path)
        report = _read(report_path)
        music = report.get("video_studio_music_observations", {})
        if music.get("schema") == "video_studio.music_observations.v1" and music.get("tempo_source") == "auto" and music.get("manual_grid_used") is False and music.get("time_origin") == "window_samples" and music.get("sample_rate") == sr:
            for event in music.get("events", []):
                kind, confidence = event.get("kind"), float(event.get("confidence", 0))
                basis = "accent_phase_estimate" if kind == "downbeat" else "librosa_beat_track"
                if kind not in ("beat", "downbeat") or event.get("basis") != basis or not math.isfinite(confidence) or not 0.6 <= confidence <= 1:
                    continue
                sample = int(window["start_sample"]) + int(event["sample"])
                frame = round((sample - audio["excerpt_start_sample"]) * 24 / sr)
                if not 0 < frame < total_frames:
                    continue
                priority = 2 if kind == "downbeat" else 1
                observation = {"frame": frame, "sample": sample, "strength": confidence * float(event.get("strength", 0)), "priority": priority, "confidence": confidence, "reasons": ["accent-estimated downbeat" if kind == "downbeat" else "tracked beat"], "basis": basis, "report_path": str(report_path), "status": "musical edit proposal; review required"}
                if kind == "downbeat":
                    observation.update(beats_per_bar=music["beats_per_bar"], meter_basis=music["meter_basis"])
                if frame not in observations or (priority, observation["strength"]) > (observations[frame]["priority"], observations[frame]["strength"]):
                    observations[frame] = observation
        entries = report.get("suggested_excerpt", {}).get("selected_excerpt_timeline", {}).get("entries", [])
        previous = None
        for entry in entries:
            sample = int(window["start_sample"]) + round(float(entry["relative_start_seconds"]) * audio["sample_rate"])
            frame = round((sample - audio["excerpt_start_sample"]) * 24 / audio["sample_rate"])
            tonal = float(entry.get("tonal_change_proxy", 0))
            energy_change = abs(float(entry["rms_dbfs"]) - float(previous["rms_dbfs"])) if previous else 0
            density_change = abs(float(entry["onset_density_per_second"]) - float(previous["onset_density_per_second"])) if previous else 0
            strength = max(tonal / 0.2, energy_change / 3, density_change / 0.75)
            previous = entry
            if not math.isfinite(strength) or strength < 1 or not 0 < frame < total_frames:
                continue
            reasons = [label for value, threshold, label in ((tonal, 0.2, "tonal-change proxy"), (energy_change, 3, "energy transition"), (density_change, 0.75, "onset-density transition")) if value >= threshold]
            observation = {"frame": frame, "sample": sample, "strength": strength, "priority": 0, "reasons": reasons, "report_path": str(report_path), "status": "signal-derived proposal; review required"}
            if frame not in observations or (observations[frame]["priority"] == 0 and observations[frame]["strength"] < strength):
                observations[frame] = observation
    return sorted(observations.values(), key=lambda item: item["frame"])


def build_sequence(audio_descriptor_path, treatment_json, references_json, root_seed=42, aspect_ratio="16:9", duration_seconds=60.0, max_shot_seconds=8.0):
    audio_path = Path(audio_descriptor_path).resolve(strict=True)
    audio = _audio_descriptor(audio_path)
    treatment = json.loads(treatment_json)
    if not isinstance(treatment, dict):
        raise ValueError("Treatment must be a JSON object with a brief and optional shots.")
    brief = str(treatment.get("brief", treatment.get("creative_brief", ""))).strip()
    refs = _references(references_json, audio_path)
    sr = int(audio["sample_rate"])
    excerpt_start, excerpt_end = int(audio["excerpt_start_sample"]), int(audio["excerpt_end_sample"])
    available = (excerpt_end - excerpt_start) / sr
    duration = available if float(duration_seconds) == 0 else float(duration_seconds)
    if not math.isfinite(duration) or duration <= 0 or duration > available + 1 / sr:
        raise ValueError("Video duration must fit the approved soundtrack excerpt; zero selects the full excerpt.")
    if not math.isfinite(max_shot_seconds) or not 5 <= max_shot_seconds <= 15:
        raise ValueError("Maximum H3 generation duration must be between five and fifteen seconds.")
    if not isinstance(aspect_ratio, str) or aspect_ratio not in GENERATION_SIZES:
        raise ValueError("Choose a supported generation orientation: " + ", ".join(GENERATION_SIZES) + ".")
    width, height = GENERATION_SIZES[aspect_ratio]
    total = round(duration * 24)
    if total < 1 or excerpt_start + round(total * sr / 24) > excerpt_end:
        raise ValueError("The requested frame clock exceeds the available soundtrack samples.")
    observations = _cut_observations(audio, audio_path, total)
    items = treatment.get("shots", [])
    if not isinstance(items, list):
        raise ValueError("Treatment shots must be a list.")
    planned = []
    if items:
        cursor = 0
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Each treatment shot must be an object.")
            start = int(item.get("start_frame", cursor))
            end = int(item["end_frame"]) if "end_frame" in item else start + round(float(item["duration_seconds"]) * 24)
            if start != cursor or end <= start:
                raise ValueError("Treatment shots must form a continuous, non-overlapping frame timeline.")
            planned.append((dict(item), start, end))
            cursor = end
        if cursor != total:
            raise ValueError("Treatment shot durations must equal the requested video duration.")
    else:
        if "cut_times_seconds" in treatment:
            cuts = {round(float(t) * 24): (0, 1.0) for t in treatment["cut_times_seconds"] if 0 < float(t) < duration}
        else:
            cuts = {item["frame"]: (item["priority"], item["strength"]) for item in observations}
        start = 0
        limit = round(max_shot_seconds * 24)
        while start < total:
            candidates = [cut for cut in cuts if start + 5 * 24 <= cut <= min(total, start + limit)]
            end = max(candidates, key=lambda frame: (cuts[frame], frame)) if candidates else min(total, start + limit)
            planned.append(({"id": f"shot_{start:09d}", "boundary": "cut"}, start, end))
            start = end
    shots = []
    ids = set()
    for item, item_start, item_end in planned:
        base_id = str(item.get("id", f"shot_{item_start:09d}"))
        pieces = math.ceil((item_end - item_start) / (max_shot_seconds * 24))
        authored_dialogue = item.get("dialogue", item.get("dialogue_text", ""))
        if authored_dialogue:
            _performance_prompt("", audio, excerpt_start + round(item_start * sr / 24), excerpt_start + round(item_end * sr / 24), authored_dialogue)
        for part in range(pieces):
            start = item_start + round((item_end - item_start) * part / pieces)
            end = item_start + round((item_end - item_start) * (part + 1) / pieces)
            shot_id = base_id if pieces == 1 else f"{base_id}.{part + 1}"
            if shot_id in ids:
                raise ValueError(f"Duplicate shot identity: {shot_id}")
            ids.add(shot_id)
            boundary = "continue" if part else str(item.get("boundary", "cut"))
            if boundary not in ("cut", "continue") or (not shots and boundary != "cut"):
                raise ValueError("Boundaries must be cut or continue; the first shot must be a cut.")
            seed = int(item.get("seed", int(_digest({"root_seed": int(root_seed), "shot_id": shot_id})[:16], 16)))
            source_refs = _references(item["references"], audio_path) if "references" in item else refs
            shot_refs, _ = normalize_references(source_refs)
            audio_start, audio_end = excerpt_start + round(start * sr / 24), excerpt_start + round(end * sr / 24)
            layout = "tail_first" if boundary == "continue" else "clean"
            piece = dict(item, reference_layout=layout, director_reference_order=item.get("director_reference_order", _reference_order(source_refs)))
            if pieces > 1 and item.get("prompt_format") == "minimax_h3_ref2va":
                fields, sections = _director_sections(item["prompt"])
                for field in ("detailed_description", "overall_soundscape", "non_diegetic_music"):
                    sections[field] = _rebase_embedded_timestamps(sections[field], (start - item_start) / 24, (end - start) / 24)
                    if not sections[field].strip():
                        sections[field] = "Follow the approved <Audio 1> excerpt for this interval."
                piece["prompt"] = _render_sections(fields, sections)
            prompt = _prompt(piece, brief, len(shots), (end - start) / 24, audio, shot_refs, boundary)
            prompt = _performance_prompt(prompt, audio, audio_start, audio_end)
            shots.append({"id": shot_id, "start_frame": start, "end_frame": end, "native_frame_count": align_frame_count(max(5, end - start)), **_authored_shot_fields(prompt, str(audio.get("performance_mode", ""))), "dialogue": str(authored_dialogue) if pieces == 1 else "", "prompt": prompt, "references": shot_refs, "reference_layout": layout, "director_reference_order": _reference_order(shot_refs, layout), "boundary": boundary, "seed": seed, "audio_start_sample": audio_start, "audio_end_sample": audio_end})
    plan = {"schema": "video_studio.sequence.v1", "version": VERSION, "width": width, "height": height, "fps": 24, "total_frames": total, "duration_seconds": total / 24, "audio_descriptor_path": str(audio_path), "audio_waveform_sha256": audio["waveform_sha256"], "performance_mode": audio.get("performance_mode", "Natural / audio-led sync"), "alignment": audio.get("alignment"), "actual_cut_frames": [shot["start_frame"] for shot in shots if shot["boundary"] == "cut"], "cut_observations": observations, "cut_observations_note": "Proposed cuts prefer verified vocal endings before gaps, then confident tracked rhythm, then signal transitions. Downbeats use an accent estimate and supplied or assumed meter. No manual tempo grid is treated as measured timing. Review and approve the actual cuts before rendering.", "shots": shots}
    if treatment.get("director"):
        plan["director"] = copy.deepcopy(treatment["director"])
    plan["identity"] = _digest(plan)
    plan["approved"] = False
    return plan


class VideoStudioSequencePlan:
    compile_reviewed_shots = staticmethod(compile_reviewed_shots)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"audio_descriptor_path": ("STRING", {"forceInput": True}), "treatment_json": ("STRING", {"multiline": True, "default": '{"brief":"A coherent cinematic music video."}'}), "references_json": ("STRING", {"multiline": True, "default": "[]"}), "output_directory": ("STRING", {"default": "output/video_studio"}), "root_seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}), "aspect_ratio": (list(GENERATION_SIZES),), "duration_seconds": ("FLOAT", {"default": 60.0, "min": 0}), "max_shot_seconds": ("FLOAT", {"default": 8.0, "min": 5, "max": 15})}}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("sequence_manifest_path", "report")
    FUNCTION = "plan"
    CATEGORY = CATEGORY

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def plan(self, **kwargs):
        directory = Path(kwargs.pop("output_directory")).resolve()
        plan = build_sequence(**kwargs)
        path = _artifact_path(directory, f"sequences/{plan['identity']}.json")
        if path.is_file():
            existing = _read(path, plan["schema"])
            if existing.get("identity") == plan["identity"]:
                plan["approved"] = existing.get("approved") is True
        _atomic_json(path, plan)
        return {"ui": {"video_studio": [{"sequence_descriptor_path": str(path)}]}, "result": (str(path), _json({"shots": len(plan["shots"]), "frames": plan["total_frames"], "approved": plan["approved"], "cuts": plan["actual_cut_frames"]}))}


def _read_audio_slice(path, start, end, sample_rate):
    chunks = []
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        if start:
            container.seek(int(Fraction(start, sample_rate) / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.sample_rate != sample_rate:
                raise ValueError("Audio guide sample rate changed after approval.")
            if frame.pts is None:
                raise ValueError("Audio guide has no sample-accurate timestamps.")
            cursor = round(frame.pts * frame.time_base * sample_rate)
            values = frame.to_ndarray()
            channels = len(frame.layout.channels)
            if not frame.format.is_planar:
                values = values.reshape(-1, channels).T
            if np.issubdtype(values.dtype, np.integer):
                midpoint = float(1 << (values.dtype.itemsize * 8 - 1))
                values = (values.astype(np.float32) - (midpoint if values.dtype.kind == "u" else 0)) / midpoint
            else:
                values = values.astype(np.float32)
            count = values.shape[-1]
            if cursor < end and cursor + count > start:
                chunks.append(values[:, max(0, start - cursor):min(count, end - cursor)])
            if cursor + count >= end:
                break
    if not chunks:
        raise ValueError("Audio guide is shorter than the shot's sample range.")
    values = np.concatenate(chunks, axis=-1)
    if values.shape[-1] != end - start:
        raise ValueError("Audio guide timestamps do not cover the shot's exact sample range.")
    return {"waveform": torch.from_numpy(values.copy()).unsqueeze(0), "sample_rate": sample_rate}


def _model_provenance(value, recipe):
    provenance = json.loads(value)
    if not isinstance(provenance, dict) or provenance.get("schema") != "video_studio.model_recipe.v1":
        raise ValueError("Provide a video_studio.model_recipe.v1 fingerprint from the actual model loaders.")
    files = provenance.get("files", [])
    roles = {entry["role"]: entry for entry in files}
    required = {"diffusion_model", "lora", "text_encoder", "reference_vae", "audio_vae"}
    if set(roles) not in (required, required | {"additional_lora"}) or len(files) != len(roles):
        raise ValueError("Model fingerprints must identify the diffusion model, LoRA, text encoder, reference VAE and audio VAE.")
    if "additional_lora" in roles:
        _validate_lora_strength(provenance.get("additional_lora_strength"))
    for entry in files:
        if _model_file_hash(entry["path"]) != entry["sha256"]:
            raise ValueError(f"Model artifact changed: {entry['role']}. Refresh its loader fingerprint.")
    if Path(roles["lora"]["path"]).name != REF2VA_LORA or float(provenance.get("lora_strength", -1)) != recipe["lora_strength"]:
        raise ValueError(f"This recipe requires {REF2VA_LORA} at strength {recipe['lora_strength']:g}.")
    if "ref2va" not in Path(roles["diffusion_model"]["path"]).name.lower():
        raise ValueError("Video Studio requires a matching Ref2VA diffusion checkpoint.")
    if not provenance.get("attention"):
        raise ValueError("Record the actual attention setting in model recipe provenance.")
    return provenance


def _resize_reference(image, pixels, multiple=32):
    height, width = image.shape[1:3]
    scale = min(1.0, math.sqrt(pixels / (width * height)))
    target_w, target_h = max(multiple, round(width * scale / multiple) * multiple), max(multiple, round(height * scale / multiple) * multiple)
    return F.interpolate(image.movedim(-1, 1), size=(target_h, target_w), mode="area").movedim(1, -1).contiguous()


def _load_references(refs, width, height, tail_path=None):
    images = {}
    if tail_path:
        tail = load_file(str(tail_path))["image"]
        images["ref_image_0"] = _resize_reference(tail, width * height)
    for index, ref in enumerate(refs):
        if _file_hash(ref["path"]) != ref["sha256"]:
            raise ValueError("A clean reference changed after sequence planning; replan and review it.")
        with Image.open(ref["path"]) as source:
            values = np.asarray(ImageOps.exif_transpose(source).convert("RGB"), dtype=np.float32).copy() / 255.0
        share = (0.4, 0.6)[index] if len(refs) == 2 else 1 / len(refs)
        images[f"ref_image_{index + int(bool(tail_path))}"] = _resize_reference(torch.from_numpy(values).unsqueeze(0), width * height * share)
    return images


def _sample_shot(shot, plan, audio, model, clip, reference_vae, audio_vae, recipe, tail_path, measurements=None):
    measurements = measurements if measurements is not None else {}
    with _measure_stage(measurements, "reference_preparation"):
        guide_path = _source_path(audio["guide_path"], plan["audio_descriptor_path"])
        guide = _read_audio_slice(guide_path, shot["audio_start_sample"], shot["audio_end_sample"], int(audio["sample_rate"]))
        references = _load_references(shot["references"], plan["width"], plan["height"], tail_path)
    with _measure_stage(measurements, "conditioning_including_native_encoder_loading"):
        positive, latent = MiniMaxH3ReferenceToVideo.execute(clip, reference_vae, audio_vae, shot["prompt"], plan["width"], plan["height"], shot["native_frame_count"], "match", ref_images=references, ref_audios={"ref_audio_0": guide}).result
    with _measure_stage(measurements, "sampling_including_native_diffusion_loading"):
        shifted_model, = MiniMaxH3SigmaShift.execute(model, recipe["video_shift"], recipe["audio_shift"]).result
        guider, = BasicGuider.execute(shifted_model, positive).result
        noise, = RandomNoise.execute(shot["seed"]).result
        sampler, = KSamplerSelect.execute(recipe["sampler"]).result
        sigmas, = BasicScheduler.execute(shifted_model, recipe["scheduler"], recipe["steps"], recipe["denoise"]).result
        sampled, _ = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent).result
        video, generated_audio = sampled["samples"].unbind()
        result = {"video": video.detach().cpu().contiguous(), "audio": generated_audio.detach().cpu().contiguous()}
    return result


def _save_tensors(path, tensors):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.partial.safetensors")
    try:
        save_file(tensors, str(temporary))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _save_generation_latents(directory, tensors):
    temporary = directory / f".samples.{uuid.uuid4().hex}.partial.safetensors"
    try:
        save_file(tensors, str(temporary))
        digest = _file_hash(temporary)
        path = directory / f"samples_{digest}.safetensors"
        os.replace(temporary, path)
        return path, digest
    finally:
        temporary.unlink(missing_ok=True)


def _valid_stage(path, identity, artifact_keys):
    if not Path(path).is_file():
        return None
    try:
        report = _read(path)
        if report.get("identity") != identity:
            return None
        for key in artifact_keys:
            artifact = Path(report[key])
            if not artifact.is_file() or _file_hash(artifact) != report[f"{key}_sha256"]:
                return None
        return report
    except (OSError, KeyError, ValueError):
        return None


def _probe_clean_plate(path, keep, width, height, decode_frames=True):
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1:
            raise ValueError("A clean plate must contain exactly one video stream.")
        stream = container.streams.video[0]
        codec = stream.codec_context
        if (codec.width, codec.height) != (width, height) or stream.average_rate != Fraction(24, 1):
            raise ValueError("Clean plate dimensions or frame rate differ from the approved shot.")
        if codec.name != "ffv1" or codec.format.name != "gbrp16le":
            raise ValueError("A clean plate must retain FFV1 16-bit RGB pixels.")
        count = 0
        if decode_frames:
            for frame in container.decode(stream):
                mm.throw_exception_if_processing_interrupted()
                if (frame.width, frame.height) != (width, height) or frame.pts is None:
                    raise ValueError("Decoded clean plate dimensions or timestamps are invalid.")
                actual_time = frame.pts * frame.time_base
                if abs(actual_time - Fraction(count, 24)) > frame.time_base:
                    raise ValueError("Clean plate timestamps do not follow the approved 24 fps clock.")
                count += 1
                if count > keep:
                    raise ValueError("Clean plate contains extra frames.")
            if count != keep:
                raise ValueError("Clean plate frame count differs from the approved shot.")
        return {"width": codec.width, "height": codec.height, "fps": [stream.average_rate.numerator, stream.average_rate.denominator], "frame_count": count if decode_frames else keep, "codec": codec.name, "pixel_format": codec.format.name, "validation": "complete frame decode" if decode_frames else "stream properties and completed writer frame count"}


def _valid_clean_plate(path, identity, keep, width, height):
    report = _valid_stage(path, identity, ("path", "tail_path"))
    if report is None:
        return None
    try:
        report["media_probe"] = _probe_clean_plate(report["path"], keep, width, height)
    except (OSError, ValueError, av.error.FFmpegError):
        return None
    return report


def _clean_plate(latent_path, decoder_vae, path, tail_path, keep, width, height, timings=None, progress=None):
    timings = timings if timings is not None else {}
    timings.update({"trt_decode_and_cpu_transfer_seconds": 0.0, "ffv1_conversion_and_encode_seconds": 0.0})
    latent = load_file(str(latent_path))["video"]
    temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.partial.mkv")
    frame_index = 0
    tail = None
    iterator = decoder_vae.iter_decode_frames(latent, max_frames=8)
    try:
        with av.open(str(temporary), "w", format="matroska") as container:
            stream = container.add_stream("ffv1", rate=Fraction(24, 1))
            stream.width, stream.height = width, height
            stream.pix_fmt = "gbrp16le"
            stream.options = {"level": "3", "g": "1", "slicecrc": "1"}
            while frame_index < keep:
                mark = time.perf_counter()
                frames = next(iterator, None)
                timings["trt_decode_and_cpu_transfer_seconds"] += time.perf_counter() - mark
                if frames is None:
                    break
                mm.throw_exception_if_processing_interrupted()
                if tuple(frames.shape[1:]) != (height, width, 3):
                    raise ValueError("TRT decoded dimensions differ from the approved sequence.")
                count = min(len(frames), keep - frame_index)
                if count <= 0:
                    break
                mark = time.perf_counter()
                for image in frames[:count]:
                    tail = image.unsqueeze(0).clone()
                    rgb = image.clamp(0, 1).mul(65535).round().to(torch.uint16).numpy()
                    video_frame = av.VideoFrame.from_ndarray(rgb, format="rgb48le").reformat(format="gbrp16le")
                    video_frame.pts = frame_index
                    video_frame.time_base = Fraction(1, 24)
                    for packet in stream.encode(video_frame):
                        container.mux(packet)
                    frame_index += 1
                timings["ffv1_conversion_and_encode_seconds"] += time.perf_counter() - mark
                if progress is not None:
                    progress(frame_index, keep)
                if frame_index == keep:
                    break
            if frame_index != keep:
                raise ValueError(f"TRT yielded {frame_index} frames; the approved shot requires {keep}.")
            mark = time.perf_counter()
            for packet in stream.encode():
                container.mux(packet)
            timings["ffv1_conversion_and_encode_seconds"] += time.perf_counter() - mark
        _save_tensors(tail_path, {"image": tail})
        os.replace(temporary, path)
        return _probe_clean_plate(path, keep, width, height, decode_frames=False)
    finally:
        iterator.close()
        temporary.unlink(missing_ok=True)


def valid_generation_dimensions(width, height):
    return all(type(value) is int and value >= 32 and value % 32 == 0 for value in (width, height))


def _validate_sequence(plan, audio):
    if plan.get("approved") is not True:
        raise ValueError("Approve the shot plan before rendering.")
    if plan["fps"] != 24 or not valid_generation_dimensions(plan["width"], plan["height"]):
        raise ValueError("Generation requires 24 fps and positive dimensions in multiples of 32 pixels; rebuild the shot plan.")
    if plan.get("audio_waveform_sha256") != audio["waveform_sha256"]:
        raise ValueError("The approved shot plan refers to a different soundtrack.")
    if plan.get("performance_mode", "Natural / audio-led sync") != audio.get("performance_mode", "Natural / audio-led sync"):
        raise ValueError("The performance mode changed after shot planning; replan and review the sequence.")
    cursor = 0
    seen = set()
    for shot in plan["shots"]:
        if shot["id"] in seen or shot["start_frame"] != cursor or shot["end_frame"] <= cursor:
            raise ValueError("Shot IDs and frame intervals must form a unique continuous sequence.")
        if shot["boundary"] not in ("cut", "continue") or (cursor == 0 and shot["boundary"] != "cut"):
            raise ValueError("The sequence has an invalid continuity boundary.")
        expected_start = audio["excerpt_start_sample"] + round(shot["start_frame"] * audio["sample_rate"] / 24)
        expected_end = audio["excerpt_start_sample"] + round(shot["end_frame"] * audio["sample_rate"] / 24)
        if (shot["audio_start_sample"], shot["audio_end_sample"]) != (expected_start, expected_end) or expected_end > audio["excerpt_end_sample"]:
            raise ValueError("Shot audio clocks do not match the locked soundtrack.")
        shot["native_frame_count"] = align_frame_count(max(5, shot["end_frame"] - cursor))
        if shot["native_frame_count"] > 362:
            raise ValueError("Shot frame counts exceed the native H3 generation window.")
        if not str(shot["prompt"]).strip() or not shot["references"]:
            raise ValueError("Every H3 shot requires its prompt and clean references.")
        layout = "tail_first" if shot["boundary"] == "continue" else "clean"
        if shot.get("reference_layout") != layout or len({ref["sha256"] for ref in shot["references"]}) != len(shot["references"]):
            raise ValueError("Reference conditioning changed. Preview the shot plan and approve its updated reference order before rendering.")
        if shot.get("prompt_format") == "minimax_h3_ref2va" or shot["prompt"].lstrip().startswith("subject_definitions:"):
            base_prompt = _director_prompt({**shot, "prompt": shot.get("authored_prompt", shot["prompt"])}, (shot["end_frame"] - shot["start_frame"]) / 24, audio, shot["references"], shot["boundary"])
        else:
            base_prompt = shot["prompt"].split("\nVerified audible events, local seconds:", 1)[0].split("\nVerified audio timing:", 1)[0]
            base_prompt = "\n".join(line for line in base_prompt.splitlines() if not line.startswith(("References:", "Boundary:", "This generation covers ")))
            base_prompt += "\nReferences: " + _reference_direction(shot["references"], int(shot["boundary"] == "continue"))
            base_prompt += "\nBoundary: " + _boundary_direction(shot["boundary"])
            base_prompt += f"\nThis generation covers {(shot['end_frame'] - shot['start_frame']) / 24:.6f} seconds at 24 fps. No unrequested captions, text, logos or watermarks."
        if shot["prompt"] != _performance_prompt(base_prompt, audio, expected_start, expected_end):
            raise ValueError("Shot instructions changed. Preview the shot plan and approve the resolved prompts before rendering.")
        for ref in shot["references"]:
            if _file_hash(ref["path"]) != ref["sha256"]:
                raise ValueError("A reference image changed after shot-plan approval.")
        cursor = shot["end_frame"]
        seen.add(shot["id"])
    if cursor != plan["total_frames"]:
        raise ValueError("Shot durations do not match the master frame count.")


class H3SequenceRender:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"sequence_manifest_path": ("STRING", {"forceInput": True}), "model": ("MODEL",), "clip": ("CLIP",), "reference_vae": ("VAE",), "audio_vae": ("VAE",), "decoder_vae": ("VAE",), "recipe": ("STRING", {"default": "Baseline 7-step", "forceInput": True}), "model_fingerprint": ("STRING", {"default": "", "multiline": True}), "output_directory": ("STRING", {"default": "output/video_studio"}), "selected_shot_ids": ("STRING", {"default": "[]"})}, "optional": {"sampling_steps": ("INT", {"default": 0, "min": 0, "max": 100})}}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("takes_manifest_path", "report")
    FUNCTION = "render"
    CATEGORY = CATEGORY

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def render(self, sequence_manifest_path, model, clip, reference_vae, audio_vae, decoder_vae, recipe, model_fingerprint, output_directory, selected_shot_ids="[]", sampling_steps=0):
        if type(sampling_steps) is not int or not 0 <= sampling_steps <= 100:
            raise ValueError("Sampling steps must be a whole number from 1 to 100, or 0 to use the recipe.")
        start_time = time.monotonic()
        progress = _ProcessingProgress(output_directory, sequence_manifest_path)
        progress.update("preparing", "Checking shot sources")
        plan = _read(sequence_manifest_path, "video_studio.sequence.v1")
        audio = _audio_descriptor(plan["audio_descriptor_path"], require_approved=True)
        _validate_sequence(plan, audio)
        if recipe not in RECIPES:
            raise ValueError("Unknown H3 sampling recipe.")
        if not str(model_fingerprint).strip():
            raise ValueError("Provide model/LoRA/text-encoder/reference-VAE fingerprints for reproducible stage reuse.")
        if "easycache" in model.model_options.get("transformer_options", {}):
            raise ValueError("Bypass EasyCache for the qualified sequence recipes.")
        if not callable(getattr(decoder_vae, "iter_decode_frames", None)):
            raise ValueError("Select the updated optimized TRT decoder with streaming frame support.")
        selected = json.loads(selected_shot_ids)
        if not isinstance(selected, list) or any(not isinstance(value, str) for value in selected):
            raise ValueError("selected_shot_ids must be a JSON array of shot IDs.")
        if set(selected) - {shot["id"] for shot in plan["shots"]}:
            raise ValueError("A selected shot ID is absent from the sequence.")
        needed = {shot["id"] for shot in plan["shots"]} if not selected else set(selected)
        forced = set(selected)
        for index, shot in enumerate(plan["shots"]):
            if shot["id"] not in selected:
                continue
            upstream = index
            while plan["shots"][upstream]["boundary"] == "continue":
                upstream -= 1
                needed.add(plan["shots"][upstream]["id"])
            downstream = index + 1
            while downstream < len(plan["shots"]) and plan["shots"][downstream]["boundary"] == "continue":
                dependent = plan["shots"][downstream]["id"]
                needed.add(dependent)
                forced.add(dependent)
                downstream += 1
        root = Path(output_directory).resolve()
        root.mkdir(parents=True, exist_ok=True)
        settings = dict(RECIPES[recipe])
        settings["name"] = recipe
        if sampling_steps:
            settings["steps"] = sampling_steps
            settings["qualification"] = "Custom sampling steps; not qualified as a preset recipe."
        provenance = _model_provenance(model_fingerprint, settings)
        model_fingerprint = _digest({key: value for key, value in provenance.items() if key not in ("decoder_engine", "measurements")})
        sampling_implementation = _sampling_implementation()
        sampling_hash = _digest(sampling_implementation)
        guide_path = _source_path(audio["guide_path"], plan["audio_descriptor_path"])
        guide_hash = _file_hash(guide_path)
        if audio.get("guide_file_sha256") and guide_hash != audio["guide_file_sha256"]:
            raise ValueError("The audio guide file changed after approval.")
        decoder_path = Path(decoder_vae.first_stage_model.decoder_runner.model_path)
        decoder_identity = {"engine_sha256": _model_file_hash(decoder_path), "stream_contract": VERSION}
        manifest_path = _artifact_path(root, f"takes/{plan['identity']}.json")
        attempt_path, attempt = None, None
        if selected:
            attempt_key = _digest({"sequence_path": str(Path(sequence_manifest_path).resolve()), "plan": plan, "selected": sorted(set(selected)), "sampling_sha256": sampling_hash, "model_fingerprint": model_fingerprint, "recipe": settings})
            attempt_path = _artifact_path(root, f"render_attempts/{attempt_key}.json")
            attempt = _read(attempt_path) if attempt_path.is_file() else None
            if attempt is None or attempt["status"] == "complete":
                attempt = {"schema": "video_studio.render_attempt.v1", "id": uuid.uuid4().hex, "status": "running", "seeds": {}}
                _atomic_json(attempt_path, attempt)
        prior_takes = {}
        if manifest_path.is_file():
            prior_takes = {take["id"]: take for take in _read(manifest_path, "video_studio.takes.v1")["shots"]}
        takes = []
        previous = None
        manifest = {"schema": "video_studio.takes.v1", "version": VERSION, "sequence_manifest_path": str(Path(sequence_manifest_path).resolve()), "audio_descriptor_path": plan["audio_descriptor_path"], "width": plan["width"], "height": plan["height"], "fps": 24, "total_frames": plan["total_frames"], "shots": takes, "complete": False, "accepted": False, "pending_shot_ids": [shot["id"] for shot in plan["shots"]], "measurement_scope": "Renderer call including validation/cache IO; excludes upstream audio, planning/model-loader nodes and downstream finishing. Per-phase CUDA peaks reset at stage start; RSS peaks sampled every 50ms.", "model_loader_measurements": provenance.get("measurements", {})}
        for shot_index, shot in enumerate(plan["shots"], 1):
            shot_start_time = time.monotonic()
            measurements = {}
            progress.update("validating", "Checking saved shot", shot_current=shot_index, shot_total=len(plan["shots"]))
            mm.throw_exception_if_processing_interrupted()
            continuation = shot["boundary"] == "continue"
            if continuation and previous is None:
                continue
            force = shot["id"] in forced
            tail_path = previous["tail_path"] if continuation else None
            guide = _read_audio_slice(guide_path, shot["audio_start_sample"], shot["audio_end_sample"], audio["sample_rate"])
            local_audio_hash = hashlib.sha256(guide["waveform"].numpy().tobytes()).hexdigest()
            del guide
            generation_spec = {"version": VERSION, "sampling_sha256": sampling_hash, "prompt": shot["prompt"], "seed": shot["seed"], "references": [{"sha256": ref["sha256"], "role": ref["role"]} for ref in shot["references"]], "reference_layout": shot["reference_layout"], "tail_sha256": previous["tail_path_sha256"] if continuation else None, "local_audio_sha256": local_audio_hash, "sample_rate": audio["sample_rate"], "width": plan["width"], "height": plan["height"], "frames": shot["native_frame_count"], "model_fingerprint": model_fingerprint, "recipe": settings}
            generation_id = _digest(generation_spec)
            directory = _artifact_path(root, f"generations/{generation_id}")
            generation_report = directory / "generation.json"
            cached_generation = _valid_stage(generation_report, generation_id, ("latent_path",))
            effective_seed = shot["seed"]
            if force:
                seeds = attempt.setdefault("seeds", {})
                if shot["id"] not in seeds:
                    previous_seed = cached_generation.get("effective_seed", shot["seed"]) if cached_generation else shot["seed"]
                    if cached_generation is not None and cached_generation.get("render_attempt_id") == attempt["id"]:
                        seeds[shot["id"]] = previous_seed
                    else:
                        seed = int(_digest({"attempt_id": attempt["id"], "shot_id": shot["id"], "seed": shot["seed"]})[:16], 16)
                        while seed in (shot["seed"], previous_seed):
                            seed = (seed + 1) % (1 << 64)
                        seeds[shot["id"]] = seed
                    _atomic_json(attempt_path, attempt)
                effective_seed = seeds[shot["id"]]
                if cached_generation is not None and cached_generation.get("render_attempt_id") != attempt["id"]:
                    cached_generation = None
            generation_reused = cached_generation is not None
            if cached_generation is None:
                if shot["id"] not in needed:
                    previous = None
                    continue
                directory.mkdir(parents=True, exist_ok=True)
                progress.update("preparing", "Preparing shot for generation")
                sampled = _sample_shot({**shot, "seed": effective_seed}, plan, audio, model, clip, reference_vae, audio_vae, settings, tail_path, measurements)
                progress.update("saving", "Saving generated shot")
                with _measure_stage(measurements, "latent_persistence"):
                    latent_path, latent_hash = _save_generation_latents(directory, sampled)
                    del sampled
                cached_generation = {"identity": generation_id, "latent_path": str(latent_path), "latent_path_sha256": latent_hash, "provenance": generation_spec, "effective_seed": effective_seed, "sampling_implementation": sampling_implementation, "model_provenance": provenance, "measurements": dict(measurements)}
                if force:
                    cached_generation["render_attempt_id"] = attempt["id"]
                _atomic_json(generation_report, cached_generation)
            latent_path = Path(cached_generation["latent_path"])
            decode_id = _digest({"latent_sha256": cached_generation["latent_path_sha256"], "decoder": decoder_identity, "retained_frames": shot["end_frame"] - shot["start_frame"], "format": "ffv1-gbrp16le-v1"})
            decode_directory = _artifact_path(root, f"plates/{decode_id}")
            plate, tail = decode_directory / "clean.mkv", decode_directory / "tail.safetensors"
            decode_report = decode_directory / "plate.json"
            progress.update("validating", "Checking saved video frames")
            cached_plate = _valid_clean_plate(decode_report, decode_id, shot["end_frame"] - shot["start_frame"], plan["width"], plan["height"])
            decode_reused = cached_plate is not None
            if cached_plate is None:
                if shot["id"] not in needed:
                    previous = None
                    continue
                decode_directory.mkdir(parents=True, exist_ok=True)
                decode_timings = {}
                progress.update("decoding", "Decoding video frames", 0, shot["end_frame"] - shot["start_frame"])
                with _measure_stage(measurements, "decode_and_clean_plate_persistence"):
                    media_probe = _clean_plate(latent_path, decoder_vae, plate, tail, shot["end_frame"] - shot["start_frame"], plan["width"], plan["height"], decode_timings,
                        lambda current, total: progress.update("decoding", "Decoding video frames", current, total))
                progress.update("saving", "Saving finished shot")
                measurements["decode_and_clean_plate_persistence"].update(decode_timings)
                cached_plate = {"identity": decode_id, "path": str(plate), "path_sha256": _file_hash(plate), "tail_path": str(tail), "tail_path_sha256": _file_hash(tail), "media_probe": media_probe, "measurements": measurements["decode_and_clean_plate_persistence"]}
                _atomic_json(decode_report, cached_plate)
            elif cached_plate.get("media_probe"):
                _atomic_json(decode_report, cached_plate)
            take = {"id": shot["id"], "path": cached_plate["path"], "sha256": cached_plate["path_sha256"], "width": plan["width"], "height": plan["height"], "fps": 24, "frame_count": shot["end_frame"] - shot["start_frame"], "start_frame": shot["start_frame"], "end_frame": shot["end_frame"], "tail_path": cached_plate["tail_path"], "tail_path_sha256": cached_plate["tail_path_sha256"], "latent_path": str(latent_path), "latent_sha256": cached_generation["latent_path_sha256"], "accepted": False, "recipe": settings, "provenance": {"generation_identity": generation_id, "decode_identity": decode_id, "decoder": decoder_identity, "clean_plate_format": "FFV1 gbrp16le", "tail_format": "float32 safetensors", "boundary": shot["boundary"], "guide_file_sha256": guide_hash}}
            take["measurements"] = {"stages": measurements, "generation_reused": generation_reused, "decode_reused": decode_reused, "shot_wall_seconds": time.monotonic() - shot_start_time}
            take["provenance"]["guide_waveform_sha256"] = audio.get("guide_waveform_sha256")
            take["provenance"]["consumed_tail_sha256"] = generation_spec["tail_sha256"]
            take["provenance"]["effective_seed"] = cached_generation.get("effective_seed", shot["seed"])
            take["media_probe"] = cached_plate.get("media_probe")
            review_path = decode_directory / "review.json"
            prior_take = prior_takes.get(shot["id"], {})
            if prior_take.get("sha256") == take["sha256"]:
                take["accepted"] = prior_take.get("accepted") is True
            if review_path.is_file():
                review = _read(review_path)
                take["accepted"] = review.get("sha256") == take["sha256"] and review.get("accepted") is True
            takes.append(take)
            previous = take
            manifest["pending_shot_ids"].remove(shot["id"])
            manifest.update(complete=not manifest["pending_shot_ids"], accepted=not manifest["pending_shot_ids"] and all(take["accepted"] for take in takes), elapsed_seconds=time.monotonic() - start_time)
            _atomic_json(manifest_path, manifest)
        manifest["elapsed_seconds"] = time.monotonic() - start_time
        _atomic_json(manifest_path, manifest)
        if attempt_path is not None:
            attempt["status"] = "complete"
            _atomic_json(attempt_path, attempt)
        progress.update("complete", "Shots saved", len(takes), len(plan["shots"]))
        return {"ui": {"video_studio": [{"takes_descriptor_path": str(manifest_path)}]}, "result": (str(manifest_path), _json({"complete": manifest["complete"], "shots": len(takes), "pending_shot_ids": manifest["pending_shot_ids"], "accepted": manifest["accepted"], "recipe": settings, "elapsed_seconds": manifest["elapsed_seconds"]}))}


def _validate_lora_strength(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not -2 <= value <= 2:
        raise ValueError("Additional LoRA strength must be between -2 and 2.")


class VideoStudioH3Models:
    @classmethod
    def INPUT_TYPES(cls):
        engines = sorted({str(path.relative_to(root)) for root in map(Path, folder_paths.get_folder_paths("vae")) for path in root.rglob("*.engine")})
        return {"required": {
            "recipe": (list(RECIPES),),
            "diffusion_model": (folder_paths.get_filename_list("diffusion_models"), {"default": "minimax_h3_ref2va_pruned_int8_convrot.safetensors"}),
            "lora": (folder_paths.get_filename_list("loras"), {"default": REF2VA_LORA}),
            "text_encoder": (folder_paths.get_filename_list("text_encoders"), {"default": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"}),
            "reference_vae": (folder_paths.get_filename_list("vae"), {"default": "minimax_h3_video_vae_fp16.safetensors"}),
            "audio_vae": (folder_paths.get_filename_list("vae"), {"default": "minimax_h3_audio_vae_fp32.safetensors"}),
            "decoder_engine": (engines, {"default": "h3vae_trt\\minimax_h3_vae_decoder.engine"}),
        }, "optional": {
            "additional_lora": (["None", *folder_paths.get_filename_list("loras")], {"default": "None"}),
            "additional_lora_strength": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0}),
        }}

    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "VAE", "VAE", "STRING", "STRING")
    RETURN_NAMES = ("model", "clip", "reference_vae", "audio_vae", "decoder_vae", "model_fingerprint", "resolved_recipe")
    FUNCTION = "load"
    CATEGORY = CATEGORY

    @staticmethod
    def _files(diffusion_model, lora, text_encoder, reference_vae, audio_vae, additional_lora="None"):
        selections = (("diffusion_model", "diffusion_models", diffusion_model), ("lora", "loras", lora), ("text_encoder", "text_encoders", text_encoder), ("reference_vae", "vae", reference_vae), ("audio_vae", "vae", audio_vae))
        if additional_lora != "None":
            if additional_lora not in folder_paths.get_filename_list("loras"):
                raise ValueError("The selected additional LoRA is unavailable. Refresh the LoRA list and select an installed file.")
            selections += (("additional_lora", "loras", additional_lora),)
        return [{"role": role, "path": str(Path(folder_paths.get_full_path_or_raise(folder, name)).resolve()), "sha256": _model_file_hash(folder_paths.get_full_path_or_raise(folder, name))} for role, folder, name in selections]

    @classmethod
    def IS_CHANGED(cls, recipe, diffusion_model, lora, text_encoder, reference_vae, audio_vae, decoder_engine, additional_lora="None", additional_lora_strength=1.0):
        _validate_lora_strength(additional_lora_strength)
        files = cls._files(diffusion_model, lora, text_encoder, reference_vae, audio_vae, additional_lora)
        decoder_hash = _model_file_hash(folder_paths.get_full_path_or_raise("vae", decoder_engine))
        return _digest({"recipe": recipe, "files": files, "additional_lora_strength": additional_lora_strength if additional_lora != "None" else None, "decoder": decoder_hash, "implementation": _file_hash(__file__)})

    def load(self, recipe, diffusion_model, lora, text_encoder, reference_vae, audio_vae, decoder_engine, additional_lora="None", additional_lora_strength=1.0):
        if recipe not in RECIPES:
            raise ValueError("Choose a supported Ref2VA sequence recipe.")
        settings = RECIPES[recipe]
        _validate_lora_strength(additional_lora_strength)
        measurements = {}
        with _measure_stage(measurements, "model_fingerprinting"):
            files = self._files(diffusion_model, lora, text_encoder, reference_vae, audio_vae, additional_lora)
            decoder_path = folder_paths.get_full_path_or_raise("vae", decoder_engine)
            provenance = {"schema": "video_studio.model_recipe.v1", "files": files, "lora_strength": settings["lora_strength"], "attention": "SageAttention auto / compile disabled", "recipe": recipe, "decoder_engine": {"path": decoder_path, "sha256": _model_file_hash(decoder_path)}}
            if additional_lora != "None":
                provenance["additional_lora_strength"] = additional_lora_strength
            _model_provenance(_json(provenance), settings)
        required_nodes = ("PathchSageAttentionKJ", "MiniMaxH3TRTVAEOptimizedLoader")
        for name in required_nodes:
            if name not in core_nodes.NODE_CLASS_MAPPINGS:
                raise ValueError(f"Video Studio requires the installed {name} node; restart ComfyUI after enabling its pack.")
        with _measure_stage(measurements, "diffusion_and_lora_loader"):
            model, = core_nodes.UNETLoader().load_unet(diffusion_model, "default")
            model, = core_nodes.LoraLoaderModelOnly().load_lora_model_only(model, lora, settings["lora_strength"])
            if additional_lora != "None" and additional_lora_strength != 0:
                patch_count = sum(len(patches) for patches in model.patches.values())
                model, = core_nodes.LoraLoaderModelOnly().load_lora_model_only(model, additional_lora, additional_lora_strength)
                if sum(len(patches) for patches in model.patches.values()) == patch_count:
                    raise ValueError("The selected additional LoRA does not match the H3 model. Choose a compatible H3 LoRA.")
            model, = core_nodes.NODE_CLASS_MAPPINGS["PathchSageAttentionKJ"]().patch(model, "auto", False)
        with _measure_stage(measurements, "text_encoder_loader"):
            clip, = core_nodes.CLIPLoader().load_clip(text_encoder, "minimax", "default")
        with _measure_stage(measurements, "vae_loaders"):
            reference, = core_nodes.VAELoader().load_vae(reference_vae)
            audio, = core_nodes.VAELoader().load_vae(audio_vae)
            decoder, = core_nodes.NODE_CLASS_MAPPINGS["MiniMaxH3TRTVAEOptimizedLoader"]().load_vae(decoder_engine, "None", 4)
        provenance["measurements"] = measurements
        return model, clip, reference, audio, decoder, _json(provenance), recipe


NODE_CLASS_MAPPINGS = {"VideoStudioSequencePlan": VideoStudioSequencePlan, "H3SequenceRender": H3SequenceRender, "VideoStudioH3Models": VideoStudioH3Models}
NODE_DISPLAY_NAME_MAPPINGS = {"VideoStudioSequencePlan": "Video Studio — Plan H3 Sequence", "H3SequenceRender": "Video Studio — Render H3 Clean Plates", "VideoStudioH3Models": "Video Studio — H3 Recipe and Models"}
