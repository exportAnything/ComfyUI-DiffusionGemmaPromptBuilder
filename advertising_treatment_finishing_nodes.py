# Copyright (c) 2026 exportAnything. All rights reserved.
# SPDX-License-Identifier: MIT

"""Deterministic finishing primitives for supplied advertisement treatments.

This module is intentionally self-contained and is not registered by the
existing Advertisement v1/v2 package.  A future supplied-treatment workflow
can opt into these nodes without changing the known-good product-advertisement
contracts or their saved node interfaces.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata
from typing import Any, Mapping

import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw, ImageFont


CATEGORY = "prompt/diffusiongemma/advertising/treatment"
VERSION = 1
TREATMENT_SOURCE_SCHEMA = "diffusiongemma.advertisement_treatment_source"
TREATMENT_SCHEMA = "diffusiongemma.advertisement_treatment"
TREATMENT_H3_PLAN_SCHEMA = "diffusiongemma.advertisement_treatment_h3_plan"
TREATMENT_ASSEMBLY_SCHEMA = "diffusiongemma.advertisement_treatment_assembly"
TREATMENT_FINISH_SCHEMA = "diffusiongemma.advertisement_treatment_finish"

SUPPORTED_ANIMATIONS = ("hold", "fade", "scale", "slam")
SUPPORTED_PLACEMENTS = (
    "top",
    "center",
    "bottom",
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
)
UNSUPPORTED_EFFECTS = (
    "three_dimensional_letter_fly_through",
    "purikura_three_dimensional_collage",
    "particle_effects",
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COLOR_RE = re.compile(r"^#[0-9A-F]{6}$")


def _json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _strict_json_object(value: Any, label: str) -> dict[str, Any]:
    def reject_constant(token: str) -> None:
        raise ValueError(f"{label} contains non-finite JSON number {token}.")

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"{label} contains duplicate JSON key {key!r}.")
            result[key] = item
        return result

    try:
        parsed = json.loads(
            str(value or ""),
            parse_constant=reject_constant,
            object_pairs_hook=reject_duplicates,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} must be valid strict JSON.") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must decode to one JSON object.")
    return parsed


def _sha_field(value: Any, label: str) -> str:
    digest = str(value or "").strip().casefold()
    if not SHA256_RE.fullmatch(digest):
        raise ValueError(f"{label} must be one lowercase 64-character SHA-256 value.")
    return digest


def _finite(value: Any, label: str, *, minimum: float | None = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number.") from exc
    if not math.isfinite(number) or (minimum is not None and number < minimum):
        raise ValueError(f"{label} must be a finite number not below {minimum}.")
    return number


def _int(value: Any, label: str, *, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise ValueError(f"{label} must be a JSON integer.")
    number = int(value)
    if minimum is not None and number < minimum:
        raise ValueError(f"{label} must be at least {minimum}.")
    return number


def _tensor_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().to(device="cpu").contiguous()
    header = _json(
        {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).replace("torch.", ""),
        }
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(header)
    payload = memoryview(tensor.view(torch.uint8).numpy()).cast("B")
    for offset in range(0, len(payload), 1024 * 1024):
        digest.update(payload[offset : offset + 1024 * 1024])
    return digest.hexdigest()


def _rgb_images(value: Any, label: str) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if tensor.ndim != 4 or int(tensor.shape[0]) < 1 or int(tensor.shape[-1]) != 3:
        raise ValueError(
            f"{label} must be a non-empty ComfyUI RGB IMAGE batch [frames,height,width,3]."
        )
    if not tensor.is_floating_point():
        tensor = tensor.to(dtype=torch.float32)
    tensor = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{label} contains non-finite pixels.")
    if float(tensor.min()) < 0.0 or float(tensor.max()) > 1.0:
        raise ValueError(f"{label} pixels must be normalized to the closed range [0,1].")
    return tensor


def _audio_parts(value: Any) -> tuple[torch.Tensor, int]:
    if not isinstance(value, Mapping):
        raise ValueError("master_audio must be a ComfyUI AUDIO mapping.")
    waveform = value.get("waveform")
    if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3:
        raise ValueError(
            "master_audio waveform must be a tensor [batch,channels,samples]."
        )
    if not waveform.is_floating_point():
        waveform = waveform.to(dtype=torch.float32)
    waveform = waveform.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if not torch.isfinite(waveform).all() or int(waveform.shape[-1]) < 1:
        raise ValueError("master_audio must contain finite waveform samples.")
    try:
        sample_rate = int(value.get("sample_rate", 0))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("master_audio sample_rate must be a positive integer.") from exc
    if sample_rate < 1:
        raise ValueError("master_audio sample_rate must be a positive integer.")
    return waveform, sample_rate


def _audio_sha256(waveform: torch.Tensor, sample_rate: int) -> str:
    header = _json(
        {
            "shape": list(waveform.shape),
            "dtype": "float32",
            "sample_rate": int(sample_rate),
        }
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(header)
    payload = memoryview(waveform.view(torch.uint8).numpy()).cast("B")
    for offset in range(0, len(payload), 1024 * 1024):
        digest.update(payload[offset : offset + 1024 * 1024])
    return digest.hexdigest()


def _schema_errors(value: Any, filename: str) -> list[str]:
    schema_path = Path(__file__).resolve().parent / "schemas" / filename
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        from jsonschema import Draft202012Validator
    except (OSError, json.JSONDecodeError, ModuleNotFoundError) as exc:
        raise ValueError(f"Could not load required treatment schema {filename}.") from exc
    return [
        f"{'.'.join(str(part) for part in error.absolute_path) or '$'}: {error.message}"
        for error in sorted(
            Draft202012Validator(schema).iter_errors(value),
            key=lambda item: tuple(str(part) for part in item.absolute_path),
        )
    ]


def _treatment_source(value: Any) -> tuple[dict[str, Any], str, str, int, int, float]:
    source_text = str(value or "")
    source = _strict_json_object(source_text, "treatment_source_json")
    if (
        source.get("schema") != TREATMENT_SOURCE_SCHEMA
        or source.get("version") != VERSION
        or source.get("authority") != "supplied_raw_prompt"
        or source.get("ready") is not True
    ):
        raise ValueError(
            "treatment_source_json is not a ready supplied-raw-prompt treatment source v1."
        )
    raw_prompt = source.get("raw_prompt")
    if not isinstance(raw_prompt, str):
        raise ValueError("Treatment source raw_prompt must be an exact JSON string.")
    raw_hash = _sha_field(source.get("raw_prompt_sha256"), "raw_prompt_sha256")
    if _sha_text(raw_prompt) != raw_hash:
        raise ValueError("raw_prompt_sha256 does not match the exact raw_prompt bytes.")
    if _int(source.get("raw_prompt_chars"), "raw_prompt_chars", minimum=1) != len(
        raw_prompt
    ):
        raise ValueError("raw_prompt_chars does not match the exact raw_prompt string.")
    source_contract_hash = _verify_embedded_hash(
        source, "source_contract_sha256", "Treatment source"
    )
    binding = source.get("binding")
    if not isinstance(binding, Mapping) or binding != {
        "required_downstream_field": "source_raw_prompt_sha256",
        "required_value": raw_hash,
        "policy": "exact_match",
    }:
        raise ValueError("Treatment source downstream hash binding is invalid.")
    format_contract = source.get("format")
    if not isinstance(format_contract, Mapping):
        raise ValueError("Treatment source has no format contract.")
    fps = _int(format_contract.get("fps"), "format.fps", minimum=1)
    total_frames = _int(
        format_contract.get("total_frames"), "format.total_frames", minimum=1
    )
    duration = _finite(
        format_contract.get("duration_seconds"),
        "format.duration_seconds",
        minimum=1.0 / fps,
    )
    if abs(duration * fps - total_frames) > 1.0e-6:
        raise ValueError(
            "Treatment source duration_seconds, fps, and total_frames disagree."
        )
    aspect = str(format_contract.get("aspect_ratio", ""))
    if not re.fullmatch(
        r"[1-9][0-9]*(?:\.[0-9]+)?:[1-9][0-9]*(?:\.[0-9]+)?", aspect
    ):
        raise ValueError("Treatment source aspect_ratio is unsupported.")
    timeline = source.get("timeline")
    if not isinstance(timeline, Mapping):
        raise ValueError("Treatment source has no timeline object.")
    mode = str(timeline.get("mode", ""))
    if mode not in {"authored_timed_sections", "director_authored_required"}:
        raise ValueError("Treatment source timeline mode is unsupported.")
    sections = timeline.get("sections")
    if not isinstance(sections, list):
        raise ValueError("Treatment source timeline.sections must be a JSON array.")
    if mode == "authored_timed_sections":
        if timeline.get("source_contiguous") is not True or timeline.get(
            "frame_contiguous"
        ) is not True:
            raise ValueError("Authored treatment timeline is not proven contiguous.")
        cursor = 0
        observed_ids: set[str] = set()
        for row_index, row in enumerate(sections):
            if not isinstance(row, Mapping):
                raise ValueError(f"timeline.sections[{row_index}] is not an object.")
            section_id = str(row.get("segment_id", "")).strip()
            if not section_id or section_id in observed_ids:
                raise ValueError("Treatment timeline section IDs must be unique and non-empty.")
            observed_ids.add(section_id)
            start = _int(
                row.get("start_frame"),
                f"timeline.sections[{row_index}].start_frame",
                minimum=0,
            )
            end = _int(
                row.get("end_frame_exclusive"),
                f"timeline.sections[{row_index}].end_frame_exclusive",
                minimum=1,
            )
            if start != cursor or end <= start:
                raise ValueError("Treatment timeline frame windows must be exact and contiguous.")
            cursor = end
        if cursor != total_frames:
            raise ValueError("Treatment timeline does not cover the exact master frame count.")
    errors = _schema_errors(source, "advertisement_treatment_source_v1.schema.json")
    if errors:
        raise ValueError("Treatment source schema validation failed: " + "; ".join(errors[:5]))
    return source, raw_hash, source_contract_hash, fps, total_frames, duration


def _verify_embedded_hash(payload: Mapping[str, Any], field: str, label: str) -> str:
    supplied = _sha_field(payload.get(field), f"{label} {field}")
    identity = dict(payload)
    identity.pop(field, None)
    if _sha_text(_json(identity)) != supplied:
        raise ValueError(f"{label} {field} does not match its canonical content.")
    return supplied


def _compiled_treatment(
    value: Any,
    *,
    source: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], str, str, str, int, int, float]:
    treatment = _strict_json_object(value, "treatment_json")
    if (
        treatment.get("schema") != TREATMENT_SCHEMA
        or treatment.get("version") != VERSION
        or treatment.get("ready") is not True
    ):
        raise ValueError("treatment_json is not a ready Advertisement treatment v1.")
    errors = _schema_errors(treatment, "advertisement_treatment_v1.schema.json")
    if errors:
        raise ValueError("Advertisement treatment schema validation failed: " + "; ".join(errors[:5]))
    raw_hash = _sha_field(
        treatment.get("source_raw_prompt_sha256"),
        "treatment source_raw_prompt_sha256",
    )
    source_contract_hash = _sha_field(
        treatment.get("source_contract_sha256"),
        "treatment source_contract_sha256",
    )
    if source is not None:
        if raw_hash != _sha_field(source.get("raw_prompt_sha256"), "source raw hash"):
            raise ValueError("Advertisement treatment belongs to a different raw prompt.")
        if source_contract_hash != _sha_field(
            source.get("source_contract_sha256"), "source contract hash"
        ):
            raise ValueError("Advertisement treatment belongs to a different source contract.")
    master = treatment.get("master")
    if not isinstance(master, Mapping):
        raise ValueError("Advertisement treatment has no master contract.")
    fps = _int(master.get("fps"), "treatment master fps", minimum=1)
    total_frames = _int(
        master.get("total_frames"), "treatment master total_frames", minimum=1
    )
    duration = _finite(
        master.get("duration_seconds"),
        "treatment master duration_seconds",
        minimum=1.0 / fps,
    )
    if abs(duration * fps - total_frames) > 1.0e-6:
        raise ValueError("Advertisement treatment master duration and frame count disagree.")
    if source is not None:
        source_format = source.get("format")
        if not isinstance(source_format, Mapping) or (
            fps != int(source_format.get("fps", 0))
            or total_frames != int(source_format.get("total_frames", 0))
            or abs(duration - float(source_format.get("duration_seconds", -1))) > 1.0e-6
            or str(master.get("aspect_ratio", ""))
            != str(source_format.get("aspect_ratio", ""))
        ):
            raise ValueError("Advertisement treatment master differs from its source authority.")
    cursor = 0
    for index, segment in enumerate(treatment.get("segments", []), start=1):
        if not isinstance(segment, Mapping):
            raise ValueError(f"Advertisement treatment segment {index} is malformed.")
        start = _int(segment.get("start_frame"), f"segment {index} start", minimum=0)
        end = _int(
            segment.get("end_frame_exclusive"), f"segment {index} end", minimum=1
        )
        if _int(segment.get("index"), f"segment {index} index", minimum=1) != index:
            raise ValueError("Advertisement treatment segment indices are not consecutive.")
        if start != cursor or end <= start:
            raise ValueError("Advertisement treatment segment windows are not contiguous.")
        cursor = end
    if cursor != total_frames:
        raise ValueError("Advertisement treatment segments do not cover the exact master.")
    contract_hash = _sha_text(_json(treatment))
    return (
        treatment,
        contract_hash,
        raw_hash,
        source_contract_hash,
        fps,
        total_frames,
        duration,
    )


def _treatment_plan(
    value: Any,
    *,
    source_raw_prompt_sha256: str,
    source_contract_sha256: str,
    treatment_contract_sha256: str,
    fps: int,
    total_frames: int,
    duration_seconds: float,
) -> tuple[dict[str, Any], str]:
    plan = _strict_json_object(value, "treatment_h3_plan_json")
    if (
        plan.get("schema") != TREATMENT_H3_PLAN_SCHEMA
        or plan.get("version") != VERSION
        or plan.get("ready") is not True
    ):
        raise ValueError("treatment_h3_plan_json is not a ready treatment H3 plan v1.")
    if (
        _sha_field(
            plan.get("source_raw_prompt_sha256"),
            "plan source_raw_prompt_sha256",
        )
        != source_raw_prompt_sha256
        or _sha_field(
            plan.get("source_contract_sha256"),
            "plan source_contract_sha256",
        )
        != source_contract_sha256
        or _sha_field(
            plan.get("treatment_contract_sha256"),
            "plan treatment_contract_sha256",
        )
        != treatment_contract_sha256
    ):
        raise ValueError("Treatment H3 plan belongs to a different treatment source.")
    plan_fps_number = _finite(plan.get("fps"), "plan fps", minimum=1)
    if not plan_fps_number.is_integer():
        raise ValueError("Treatment H3 plan fps must be an integer-valued number.")
    if (
        int(plan_fps_number) != fps
        or _int(plan.get("total_frames"), "plan total_frames", minimum=1)
        != total_frames
        or abs(
            _finite(
                plan.get("production_duration_seconds"),
                "plan production_duration_seconds",
                minimum=1.0 / fps,
            )
            - duration_seconds
        )
        > 1.0e-6
    ):
        raise ValueError("Treatment H3 plan timing differs from its source contract.")
    lanes = plan.get("lanes")
    if not isinstance(lanes, list) or not 1 <= len(lanes) <= 4:
        raise ValueError("Treatment H3 plan must contain from one to four lanes.")
    if _int(
        plan.get("effective_generation_lane_count"),
        "effective_generation_lane_count",
        minimum=1,
    ) != len(lanes):
        raise ValueError("Treatment H3 plan lane count is inconsistent.")
    cursor = 0
    for index, lane in enumerate(lanes, start=1):
        if not isinstance(lane, Mapping) or lane.get("ready") is not True:
            raise ValueError(f"Treatment H3 lane {index} is not ready.")
        lane_index = _int(lane.get("lane_index"), f"lane {index} index", minimum=1)
        start = _int(lane.get("start_frame"), f"lane {index} start_frame", minimum=0)
        end = _int(
            lane.get("end_frame_exclusive"),
            f"lane {index} end_frame_exclusive",
            minimum=1,
        )
        retained = _int(
            lane.get("retained_frame_count"),
            f"lane {index} retained_frame_count",
            minimum=1,
        )
        if lane_index != index or start != cursor or end <= start or retained != end - start:
            raise ValueError("Treatment H3 lane frame windows must be ordered and contiguous.")
        cursor = end
    if cursor != total_frames:
        raise ValueError("Treatment H3 plan lanes do not cover the exact master frame count.")
    errors = _schema_errors(plan, "advertisement_treatment_h3_plan_v1.schema.json")
    if errors:
        raise ValueError("Treatment H3 plan schema validation failed: " + "; ".join(errors[:5]))
    return plan, _verify_embedded_hash(plan, "plan_sha256", "Treatment H3 plan")


def _copy_authority(source: Mapping[str, Any]) -> tuple[dict[str, Mapping[str, Any]], list[str]]:
    copy_contract = source.get("copy")
    if not isinstance(copy_contract, Mapping) or copy_contract.get(
        "authority"
    ) != "source_exact_no_rewrite":
        raise ValueError("Treatment source has no exact-copy authority.")
    cues = copy_contract.get("cues")
    if not isinstance(cues, list) or _int(
        copy_contract.get("cue_count"), "copy.cue_count", minimum=0
    ) != len(cues):
        raise ValueError("Treatment source copy cue count is inconsistent.")
    by_id: dict[str, Mapping[str, Any]] = {}
    order: list[str] = []
    for index, cue in enumerate(cues):
        if not isinstance(cue, Mapping):
            raise ValueError(f"copy.cues[{index}] is not an object.")
        cue_id = str(cue.get("cue_id", "")).strip()
        text = cue.get("text")
        if not cue_id or cue_id in by_id or not isinstance(text, str) or not text:
            raise ValueError("Treatment exact-copy cues need unique IDs and non-empty exact text.")
        if str(cue.get("source_kind", "")) not in {"quoted", "standalone"}:
            raise ValueError("Treatment exact-copy cue source_kind is unsupported.")
        by_id[cue_id] = cue
        order.append(cue_id)
    return by_id, order


def _final_hold(
    source: Mapping[str, Any], total_frames: int
) -> tuple[int, dict[str, Any] | None]:
    quantization = source.get("frame_quantization")
    if not isinstance(quantization, Mapping):
        raise ValueError("Treatment source has no frame_quantization evidence.")
    holds = quantization.get("hold_cues")
    if not isinstance(holds, list):
        raise ValueError("frame_quantization.hold_cues must be a JSON array.")
    final_candidates: list[tuple[int, dict[str, Any]]] = []
    for raw in holds:
        if not isinstance(raw, Mapping):
            raise ValueError("frame_quantization.hold_cues contains a malformed row.")
        row = dict(raw)
        frame_value = None
        for field in (
            "snapped_frame_count",
            "snapped_frames",
            "frame_count",
            "hold_frames",
        ):
            if field in row:
                frame_value = row[field]
                break
        if frame_value is None and type(row.get("start_frame")) is int and type(
            row.get("end_frame_exclusive")
        ) is int:
            frame_value = int(row["end_frame_exclusive"]) - int(row["start_frame"])
        if type(frame_value) is not int or int(frame_value) < 1:
            raise ValueError("A treatment hold cue has no positive snapped frame count.")
        frames = int(frame_value)
        ends_at_master = (
            row.get("is_final_hold") is True
            or row.get("end_frame_exclusive") == total_frames
            or "final frame" in str(row.get("source_text", row.get("source_line", ""))).casefold()
        )
        if ends_at_master:
            final_candidates.append((frames, row))
    if not final_candidates:
        return 0, None
    if len(final_candidates) != 1:
        raise ValueError("Treatment source must identify at most one snapped final-frame hold cue.")
    frames, evidence = final_candidates[0]
    if frames >= total_frames:
        raise ValueError("Final freeze must be shorter than the treatment master.")
    if type(evidence.get("start_frame")) is int and int(evidence["start_frame"]) != total_frames - frames:
        raise ValueError("The source final hold start frame disagrees with its snapped length.")
    if type(evidence.get("end_frame_exclusive")) is int and int(
        evidence["end_frame_exclusive"]
    ) != total_frames:
        raise ValueError("The source final hold does not end at the exact master boundary.")
    return frames, evidence


def _normalized_box(value: Any, label: str) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object.")
    result = {
        key: _finite(value.get(key), f"{label}.{key}", minimum=0.0)
        for key in ("left", "top", "right", "bottom")
    }
    if (
        result["right"] > 1.0
        or result["bottom"] > 1.0
        or result["left"] >= result["right"]
        or result["top"] >= result["bottom"]
    ):
        raise ValueError(f"{label} must be an ordered normalized rectangle inside [0,1].")
    return result


def _pixel_box(box: Mapping[str, float], width: int, height: int) -> tuple[int, int, int, int]:
    left = int(math.ceil(float(box["left"]) * width))
    top = int(math.ceil(float(box["top"]) * height))
    right = int(math.floor(float(box["right"]) * width))
    bottom = int(math.floor(float(box["bottom"]) * height))
    if right <= left or bottom <= top:
        raise ValueError("A normalized finishing rectangle collapses at the master resolution.")
    return left, top, right, bottom


def _boxes_intersect(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(
        a[3], b[3]
    )


def _graphics_contract(
    source: Mapping[str, Any],
    treatment: Mapping[str, Any],
    *,
    total_frames: int,
) -> tuple[dict[str, Any], dict[str, Mapping[str, Any]], int, dict[str, Any] | None]:
    """Compile host-owned deterministic graphics decisions from governed inputs."""

    source_cues, _source_order = _copy_authority(source)
    finishing = treatment.get("finishing")
    if not isinstance(finishing, Mapping) or finishing.get("retain_generated_tail") is not True:
        raise ValueError("Advertisement treatment must retain the generated hero tail.")
    palette = finishing.get("palette")
    if not isinstance(palette, Mapping):
        raise ValueError("Advertisement treatment has no finishing palette.")
    background = str(palette.get("background", ""))
    brand = str(palette.get("brand", ""))
    accent = str(palette.get("accent", ""))
    _color(background, "treatment finishing background")
    _color(brand, "treatment finishing brand")
    _color(accent, "treatment finishing accent")

    final_frames, hold_evidence = _final_hold(source, total_frames)
    requested_final = _int(
        finishing.get("final_hold_frames"),
        "treatment finishing final_hold_frames",
        minimum=0,
    )
    if requested_final != final_frames:
        raise ValueError(
            "Advertisement treatment final_hold_frames differs from the exact snapped source hold."
        )

    unsupported: list[str] = []
    authored_unsupported = finishing.get("unsupported_effects", [])
    if not isinstance(authored_unsupported, list) or any(
        not isinstance(value, str) or not value.strip() for value in authored_unsupported
    ):
        raise ValueError("Treatment finishing unsupported_effects must contain non-empty strings.")
    for value in authored_unsupported:
        if value not in unsupported:
            unsupported.append(value)

    cues: list[dict[str, Any]] = []
    observed_source_ids: set[str] = set()
    color_cycle = (brand, accent)
    for segment in treatment.get("segments", []):
        if not isinstance(segment, Mapping):
            continue
        segment_start = int(segment["start_frame"])
        segment_end = int(segment["end_frame_exclusive"])
        for treatment_cue in segment.get("copy_cues", []):
            if not isinstance(treatment_cue, Mapping):
                raise ValueError("Advertisement treatment contains a malformed copy cue.")
            source_id = str(treatment_cue.get("source_copy_cue_id", "")).strip()
            if source_id not in source_cues:
                raise ValueError(
                    "Every treatment copy cue must bind to one exact source_copy_cue_id."
                )
            if source_id in observed_source_ids:
                raise ValueError(
                    f"Source copy cue {source_id!r} is rendered more than once by the treatment."
                )
            observed_source_ids.add(source_id)
            source_cue = source_cues[source_id]
            text = treatment_cue.get("text")
            if not isinstance(text, str) or text != source_cue.get("text"):
                raise ValueError(
                    f"Treatment copy cue {source_id!r} is not byte-exact source-authoritative copy."
                )
            start = _int(
                treatment_cue.get("start_frame"),
                f"treatment copy cue {source_id} start_frame",
                minimum=0,
            )
            end = _int(
                treatment_cue.get("end_frame_exclusive"),
                f"treatment copy cue {source_id} end_frame_exclusive",
                minimum=1,
            )
            if start < segment_start or end > segment_end or end <= start:
                raise ValueError(
                    f"Treatment copy cue {source_id!r} escapes its treatment segment."
                )
            source_start = source_cue.get("start_frame")
            source_end = source_cue.get("end_frame_exclusive")
            if type(source_start) is int and start < int(source_start):
                raise ValueError(
                    f"Treatment copy cue {source_id!r} precedes its source-authorized window."
                )
            if type(source_end) is int and end > int(source_end):
                raise ValueError(
                    f"Treatment copy cue {source_id!r} exceeds its source-authorized window."
                )
            requested_animation = str(treatment_cue.get("animation", ""))
            style = str(treatment_cue.get("style", ""))
            instruction = str(source_cue.get("instruction_source_text", ""))
            effective_animation = requested_animation
            if requested_animation == "none":
                effective_animation = (
                    "scale"
                    if re.search(r"\b(?:scale|scales|scaling|grow|grows|zoom)\b", style + " " + instruction, re.I)
                    else "hold"
                )
            elif requested_animation in {"wipe", "type"}:
                effective_animation = "hold"
                label = f"{requested_animation}_text_reveal"
                if label not in unsupported:
                    unsupported.append(label)
            if effective_animation not in SUPPORTED_ANIMATIONS:
                raise ValueError(
                    f"Treatment copy cue {source_id!r} requests unsupported animation {requested_animation!r}."
                )
            cue_index = len(cues)
            text_length = max(len(line) for line in text.splitlines())
            ratio = 0.115 if text_length <= 12 else 0.085 if text_length <= 24 else 0.060
            placements = list(SUPPORTED_PLACEMENTS)
            rotation = cue_index % len(placements)
            placements = placements[rotation:] + placements[:rotation]
            cues.append(
                {
                    "cue_id": f"{source_id}_finish",
                    "source_copy_cue_id": source_id,
                    "text": text,
                    "language": str(treatment_cue.get("language", source_cue.get("language_candidate", "und"))),
                    "requested_animation": requested_animation,
                    "animation": effective_animation,
                    "style": style,
                    "start_frame": start,
                    "end_frame_exclusive": end,
                    "placement_candidates": placements,
                    "z_index": cue_index,
                    "font_size_ratio": ratio,
                    "minimum_font_size_px": 8,
                    "max_width_fraction": 1.0,
                    "max_height_fraction": 0.42,
                    "text_color": color_cycle[cue_index % len(color_cycle)],
                    "stroke_color": background,
                    "bold": True,
                }
            )
    simultaneous_windows: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for cue in cues:
        window = (int(cue["start_frame"]), int(cue["end_frame_exclusive"]))
        simultaneous_windows.setdefault(window, []).append(cue)
    for (start, end), group in simultaneous_windows.items():
        if len(group) < 3:
            continue
        group_id = f"vertical_stack:{start}:{end}"
        for stack_index, cue in enumerate(group):
            cue["layout_mode"] = "vertical_stack"
            cue["layout_group_id"] = group_id
            cue["layout_group_index"] = stack_index
            cue["layout_group_count"] = len(group)
            cue["placement_candidates"] = ["center"]
            cue["max_height_fraction"] = 1.0
    return (
        {
            "safe_area": {"left": 0.05, "top": 0.06, "right": 0.95, "bottom": 0.94},
            "reserved_regions": [
                {
                    "id": "brand_logo_safe",
                    "purpose": "automatic_brand_logo_safety",
                    "left": 0.76,
                    "top": 0.80,
                    "right": 0.95,
                    "bottom": 0.94,
                }
            ],
            "cues": cues,
            "unsupported_effects": unsupported,
            "palette": {"background": background, "brand": brand, "accent": accent},
        },
        source_cues,
        final_frames,
        hold_evidence,
    )


def _color(value: Any, label: str) -> tuple[int, int, int]:
    text = str(value or "")
    if not COLOR_RE.fullmatch(text):
        raise ValueError(f"{label} must be exact uppercase #RRGGBB.")
    return tuple(int(component) for component in ImageColor.getrgb(text))


def _font_candidates(needs_cjk: bool, bold: bool) -> tuple[Path, ...]:
    windows = Path("C:/Windows/Fonts")
    if needs_cjk:
        names = (
            "YuGothB.ttc" if bold else "YuGothM.ttc",
            "meiryob.ttc" if bold else "meiryo.ttc",
            "msgothic.ttc",
        )
        linux = (
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
            if bold
            else Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        )
    else:
        names = ("arialbd.ttf" if bold else "arial.ttf", "arial.ttf")
        linux = (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
            if bold
            else Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        )
    return tuple(windows / name for name in names) + linux


def _needs_cjk(text: str) -> bool:
    return any(
        "CJK" in unicodedata.name(character, "")
        or "HIRAGANA" in unicodedata.name(character, "")
        or "KATAKANA" in unicodedata.name(character, "")
        for character in text
    )


def _font_path(value: Any, text: str, bold: bool) -> Path:
    supplied = str(value or "").strip()
    candidates = (Path(supplied),) if supplied else _font_candidates(_needs_cjk(text), bold)
    for candidate in candidates:
        try:
            resolved = candidate.expanduser().resolve(strict=True)
        except OSError:
            continue
        if resolved.suffix.casefold() not in {".ttf", ".otf", ".ttc"}:
            continue
        return resolved
    raise ValueError(
        "No usable font file was supplied or discovered for an exact treatment copy cue."
    )


@lru_cache(maxsize=32)
def _font_codepoints(path_text: str) -> frozenset[int]:
    try:
        from fontTools.ttLib import TTFont
    except ModuleNotFoundError as exc:
        raise ValueError(
            "Exact treatment copy requires fontTools so glyph coverage can fail closed."
        ) from exc
    try:
        font = TTFont(path_text, fontNumber=0, lazy=True)
        codepoints: set[int] = set()
        for table in font["cmap"].tables:
            if table.isUnicode():
                codepoints.update(int(value) for value in table.cmap)
        font.close()
    except Exception as exc:
        raise ValueError(f"Could not inspect font glyph coverage: {path_text}") from exc
    if not codepoints:
        raise ValueError(f"Font has no inspectable Unicode cmap: {path_text}")
    return frozenset(codepoints)


def _verify_glyphs(path: Path, text: str, cue_id: str) -> None:
    coverage = _font_codepoints(str(path))
    missing = [
        character
        for character in dict.fromkeys(text)
        if character not in {"\n", "\r", "\t"}
        and not character.isspace()
        and ord(character) not in coverage
    ]
    if missing:
        rendered = " ".join(f"U+{ord(value):04X}" for value in missing[:12])
        raise ValueError(
            f"Graphics cue {cue_id!r} font is missing exact-copy glyphs: {rendered}."
        )


def _max_scale(animation: str) -> float:
    if animation == "slam":
        return 1.6
    return 1.0


def _animation_state(cue: Mapping[str, Any], frame: int) -> tuple[float, float]:
    start = int(cue["start_frame"])
    end = int(cue["end_frame_exclusive"])
    local = frame - start
    duration = end - start
    animation = str(cue["animation"])
    if animation == "hold":
        return 1.0, 1.0
    if animation == "fade":
        fade_frames = int(cue.get("fade_frames", max(1, min(6, duration // 3))))
        fade_frames = max(1, min(fade_frames, max(1, duration // 2)))
        alpha = min(1.0, (local + 1) / fade_frames, (duration - local) / fade_frames)
        return 1.0, max(0.0, alpha)
    animation_frames = int(cue.get("animation_frames", min(6, duration)))
    animation_frames = max(1, min(animation_frames, duration))
    progress = min(1.0, (local + 1) / animation_frames)
    eased = 1.0 - (1.0 - progress) ** 3
    if animation == "scale":
        return 0.72 + 0.28 * eased, 1.0
    scale = 1.6 - 0.6 * eased
    alpha = min(1.0, (local + 1) / min(2, duration))
    return scale, alpha


def _text_layer(
    text: str,
    font: ImageFont.FreeTypeFont,
    color: tuple[int, int, int],
    stroke_color: tuple[int, int, int],
    stroke_width: int,
    spacing: int,
) -> Image.Image:
    probe = Image.new("L", (8, 8), 0)
    draw = ImageDraw.Draw(probe)
    box = draw.multiline_textbbox(
        (0, 0),
        text,
        font=font,
        spacing=spacing,
        align="center",
        stroke_width=stroke_width,
    )
    width = max(1, int(box[2] - box[0]))
    height = max(1, int(box[3] - box[1]))
    pad = max(2, stroke_width + 2)
    layer = Image.new("RGBA", (width + pad * 2, height + pad * 2), (0, 0, 0, 0))
    layer_draw = ImageDraw.Draw(layer)
    layer_draw.multiline_text(
        (pad - int(box[0]), pad - int(box[1])),
        text,
        font=font,
        fill=(*color, 255),
        spacing=spacing,
        align="center",
        stroke_width=stroke_width,
        stroke_fill=(*stroke_color, 255),
    )
    return layer


def _position(
    placement: str,
    safe_box: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int]:
    left, top, right, bottom = safe_box
    if placement.endswith("_left"):
        x = left
    elif placement.endswith("_right"):
        x = right - width
    else:
        x = left + (right - left - width) // 2
    if placement.startswith("top"):
        y = top
    elif placement.startswith("bottom"):
        y = bottom - height
    else:
        y = top + (bottom - top - height) // 2
    return x, y


def _vertical_stack_box(
    safe_box: tuple[int, int, int, int],
    reserved_boxes: list[tuple[str, tuple[int, int, int, int]]],
    *,
    stack_index: int,
    stack_count: int,
) -> tuple[int, int, int, int]:
    if stack_count < 3 or stack_index < 0 or stack_index >= stack_count:
        raise ValueError("A vertical graphics stack must contain at least three ordered cues.")
    left, top, right, bottom = safe_box
    available_height = bottom - top
    band_top = top + (available_height * stack_index) // stack_count
    band_bottom = top + (available_height * (stack_index + 1)) // stack_count
    gap = max(1, int(round(available_height * 0.006)))
    if stack_index:
        band_top += gap
    if stack_index + 1 < stack_count:
        band_bottom -= gap

    # Edge-touching governed regions can safely carve a stack band. Central
    # regions remain collision authorities and still make an impossible layout
    # fail closed inside _cue_layout.
    for _region_id, box in reserved_boxes:
        if max(band_top, box[1]) >= min(band_bottom, box[3]):
            continue
        if box[0] <= left < box[2] < right:
            left = max(left, box[2] + gap)
        elif left < box[0] < right <= box[2]:
            right = min(right, box[0] - gap)
    if right <= left or band_bottom <= band_top:
        raise ValueError("A governed safe region leaves no room for the vertical graphics stack.")
    return left, band_top, right, band_bottom


def _cue_layout(
    cue: Mapping[str, Any],
    width: int,
    height: int,
    safe_box: tuple[int, int, int, int],
    reserved_boxes: list[tuple[str, tuple[int, int, int, int]]],
) -> dict[str, Any]:
    cue_id = str(cue["cue_id"])
    text = str(cue["text"])
    bold = bool(cue.get("bold", True))
    font_path = _font_path(cue.get("font_path", ""), text, bold)
    _verify_glyphs(font_path, text, cue_id)
    target_ratio = _finite(
        cue.get("font_size_ratio", 0.10),
        f"graphics cue {cue_id} font_size_ratio",
        minimum=0.01,
    )
    if target_ratio > 0.5:
        raise ValueError(f"Graphics cue {cue_id!r} font_size_ratio exceeds 0.5.")
    minimum_px = _int(
        cue.get("minimum_font_size_px", max(4, int(round(height * 0.025)))),
        f"graphics cue {cue_id} minimum_font_size_px",
        minimum=4,
    )
    target_px = max(minimum_px, int(round(height * target_ratio)))
    max_width_fraction = _finite(
        cue.get("max_width_fraction", 1.0),
        f"graphics cue {cue_id} max_width_fraction",
        minimum=0.05,
    )
    max_height_fraction = _finite(
        cue.get("max_height_fraction", 0.5),
        f"graphics cue {cue_id} max_height_fraction",
        minimum=0.05,
    )
    if max_width_fraction > 1.0 or max_height_fraction > 1.0:
        raise ValueError("Graphics cue fit fractions cannot exceed 1.0.")
    color = _color(cue.get("text_color", "#FFFFFF"), f"graphics cue {cue_id} text_color")
    stroke_color = _color(
        cue.get("stroke_color", "#000000"),
        f"graphics cue {cue_id} stroke_color",
    )
    stroke_width = _int(
        cue.get("stroke_width_px", max(1, int(round(height * 0.002)))),
        f"graphics cue {cue_id} stroke_width_px",
        minimum=0,
    )
    spacing = _int(
        cue.get("line_spacing_px", max(1, int(round(height * 0.008)))),
        f"graphics cue {cue_id} line_spacing_px",
        minimum=0,
    )
    available_width = int((safe_box[2] - safe_box[0]) * max_width_fraction)
    available_height = int((safe_box[3] - safe_box[1]) * max_height_fraction)
    scale_ceiling = _max_scale(str(cue["animation"]))
    selected: tuple[int, ImageFont.FreeTypeFont, Image.Image] | None = None
    for size in range(target_px, minimum_px - 1, -1):
        try:
            font = ImageFont.truetype(str(font_path), size=size, index=0)
        except OSError as exc:
            raise ValueError(f"Could not load treatment font {font_path}.") from exc
        layer = _text_layer(text, font, color, stroke_color, stroke_width, spacing)
        if (
            math.ceil(layer.width * scale_ceiling) <= available_width
            and math.ceil(layer.height * scale_ceiling) <= available_height
        ):
            selected = (size, font, layer)
            break
    if selected is None:
        raise ValueError(
            f"Graphics cue {cue_id!r} exact copy cannot fit its safe area at the minimum font size."
        )
    font_size, _font, layer = selected
    maximum_width = int(math.ceil(layer.width * scale_ceiling))
    maximum_height = int(math.ceil(layer.height * scale_ceiling))
    raw_candidates = cue.get("placement_candidates")
    if isinstance(raw_candidates, list):
        placement_candidates = [str(value) for value in raw_candidates]
    else:
        placement_candidates = [str(cue.get("placement", "center"))]
    placement_candidates = [
        value for value in placement_candidates if value in SUPPORTED_PLACEMENTS
    ]
    if not placement_candidates:
        raise ValueError(f"Graphics cue {cue_id!r} has no supported placement candidate.")
    chosen_placement: str | None = None
    maximum_box: tuple[int, int, int, int] | None = None
    collision_names: set[str] = set()
    for placement in placement_candidates:
        maximum_box_xy = _position(
            placement, safe_box, maximum_width, maximum_height
        )
        candidate = (
            maximum_box_xy[0],
            maximum_box_xy[1],
            maximum_box_xy[0] + maximum_width,
            maximum_box_xy[1] + maximum_height,
        )
        if (
            candidate[0] < safe_box[0]
            or candidate[1] < safe_box[1]
            or candidate[2] > safe_box[2]
            or candidate[3] > safe_box[3]
        ):
            continue
        collisions = [
            region_id
            for region_id, box in reserved_boxes
            if _boxes_intersect(candidate, box)
        ]
        collision_names.update(collisions)
        if not collisions:
            chosen_placement = placement
            maximum_box = candidate
            break
    if chosen_placement is None or maximum_box is None:
        detail = f" ({', '.join(sorted(collision_names))})" if collision_names else ""
        raise ValueError(
            f"Graphics cue {cue_id!r} cannot fit without entering a governed safe region{detail}."
        )
    return {
        "font_path": font_path,
        "font_sha256": _sha_bytes(font_path.read_bytes()),
        "font_size_px": font_size,
        "base_layer": layer,
        "maximum_box": maximum_box,
        "placement": chosen_placement,
    }


def _pil_frame(frame: torch.Tensor) -> Image.Image:
    array = (
        frame.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(dtype=torch.uint8)
        .numpy()
    )
    return Image.fromarray(array, mode="RGB")


def _tensor_frame(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array.copy())


def _alpha_scaled(layer: Image.Image, opacity: float) -> Image.Image:
    if opacity >= 1.0 - 1.0e-9:
        return layer
    value = layer.copy()
    alpha = np.asarray(value.getchannel("A"), dtype=np.float32)
    alpha = np.clip(np.rint(alpha * max(0.0, opacity)), 0, 255).astype(np.uint8)
    value.putalpha(Image.fromarray(alpha, mode="L"))
    return value


def _plate_inputs(
    graphic_plate: Any,
    graphic_plate_alpha: Any,
    plan: Mapping[str, Any],
    width: int,
    height: int,
    total_frames: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
    descriptor = plan.get("graphic_plate")
    if descriptor is None:
        if graphic_plate is not None or graphic_plate_alpha is not None:
            raise ValueError("Graphic plate pixels were supplied without a graphics-plan descriptor.")
        return None, None, None
    if not isinstance(descriptor, Mapping) or graphic_plate is None:
        raise ValueError("A graphics-plan graphic_plate descriptor requires plate pixels.")
    plate = graphic_plate if isinstance(graphic_plate, torch.Tensor) else torch.as_tensor(graphic_plate)
    if plate.ndim != 4 or int(plate.shape[0]) < 1 or int(plate.shape[-1]) not in {3, 4}:
        raise ValueError("graphic_plate must have shape [batch,height,width,3 or 4].")
    plate = plate.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if not torch.isfinite(plate).all() or float(plate.min()) < 0.0 or float(plate.max()) > 1.0:
        raise ValueError("graphic_plate pixels must be finite and normalized to [0,1].")
    if int(plate.shape[1]) != height or int(plate.shape[2]) != width:
        raise ValueError("graphic_plate dimensions must exactly match the treatment master.")
    embedded_alpha = plate[..., 3] if int(plate.shape[-1]) == 4 else None
    rgb = plate[..., :3]
    supplied_alpha = None
    if graphic_plate_alpha is not None:
        supplied_alpha = (
            graphic_plate_alpha
            if isinstance(graphic_plate_alpha, torch.Tensor)
            else torch.as_tensor(graphic_plate_alpha)
        )
        if supplied_alpha.ndim == 4 and int(supplied_alpha.shape[-1]) == 1:
            supplied_alpha = supplied_alpha[..., 0]
        if supplied_alpha.ndim != 3:
            raise ValueError("graphic_plate_alpha must be a MASK batch [batch,height,width].")
        supplied_alpha = supplied_alpha.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if (
            not torch.isfinite(supplied_alpha).all()
            or float(supplied_alpha.min()) < 0.0
            or float(supplied_alpha.max()) > 1.0
            or int(supplied_alpha.shape[1]) != height
            or int(supplied_alpha.shape[2]) != width
        ):
            raise ValueError("graphic_plate_alpha must match the master and use [0,1].")
    if embedded_alpha is None and supplied_alpha is None:
        raise ValueError("An RGB graphic plate requires an explicit alpha MASK.")
    alpha = embedded_alpha if supplied_alpha is None else supplied_alpha
    if embedded_alpha is not None and supplied_alpha is not None:
        alpha = embedded_alpha * supplied_alpha
    start = _int(descriptor.get("start_frame"), "graphic_plate start_frame", minimum=0)
    end = _int(
        descriptor.get("end_frame_exclusive"),
        "graphic_plate end_frame_exclusive",
        minimum=1,
    )
    if end <= start or end > total_frames:
        raise ValueError("graphic_plate has an invalid frame window.")
    animation = str(descriptor.get("animation", "hold"))
    if animation not in {"hold", "fade"}:
        raise ValueError("Full-frame graphic_plate supports only hold or fade animation.")
    opacity = _finite(descriptor.get("opacity", 1.0), "graphic_plate opacity", minimum=0.0)
    if opacity > 1.0:
        raise ValueError("graphic_plate opacity cannot exceed 1.0.")
    active = end - start
    for batch, label in ((int(rgb.shape[0]), "graphic_plate"), (int(alpha.shape[0]), "graphic_plate_alpha")):
        if batch not in {1, active, total_frames}:
            raise ValueError(
                f"{label} batch must contain 1, the active-window count, or total master frames."
            )
    report = {
        "start_frame": start,
        "end_frame_exclusive": end,
        "animation": animation,
        "opacity": round(opacity, 6),
        "pixel_sha256": _tensor_sha256(rgb),
        "alpha_sha256": _tensor_sha256(alpha),
    }
    alpha_extent = alpha.amax(dim=0) if int(alpha.shape[0]) > 1 else alpha[0]
    occupied = torch.nonzero(alpha_extent > 1.0e-6, as_tuple=False)
    if int(occupied.shape[0]) < 1:
        raise ValueError("graphic_plate alpha is empty; no supplied graphic is visible.")
    top = int(occupied[:, 0].min())
    bottom = int(occupied[:, 0].max()) + 1
    left = int(occupied[:, 1].min())
    right = int(occupied[:, 1].max()) + 1
    report["alpha_pixel_box"] = [left, top, right, bottom]
    return rgb, alpha, report


def _batch_frame(value: torch.Tensor, frame: int, start: int, total: int) -> torch.Tensor:
    batch = int(value.shape[0])
    if batch == 1:
        return value[0]
    if batch == total:
        return value[frame]
    return value[frame - start]


def _frame_sha_rows(master: torch.Tensor, indices: range) -> list[dict[str, Any]]:
    return [
        {"frame_index": index, "pixel_sha256": _tensor_sha256(master[index : index + 1])}
        for index in indices
    ]


def _validate_finish_schema(report: Mapping[str, Any]) -> None:
    schema_path = Path(__file__).resolve().parent / "schemas" / "advertisement_treatment_finish_v1.schema.json"
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        from jsonschema import Draft202012Validator

        errors = sorted(Draft202012Validator(schema).iter_errors(report), key=lambda item: list(item.path))
    except (OSError, json.JSONDecodeError, ModuleNotFoundError) as exc:
        raise ValueError("Could not validate the treatment finish report schema.") from exc
    if errors:
        rendered = "; ".join(error.message for error in errors[:5])
        raise ValueError(f"Treatment finish report failed schema validation: {rendered}")


class TreatmentMasterAssemblerV1:
    """Assemble treatment H3 lanes without product-advertisement assumptions."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "treatment_json": ("STRING", {"forceInput": True, "multiline": True}),
                "treatment_h3_plan_json": ("STRING", {"forceInput": True, "multiline": True}),
                "master_audio": ("AUDIO",),
            },
            "optional": {
                "lane_1_images": ("IMAGE", {"lazy": True}),
                "lane_2_images": ("IMAGE", {"lazy": True}),
                "lane_3_images": ("IMAGE", {"lazy": True}),
                "lane_4_images": ("IMAGE", {"lazy": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = (
        "assembled_master",
        "locked_master_audio",
        "assembly_report_json",
        "status",
        "ready",
    )
    FUNCTION = "assemble"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Assembles one to four supplied-treatment H3 lanes using only the plan's exact retained frame counts; "
        "it verifies treatment hashes, contiguous frame windows, and exact master-audio duration."
    )

    @staticmethod
    def _required_inputs(treatment_json: str, treatment_h3_plan_json: str) -> list[str]:
        (
            _treatment,
            treatment_hash,
            raw_hash,
            source_contract_hash,
            fps,
            total,
            duration,
        ) = _compiled_treatment(
            treatment_json
        )
        plan, _plan_hash = _treatment_plan(
            treatment_h3_plan_json,
            source_raw_prompt_sha256=raw_hash,
            source_contract_sha256=source_contract_hash,
            treatment_contract_sha256=treatment_hash,
            fps=fps,
            total_frames=total,
            duration_seconds=duration,
        )
        return [f"lane_{index}_images" for index in range(1, len(plan["lanes"]) + 1)]

    def check_lazy_status(
        self,
        treatment_json: str,
        treatment_h3_plan_json: str,
        master_audio: Any,
        lane_1_images: Any = None,
        lane_2_images: Any = None,
        lane_3_images: Any = None,
        lane_4_images: Any = None,
    ) -> list[str]:
        supplied = (lane_1_images, lane_2_images, lane_3_images, lane_4_images)
        required = self._required_inputs(treatment_json, treatment_h3_plan_json)
        return [name for index, name in enumerate(required) if supplied[index] is None]

    def assemble(
        self,
        treatment_json: str,
        treatment_h3_plan_json: str,
        master_audio: Any,
        lane_1_images: Any = None,
        lane_2_images: Any = None,
        lane_3_images: Any = None,
        lane_4_images: Any = None,
    ):
        (
            _treatment,
            treatment_hash,
            raw_hash,
            source_contract_hash,
            fps,
            total_frames,
            duration,
        ) = _compiled_treatment(treatment_json)
        plan, plan_hash = _treatment_plan(
            treatment_h3_plan_json,
            source_raw_prompt_sha256=raw_hash,
            source_contract_sha256=source_contract_hash,
            treatment_contract_sha256=treatment_hash,
            fps=fps,
            total_frames=total_frames,
            duration_seconds=duration,
        )
        waveform, sample_rate = _audio_parts(master_audio)
        expected_samples = int(round(duration * sample_rate))
        received_samples = int(waveform.shape[-1])
        delta_samples = received_samples - expected_samples
        tolerance_samples = int(math.ceil(sample_rate / fps))
        if abs(delta_samples) > tolerance_samples:
            raise ValueError(
                f"Treatment master audio must contain exactly {expected_samples} samples; "
                f"received {received_samples}. The {abs(delta_samples)}-sample difference "
                f"exceeds the one-frame tolerance of {tolerance_samples} samples at {fps} fps."
            )
        original_waveform = master_audio.get("waveform")
        if not isinstance(original_waveform, torch.Tensor):
            raise ValueError("master_audio waveform must be a tensor [batch,channels,samples].")
        audio_alignment_action = "none"
        aligned_waveform = original_waveform
        if delta_samples < 0:
            silence = original_waveform.new_zeros(
                (*original_waveform.shape[:-1], -delta_samples)
            )
            aligned_waveform = torch.cat((original_waveform, silence), dim=-1)
            audio_alignment_action = "pad_tail_silence"
        elif delta_samples > 0:
            aligned_waveform = original_waveform[..., :expected_samples].contiguous()
            audio_alignment_action = "trim_tail"
        if audio_alignment_action == "none":
            locked_master_audio = master_audio
        else:
            locked_master_audio = dict(master_audio)
            locked_master_audio["waveform"] = aligned_waveform
        locked_waveform, locked_sample_rate = _audio_parts(locked_master_audio)
        if (
            locked_sample_rate != sample_rate
            or int(locked_waveform.shape[-1]) != expected_samples
        ):
            raise ValueError("Treatment master audio alignment did not produce the exact duration.")
        supplied = (lane_1_images, lane_2_images, lane_3_images, lane_4_images)
        retained_batches: list[torch.Tensor] = []
        lane_reports: list[dict[str, Any]] = []
        dimensions: tuple[int, int] | None = None
        for index, lane in enumerate(plan["lanes"]):
            if supplied[index] is None:
                raise ValueError(f"Treatment lane {index + 1} images are missing.")
            images = _rgb_images(supplied[index], f"lane_{index + 1}_images")
            current_dimensions = (int(images.shape[1]), int(images.shape[2]))
            if dimensions is None:
                dimensions = current_dimensions
            elif current_dimensions != dimensions:
                raise ValueError("All treatment H3 lanes must have identical dimensions.")
            retained = int(lane["retained_frame_count"])
            if int(images.shape[0]) < retained:
                raise ValueError(
                    f"Treatment lane {index + 1} needs {retained} retained frames, "
                    f"but received {int(images.shape[0])}."
                )
            segment = images[:retained].clone()
            retained_batches.append(segment)
            lane_reports.append(
                {
                    "lane_index": index + 1,
                    "start_frame": int(lane["start_frame"]),
                    "end_frame_exclusive": int(lane["end_frame_exclusive"]),
                    "received_frame_count": int(images.shape[0]),
                    "retained_frame_count": retained,
                    "discarded_padding_frame_count": int(images.shape[0]) - retained,
                    "retained_pixel_sha256": _tensor_sha256(segment),
                }
            )
        assembled = torch.cat(retained_batches, dim=0)
        if int(assembled.shape[0]) != total_frames:
            raise ValueError("Treatment lane assembly did not produce the exact master frame count.")
        report: dict[str, Any] = {
            "schema": TREATMENT_ASSEMBLY_SCHEMA,
            "version": VERSION,
            "source_raw_prompt_sha256": raw_hash,
            "source_contract_sha256": source_contract_hash,
            "treatment_contract_sha256": treatment_hash,
            "treatment_h3_plan_sha256": plan_hash,
            "fps": fps,
            "production_duration_seconds": round(duration, 6),
            "total_frames": total_frames,
            "pixel_dimensions": [int(assembled.shape[2]), int(assembled.shape[1])],
            "master_audio_sha256": _audio_sha256(locked_waveform, sample_rate),
            "master_audio_sample_rate": sample_rate,
            "master_audio_sample_count": int(locked_waveform.shape[-1]),
            "master_audio_alignment": {
                "expected_samples": expected_samples,
                "received_samples": received_samples,
                "delta_samples": delta_samples,
                "tolerance_samples": tolerance_samples,
                "action": audio_alignment_action,
            },
            "assembled_pixel_sha256": _tensor_sha256(assembled),
            "lanes": lane_reports,
            "duration_preserved": True,
            "dimensions_preserved": True,
            "ready": True,
        }
        report["report_sha256"] = _sha_text(_json(report))
        return (
            assembled,
            locked_master_audio,
            _json(report),
            f"Assembled exact {total_frames}-frame treatment master from {len(retained_batches)} H3 lane(s).",
            True,
        )


class AdvertisementTreatmentTimedGraphicsFinisherV1:
    """Apply exact-copy timed graphics and an exact final hold to a treatment master."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "master_images": ("IMAGE",),
                "source_contract_json": ("STRING", {"forceInput": True, "multiline": True}),
                "treatment_json": ("STRING", {"forceInput": True, "multiline": True}),
            },
            "optional": {
                "graphic_plate": ("IMAGE",),
                "graphic_plate_alpha": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = (
        "finished_master",
        "treatment_finish_report_json",
        "status",
        "ready",
    )
    FUNCTION = "finish"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Deterministically overlays source-exact English/Japanese timed copy on an existing RGB treatment "
        "master, optionally composites one RGBA graphic plate, then applies the source-snapped final freeze "
        "without replacing the hero tail or changing duration/dimensions."
    )

    def finish(
        self,
        master_images: Any,
        source_contract_json: str,
        treatment_json: str,
        graphic_plate: Any = None,
        graphic_plate_alpha: Any = None,
    ):
        source, raw_hash, source_contract_hash, fps, total_frames, duration = _treatment_source(
            source_contract_json
        )
        (
            treatment,
            treatment_hash,
            treatment_raw_hash,
            treatment_source_hash,
            treatment_fps,
            treatment_frames,
            treatment_duration,
        ) = _compiled_treatment(treatment_json, source=source)
        if (
            treatment_raw_hash != raw_hash
            or treatment_source_hash != source_contract_hash
            or treatment_fps != fps
            or treatment_frames != total_frames
            or abs(treatment_duration - duration) > 1.0e-6
        ):
            raise ValueError("Treatment/source binding changed during finishing validation.")
        master = _rgb_images(master_images, "master_images")
        if int(master.shape[0]) != total_frames:
            raise ValueError(
                f"Treatment graphics expected {total_frames} master frames; received {int(master.shape[0])}."
            )
        height, width = int(master.shape[1]), int(master.shape[2])
        plan, source_cues, freeze_frames, hold_evidence = _graphics_contract(
            source,
            treatment,
            total_frames=total_frames,
        )
        safe_normalized = _normalized_box(plan["safe_area"], "graphics safe_area")
        safe_box = _pixel_box(safe_normalized, width, height)
        if graphic_plate is not None:
            plan["graphic_plate"] = {
                "start_frame": 0,
                "end_frame_exclusive": total_frames,
                "animation": "hold",
                "opacity": 1.0,
            }
        plate_rgb, plate_alpha, plate_report = _plate_inputs(
            graphic_plate,
            graphic_plate_alpha,
            plan,
            width,
            height,
            total_frames,
        )
        reserved_reports: list[dict[str, Any]] = []
        reserved_boxes: list[tuple[str, tuple[int, int, int, int]]] = []
        for row in plan.get("reserved_regions", []):
            normalized = _normalized_box(row, f"reserved region {row.get('id', '')}")
            pixels = _pixel_box(normalized, width, height)
            region_id = str(row["id"])
            reserved_boxes.append((region_id, pixels))
            reserved_reports.append(
                {
                    "id": region_id,
                    "purpose": str(row.get("purpose", "brand_or_logo_safety")),
                    "normalized_box": normalized,
                    "pixel_box": list(pixels),
                }
            )
        if plate_report is not None:
            plate_box = tuple(int(value) for value in plate_report["alpha_pixel_box"])
            reserved_boxes.append(("supplied_graphic_plate", plate_box))
            reserved_reports.append(
                {
                    "id": "supplied_graphic_plate",
                    "purpose": "supplied_graphic_plate_alpha_safety",
                    "normalized_box": {
                        "left": round(plate_box[0] / width, 6),
                        "top": round(plate_box[1] / height, 6),
                        "right": round(plate_box[2] / width, 6),
                        "bottom": round(plate_box[3] / height, 6),
                    },
                    "pixel_box": list(plate_box),
                }
            )
        cue_rows = sorted(plan["cues"], key=lambda row: int(row["z_index"]))
        layouts: dict[str, dict[str, Any]] = {}
        governed_boxes = list(reserved_boxes)
        governed_windows: list[tuple[int, int, str, tuple[int, int, int, int]]] = []
        for cue in cue_rows:
            cue_id = str(cue["cue_id"])
            start = int(cue["start_frame"])
            end = int(cue["end_frame_exclusive"])
            layout_box = safe_box
            if cue.get("layout_mode") == "vertical_stack":
                layout_box = _vertical_stack_box(
                    safe_box,
                    governed_boxes,
                    stack_index=int(cue["layout_group_index"]),
                    stack_count=int(cue["layout_group_count"]),
                )
            active_boxes = list(governed_boxes)
            active_boxes.extend(
                (f"overlapping_copy:{other_id}", box)
                for other_start, other_end, other_id, box in governed_windows
                if max(start, other_start) < min(end, other_end)
            )
            layout = _cue_layout(cue, width, height, layout_box, active_boxes)
            layout["position_box"] = layout_box
            layouts[cue_id] = layout
            governed_windows.append((start, end, cue_id, layout["maximum_box"]))
        output = master.clone()
        modified_frames: set[int] = set()
        if plate_report is not None and plate_rgb is not None and plate_alpha is not None:
            start = int(plate_report["start_frame"])
            end = int(plate_report["end_frame_exclusive"])
            descriptor = plan["graphic_plate"]
            for frame_index in range(start, end):
                local = frame_index - start
                active = end - start
                opacity = float(plate_report["opacity"])
                if plate_report["animation"] == "fade":
                    fade = int(descriptor.get("fade_frames", max(1, min(6, active // 3))))
                    fade = max(1, min(fade, max(1, active // 2)))
                    opacity *= min(
                        1.0,
                        (local + 1) / fade,
                        (active - local) / fade,
                    )
                rgb = _batch_frame(plate_rgb, frame_index, start, total_frames)
                alpha = _batch_frame(plate_alpha, frame_index, start, total_frames)
                base = output[frame_index]
                effective_alpha = (alpha * opacity).unsqueeze(-1)
                output[frame_index] = rgb * effective_alpha + base * (1.0 - effective_alpha)
                modified_frames.add(frame_index)
        cue_reports: list[dict[str, Any]] = []
        for cue in cue_rows:
            cue_id = str(cue["cue_id"])
            layout = layouts[cue_id]
            start = int(cue["start_frame"])
            end = int(cue["end_frame_exclusive"])
            base_layer: Image.Image = layout["base_layer"]
            for frame_index in range(start, end):
                scale, opacity = _animation_state(cue, frame_index)
                scaled_width = max(1, int(round(base_layer.width * scale)))
                scaled_height = max(1, int(round(base_layer.height * scale)))
                if (scaled_width, scaled_height) == base_layer.size:
                    layer = base_layer
                else:
                    layer = base_layer.resize(
                        (scaled_width, scaled_height), Image.Resampling.LANCZOS
                    )
                layer = _alpha_scaled(layer, opacity)
                x, y = _position(
                    str(layout["placement"]),
                    tuple(int(value) for value in layout["position_box"]),
                    layer.width,
                    layer.height,
                )
                box = (x, y, x + layer.width, y + layer.height)
                if any(_boxes_intersect(box, reserved) for _name, reserved in reserved_boxes):
                    raise ValueError(
                        f"Graphics cue {cue_id!r} animation enters a reserved brand/logo region."
                    )
                frame_image = _pil_frame(output[frame_index]).convert("RGBA")
                frame_image.alpha_composite(layer, (x, y))
                output[frame_index] = _tensor_frame(frame_image)
                modified_frames.add(frame_index)
            source_id = str(cue["source_copy_cue_id"])
            cue_identity = dict(cue)
            cue_reports.append(
                {
                    "cue_id": cue_id,
                    "source_copy_cue_id": source_id,
                    "source_copy_index": int(source_cues[source_id]["index"]),
                    "text": str(cue["text"]),
                    "exact_text_sha256": _sha_text(str(cue["text"])),
                    "cue_sha256": _sha_text(_json(cue_identity)),
                    "language": str(cue.get("language", source_cues[source_id].get("language_candidate", "und"))),
                    "requested_animation": str(cue["requested_animation"]),
                    "effective_animation": str(cue["animation"]),
                    "placement": str(layout["placement"]),
                    "style": str(cue["style"]),
                    "z_index": int(cue["z_index"]),
                    "start_frame": start,
                    "end_frame_exclusive": end,
                    "font_path": str(layout["font_path"]),
                    "font_sha256": str(layout["font_sha256"]),
                    "font_size_px": int(layout["font_size_px"]),
                    "maximum_pixel_box": list(layout["maximum_box"]),
                }
            )
        freeze_start = total_frames - freeze_frames
        freeze_source_frame = total_frames - 1
        if freeze_frames:
            frozen = output[freeze_source_frame : freeze_source_frame + 1].clone()
            output[freeze_start:total_frames] = frozen.repeat(freeze_frames, 1, 1, 1)
            modified_frames.update(range(freeze_start, total_frames))
        for report in cue_reports:
            report["rendered_frame_hashes"] = _frame_sha_rows(
                output,
                range(int(report["start_frame"]), int(report["end_frame_exclusive"])),
            )
        changed = torch.any(output != master, dim=(1, 2, 3))
        modified_frames = {
            int(index)
            for index in torch.nonzero(changed, as_tuple=False).flatten().tolist()
        }
        unsupported = list(plan["unsupported_effects"])
        report: dict[str, Any] = {
            "schema": TREATMENT_FINISH_SCHEMA,
            "version": VERSION,
            "source_raw_prompt_sha256": raw_hash,
            "source_contract_sha256": source_contract_hash,
            "treatment_contract_sha256": treatment_hash,
            "copy_authority": "source_exact_no_rewrite",
            "fps": fps,
            "production_duration_seconds": round(duration, 6),
            "total_frames": total_frames,
            "pixel_dimensions": [width, height],
            "palette": dict(plan["palette"]),
            "input_master_pixel_sha256": _tensor_sha256(master),
            "output_master_pixel_sha256": _tensor_sha256(output),
            "safe_area": {
                "normalized_box": safe_normalized,
                "pixel_box": list(safe_box),
            },
            "reserved_regions": reserved_reports,
            "cues": cue_reports,
            "graphic_plate": plate_report,
            "final_freeze": {
                "frame_count": freeze_frames,
                "start_frame": freeze_start,
                "end_frame_exclusive": total_frames,
                "source_frame_index": freeze_source_frame,
                "source_policy": "generated_final_hero_frame",
                "source_hold_evidence_sha256": _sha_text(_json(hold_evidence))
                if hold_evidence is not None
                else None,
                "application_order": "after_all_overlays",
                "frame_hashes": _frame_sha_rows(output, range(freeze_start, total_frames)),
            },
            "modified_frame_count": len(modified_frames),
            "modified_frame_hashes": _frame_sha_rows(output, range(total_frames))
            if len(modified_frames) == total_frames
            else [
                {
                    "frame_index": index,
                    "pixel_sha256": _tensor_sha256(output[index : index + 1]),
                }
                for index in sorted(modified_frames)
            ],
            "unsupported_effects": unsupported,
            "duration_preserved": int(output.shape[0]) == int(master.shape[0]),
            "dimensions_preserved": tuple(output.shape[1:]) == tuple(master.shape[1:]),
            "hero_tail_replaced": False,
            "ready": True,
        }
        report["report_sha256"] = _sha_text(_json(report))
        _validate_finish_schema(report)
        return (
            output,
            _json(report),
            (
                f"Applied {len(cue_reports)} exact timed treatment cue(s), preserved the hero tail, "
                f"and froze the final {freeze_frames} frame(s) without changing the {total_frames}-frame master."
            ),
            True,
        )


NODE_CLASS_MAPPINGS = {
    "DiffusionGemmaTreatmentMasterAssemblerV1": TreatmentMasterAssemblerV1,
    "DiffusionGemmaAdvertisementTreatmentTimedGraphicsFinisherV1": (
        AdvertisementTreatmentTimedGraphicsFinisherV1
    ),
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DiffusionGemmaTreatmentMasterAssemblerV1": (
        "DiffusionGemma Treatment Master Assembler V1"
    ),
    "DiffusionGemmaAdvertisementTreatmentTimedGraphicsFinisherV1": (
        "DiffusionGemma Advertisement Treatment Timed Graphics Finisher V1"
    ),
}

__all__ = [
    "AdvertisementTreatmentTimedGraphicsFinisherV1",
    "TreatmentMasterAssemblerV1",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
