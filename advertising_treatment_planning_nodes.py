# Copyright (c) 2026 exportAnything. All rights reserved.
# SPDX-License-Identifier: MIT

"""Source-bound advertisement treatment planning for MiniMax H3.

This module is deliberately additive.  It does not reuse the product-aware
Advertisement planner contract: a supplied treatment may describe fashion,
animation, a campaign object, or no product subject at all.  The planner only
partitions at frame-exact treatment segment boundaries and makes each selected
boundary's authored transition mode explicit to the H3 lane.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping

import torch
import torch.nn.functional as torch_functional

try:
    from .production_planning_nodes import (
        H3_FPS,
        _h3_frames,
        _leading_shot_timestamp_seconds,
        _section_map,
        _segment_prompt,
        _shot_blocks,
    )
except ImportError:  # Standalone repository tests.
    from production_planning_nodes import (
        H3_FPS,
        _h3_frames,
        _leading_shot_timestamp_seconds,
        _section_map,
        _segment_prompt,
        _shot_blocks,
    )


CATEGORY = "prompt/diffusiongemma/advertising"
TREATMENT_SCHEMA = "diffusiongemma.advertisement_treatment"
PLAN_SCHEMA = "diffusiongemma.advertisement_treatment_h3_plan"
RELAY_ARTIFACT_SCHEMA = "diffusiongemma.advertisement_treatment_relay_artifact"
VERSION = 1
MAX_LANES = 4
MIN_LANE_FRAMES = int(5 * H3_FPS)
MAX_LANE_FRAMES = int(15 * H3_FPS)
MAX_JSON_CHARS = 250_000
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
PICTURE_TAG_RE = re.compile(r"<\s*Picture\s+([1-9]\d*)\s*>", re.IGNORECASE)
LEADING_TIMESTAMP_RE = re.compile(
    r"(?is)^\s*(?:at\s+)?(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?\s*[,;:\-]?\s*"
)
BOUNDARY_MODES = (
    "relay_continuity",
    "practical_transition",
    "hard_cut",
)
RELAY_MODES = frozenset(("relay_continuity", "practical_transition"))
PREFERRED_RESET_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bsilent\s+break\b",
        r"\bpure\s+white\b",
        r"\bcomplete\s+stop\b",
        r"\beverything\b.{0,40}\b(?:stop|stops|stopped)\b",
        r"\bhard\s+reset\b",
        r"\bfull\s+silence\b",
    )
)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha_text(value: str) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON contains duplicate key {key!r}.")
        result[key] = value
    return result


def _strict_object(value: str, label: str) -> dict[str, Any]:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{label} is empty.")
    if len(text) > MAX_JSON_CHARS:
        raise ValueError(f"{label} exceeds the {MAX_JSON_CHARS}-character limit.")
    try:
        decoded = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"JSON contains non-finite number {token}.")
            ),
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"{label} must be strict JSON: {exc}") from exc
    if not isinstance(decoded, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return decoded


def _schema_path(filename: str) -> Path:
    return Path(__file__).resolve().parent / "schemas" / filename


def _validate_schema(payload: Mapping[str, Any], filename: str, label: str) -> None:
    try:
        from jsonschema import Draft202012Validator
    except Exception as exc:  # pragma: no cover - package dependency.
        raise RuntimeError("Advertisement treatment planning requires jsonschema.") from exc
    schema = json.loads(_schema_path(filename).read_text(encoding="utf-8"))
    errors = sorted(
        Draft202012Validator(schema).iter_errors(payload),
        key=lambda item: tuple(str(part) for part in item.absolute_path),
    )
    if not errors:
        return
    error = errors[0]
    path = "$" + "".join(
        f"[{part}]" if isinstance(part, int) else f".{part}"
        for part in error.absolute_path
    )
    raise ValueError(f"{label} failed schema validation at {path}: {error.message}")


def _hash_field(value: Any, label: str) -> str:
    rendered = str(value or "").strip().casefold()
    if not SHA256_RE.fullmatch(rendered):
        raise ValueError(f"{label} must be an exact lowercase SHA-256 value.")
    return rendered


def _frame_seconds(frame: int) -> float:
    return round(int(frame) / float(H3_FPS), 6)


def _segment_id(index: int) -> str:
    return f"treatment_segment_{int(index):03d}"


def _incoming_reset_search_text(incoming: Mapping[str, Any]) -> str:
    pieces: list[str] = []
    for key in (
        "title",
        "look_id",
        "camera",
        "environment",
        "foreground_motion",
        "background_motion",
    ):
        pieces.append(str(incoming.get(key, "")))
    for cue in incoming.get("audio_cues", []):
        if isinstance(cue, Mapping):
            pieces.append(str(cue.get("description", "")))
    return "\n".join(pieces)


def _preferred_hard_reset(incoming: Mapping[str, Any]) -> bool:
    if str(incoming.get("boundary_mode", "")) != "hard_cut":
        return False
    # Classify the state that actually begins at this boundary.  In particular,
    # do not promote future actions embedded in the preceding treatment beat
    # (SOLVÉRA's 9.9s "everything stops" cue) over the authored SILENT BREAK
    # that opens on the exact 10.0s boundary.
    text = _incoming_reset_search_text(incoming)
    return any(pattern.search(text) for pattern in PREFERRED_RESET_PATTERNS)


def _treatment(value: str) -> tuple[dict[str, Any], str]:
    treatment = _strict_object(value, "treatment_json")
    _validate_schema(
        treatment,
        "advertisement_treatment_v1.schema.json",
        "Advertisement treatment",
    )
    if (
        treatment.get("schema") != TREATMENT_SCHEMA
        or treatment.get("version") != VERSION
        or treatment.get("ready") is not True
    ):
        raise ValueError("treatment_json is not a ready supported Advertisement treatment.")
    _hash_field(treatment.get("source_raw_prompt_sha256"), "source_raw_prompt_sha256")
    _hash_field(treatment.get("source_contract_sha256"), "source_contract_sha256")

    master = treatment.get("master")
    if not isinstance(master, Mapping):
        raise ValueError("Advertisement treatment has no master clock.")
    fps = int(master.get("fps", 0))
    total_frames = int(master.get("total_frames", 0))
    duration = float(master.get("duration_seconds", 0.0))
    if fps != H3_FPS:
        raise ValueError(f"Advertisement treatment must use the {H3_FPS} fps H3 clock.")
    if not math.isfinite(duration) or not 5.0 <= duration <= 60.0:
        raise ValueError("Advertisement treatment duration must be from 5 to 60 seconds.")
    if total_frames != int(round(duration * H3_FPS)):
        raise ValueError("Advertisement treatment duration and total_frames disagree.")
    if not MIN_LANE_FRAMES <= total_frames <= MAX_LANES * MAX_LANE_FRAMES:
        raise ValueError("Advertisement treatment cannot fit one to four 5-15 second H3 lanes.")

    raw_segments = treatment.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("Advertisement treatment has no explicit timed segments.")
    expected_start = 0
    seen_ids: set[str] = set()
    for position, segment in enumerate(raw_segments, start=1):
        if not isinstance(segment, Mapping):
            raise ValueError(f"Treatment segment {position} must be an object.")
        if int(segment.get("index", 0)) != position:
            raise ValueError("Treatment segment indices must be consecutive from 1.")
        segment_id = _segment_id(position)
        if segment_id in seen_ids:
            raise ValueError("Treatment segment identifiers must be unique.")
        seen_ids.add(segment_id)
        start = int(segment.get("start_frame", -1))
        end = int(segment.get("end_frame_exclusive", -1))
        if start != expected_start:
            raise ValueError(
                f"Treatment segment {position} begins at frame {start}, but exact contiguous coverage requires {expected_start}."
            )
        if end <= start or end > total_frames:
            raise ValueError(f"Treatment segment {position} has an invalid frame interval.")
        mode = str(segment.get("boundary_mode", ""))
        if position == 1:
            if mode != "project_start":
                raise ValueError("Treatment segment 1 must use boundary_mode project_start.")
        elif mode not in BOUNDARY_MODES:
            raise ValueError(
                "Later treatment segments must use relay_continuity, practical_transition, or hard_cut."
            )
        expected_start = end
    if expected_start != total_frames:
        raise ValueError(
            f"Treatment segments end at frame {expected_start}, not the master frame {total_frames}."
        )
    canonical = _canonical_json(treatment)
    return treatment, _sha_text(canonical)


def _boundary_records(segments: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for position in range(1, len(segments)):
        incoming = segments[position]
        frame = int(incoming["start_frame"])
        records.append(
            {
                "frame": frame,
                "seconds": _frame_seconds(frame),
                "incoming_segment_index": position + 1,
                "mode": str(incoming["boundary_mode"]),
                "preferred_hard_reset": _preferred_hard_reset(incoming),
            }
        )
    return records


def _partition_score(
    internal_frames: tuple[int, ...],
    boundaries_by_frame: Mapping[int, Mapping[str, Any]],
    total_frames: int,
) -> tuple[Any, ...]:
    selected = [boundaries_by_frame[frame] for frame in internal_frames]
    preferred = sum(bool(row["preferred_hard_reset"]) for row in selected)
    transition_weight = sum(
        {"hard_cut": 3, "practical_transition": 2, "relay_continuity": 1}[
            str(row["mode"])
        ]
        for row in selected
    )
    points = (0, *internal_frames, total_frames)
    lengths = [points[index + 1] - points[index] for index in range(len(points) - 1)]
    target = total_frames / len(lengths)
    variance = sum((length - target) ** 2 for length in lengths)
    spread = max(lengths) - min(lengths)
    return (
        -preferred,
        -transition_weight,
        round(variance, 6),
        spread,
        internal_frames,
    )


def _select_boundaries(
    records: list[dict[str, Any]], total_frames: int
) -> tuple[list[int], list[dict[str, Any]]]:
    minimum_lane_count = int(math.ceil(total_frames / MAX_LANE_FRAMES))
    if minimum_lane_count > MAX_LANES:
        raise ValueError("Advertisement treatment requires more than four H3 lanes.")
    candidates = tuple(int(row["frame"]) for row in records)
    records_by_frame = {int(row["frame"]): row for row in records}

    preferred_lane_count = minimum_lane_count
    if minimum_lane_count == 1:
        legal_preferred_reset = any(
            bool(row["preferred_hard_reset"])
            and int(row["frame"]) >= MIN_LANE_FRAMES
            and total_frames - int(row["frame"]) >= MIN_LANE_FRAMES
            for row in records
        )
        if legal_preferred_reset:
            preferred_lane_count = 2
    lane_order = [
        *range(preferred_lane_count, MAX_LANES + 1),
        *range(preferred_lane_count - 1, minimum_lane_count - 1, -1),
    ]
    for lane_count in lane_order:
        best: tuple[tuple[Any, ...], tuple[int, ...]] | None = None
        for internal in itertools.combinations(candidates, lane_count - 1):
            points = (0, *internal, total_frames)
            lengths = [
                points[index + 1] - points[index]
                for index in range(lane_count)
            ]
            if any(
                value < MIN_LANE_FRAMES or value > MAX_LANE_FRAMES
                for value in lengths
            ):
                continue
            score = _partition_score(internal, records_by_frame, total_frames)
            if best is None or score < best[0]:
                best = (score, internal)
        if best is not None:
            selected_frames = [0, *best[1], total_frames]
            selected_rows = [records_by_frame[frame] for frame in best[1]]
            return selected_frames, selected_rows
    rendered = ", ".join(str(frame) for frame in candidates) or "none"
    raise ValueError(
        "No authored treatment-boundary plan fits one to four 5-15 second H3 lanes. "
        f"Available internal boundary frames were: {rendered}. No treatment segment was retimed."
    )


def _base_prompt_parts(
    base_h3_prompt: str,
    segments: list[Mapping[str, Any]],
) -> tuple[str, tuple[str, ...], dict[str, str], str, list[str]]:
    prompt = str(base_h3_prompt or "").strip()
    if not prompt:
        raise ValueError("base_h3_prompt is empty.")
    if len(prompt) > MAX_JSON_CHARS:
        raise ValueError("base_h3_prompt exceeds the treatment-planner limit.")
    if re.search(r"<\s*Picture\s+4\s*>", prompt, flags=re.IGNORECASE):
        raise ValueError(
            "base_h3_prompt must not pre-author Picture 4; the treatment planner owns relay injection."
        )
    mode, fields, sections = _section_map(prompt)
    if mode != "ref2va" or len(fields) != 6:
        raise ValueError("Treatment H3 planning requires the native six-section Ref2VA prompt.")
    prefix, blocks = _shot_blocks(sections["detailed_description"])
    if len(blocks) != len(segments):
        raise ValueError(
            f"Treatment contains {len(segments)} timed segments, but the H3 prompt contains {len(blocks)} native shots."
        )
    for position, (block, segment) in enumerate(zip(blocks, segments), start=1):
        expected_frame = int(segment["start_frame"])
        timestamp = _leading_shot_timestamp_seconds(block)
        if position == 1:
            if timestamp is not None and int(round(timestamp * H3_FPS)) != 0:
                raise ValueError("Native [Shot 1] must begin at treatment frame 0.")
            continue
        if timestamp is None:
            raise ValueError(
                f"Native [Shot {position}] needs a leading At MM:SS.mmm treatment timestamp."
            )
        actual_frame = int(round(timestamp * H3_FPS))
        if actual_frame != expected_frame:
            raise ValueError(
                f"Native [Shot {position}] maps to frame {actual_frame}, but treatment segment {position} begins at frame {expected_frame}; retiming is prohibited."
            )
    return mode, fields, sections, prefix, blocks


def _insert_opening_directive(block: str, directive: str) -> str:
    source = str(block or "").strip()
    if not directive:
        return source
    match = LEADING_TIMESTAMP_RE.match(source)
    if match is None:
        return f"{directive} {source}".strip()
    return f"{source[:match.end()]}{directive} {source[match.end():]}".strip()


def _opening_directive(mode: str, lane_index: int) -> str:
    if mode == "relay_continuity":
        return (
            f"Relay-continuity opening for generation lane {lane_index}: <Picture 4> is only the exact retained "
            "final frame from the preceding lane. Match its opening composition, performer state, camera, "
            "environment, lighting, and motion before continuing the authored treatment; it is not identity authority."
        )
    if mode == "practical_transition":
        return (
            f"Practical-transition opening for generation lane {lane_index}: use <Picture 4> only to continue "
            "the authored wipe, occlusion, foreground pass, or lens-cover transition from the preceding lane, "
            "then reveal this segment's authored new state; it is not identity authority."
        )
    if mode == "hard_cut":
        return (
            f"Authored hard-cut opening for generation lane {lane_index}: begin immediately in this treatment "
            "segment's new composition, look, environment, and lighting. Do not continuity-match the preceding lane."
        )
    return ""


def _exit_directive(mode: str, lane_index: int) -> str:
    if mode == "relay_continuity":
        return (
            f"Relay-continuity exit for generation lane {lane_index}: finish on a stable retained registration "
            "frame whose composition, performer state, camera, environment, lighting, and motion can be matched "
            "by the next generation lane's continuity-only retained-frame relay."
        )
    if mode == "practical_transition":
        return (
            f"Practical-transition exit for generation lane {lane_index}: finish on the authored wipe, occlusion, "
            "foreground pass, or lens-cover transition frame that the next generation lane's retained-frame relay will carry forward."
        )
    return ""


def _picture_tags(prompt: str) -> list[str]:
    values: list[str] = []
    for ordinal in PICTURE_TAG_RE.findall(str(prompt or "")):
        tag = f"<Picture {int(ordinal)}>"
        if tag not in values:
            values.append(tag)
    return values


class AdvertisementTreatmentH3PlannerV1:
    """Partition one source-bound treatment at its explicit authored boundaries."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "treatment_json": (
                    "STRING",
                    {"forceInput": True, "multiline": True},
                ),
                "base_h3_prompt": (
                    "STRING",
                    {"forceInput": True, "multiline": True},
                ),
            }
        }

    _lane_types: list[str] = []
    _lane_names: list[str] = []
    for _index in range(1, MAX_LANES + 1):
        _lane_types.extend(("STRING", "FLOAT", "FLOAT", "INT", "BOOLEAN"))
        _lane_names.extend(
            (
                f"lane_{_index}_prompt",
                f"lane_{_index}_start",
                f"lane_{_index}_duration",
                f"lane_{_index}_frames",
                f"lane_{_index}_ready",
            )
        )

    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN", "INT", *_lane_types)
    RETURN_NAMES = (
        "treatment_h3_plan_json",
        "status",
        "ready",
        "generation_lane_count",
        *_lane_names,
    )
    FUNCTION = "plan"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Plans one to four 5-15 second H3 lanes only at exact source-bound treatment segment boundaries. "
        "Relay and practical seams receive continuity-only Picture 4; hard cuts never do."
    )

    def plan(self, treatment_json: str, base_h3_prompt: str):
        treatment, treatment_sha = _treatment(treatment_json)
        segments = list(treatment["segments"])
        master = treatment["master"]
        total_frames = int(master["total_frames"])
        duration = float(master["duration_seconds"])
        boundary_records = _boundary_records(segments)
        selected_frames, selected_rows = _select_boundaries(
            boundary_records,
            total_frames,
        )
        selected_by_frame = {
            int(row["frame"]): row for row in selected_rows
        }
        mode, fields, sections, prefix, blocks = _base_prompt_parts(
            base_h3_prompt,
            segments,
        )
        base_prompt_sha = _sha_text(str(base_h3_prompt or "").strip())

        outputs: list[Any] = []
        lanes: list[dict[str, Any]] = []
        flattened_indices: list[int] = []
        for lane_offset in range(len(selected_frames) - 1):
            lane_index = lane_offset + 1
            start_frame = int(selected_frames[lane_offset])
            end_frame = int(selected_frames[lane_offset + 1])
            retained_frames = end_frame - start_frame
            start_seconds = start_frame / float(H3_FPS)
            lane_duration = retained_frames / float(H3_FPS)
            incoming_mode = (
                "project_start"
                if lane_index == 1
                else str(selected_by_frame[start_frame]["mode"])
            )
            outgoing_mode = (
                "project_end"
                if lane_index == len(selected_frames) - 1
                else str(selected_by_frame[end_frame]["mode"])
            )
            source_positions = [
                index
                for index, segment in enumerate(segments)
                if int(segment["start_frame"]) >= start_frame
                and int(segment["end_frame_exclusive"]) <= end_frame
            ]
            if not source_positions:
                raise AssertionError("Treatment lane selection produced an empty lane.")
            selected_blocks = [blocks[index] for index in source_positions]
            opening = _opening_directive(incoming_mode, lane_index)
            if opening:
                selected_blocks[0] = _insert_opening_directive(
                    selected_blocks[0], opening
                )
            closing = _exit_directive(outgoing_mode, lane_index)
            if closing:
                selected_blocks[-1] = (
                    f"{selected_blocks[-1].rstrip()} {closing}"
                ).strip()
            relay_required = incoming_mode in RELAY_MODES
            lane_prompt = _segment_prompt(
                mode,
                fields,
                sections,
                prefix,
                selected_blocks,
                lane_index,
                len(selected_frames) - 1,
                start_seconds,
                lane_duration,
                "Natural / audio-led sync",
                [],
                "natural_audio_led",
                ["<Picture 1>"],
                "<Picture 4>" if relay_required else "",
                "<Subject 1>",
            )
            if relay_required and "<Picture 4>" not in lane_prompt:
                raise AssertionError("Treatment relay lane lost continuity-only Picture 4.")
            if incoming_mode == "hard_cut" and "<Picture 4>" in lane_prompt:
                raise AssertionError("Treatment hard-cut lane must not contain Picture 4.")

            indices = [int(segments[index]["index"]) for index in source_positions]
            ids = [_segment_id(index) for index in indices]
            flattened_indices.extend(indices)
            mappings = [
                {
                    "index": int(segments[index]["index"]),
                    "segment_id": _segment_id(int(segments[index]["index"])),
                    "start_frame": int(segments[index]["start_frame"]),
                    "end_frame_exclusive": int(
                        segments[index]["end_frame_exclusive"]
                    ),
                    "treatment_segment_sha256": _sha_text(
                        _canonical_json(segments[index])
                    ),
                }
                for index in source_positions
            ]
            generated_frames = int(_h3_frames(lane_duration))
            lane = {
                "lane_index": lane_index,
                "start_seconds": _frame_seconds(start_frame),
                "duration_seconds": _frame_seconds(retained_frames),
                "start_frame": start_frame,
                "end_frame_exclusive": end_frame,
                "retained_frame_count": retained_frames,
                "generated_h3_frames": generated_frames,
                "source_segment_indices": indices,
                "source_segment_ids": ids,
                "segments": mappings,
                "incoming_boundary_mode": incoming_mode,
                "outgoing_boundary_mode": outgoing_mode,
                "relay_required": relay_required,
                "reference_picture_tags": _picture_tags(lane_prompt),
                "prompt": lane_prompt,
                "prompt_sha256": _sha_text(lane_prompt),
                "ready": True,
            }
            lanes.append(lane)
            outputs.extend(
                (
                    lane_prompt,
                    _frame_seconds(start_frame),
                    _frame_seconds(retained_frames),
                    generated_frames,
                    True,
                )
            )

        expected_indices = list(range(1, len(segments) + 1))
        if flattened_indices != expected_indices:
            raise AssertionError(
                "Treatment lane partition duplicated, dropped, or reordered a source segment."
            )
        while len(outputs) < MAX_LANES * 5:
            outputs.extend(("", 0.0, 0.0, 0, False))

        selected_internal = set(selected_frames[1:-1])
        selected_modes = [
            "project_start",
            *(str(row["mode"]) for row in selected_rows),
        ]
        plan: dict[str, Any] = {
            "schema": PLAN_SCHEMA,
            "version": VERSION,
            "source_raw_prompt_sha256": _hash_field(
                treatment["source_raw_prompt_sha256"],
                "source_raw_prompt_sha256",
            ),
            "source_contract_sha256": _hash_field(
                treatment["source_contract_sha256"],
                "source_contract_sha256",
            ),
            "treatment_contract_sha256": treatment_sha,
            "base_h3_prompt_sha256": base_prompt_sha,
            "production_duration_seconds": duration,
            "fps": H3_FPS,
            "total_frames": total_frames,
            "source_segment_count": len(segments),
            "effective_generation_lane_count": len(lanes),
            "boundary_selection": {
                "policy": "authored_treatment_boundaries_only",
                "minimum_lane_seconds": 5,
                "maximum_lane_seconds": 15,
                "source_boundary_frames": [
                    int(row["frame"]) for row in boundary_records
                ],
                "selected_boundary_frames": selected_frames,
                "selected_boundary_modes": selected_modes,
                "boundaries": [
                    {
                        **row,
                        "selected": int(row["frame"]) in selected_internal,
                    }
                    for row in boundary_records
                ],
                "preferred_hard_reset_selected": any(
                    bool(row["preferred_hard_reset"])
                    and int(row["frame"]) in selected_internal
                    for row in boundary_records
                ),
                "retimed_source_segments": False,
                "dropped_source_segments": False,
                "duplicated_source_segments": False,
            },
            "reference_policy": {
                "relay_picture_tag": "<Picture 4>",
                "relay_modes": [
                    "relay_continuity",
                    "practical_transition",
                ],
                "hard_cut_injects_relay": False,
                "product_subject_required": False,
            },
            "lanes": lanes,
            "ready": True,
        }
        plan["plan_sha256"] = _sha_text(_canonical_json(plan))
        _validate_schema(
            plan,
            "advertisement_treatment_h3_plan_v1.schema.json",
            "Advertisement treatment H3 plan",
        )
        status = (
            f"Treatment planner preserved {len(segments)} source segments exactly once across {len(lanes)} "
            "authored-boundary H3 lane"
            f"{'s' if len(lanes) != 1 else ''}; no source frame was retimed."
        )
        return (
            _canonical_json(plan),
            status,
            True,
            len(lanes),
            *outputs,
        )


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _bound_treatment_plan(
    treatment_json: str,
    treatment_h3_plan_json: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    treatment, treatment_sha = _treatment(treatment_json)
    plan = _strict_object(treatment_h3_plan_json, "treatment_h3_plan_json")
    _validate_schema(
        plan,
        "advertisement_treatment_h3_plan_v1.schema.json",
        "Advertisement treatment H3 plan",
    )
    if (
        plan.get("schema") != PLAN_SCHEMA
        or plan.get("version") != VERSION
        or plan.get("ready") is not True
    ):
        raise ValueError(
            "treatment_h3_plan_json is not a ready supported treatment H3 plan."
        )
    plan_sha = _hash_field(plan.get("plan_sha256"), "plan_sha256")
    unsigned_plan = dict(plan)
    unsigned_plan.pop("plan_sha256", None)
    if _sha_text(_canonical_json(unsigned_plan)) != plan_sha:
        raise ValueError("treatment_h3_plan_json has a stale canonical plan_sha256.")
    expected_bindings = {
        "source_raw_prompt_sha256": _hash_field(
            treatment["source_raw_prompt_sha256"],
            "source_raw_prompt_sha256",
        ),
        "source_contract_sha256": _hash_field(
            treatment["source_contract_sha256"],
            "source_contract_sha256",
        ),
        "treatment_contract_sha256": treatment_sha,
    }
    for key, expected in expected_bindings.items():
        if _hash_field(plan.get(key), key) != expected:
            raise ValueError(
                f"treatment_h3_plan_json {key} does not match the supplied canonical treatment."
            )
    master = treatment["master"]
    if (
        int(plan.get("fps", 0)) != int(master["fps"])
        or int(plan.get("total_frames", 0)) != int(master["total_frames"])
        or abs(
            float(plan.get("production_duration_seconds", 0.0))
            - float(master["duration_seconds"])
        )
        > 1.0e-6
    ):
        raise ValueError(
            "treatment_h3_plan_json master clock does not match the supplied treatment."
        )
    lanes = plan.get("lanes")
    count = int(plan.get("effective_generation_lane_count", 0))
    if not isinstance(lanes, list) or len(lanes) != count or not 1 <= count <= MAX_LANES:
        raise ValueError("treatment_h3_plan_json has an invalid generation-lane list.")
    for index, lane in enumerate(lanes, start=1):
        if not isinstance(lane, Mapping) or int(lane.get("lane_index", 0)) != index:
            raise ValueError(
                f"treatment_h3_plan_json generation lane {index} metadata is invalid."
            )
        incoming_mode = str(lane.get("incoming_boundary_mode", ""))
        expected_relay = incoming_mode in RELAY_MODES
        if bool(lane.get("relay_required")) != expected_relay:
            raise ValueError(
                f"Treatment generation lane {index} relay requirement conflicts with its incoming boundary mode."
            )
        prompt = str(lane.get("prompt", ""))
        tags = lane.get("reference_picture_tags")
        if not isinstance(tags, list):
            raise ValueError(
                f"Treatment generation lane {index} has invalid reference Picture metadata."
            )
        has_picture_4 = "<Picture 4>" in prompt or "<Picture 4>" in tags
        if has_picture_4 != expected_relay:
            raise ValueError(
                f"Treatment generation lane {index} Picture 4 usage conflicts with its incoming boundary mode."
            )
    return treatment, plan


def _default_treatment_relay_root() -> Path:
    try:
        import folder_paths

        return (
            Path(folder_paths.get_output_directory())
            / "diffusiongemma_advertisement"
            / "treatment_relay_artifacts"
        )
    except ModuleNotFoundError:
        return (
            Path.cwd()
            / "output"
            / "diffusiongemma_advertisement"
            / "treatment_relay_artifacts"
        )


def _relay_tail_tensor(
    images: Any,
    max_megapixels: float,
    retained_frames: int,
) -> torch.Tensor:
    tensor = images if isinstance(images, torch.Tensor) else torch.as_tensor(images)
    if tensor.ndim != 4 or int(tensor.shape[-1]) != 3 or int(tensor.shape[0]) < 1:
        raise ValueError("lane_images must be a non-empty ComfyUI RGB IMAGE batch.")
    retained = int(retained_frames)
    if retained < 1 or int(tensor.shape[0]) < retained:
        raise ValueError(
            f"lane_images must contain at least {retained} frames to persist the exact retained relay tail."
        )
    tail = (
        tensor[retained - 1 : retained]
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous()
    )
    height, width = int(tail.shape[1]), int(tail.shape[2])
    target_pixels = max(32 * 32, int(float(max_megapixels) * 1_000_000))
    if height * width > target_pixels:
        scale = math.sqrt(target_pixels / float(height * width))
        out_width = max(32, int(math.floor(width * scale / 16.0)) * 16)
        out_height = max(32, int(math.floor(height * scale / 16.0)) * 16)
        tail = (
            torch_functional.interpolate(
                tail.permute(0, 3, 1, 2),
                size=(out_height, out_width),
                mode="area",
            )
            .permute(0, 2, 3, 1)
            .contiguous()
        )
    return tail


def _relay_tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    header = _canonical_json(
        {"shape": list(value.shape), "dtype": "float32"}
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(header)
    payload = memoryview(value.view(torch.uint8).numpy()).cast("B")
    for offset in range(0, len(payload), 1024 * 1024):
        digest.update(payload[offset : offset + 1024 * 1024])
    return digest.hexdigest()


def _relay_identity(
    plan: Mapping[str, Any],
    completed_lane_index: int,
    next_lane_index: int,
    incoming_boundary_mode: str,
    pixel_sha256: str,
    shape: list[int],
    source_retained_frame_index: int,
) -> dict[str, Any]:
    return {
        "schema": RELAY_ARTIFACT_SCHEMA,
        "version": VERSION,
        "source_raw_prompt_sha256": str(plan["source_raw_prompt_sha256"]),
        "source_contract_sha256": str(plan["source_contract_sha256"]),
        "treatment_contract_sha256": str(plan["treatment_contract_sha256"]),
        "treatment_h3_plan_sha256": str(plan["plan_sha256"]),
        "completed_lane_index": int(completed_lane_index),
        "next_lane_index": int(next_lane_index),
        "incoming_boundary_mode": str(incoming_boundary_mode),
        "picture_tag": "<Picture 4>",
        "pixel_sha256": str(pixel_sha256),
        "shape": [int(value) for value in shape],
        "source_retained_frame_index": int(source_retained_frame_index),
    }


class AdvertisementTreatmentRelayArtifactV1:
    """Persist a hash-bound retained tail only for treatment relay boundaries."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lane_images": ("IMAGE",),
                "treatment_h3_plan_json": (
                    "STRING",
                    {"forceInput": True, "multiline": True},
                ),
                "treatment_json": (
                    "STRING",
                    {"forceInput": True, "multiline": True},
                ),
                "completed_lane_index": (
                    "INT",
                    {"default": 1, "min": 1, "max": 3},
                ),
                "next_lane_index": (
                    "INT",
                    {"default": 2, "min": 2, "max": 4},
                ),
                "max_megapixels": (
                    "FLOAT",
                    {
                        "default": 0.064,
                        "min": 0.01,
                        "max": 0.25,
                        "step": 0.001,
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = ("relay_artifact_json", "artifact_id", "status", "ready")
    FUNCTION = "persist"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Persists an exact retained tail only when the next treatment lane declares relay_continuity "
        "or practical_transition. Hard cuts create no Picture 4 artifact."
    )

    def persist(
        self,
        lane_images: Any,
        treatment_h3_plan_json: str,
        treatment_json: str,
        completed_lane_index: int,
        next_lane_index: int,
        max_megapixels: float = 0.064,
        artifact_root: str | Path | None = None,
    ):
        _treatment_payload, plan = _bound_treatment_plan(
            treatment_json,
            treatment_h3_plan_json,
        )
        completed = int(completed_lane_index)
        next_lane = int(next_lane_index)
        if next_lane != completed + 1:
            raise ValueError(
                "Treatment relay artifact must connect immediately consecutive generation lanes."
            )
        if not 1 <= completed <= MAX_LANES - 1 or not 2 <= next_lane <= MAX_LANES:
            raise ValueError("Treatment relay artifact lane indices are invalid.")
        lanes = plan["lanes"]
        if next_lane > len(lanes):
            return (
                "",
                "",
                f"Treatment generation lane {next_lane} is not planned; no relay artifact is created.",
                True,
            )
        destination = lanes[next_lane - 1]
        incoming_mode = str(destination["incoming_boundary_mode"])
        if incoming_mode == "hard_cut":
            return (
                "",
                "",
                f"Treatment lane {next_lane} begins with an authored hard cut; Picture 4 is prohibited and no relay artifact is created.",
                True,
            )
        if incoming_mode not in RELAY_MODES or not bool(
            destination.get("relay_required")
        ):
            raise ValueError(
                f"Treatment lane {next_lane} has an unsupported relay boundary policy."
            )
        retained_frames = int(lanes[completed - 1]["retained_frame_count"])
        tail = _relay_tail_tensor(
            lane_images,
            float(max_megapixels),
            retained_frames,
        )
        pixel_hash = _relay_tensor_sha256(tail)
        identity = _relay_identity(
            plan,
            completed,
            next_lane,
            incoming_mode,
            pixel_hash,
            list(tail.shape),
            retained_frames - 1,
        )
        artifact_id = _sha_text(_canonical_json(identity))
        root = (
            Path(artifact_root)
            if artifact_root is not None
            else _default_treatment_relay_root()
        )
        root.mkdir(parents=True, exist_ok=True)
        filename = f"{artifact_id}.safetensors"
        path = root / filename
        try:
            from safetensors.torch import save_file
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Advertisement treatment relay persistence requires safetensors."
            ) from exc
        if not path.exists():
            temporary = root / f".{artifact_id}.{os.getpid()}.tmp.safetensors"
            try:
                save_file(
                    {"image": tail},
                    str(temporary),
                    metadata={"manifest": _canonical_json(identity)},
                )
                os.replace(temporary, path)
            finally:
                if temporary.exists():
                    temporary.unlink()
        manifest = {
            **identity,
            "artifact_id": artifact_id,
            "filename": filename,
            "file_sha256": _sha_bytes(path.read_bytes()),
            "persistent": True,
        }
        _validate_schema(
            manifest,
            "advertisement_treatment_relay_artifact_v1.schema.json",
            "Advertisement treatment relay artifact",
        )
        return (
            _canonical_json(manifest),
            artifact_id,
            f"Persisted treatment relay Picture 4 for lane {next_lane} as {artifact_id[:12]}….",
            True,
        )


class AdvertisementTreatmentRelayGateV1:
    """Emit a verified Picture 4 only for the treatment's two relay modes."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "relay_artifact_json": (
                    "STRING",
                    {"forceInput": True, "multiline": True, "lazy": True},
                ),
                "treatment_h3_plan_json": (
                    "STRING",
                    {"forceInput": True, "multiline": True},
                ),
                "treatment_json": (
                    "STRING",
                    {"forceInput": True, "multiline": True},
                ),
                "lane_index": (
                    "INT",
                    {"default": 2, "min": 2, "max": 4},
                ),
                "enabled": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = ("relay_reference", "relay_picture_tag", "status", "ready")
    FUNCTION = "load"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Verifies source, treatment, plan, lane, file, and pixels before emitting Picture 4. "
        "Hard-cut treatment lanes always receive no relay reference."
    )

    @staticmethod
    def _destination_policy(
        treatment_json: str,
        treatment_h3_plan_json: str,
        lane_index: Any,
    ) -> tuple[dict[str, Any], bool, str]:
        _treatment_payload, plan = _bound_treatment_plan(
            treatment_json,
            treatment_h3_plan_json,
        )
        lane = int(lane_index)
        if not 2 <= lane <= MAX_LANES:
            raise ValueError(f"lane_index must be between 2 and {MAX_LANES}.")
        if lane > len(plan["lanes"]):
            return plan, False, "inactive"
        mode = str(plan["lanes"][lane - 1]["incoming_boundary_mode"])
        if mode not in (*RELAY_MODES, "hard_cut"):
            raise ValueError(
                f"Treatment lane {lane} has an unsupported incoming boundary mode."
            )
        return plan, mode in RELAY_MODES, mode

    def check_lazy_status(
        self,
        relay_artifact_json: str | None,
        treatment_h3_plan_json: str,
        treatment_json: str,
        lane_index: int,
        enabled: bool = True,
    ) -> list[str]:
        if not bool(enabled):
            return []
        try:
            _plan_payload, requires_relay, _mode = self._destination_policy(
                treatment_json,
                treatment_h3_plan_json,
                lane_index,
            )
        except ValueError:
            return []
        return (
            ["relay_artifact_json"]
            if requires_relay and not relay_artifact_json
            else []
        )

    def load(
        self,
        relay_artifact_json: str | None,
        treatment_h3_plan_json: str,
        treatment_json: str,
        lane_index: int,
        enabled: bool = True,
        artifact_root: str | Path | None = None,
    ):
        lane = int(lane_index)
        if not bool(enabled):
            return None, "", "Advertisement treatment relay is disabled.", True
        plan, requires_relay, incoming_mode = self._destination_policy(
            treatment_json,
            treatment_h3_plan_json,
            lane,
        )
        if incoming_mode == "inactive":
            return (
                None,
                "",
                f"Treatment generation lane {lane} is not planned; no relay reference is emitted.",
                True,
            )
        if incoming_mode == "hard_cut":
            return (
                None,
                "",
                f"Treatment lane {lane} begins with an authored hard cut; Picture 4 is prohibited.",
                True,
            )
        if not requires_relay:
            raise AssertionError("Treatment relay policy did not resolve deterministically.")
        manifest = _strict_object(
            str(relay_artifact_json or ""),
            "relay_artifact_json",
        )
        _validate_schema(
            manifest,
            "advertisement_treatment_relay_artifact_v1.schema.json",
            "Advertisement treatment relay artifact",
        )
        if (
            manifest.get("schema") != RELAY_ARTIFACT_SCHEMA
            or manifest.get("version") != VERSION
        ):
            raise ValueError("relay_artifact_json has an unsupported schema or version.")
        bindings = {
            "source_raw_prompt_sha256": plan["source_raw_prompt_sha256"],
            "source_contract_sha256": plan["source_contract_sha256"],
            "treatment_contract_sha256": plan["treatment_contract_sha256"],
            "treatment_h3_plan_sha256": plan["plan_sha256"],
        }
        for key, expected in bindings.items():
            if str(manifest.get(key, "")) != str(expected):
                raise ValueError(f"Treatment relay artifact {key} binding mismatch.")
        if (
            int(manifest.get("completed_lane_index", 0)) != lane - 1
            or int(manifest.get("next_lane_index", 0)) != lane
        ):
            raise ValueError("Treatment relay artifact destination lane mismatch.")
        if str(manifest.get("incoming_boundary_mode", "")) != incoming_mode:
            raise ValueError("Treatment relay artifact boundary-mode mismatch.")
        identity = _relay_identity(
            plan,
            lane - 1,
            lane,
            incoming_mode,
            str(manifest.get("pixel_sha256", "")),
            list(manifest.get("shape", [])),
            int(manifest.get("source_retained_frame_index", -1)),
        )
        artifact_id = str(manifest.get("artifact_id", ""))
        if artifact_id != _sha_text(_canonical_json(identity)):
            raise ValueError("Treatment relay artifact_id does not match its bound identity.")
        expected_filename = f"{artifact_id}.safetensors"
        if str(manifest.get("filename", "")) != expected_filename:
            raise ValueError(
                "Treatment relay artifact filename is not hash-addressed by artifact_id."
            )
        source_lane = plan["lanes"][lane - 2]
        expected_tail_index = int(source_lane["retained_frame_count"]) - 1
        if int(manifest.get("source_retained_frame_index", -1)) != expected_tail_index:
            raise ValueError(
                "Treatment relay artifact retained-tail frame does not match the source lane."
            )
        root = (
            Path(artifact_root)
            if artifact_root is not None
            else _default_treatment_relay_root()
        )
        path = root / expected_filename
        if not path.is_file():
            raise ValueError("Persistent treatment relay artifact file is missing.")
        if _sha_bytes(path.read_bytes()) != str(manifest.get("file_sha256", "")):
            raise ValueError("Persistent treatment relay artifact file SHA-256 mismatch.")
        try:
            from safetensors.torch import load_file
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Advertisement treatment relay loading requires safetensors."
            ) from exc
        tensors = load_file(str(path), device="cpu")
        image = tensors.get("image")
        if image is None:
            raise ValueError("Persistent treatment relay artifact has no image tensor.")
        if list(image.shape) != list(manifest.get("shape", [])):
            raise ValueError("Persistent treatment relay artifact shape mismatch.")
        if _relay_tensor_sha256(image) != str(manifest.get("pixel_sha256", "")):
            raise ValueError("Persistent treatment relay artifact pixel SHA-256 mismatch.")
        return (
            image,
            "<Picture 4>",
            f"Verified treatment relay Picture 4 for lane {lane} ({incoming_mode}).",
            True,
        )


NODE_CLASS_MAPPINGS = {
    "DiffusionGemmaAdvertisementTreatmentH3PlannerV1": AdvertisementTreatmentH3PlannerV1,
    "DiffusionGemmaAdvertisementTreatmentRelayArtifactV1": AdvertisementTreatmentRelayArtifactV1,
    "DiffusionGemmaAdvertisementTreatmentRelayGateV1": AdvertisementTreatmentRelayGateV1,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DiffusionGemmaAdvertisementTreatmentH3PlannerV1": "DiffusionGemma Advertisement Treatment H3 Planner v1",
    "DiffusionGemmaAdvertisementTreatmentRelayArtifactV1": "DiffusionGemma Advertisement Treatment Relay Artifact v1",
    "DiffusionGemmaAdvertisementTreatmentRelayGateV1": "DiffusionGemma Advertisement Treatment Relay Gate v1",
}

__all__ = [
    "AdvertisementTreatmentH3PlannerV1",
    "AdvertisementTreatmentRelayArtifactV1",
    "AdvertisementTreatmentRelayGateV1",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
