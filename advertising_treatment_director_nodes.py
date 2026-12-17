# Copyright (c) 2026 exportAnything. All rights reserved.
# SPDX-License-Identifier: MIT

"""Prompt-authoritative Advertisement Treatment Director nodes.

The existing Advertisement workflow is intentionally product-first.  This
module is additive: it accepts an immutable supplied treatment, lets
DiffusionGemma fill the production decisions that are not already authored,
and compiles a native six-section MiniMax H3 Ref2VA prompt without asking H3
to render exact typography.  Exact copy remains the deterministic finisher's
job.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

try:
    from .advertising_contract_nodes import (
        _budgeted_image,
        _director_canvas,
        _finite as _ad_finite,
        _image_content_sha256,
        _image_sha256,
        _image_tensor,
    )
except ImportError:  # Direct-file repository tests.
    from advertising_contract_nodes import (
        _budgeted_image,
        _director_canvas,
        _finite as _ad_finite,
        _image_content_sha256,
        _image_sha256,
        _image_tensor,
    )

try:
    from .nodes import (
        BackendRunOptions,
        MEDIA_TYPE,
        MODEL_TYPE,
        MediaContext,
        RuntimeConfig,
        _extract_json_object,
        _maybe_unload,
        _minimax_h3_prompt_validation_reasons,
        _run_backend,
        _run_backend_detailed,
        _runtime_config_with_temperature,
    )
except ImportError:  # Direct-file repository tests.
    from nodes import (
        BackendRunOptions,
        MEDIA_TYPE,
        MODEL_TYPE,
        MediaContext,
        RuntimeConfig,
        _extract_json_object,
        _maybe_unload,
        _minimax_h3_prompt_validation_reasons,
        _run_backend,
        _run_backend_detailed,
        _runtime_config_with_temperature,
    )


CATEGORY = "prompt/diffusiongemma/advertising/treatment"
TREATMENT_SCHEMA = "diffusiongemma.advertisement_treatment"
TREATMENT_VERSION = 1
PROMPT_REVISION = 6
H3_FPS = 24
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COLOR_RE = re.compile(r"^#[0-9A-F]{6}$")
COPY_OWNERSHIP_SENTENCE = (
    "Readable typography is absent from the generated plate; preserve clean "
    "graphic-safe negative space for the deterministic timed-copy finisher."
)


def _json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha_text(value: Any) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def _extract_treatment_object(text: Any) -> dict[str, Any] | None:
    """Recover one complete JSON object without inventing missing values."""

    raw = str(text or "")
    exact = _extract_json_object(raw)
    if exact is not None:
        return exact
    payloads = [raw]
    unfenced = re.sub(r"```(?:json)?", "", raw, flags=re.IGNORECASE).replace(
        "```", ""
    )
    if unfenced != raw:
        payloads.append(unfenced)
    decoder = json.JSONDecoder()
    for payload in payloads:
        for match in re.finditer(r"\{", payload):
            try:
                value, _end = decoder.raw_decode(payload[match.start() :])
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
            if isinstance(value, dict):
                return value
            if isinstance(value, str):
                nested = _extract_json_object(value)
                if nested is not None:
                    return nested
    return None


def _run_treatment_backend(
    runtime: RuntimeConfig,
    prompt: str,
    media: MediaContext,
    max_new_tokens: int,
    seed: int,
    node_id: str | None,
) -> str:
    """Run this Director with thinking disabled and deterministic sampling."""

    if runtime.backend != "transformers_inprocess":
        return _run_backend(
            runtime,
            prompt,
            media,
            int(max_new_tokens),
            node_id=node_id,
        )
    options = BackendRunOptions(
        sampling_profile="checkpoint_defaults",
        thinking_mode="off",
        seed=int(seed),
        enable_telemetry=False,
        require_transport=True,
        fail_closed_telemetry=False,
        visual_first=True,
        asset_registry={"expected_image_count": 3},
        stage="advertisement_treatment_director",
    )
    return _run_backend_detailed(
        runtime,
        prompt,
        media,
        int(max_new_tokens),
        options,
        node_id=node_id,
    ).decoded_text


def _parse_object(value: Any, label: str) -> dict[str, Any]:
    try:
        parsed = json.loads(str(value or ""))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} must be valid JSON.") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must be one JSON object.")
    return parsed


def _schema(name: str) -> dict[str, Any]:
    path = Path(__file__).resolve().parent / "schemas" / name
    if not path.is_file():
        raise RuntimeError(f"Required Advertisement treatment schema is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _schema_errors(value: Any, schema: Mapping[str, Any]) -> list[str]:
    try:
        from jsonschema import Draft202012Validator
    except Exception as exc:
        raise RuntimeError("Advertisement Treatment Director requires jsonschema.") from exc

    def path(error: Any) -> str:
        parts = [str(part) for part in error.absolute_path]
        return "$" + "".join(
            f"[{part}]" if part.isdigit() else f".{part}" for part in parts
        )

    return [
        f"{path(error)}: {error.message}"
        for error in sorted(
            Draft202012Validator(dict(schema)).iter_errors(value),
            key=lambda item: tuple(str(part) for part in item.absolute_path),
        )
    ]


def _verify_source_contract(value: Any) -> dict[str, Any]:
    source = _parse_object(value, "source_contract_json")
    if (
        source.get("schema") != "diffusiongemma.advertisement_treatment_source"
        or source.get("version") != 1
    ):
        raise ValueError("source_contract_json has an unsupported schema or version.")
    if source.get("authority") != "supplied_raw_prompt":
        raise ValueError("The Treatment Director accepts only supplied_raw_prompt authority.")
    raw_prompt = source.get("raw_prompt")
    raw_hash = str(source.get("raw_prompt_sha256", "")).casefold()
    if not isinstance(raw_prompt, str) or not raw_prompt.strip():
        raise ValueError("Treatment source raw_prompt must not be empty.")
    if len(raw_prompt) > 20_000:
        raise ValueError("Treatment source raw_prompt exceeds the 20,000-character limit.")
    if not SHA256_RE.fullmatch(raw_hash) or _sha_text(raw_prompt) != raw_hash:
        raise ValueError("Treatment source raw_prompt_sha256 does not match the exact supplied text.")
    if int(source.get("raw_prompt_chars", -1)) != len(raw_prompt):
        raise ValueError("Treatment source raw_prompt_chars does not match the exact supplied text.")
    contract_hash = str(source.get("source_contract_sha256", "")).casefold()
    identity = copy.deepcopy(source)
    identity.pop("source_contract_sha256", None)
    if not SHA256_RE.fullmatch(contract_hash) or _sha_text(_json(identity)) != contract_hash:
        raise ValueError("Treatment source_contract_sha256 does not match canonical content.")
    binding = source.get("binding")
    if not isinstance(binding, Mapping) or (
        binding.get("required_downstream_field") != "source_raw_prompt_sha256"
        or binding.get("required_value") != raw_hash
        or binding.get("policy") != "exact_match"
    ):
        raise ValueError("Treatment source binding is incomplete or does not bind the raw prompt.")
    format_value = source.get("format")
    if not isinstance(format_value, Mapping):
        raise ValueError("Treatment source has no format authority.")
    duration = _finite(format_value.get("duration_seconds"), "format.duration_seconds")
    fps = int(format_value.get("fps", 0))
    total_frames = int(format_value.get("total_frames", 0))
    aspect = str(format_value.get("aspect_ratio", "")).strip()
    if fps != H3_FPS:
        raise ValueError("Advertisement supplied-treatment workflow requires a 24 fps source contract.")
    if not 1 <= total_frames <= 1440 or abs(total_frames / fps - duration) > 1.0 / fps + 1e-6:
        raise ValueError("Treatment source total_frames is inconsistent with duration_seconds at 24 fps.")
    if not re.fullmatch(r"[1-9][0-9]*(?:\.[0-9]+)?:[1-9][0-9]*(?:\.[0-9]+)?", aspect):
        raise ValueError("Treatment source aspect_ratio is invalid.")
    return source


def _finite(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number.") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be positive and finite.")
    return number


def _source_sections(source: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    timeline = source.get("timeline")
    if not isinstance(timeline, Mapping):
        return []
    sections = timeline.get("sections")
    return [item for item in sections if isinstance(item, Mapping)] if isinstance(sections, list) else []


def _timeline_mode(source: Mapping[str, Any]) -> str:
    timeline = source.get("timeline")
    if not isinstance(timeline, Mapping):
        return "director_authored_required"
    return str(timeline.get("mode", "director_authored_required"))


def _unique_source_candidate(source: Mapping[str, Any], name: str) -> str:
    candidates = source.get("candidates")
    rows = candidates.get(name) if isinstance(candidates, Mapping) else None
    values = {
        str(row.get("value", "")).strip()
        for row in rows or []
        if isinstance(row, Mapping) and str(row.get("value", "")).strip()
    }
    return next(iter(values)) if len(values) == 1 else ""


def _bind_host_authorities(candidate: dict[str, Any], source: Mapping[str, Any]) -> dict[str, Any]:
    """Bind cryptographic/timing fields that are host facts, not creative work."""

    result = copy.deepcopy(candidate)
    result["schema"] = TREATMENT_SCHEMA
    result["version"] = TREATMENT_VERSION
    result["source_raw_prompt_sha256"] = source["raw_prompt_sha256"]
    result["source_contract_sha256"] = source["source_contract_sha256"]
    source_format = source["format"]
    result["master"] = {
        "duration_seconds": float(source_format["duration_seconds"]),
        "fps": H3_FPS,
        "aspect_ratio": str(source_format["aspect_ratio"]),
        "total_frames": int(source_format["total_frames"]),
    }
    result["ready"] = True
    campaign = result.get("campaign")
    if isinstance(campaign, dict):
        source_brand = _unique_source_candidate(source, "brand")
        source_campaign = _unique_source_candidate(source, "campaign")
        if source_brand:
            campaign["brand_name"] = source_brand
        if source_campaign:
            campaign["campaign_name"] = source_campaign
    sections = _source_sections(source)
    segments = result.get("segments")
    if sections and isinstance(segments, list) and len(segments) == len(sections):
        for index, (segment, authored) in enumerate(zip(segments, sections), start=1):
            if isinstance(segment, dict):
                segment["index"] = index
                segment["start_frame"] = int(authored["start_frame"])
                segment["end_frame_exclusive"] = int(authored["end_frame_exclusive"])
                segment["title"] = str(authored["title"])
    elif isinstance(segments, list):
        for index, segment in enumerate(segments, start=1):
            if isinstance(segment, dict):
                segment["index"] = index
    source_cues = _source_copy_cues(source)
    # Exact readable copy is source authority, not Director creativity.  Models
    # sometimes merge repeated wording (for example SOLVÉRA has two distinct
    # "NO RULES" cues) even when the prompt forbids it.  Restore any missing
    # section-bound cue by its immutable cue ID and authored frame window.  The
    # model still owns existing animation/style choices; a restored cue uses the
    # conservative deterministic animation inferred from its source wording.
    if sections and isinstance(segments, list) and len(segments) == len(sections):
        observed_copy_ids = {
            str(cue.get("source_copy_cue_id", ""))
            for segment in segments
            if isinstance(segment, Mapping)
            for cue in (
                segment.get("copy_cues", [])
                if isinstance(segment.get("copy_cues"), list)
                else []
            )
            if isinstance(cue, Mapping)
        }
        section_positions = {
            str(section.get("segment_id", "")): position
            for position, section in enumerate(sections)
            if str(section.get("segment_id", ""))
        }
        for cue_id, source_cue in source_cues.items():
            section_id = str(source_cue.get("source_section_id", ""))
            position = section_positions.get(section_id)
            if not section_id or position is None or cue_id in observed_copy_ids:
                continue
            segment = segments[position]
            if not isinstance(segment, dict):
                continue
            copy_cues = segment.get("copy_cues")
            if not isinstance(copy_cues, list):
                copy_cues = []
                segment["copy_cues"] = copy_cues
            source_text = " ".join(
                str(source_cue.get(key, "")).strip()
                for key in (
                    "instruction_source_text",
                    "source_context",
                    "source_text",
                )
            ).casefold()
            animation = "hold"
            for pattern, value in (
                (r"\bslam", "slam"),
                (r"\bfade", "fade"),
                (r"\bwip", "wipe"),
                (r"\btype", "type"),
                (r"\b(?:scale|grow|expand)", "scale"),
            ):
                if re.search(pattern, source_text):
                    animation = value
                    break
            start = source_cue.get("start_frame")
            end = source_cue.get("end_frame_exclusive")
            copy_cues.append(
                {
                    "source_copy_cue_id": cue_id,
                    "text": str(source_cue.get("text", "")),
                    "language": str(source_cue.get("language_candidate", "und"))
                    or "und",
                    "animation": animation,
                    "start_frame": int(
                        start if start is not None else segment["start_frame"]
                    ),
                    "end_frame_exclusive": int(
                        end if end is not None else segment["end_frame_exclusive"]
                    ),
                    "style": "",
                }
            )
            observed_copy_ids.add(cue_id)
    finishing = result.get("finishing")
    palette = finishing.get("palette") if isinstance(finishing, Mapping) else None
    palette_text = ""
    if isinstance(palette, Mapping):
        palette_rows = [
            f"{str(name).strip()}={str(value).strip()}"
            for name, value in palette.items()
            if str(name).strip() and str(value).strip()
        ]
        palette_text = ", ".join(palette_rows)
    if isinstance(segments, list):
        for segment in segments:
            if not isinstance(segment, dict) or not isinstance(segment.get("copy_cues"), list):
                continue
            for cue in segment["copy_cues"]:
                if not isinstance(cue, dict):
                    continue
                source_cue = source_cues.get(str(cue.get("source_copy_cue_id", "")))
                if source_cue is not None:
                    cue["text"] = source_cue["text"]
                    cue["language"] = (
                        str(source_cue.get("language_candidate", "und")) or "und"
                    )
                    if source_cue.get("start_frame") is not None:
                        cue["start_frame"] = int(source_cue["start_frame"])
                    if source_cue.get("end_frame_exclusive") is not None:
                        cue["end_frame_exclusive"] = int(
                            source_cue["end_frame_exclusive"]
                        )
                # Typography layout is a deterministic finishing concern.  Some
                # otherwise valid Director responses omit the descriptive style
                # string even when the schema requests it.  Bind that mechanical
                # field from the authored segment, animation, source instruction,
                # and prompt-derived palette instead of spending a model repair on
                # it or accepting a fixed campaign preset.
                if not isinstance(cue.get("style"), str) or not cue["style"].strip():
                    title = str(segment.get("title", "authored treatment beat")).strip()
                    animation = str(cue.get("animation", "hold")).strip() or "hold"
                    instruction = ""
                    if source_cue is not None:
                        instruction = str(
                            source_cue.get("instruction_source_text", "")
                        ).strip()
                    pieces = [
                        f"Prompt-derived campaign typography for {title}.",
                        f"Use {animation} timing with automatic safe placement and exact source copy.",
                    ]
                    if palette_text:
                        pieces.append(f"Treatment palette: {palette_text}.")
                    if instruction:
                        pieces.append(f"Source direction: {instruction}.")
                    cue["style"] = " ".join(pieces)[:600].strip()
    if isinstance(finishing, dict):
        palette = finishing.get("palette")
        if isinstance(palette, dict):
            for color_name in ("background", "brand", "accent"):
                color = palette.get(color_name)
                if isinstance(color, str) and re.fullmatch(
                    r"#[0-9A-Fa-f]{6}", color.strip()
                ):
                    palette[color_name] = color.strip().upper()
        finishing["retain_generated_tail"] = True
        total_frames = int(source_format["total_frames"])
        hold_contract = source.get("frame_quantization")
        holds = hold_contract.get("hold_cues") if isinstance(hold_contract, Mapping) else []
        final_holds = [
            cue
            for cue in holds or []
            if isinstance(cue, Mapping) and cue.get("end_frame_exclusive") == total_frames
        ]
        finishing["final_hold_frames"] = (
            int(final_holds[-1]["snapped_frame_count"]) if final_holds else 0
        )
    subject_authorities = result.get("subject_authorities")
    if (
        isinstance(subject_authorities, list)
        and len(subject_authorities) == 2
        and all(isinstance(item, dict) for item in subject_authorities)
    ):
        subject_authorities[0]["subject_tag"] = "<Subject 1>"
        subject_authorities[0]["kind"] = "performer"
        subject_authorities[0]["picture_tags"] = ["<Picture 1>", "<Picture 2>"]
        subject_authorities[1]["subject_tag"] = "<Subject 2>"
        subject_authorities[1]["picture_tags"] = ["<Picture 3>"]
    soundtrack = result.get("soundtrack")
    if isinstance(soundtrack, dict):
        music = source.get("music")
        bpm_rows = music.get("bpm_candidates") if isinstance(music, Mapping) else None
        bpm_values = {
            float(row["value"])
            for row in bpm_rows or []
            if isinstance(row, Mapping)
            and isinstance(row.get("value"), (int, float))
            and math.isfinite(float(row["value"]))
            and float(row["value"]) > 0
        }
        if len(bpm_values) == 1:
            soundtrack["bpm"] = next(iter(bpm_values))
        if not isinstance(soundtrack.get("arrangement_notes"), str) or not soundtrack[
            "arrangement_notes"
        ].strip():
            music_text = (
                str(music.get("raw_text", "")).strip()
                if isinstance(music, Mapping)
                else ""
            )
            if music_text:
                soundtrack["arrangement_notes"] = music_text[:2400]
        if str(soundtrack.get("content_mode", "")).casefold() == "instrumental":
            if not isinstance(soundtrack.get("lyrics"), str):
                soundtrack["lyrics"] = ""
            if not isinstance(soundtrack.get("language"), str) or not soundtrack[
                "language"
            ].strip():
                soundtrack["language"] = "instrumental"
    if isinstance(soundtrack, dict) and (
        not isinstance(soundtrack.get("do_not_sound_like"), str)
        or not soundtrack["do_not_sound_like"].strip()
    ):
        avoid = source.get("avoid")
        directives = avoid.get("directives") if isinstance(avoid, Mapping) else None
        authored_avoid = [
            str(value).strip()
            for value in directives or []
            if str(value).strip()
        ]
        soundtrack["do_not_sound_like"] = (
            "Avoid these source-authored failure modes: " + ", ".join(authored_avoid)
            if authored_avoid
            else "Avoid contradicting the supplied treatment's authored soundtrack and visual tone."
        )[:1200]
    negative_prompt = result.get("negative_prompt")
    if not isinstance(negative_prompt, str) or not negative_prompt.strip():
        avoid = source.get("avoid")
        directives = avoid.get("directives") if isinstance(avoid, Mapping) else None
        authored_avoid = [
            str(value).strip() for value in directives or [] if str(value).strip()
        ]
        if authored_avoid:
            result["negative_prompt"] = ", ".join(authored_avoid)[:2400]
    return result


def _source_copy_cues(source: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    copy_contract = source.get("copy")
    cues = copy_contract.get("cues") if isinstance(copy_contract, Mapping) else None
    result: dict[str, Mapping[str, Any]] = {}
    if isinstance(cues, list):
        for cue in cues:
            if not isinstance(cue, Mapping):
                continue
            cue_id = str(cue.get("cue_id", ""))
            if cue_id:
                result[cue_id] = cue
    return result


def treatment_errors(value: Any, source: Mapping[str, Any]) -> list[str]:
    errors = _schema_errors(value, _schema("advertisement_treatment_v1.schema.json"))
    if not isinstance(value, Mapping):
        return errors
    if value.get("source_raw_prompt_sha256") != source.get("raw_prompt_sha256"):
        errors.append("$.source_raw_prompt_sha256: source binding mismatch")
    if value.get("source_contract_sha256") != source.get("source_contract_sha256"):
        errors.append("$.source_contract_sha256: source contract binding mismatch")
    master = value.get("master")
    source_format = source.get("format")
    if isinstance(master, Mapping) and isinstance(source_format, Mapping):
        expected = (
            float(source_format.get("duration_seconds", 0)),
            H3_FPS,
            str(source_format.get("aspect_ratio", "")),
            int(source_format.get("total_frames", 0)),
        )
        actual = (
            float(master.get("duration_seconds", 0)),
            int(master.get("fps", 0)),
            str(master.get("aspect_ratio", "")),
            int(master.get("total_frames", 0)),
        )
        if actual != expected:
            errors.append("$.master: does not exactly match supplied format authority")

    segments = value.get("segments")
    source_copy_cues = _source_copy_cues(source)
    observed_copy_ids: list[str] = []
    total_frames = int(source_format.get("total_frames", 0)) if isinstance(source_format, Mapping) else 0
    if isinstance(segments, list):
        cursor = 0
        for index, segment in enumerate(segments, start=1):
            path = f"$.segments[{index - 1}]"
            if not isinstance(segment, Mapping):
                continue
            start = int(segment.get("start_frame", -1))
            end = int(segment.get("end_frame_exclusive", -1))
            if int(segment.get("index", 0)) != index:
                errors.append(f"{path}.index: must be consecutive from 1")
            if start != cursor:
                errors.append(f"{path}.start_frame: timeline must be contiguous; expected {cursor}")
            if end <= start:
                errors.append(f"{path}.end_frame_exclusive: must be greater than start_frame")
            cursor = end
            boundary = str(segment.get("boundary_mode", ""))
            if index == 1 and boundary != "project_start":
                errors.append(f"{path}.boundary_mode: first segment must use project_start")
            if index > 1 and boundary == "project_start":
                errors.append(f"{path}.boundary_mode: project_start is valid only for segment 1")
            for cue_kind in ("copy_cues", "audio_cues"):
                cues = segment.get(cue_kind)
                if not isinstance(cues, list):
                    continue
                for cue_index, cue in enumerate(cues):
                    if not isinstance(cue, Mapping):
                        continue
                    cue_start = int(cue.get("start_frame", -1))
                    cue_end = int(cue.get("end_frame_exclusive", -1))
                    if cue_start < start or cue_end > end or cue_end <= cue_start:
                        errors.append(
                            f"{path}.{cue_kind}[{cue_index}]: cue window must stay inside its segment"
                        )
                    if cue_kind == "copy_cues":
                        cue_path = f"{path}.copy_cues[{cue_index}]"
                        source_id = str(cue.get("source_copy_cue_id", ""))
                        if source_id:
                            observed_copy_ids.append(source_id)
                        source_cue = source_copy_cues.get(source_id)
                        if source_cue is None:
                            errors.append(
                                f"{cue_path}.source_copy_cue_id: must name one exact supplied source copy cue"
                            )
                        else:
                            if str(cue.get("text", "")) != str(source_cue.get("text", "")):
                                errors.append(
                                    f"{cue_path}.text: must match {source_id} byte-for-byte"
                                )
                            source_start = source_cue.get("start_frame")
                            source_end = source_cue.get("end_frame_exclusive")
                            if source_start is not None and cue_start < int(source_start):
                                errors.append(
                                    f"{cue_path}.start_frame: precedes the source-authorized cue window"
                                )
                            if source_end is not None and cue_end > int(source_end):
                                errors.append(
                                    f"{cue_path}.end_frame_exclusive: exceeds the source-authorized cue window"
                                )
                            source_section_id = source_cue.get("source_section_id")
                            authored_sections = _source_sections(source)
                            if source_section_id and index <= len(authored_sections):
                                expected_section_id = authored_sections[index - 1].get("segment_id")
                                if source_section_id != expected_section_id:
                                    errors.append(
                                        f"{cue_path}.source_copy_cue_id: belongs to {source_section_id}, not {expected_section_id}"
                                    )
        if cursor != total_frames:
            errors.append(f"$.segments: timeline must end exactly at frame {total_frames}")
        duplicate_copy_ids = sorted(
            {cue_id for cue_id in observed_copy_ids if observed_copy_ids.count(cue_id) > 1}
        )
        if duplicate_copy_ids:
            errors.append(
                "$.segments: source copy cue IDs may be rendered exactly once: "
                + ", ".join(duplicate_copy_ids)
            )
        required_copy_ids = {
            cue_id
            for cue_id, cue in source_copy_cues.items()
            if cue.get("source_section_id") is not None
        }
        missing_copy_ids = sorted(required_copy_ids - set(observed_copy_ids))
        if missing_copy_ids:
            errors.append(
                "$.segments: every section-bound source copy cue must be preserved; missing "
                + ", ".join(missing_copy_ids)
            )

    authored = _source_sections(source)
    if authored:
        if not isinstance(segments, list) or len(segments) != len(authored):
            errors.append(
                f"$.segments: supplied treatment has {len(authored)} authored timed sections and requires the same count"
            )
        else:
            for index, (segment, section) in enumerate(zip(segments, authored)):
                if not isinstance(segment, Mapping):
                    continue
                if (
                    int(segment.get("start_frame", -1)) != int(section.get("start_frame", -2))
                    or int(segment.get("end_frame_exclusive", -1))
                    != int(section.get("end_frame_exclusive", -2))
                ):
                    errors.append(
                        f"$.segments[{index}]: frames differ from the immutable supplied section"
                    )

    finishing = value.get("finishing")
    if isinstance(finishing, Mapping):
        palette = finishing.get("palette")
        if isinstance(palette, Mapping):
            for name in ("background", "brand", "accent"):
                color = str(palette.get(name, ""))
                if not COLOR_RE.fullmatch(color):
                    errors.append(f"$.finishing.palette.{name}: use uppercase #RRGGBB")
        hold_contract = source.get("frame_quantization")
        hold_cues = (
            hold_contract.get("hold_cues")
            if isinstance(hold_contract, Mapping)
            else None
        )
        final_source_holds = [
            cue
            for cue in hold_cues or []
            if isinstance(cue, Mapping)
            and cue.get("end_frame_exclusive") == total_frames
        ]
        expected_hold = (
            int(final_source_holds[-1]["snapped_frame_count"])
            if final_source_holds
            else 0
        )
        if int(finishing.get("final_hold_frames", -1)) != expected_hold:
            errors.append(
                f"$.finishing.final_hold_frames: must equal the source-snapped final hold of {expected_hold} frames"
            )
    return list(dict.fromkeys(errors))


def _timecode(frame: int) -> str:
    milliseconds = int(round(frame * 1000.0 / H3_FPS))
    minutes, remainder = divmod(milliseconds, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{minutes:02d}:{seconds:02d}.{millis:03d}"


def _reference_manifest(treatment: Mapping[str, Any]) -> str:
    subjects = treatment["subject_authorities"]
    subject_1 = subjects[0]
    subject_2 = subjects[1]
    return "\n".join(
        (
            f"<Picture 1>: Primary performer identity and appearance reference for <Subject 1>; {subject_1['description']}",
            f"<Picture 2>: Supplemental performer look and wardrobe reference for the same <Subject 1>; {subject_1['retention']}",
            f"<Picture 3>: Campaign visual authority for <Subject 2> ({subject_2['kind']}); {subject_2['description']}",
        )
    )


def _plate_clean(value: Any, exact_copy: list[str]) -> str:
    """Remove finisher-owned readable copy from H3 plate prose.

    The compiled treatment keeps byte-exact copy; only the H3 carrier replaces
    those strings with a neutral composition cue.  This prevents H3 from
    drawing a second, misspelled copy layer underneath the deterministic one.
    """

    text = str(value)
    replacement = "the reserved timed-copy composition"
    for copy_text in sorted(
        {item for item in exact_copy if item}, key=len, reverse=True
    ):
        text = text.replace(copy_text, replacement)
    text = re.sub(r"[\u201c\u201d\"]\s*[\u201c\u201d\"]", "", text)
    return " ".join(text.split())


def compile_h3_prompt(treatment: Mapping[str, Any]) -> tuple[str, str]:
    subject_1, subject_2 = treatment["subject_authorities"]
    campaign = treatment["campaign"]
    master = treatment["master"]
    segments = treatment["segments"]
    soundtrack = treatment["soundtrack"]
    exact_copy = [
        str(cue["text"])
        for segment in segments
        for cue in segment["copy_cues"]
    ]
    subject_definitions = (
        f"<Subject 1>: {subject_1['description']} Reference sources: <Picture 1>, <Picture 2>.\n"
        f"<Subject 2>: {subject_2['description']} Reference source: <Picture 3>."
    )
    summary = (
        "[reference generation + audio reference] "
        f"A {master['duration_seconds']:g}-second {master['aspect_ratio']} campaign film for "
        f"{campaign['brand_name']}: {campaign['objective']}"
    )
    look_policy = (
        "Authorized wardrobe/look changes are defined per shot and must preserve face, anatomy, and signature identity."
        if subject_1["authorized_look_changes"]
        else "Wardrobe and appearance remain unchanged across every shot."
    )
    retention = (
        f"<Subject 1> (from <Picture 1> and <Picture 2>): fully_preserved - {subject_1['retention']} {look_policy}\n"
        f"<Subject 2> (from <Picture 3>): fully_preserved - {subject_2['retention']}"
    )
    palette = treatment["finishing"]["palette"]
    style_opening = (
        "This is a polished 2D cel-animation anime campaign plate, with no live action and no 3D animation. "
        f"The visual treatment is {_plate_clean(campaign['style'], exact_copy)} "
        f"The campaign theme is {_plate_clean(campaign['theme'], exact_copy)} "
        f"Use palette anchors {palette['background']}, {palette['brand']}, and {palette['accent']} in the generated plate. "
        f"{COPY_OWNERSHIP_SENTENCE}"
    )
    shot_blocks: list[str] = []
    final_hold_frames = int(treatment["finishing"].get("final_hold_frames", 0))
    final_segment_index = len(segments)
    for segment in segments:
        if int(segment["index"]) == 1:
            transition_opening = ""
        elif segment["boundary_mode"] == "hard_cut":
            transition_opening = "the camera hard cuts to "
        elif segment["boundary_mode"] == "practical_transition":
            transition_opening = "the scene transitions to "
        else:
            transition_opening = "the shot cuts to a continuity-matched view of "
        copy_space = ""
        if segment["copy_cues"]:
            copy_space = (
                " Reserve intentional clean composition space for the timed graphic-copy layer; "
                "do not draw letters, words, captions, logos, or title cards in the generated plate."
            )
        audio_events = ""
        if segment["audio_cues"]:
            audio_events = " Event-linked sound cues: " + "; ".join(
                cue["description"] for cue in segment["audio_cues"]
            ) + "."
        # The treatment camera field is already Director-authored creative
        # content.  Give it a stable, validator-recognized sentence frame so an
        # explicit but unusual path (for example an 18 mm rush or lens-threaded
        # foreground pass) cannot be mistaken for an unspecified camera.  The
        # host does not replace the choreography or force a static fallback.
        camera_specification = (
            "The camera follows this explicit treatment-authored choreography: "
            f"{_plate_clean(segment['camera'], exact_copy)}"
        )
        final_hold = ""
        if int(segment["index"]) == final_segment_index and final_hold_frames > 0:
            final_hold = (
                " The final frame holds on the completed closing composition as a static held frame "
                f"for exactly {final_hold_frames} frames."
            )
        shot_blocks.append(
            f"[Shot {segment['index']}] At {_timecode(int(segment['start_frame']))}, "
            f"{transition_opening}{_plate_clean(segment['title'], exact_copy)}. "
            f"<Subject 1> uses the authorized look "
            f"{_plate_clean(segment['look_id'], exact_copy)} and performs this visible action: "
            f"{_plate_clean(segment['visual_action'], exact_copy)} The setting is "
            f"{_plate_clean(segment['environment'], exact_copy)} {camera_specification} Foreground motion: "
            f"{_plate_clean(segment['foreground_motion'], exact_copy)} Background motion: "
            f"{_plate_clean(segment['background_motion'], exact_copy)} Boundary intent: {segment['boundary_mode']}. "
            f"Preserve <Subject 2> according to its campaign authority wherever it is visibly used."
            f"{copy_space}{audio_events}{final_hold}"
        )
    detailed = style_opening + "\n" + "\n".join(shot_blocks)
    soundscape_events = [
        cue["description"]
        for segment in segments
        for cue in segment["audio_cues"]
    ]
    soundscape = (
        "Event-linked physical sounds and ambience follow the visible action: "
        + ("; ".join(soundscape_events) if soundscape_events else "subtle production ambience and action-synchronous Foley")
        + "."
    )
    music = (
        f"{soundtrack['genre_style']}; {soundtrack['mood']}; instrumentation: "
        f"{soundtrack['instrumentation']}; {soundtrack['bpm']:g} BPM in {soundtrack['time_signature']}/4. "
        f"Arrangement: {soundtrack['arrangement_notes']}"
    )
    prompt = "\n\n".join(
        (
            f"subject_definitions:\n{subject_definitions}",
            f"summary:\n{summary}",
            f"retention_analysis:\n{retention}",
            f"detailed_description:\n{detailed}",
            f"overall_soundscape:\n{soundscape}",
            f"non_diegetic_music:\n{music}",
        )
    )
    return prompt, _reference_manifest(treatment)


def _director_prompt(source: Mapping[str, Any], assets: Mapping[str, Any], schema: Mapping[str, Any], seed: int) -> str:
    compact_schema = _json(schema)
    return f"""You are DiffusionGemma acting as the production designer and timeline director for a prompt-authoritative MiniMax H3 advertisement.
Return exactly one JSON object and nothing else. It must validate against the JSON Schema below.

The SUPPLIED RAW PROMPT is the highest creative authority. Preserve every explicit duration, aspect ratio, frame rate, timed section, hard cut, action, outfit change, camera move, exact English/Japanese copy, music stop, sound cue, and finishing hold. Do not turn deliberate hard cuts into continuity transitions. H3 may use orbit, roll, whip, swirling movement, and pronounced parallax when the supplied treatment asks for them. Do not weaken energetic camera language merely because older LTX workflows avoided it.

The host owns hashes, master format, and exact authored section frames. Fill every creative field. For authored timed sections, return exactly one segment per source section in the same order. When the source says director_authored_required, invent a complete practical timeline derived solely from the brief. Each segment needs an explicit camera specification; never write unspecified, cinematic movement, dynamic camera, or camera follows without the actual path/support/framing. Use boundary_mode=hard_cut for an authored cut or intentional reset, practical_transition for a motivated in-shot transition, relay_continuity only for a true continuity seam, and project_start only for segment 1.

Picture 1 and Picture 2 are one performer authority. Picture 3 is a second campaign authority whose kind may be product_package, fashion_collection, or campaign_object. A fashion prompt does not need a fake product. Author the three asset_prompts so an image generator can create compatible pre-generation assets if the user has not supplied them. Subject 1 may change outfit only when the raw prompt authorizes it; preserve identity across those looks. Split-screen duplicates are the same Subject 1, not extra identities.

Exact readable copy belongs in copy_cues verbatim, including accents and Japanese characters. Every copy cue must carry the exact source_copy_cue_id from the immutable source copy.cues list; never merge two source cues merely because their wording repeats. Keep its rendered frame window inside every non-null source cue window. Do not ask H3 to draw it into the plate. Timed copy animations must be one of slam, fade, hold, wipe, type, scale, or none. Choose the palette entirely from the supplied treatment and campaign—not from GLOWBLOOM examples or fixed defaults. retain_generated_tail must be true. If an authored effect cannot be expressed by the deterministic finisher, preserve the underlying shot and list the missing effect plainly in unsupported_effects; do not silently omit it.

Music 3 fields describe the intended source score. Preserve precise silence/stops/isolated effects in segment audio_cues and arrangement_notes. If exact audio timing is mission-critical, the workflow may use an uploaded scored song instead.

Creative entropy seed (never include this number in output): {int(seed)}

Immutable source contract:
{_json(source)}

Reference asset manifest (pixels are attached when the active backend supports them):
{_json(assets)}

JSON Schema:
{compact_schema}"""


def _repair_prompt(
    source: Mapping[str, Any],
    assets: Mapping[str, Any],
    schema: Mapping[str, Any],
    candidate: Any,
    errors: list[str],
    seed: int,
) -> str:
    if candidate is None:
        return (
            "The prior response contained no parseable JSON. Start over.\n\n"
            + _director_prompt(source, assets, schema, seed)
        )
    return f"""Repair the candidate Advertisement treatment. Return exactly one corrected JSON object and nothing else.
Do not paraphrase exact supplied copy or change the number/order of authored timed sections. Do not add fields.
Validation errors:
- {chr(10).join(errors)}

Immutable source contract:
{_json(source)}

Candidate:
{_json(candidate)}

JSON Schema:
{_json(schema)}"""


def _asset_manifest(value: Any) -> dict[str, Any]:
    assets = _parse_object(value, "reference_asset_manifest_json")
    rows = assets.get("assets")
    if not isinstance(rows, list) or len(rows) != 3:
        raise ValueError("Treatment Director needs a three-picture reference asset manifest.")
    expected = ["<Picture 1>", "<Picture 2>", "<Picture 3>"]
    if [str(row.get("picture_tag", "")) for row in rows if isinstance(row, Mapping)] != expected:
        raise ValueError("Reference assets must be ordered Picture 1, Picture 2, Picture 3.")
    for row in rows:
        if not isinstance(row, Mapping) or not SHA256_RE.fullmatch(str(row.get("sha256", ""))):
            raise ValueError("Every reference asset needs a valid source pixel SHA-256.")
    return assets


def _cache_path(source: Mapping[str, Any], assets: Mapping[str, Any], model: RuntimeConfig, seed: int) -> Path | None:
    try:
        import folder_paths
    except Exception:
        return None
    identity = {
        "source_contract_sha256": source["source_contract_sha256"],
        "asset_manifest_sha256": _sha_text(_json(assets)),
        "model_path": str(model.model_path),
        "backend": str(model.backend),
        "seed": int(seed),
        "prompt_revision": PROMPT_REVISION,
    }
    digest = _sha_text(_json(identity))
    return (
        Path(folder_paths.get_output_directory()).resolve()
        / "diffusiongemma"
        / "advertisement_treatment"
        / "director"
        / digest
        / "treatment.json"
    )


def _load_cache(path: Path | None, source: Mapping[str, Any]) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return value if not treatment_errors(value, source) else None


def _save_cache(path: Path | None, value: Mapping[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(_json(value), encoding="utf-8")
    temporary.replace(path)


def _save_rejected_response(
    cache_path: Path | None, label: str, value: Any
) -> Path | None:
    if cache_path is None:
        return None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    destination = cache_path.parent / f"rejected_{label}.txt"
    destination.write_text(str(value or ""), encoding="utf-8")
    return destination


class DiffusionGemmaAdvertisementTreatmentAssetPrepV1:
    """Prepare three generic treatment authorities without product semantics."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "picture_1_primary_subject": (
                    "IMAGE",
                    {"tooltip": "Primary performer/hero identity authority for <Picture 1>."},
                ),
                "picture_2_subject_look_sheet": (
                    "IMAGE",
                    {"tooltip": "Same-subject alternate looks/contact sheet for <Picture 2>."},
                ),
                "picture_3_campaign_asset": (
                    "IMAGE",
                    {"tooltip": "Product, fashion collection, or campaign-object authority for <Picture 3>."},
                ),
                "generation_width": ("INT", {"default": 480, "min": 256, "max": 8192, "step": 8}),
                "generation_height": ("INT", {"default": 864, "min": 256, "max": 8192, "step": 8}),
                "subject_area_ratio": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 2.0, "step": 0.05}),
                "picture_1_share": ("FLOAT", {"default": 0.6, "min": 0.2, "max": 0.8, "step": 0.05}),
                "campaign_asset_area_ratio": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 1.5, "step": 0.05}),
            }
        }

    RETURN_TYPES = (
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "STRING",
        "STRING",
        "STRING",
        "IMAGE",
        "STRING",
        "STRING",
        "BOOLEAN",
    )
    RETURN_NAMES = (
        "picture_1",
        "picture_2",
        "picture_3",
        "picture_1_sha256",
        "picture_2_sha256",
        "picture_3_sha256",
        "director_reference_batch",
        "reference_asset_manifest_json",
        "status",
        "ready",
    )
    FUNCTION = "prepare"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Downscale-only, hash-bound preparation for a primary performer, same-performer look sheet, "
        "and a dynamic product/fashion/campaign authority. No slot is hard-coded as a beverage product."
    )

    def prepare(
        self,
        picture_1_primary_subject: Any,
        picture_2_subject_look_sheet: Any,
        picture_3_campaign_asset: Any,
        generation_width: int,
        generation_height: int,
        subject_area_ratio: float,
        picture_1_share: float,
        campaign_asset_area_ratio: float,
    ):
        width = int(generation_width)
        height = int(generation_height)
        if not 256 <= width <= 8192 or not 256 <= height <= 8192:
            raise ValueError("generation dimensions must be between 256 and 8192.")
        subject_ratio = _ad_finite(
            subject_area_ratio, "subject_area_ratio", minimum=0.25, maximum=2.0
        )
        primary_share = _ad_finite(
            picture_1_share, "picture_1_share", minimum=0.2, maximum=0.8
        )
        campaign_ratio = _ad_finite(
            campaign_asset_area_ratio,
            "campaign_asset_area_ratio",
            minimum=0.1,
            maximum=1.5,
        )
        source_images = (
            _image_tensor(picture_1_primary_subject, "picture_1_primary_subject"),
            _image_tensor(picture_2_subject_look_sheet, "picture_2_subject_look_sheet"),
            _image_tensor(picture_3_campaign_asset, "picture_3_campaign_asset"),
        )
        source_hashes = tuple(_image_content_sha256(image) for image in source_images)
        if len(set(source_hashes)) != 3:
            raise ValueError("Picture 1, Picture 2, and Picture 3 must be three distinct source images.")
        frame_area = float(width * height)
        subject_area = frame_area * subject_ratio
        budgets = (
            subject_area * primary_share,
            subject_area * (1.0 - primary_share),
            frame_area * campaign_ratio,
        )
        prepared = tuple(
            _budgeted_image(image, maximum_area=budget)
            for image, budget in zip(source_images, budgets)
        )
        roles = (
            "primary_subject",
            "same_subject_look_sheet",
            "campaign_asset",
        )
        role_hashes = tuple(
            _image_sha256(image, role) for image, role in zip(prepared, roles)
        )
        director_batch = __import__("torch").cat(
            [_director_canvas(image, width, height) for image in prepared], dim=0
        )
        rows = []
        for index, (role, image, source_hash, role_hash, budget) in enumerate(
            zip(roles, prepared, source_hashes, role_hashes, budgets), start=1
        ):
            rows.append(
                {
                    "picture_tag": f"<Picture {index}>",
                    "role": role,
                    "sha256": source_hash,
                    "prepared_role_sha256": role_hash,
                    "width": int(image.shape[2]),
                    "height": int(image.shape[1]),
                    "pixel_area_budget": int(math.floor(budget)),
                    "upscaled": False,
                }
            )
        manifest = {
            "schema": "diffusiongemma.advertisement_treatment_assets",
            "version": 1,
            "generation_width": width,
            "generation_height": height,
            "assets": rows,
            "director_batch": {
                "count": 3,
                "width": width,
                "height": height,
                "aspect_policy": "preserve_then_neutral_pad",
                "role_order": list(roles),
            },
            "ready": True,
        }
        errors = _schema_errors(
            manifest, _schema("advertisement_treatment_assets_v1.schema.json")
        )
        if errors:
            raise ValueError("Treatment reference asset manifest is invalid: " + "; ".join(errors))
        status = (
            "Prepared three distinct prompt-treatment authorities: primary subject, "
            "same-subject looks, and dynamic campaign asset."
        )
        return (
            prepared[0],
            prepared[1],
            prepared[2],
            source_hashes[0],
            source_hashes[1],
            source_hashes[2],
            director_batch,
            _json(manifest),
            status,
            True,
        )


class DiffusionGemmaAdvertisementTreatmentDirectorV1:
    """Author and validate one prompt-bound production treatment."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_config": (MODEL_TYPE,),
                "source_contract_json": ("STRING", {"forceInput": True, "multiline": True}),
                "reference_asset_manifest_json": ("STRING", {"forceInput": True, "multiline": True}),
                "director_reference_images": ("IMAGE",),
                "seed": (
                    "INT",
                    {
                        "default": 26082501,
                        "min": 0,
                        "max": 9223372036854775807,
                        "control_after_generate": False,
                    },
                ),
                "temperature": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05}),
                "max_new_tokens": ("INT", {"default": 6144, "min": 2048, "max": 8192, "step": 256}),
                "cache_mode": (["reuse", "refresh", "off"], {"default": "reuse"}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = (
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "FLOAT",
        "INT",
        "STRING",
        "STRING",
        "FLOAT",
        "STRING",
        "BOOLEAN",
    )
    RETURN_NAMES = (
        "treatment_json",
        "minimax_h3_prompt",
        "director_final_json",
        "reference_manifest",
        "picture_1_asset_prompt",
        "picture_2_asset_prompt",
        "picture_3_asset_prompt",
        "music3_caption",
        "music3_bpm",
        "native_shot_count",
        "music3_tagged_lyrics",
        "negative_prompt",
        "duration_seconds",
        "status",
        "ready",
    )
    FUNCTION = "direct"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Uses the supplied prompt as the creative authority, validates its exact timeline/copy binding, "
        "and compiles a native six-section H3 prompt plus Music 3 and deterministic-finishing carriers."
    )

    def _result(self, treatment: Mapping[str, Any], status: str):
        encoded = _json(treatment)
        h3_prompt, reference_manifest = compile_h3_prompt(treatment)
        soundtrack = treatment["soundtrack"]
        caption = (
            f"{soundtrack['genre_style']}, {soundtrack['mood']}, {soundtrack['instrumentation']}, "
            f"{soundtrack['bpm']:g} BPM, {soundtrack['time_signature']}/4; "
            f"{soundtrack['arrangement_notes']}"
        )
        lyrics = str(soundtrack["lyrics"]).strip()
        if soundtrack["content_mode"] == "instrumental":
            lyrics = "[Intro]\n\n[Instrumental]\n\n[Bridge]\n\n[Instrumental]\n\n[Outro]"
        packet = {
            "ltx_prompt": "",
            "ideogram_prompt": _json(treatment["asset_prompts"]),
            "minimax_h3_prompt": h3_prompt,
            "negative_prompt": treatment["negative_prompt"],
            "scene_segments": treatment["segments"],
            "metadata": {
                "schema": "diffusiongemma.advertisement_treatment_director_packet",
                "version": 1,
                "source_raw_prompt_sha256": treatment["source_raw_prompt_sha256"],
                "source_contract_sha256": treatment["source_contract_sha256"],
                "treatment_sha256": _sha_text(encoded),
                "typography_owner": "deterministic_timed_finisher",
            },
        }
        result = (
            encoded,
            h3_prompt,
            _json(packet),
            reference_manifest,
            treatment["asset_prompts"]["picture_1"],
            treatment["asset_prompts"]["picture_2"],
            treatment["asset_prompts"]["picture_3"],
            caption,
            float(soundtrack["bpm"]),
            len(treatment["segments"]),
            lyrics,
            treatment["negative_prompt"],
            float(treatment["master"]["duration_seconds"]),
            status,
            True,
        )
        return {
            "ui": {
                "advertisement_treatment": [encoded],
                "advertisement_treatment_status": [status],
            },
            "result": result,
        }

    def direct(
        self,
        model_config: RuntimeConfig,
        source_contract_json: str,
        reference_asset_manifest_json: str,
        director_reference_images: Any,
        seed: int,
        temperature: float,
        max_new_tokens: int,
        cache_mode: str,
        unique_id: str | None = None,
    ):
        if not isinstance(model_config, RuntimeConfig):
            raise TypeError("model_config must come from DiffusionGemma Model Loader.")
        source = _verify_source_contract(source_contract_json)
        assets = _asset_manifest(reference_asset_manifest_json)
        if cache_mode not in {"reuse", "refresh", "off"}:
            raise ValueError("cache_mode must be reuse, refresh, or off.")
        schema = _schema("advertisement_treatment_v1.schema.json")
        runtime = _runtime_config_with_temperature(model_config, float(temperature))
        cache = _cache_path(source, assets, runtime, int(seed))
        if cache_mode == "reuse":
            cached = _load_cache(cache, source)
            if cached is not None:
                return self._result(cached, "Reused exact hash-bound Advertisement treatment cache.")

        media = MediaContext(
            images=director_reference_images,
            source="advertisement_treatment_reference_batch",
            metadata={
                "expected_image_count": 3,
                "picture_order": ["<Picture 1>", "<Picture 2>", "<Picture 3>"],
                "reference_asset_manifest": assets,
            },
        )
        node_id = str(unique_id) if unique_id is not None else None
        raw_record: dict[str, Any] = {}
        try:
            initial_raw = _run_treatment_backend(
                runtime,
                _director_prompt(source, assets, schema, int(seed)),
                media,
                int(max_new_tokens),
                int(seed),
                node_id,
            )
            raw_record["initial"] = initial_raw
            candidate = _extract_treatment_object(initial_raw)
            if candidate is None:
                _save_rejected_response(cache, "initial", initial_raw)
            if candidate is not None:
                candidate = _bind_host_authorities(candidate, source)
            errors = treatment_errors(candidate, source)
            if errors:
                print(
                    "[DiffusionGemma Advertisement Treatment] Initial Director response requires one structured repair: "
                    + "; ".join(errors)
                )
                repair_raw = _run_treatment_backend(
                    runtime,
                    _repair_prompt(source, assets, schema, candidate, errors, int(seed) + 1),
                    media,
                    int(max_new_tokens),
                    int(seed) + 1,
                    node_id,
                )
                raw_record["repair"] = repair_raw
                candidate = _extract_treatment_object(repair_raw)
                if candidate is None:
                    _save_rejected_response(cache, "repair", repair_raw)
                if candidate is not None:
                    candidate = _bind_host_authorities(candidate, source)
                errors = treatment_errors(candidate, source)
            if errors or candidate is None:
                raise RuntimeError(
                    "DiffusionGemma could not produce a source-bound Advertisement treatment after one repair: "
                    + "; ".join(errors or ["response contained no JSON object"])
                )

            h3_prompt, manifest = compile_h3_prompt(candidate)
            h3_reasons = _minimax_h3_prompt_validation_reasons(
                h3_prompt,
                float(candidate["master"]["duration_seconds"]),
                str(source["raw_prompt"]),
                "auto_scene_audio",
                0,
                "ref2va",
                manifest,
                str(len(candidate["segments"])),
                "off",
                0,
                "",
                2,
            )
            if h3_reasons:
                raise RuntimeError(
                    "Host-compiled Advertisement treatment prompt failed native H3 validation: "
                    + " ".join(h3_reasons)
                )
            if cache_mode != "off":
                _save_cache(cache, candidate)
            repair_note = " after one structured repair" if "repair" in raw_record else ""
            return self._result(
                candidate,
                f"Authored and validated {len(candidate['segments'])} prompt-bound shots{repair_note}; exact copy is reserved for deterministic finishing.",
            )
        finally:
            _maybe_unload(runtime)


NODE_CLASS_MAPPINGS = {
    "DiffusionGemmaAdvertisementTreatmentAssetPrepV1": DiffusionGemmaAdvertisementTreatmentAssetPrepV1,
    "DiffusionGemmaAdvertisementTreatmentDirectorV1": DiffusionGemmaAdvertisementTreatmentDirectorV1,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DiffusionGemmaAdvertisementTreatmentAssetPrepV1": "DiffusionGemma Advertisement Treatment Asset Prep V1",
    "DiffusionGemmaAdvertisementTreatmentDirectorV1": "DiffusionGemma Advertisement Supplied-Treatment Director V1",
}


__all__ = [
    "DiffusionGemmaAdvertisementTreatmentAssetPrepV1",
    "DiffusionGemmaAdvertisementTreatmentDirectorV1",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "compile_h3_prompt",
    "treatment_errors",
]
