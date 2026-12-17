# Copyright (c) 2026 exportAnything. All rights reserved.
# SPDX-License-Identifier: MIT

"""Prompt-authority contracts for supplied advertisement treatments.

The supplied prompt is evidence, not a suggestion.  This module preserves the
exact input text and its SHA-256, extracts only source-backed structure, and
keeps source clock values separate from their deterministic render-frame
quantization.  A later model-populated treatment must echo the source prompt
hash declared by the binding object before it can be trusted.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping


CATEGORY = "prompt/diffusiongemma/advertising/treatment"
SOURCE_SCHEMA = "diffusiongemma.advertisement_treatment_source"
SOURCE_VERSION = 1
DEFAULT_ADVERTISEMENT_FPS = 24
SCHEMA_FILENAME = "advertisement_treatment_source_v1.schema.json"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TIMED_SECTION_RE = re.compile(
    r"^\s*(?P<start>\d+(?:\.\d+)?)\s*[\-\u2013\u2014]\s*"
    r"(?P<end>\d+(?:\.\d+)?)\s*(?:s|sec(?:ond)?s?)\s*"
    r"[\-\u2013\u2014]\s*(?P<title>\S.*?)\s*$",
    flags=re.IGNORECASE,
)
_STRUCTURAL_HEADING_RE = re.compile(
    r"^\s*(?:THEME|STYLE|CHARACTER(?:\s+[\-\u2013\u2014].*)?|VISUAL RULE|"
    r"MUSIC|SOUNDTRACK|AVOID|DO NOT|FINAL FEEL)\s*:\s*$",
    flags=re.IGNORECASE,
)
_ASPECT_RE = re.compile(
    r"(?<![\d:])(?P<width>[1-9]\d?)\s*:\s*(?P<height>[1-9]\d?)(?![\d.])"
)
_FPS_RE = re.compile(r"(?<!\d)(?P<fps>\d{1,3}(?:\.\d+)?)\s*fps\b", flags=re.IGNORECASE)
_HYPHENATED_DURATION_RE = re.compile(
    r"(?<!\d)(?P<duration>\d+(?:\.\d+)?)\s*[\-\u2010\u2011]\s*seconds?\b",
    flags=re.IGNORECASE,
)
_LABELED_DURATION_RE = re.compile(
    r"\b(?:duration|runtime)\s*(?:of|:|=)?\s*(?P<duration>\d+(?:\.\d+)?)\s*"
    r"(?:s|seconds?)\b",
    flags=re.IGNORECASE,
)
_CREATION_DURATION_RE = re.compile(
    r"\b(?:create|make|produce|deliver)\b[^.\r\n]{0,120}?"
    r"(?P<duration>\d+(?:\.\d+)?)\s*(?:[\-\u2010\u2011]\s*)?seconds?\b",
    flags=re.IGNORECASE,
)
_DOUBLE_QUOTE_RE = re.compile(r"\u201c[^\u201d\r\n]+\u201d|\"[^\"\r\n]+\"")
_HOLD_RE = re.compile(
    r"\b(?:freeze|hold)\b[^\r\n]{0,120}?\b(?:for\s+)?"
    r"(?P<duration>\d+(?:\.\d+)?)\s*(?:s|sec(?:ond)?s?)\b",
    flags=re.IGNORECASE,
)
_BPM_RE = re.compile(r"(?<!\d)(?P<bpm>\d+(?:\.\d+)?)\s*BPM\b", flags=re.IGNORECASE)
_MUSIC_TIMING_RE = re.compile(
    r"^\s*(?P<time>\d+(?:\.\d+)?(?:\s*[\-\u2013\u2014]\s*\d+(?:\.\d+)?)?s)\s*:",
    flags=re.IGNORECASE,
)
_JAPANESE_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_COPY_INSTRUCTION_RE = re.compile(
    r"\b(?:text|typography|title|headline|tagline|logo|wordmark|copy|then)\b",
    flags=re.IGNORECASE,
)
_STANDALONE_COPY_LABEL_RE = re.compile(
    r"^\s*(?:(?:huge|large|small)(?:\s+white|\s+japanese)?\s+"
    r"(?:text|typography)(?:\s+[^:]*)?|japanese\s+text|text|copy|then)\s*:\s*$",
    flags=re.IGNORECASE,
)
_BRANDED_PRODUCT_RE = re.compile(
    r"\b(?:beverage|drink|product)\s+"
    r"(?P<name>[A-Z\u00c0-\u00d6\u00d8-\u00de][A-Z0-9\u00c0-\u00d6\u00d8-\u00de]*"
    r"(?:\s+[A-Z0-9\u00c0-\u00d6\u00d8-\u00de]+){0,3})"
    r"(?=\s*(?:,|\.|;|\b(?:aimed|for|with|that|which)\b))"
)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _schema_path() -> Path:
    return Path(__file__).resolve().parent / "schemas" / SCHEMA_FILENAME


def _validate_schema(payload: Mapping[str, Any]) -> None:
    try:
        from jsonschema import Draft202012Validator
    except Exception as exc:  # pragma: no cover - dependency is part of the package.
        raise RuntimeError("Advertisement treatment contracts require jsonschema.") from exc
    schema = json.loads(_schema_path().read_text(encoding="utf-8"))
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
    raise ValueError(
        f"Advertisement treatment source failed schema validation at {path}: {error.message}"
    )


def _strict_json_object(value: Any, label: str) -> dict[str, Any]:
    def reject_constant(token: str) -> None:
        raise ValueError(f"{label} contains non-finite JSON number {token}.")

    try:
        parsed = json.loads(str(value or ""), parse_constant=reject_constant)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} must be valid strict JSON.") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return parsed


def _decimal(text: str, label: str) -> Decimal:
    try:
        value = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{label} is not a valid decimal clock value.") from exc
    if not value.is_finite():
        raise ValueError(f"{label} must be finite.")
    return value


def _json_number(value: Decimal, *, places: int = 9) -> int | float:
    if value == value.to_integral_value():
        return int(value)
    quantizer = Decimal(1).scaleb(-places)
    rounded = value.quantize(quantizer).normalize()
    return float(rounded)


def _snap_frame(seconds: Decimal, fps: int) -> int:
    return int((seconds * Decimal(fps)).to_integral_value(rounding=ROUND_HALF_UP))


def _line_records(raw_prompt: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    offset = 0
    for index, full_text in enumerate(raw_prompt.splitlines(keepends=True), start=1):
        content = full_text.rstrip("\r\n")
        records.append(
            {
                "number": index,
                "content": content,
                "full_text": full_text,
                "start": offset,
                "content_end": offset + len(content),
                "end": offset + len(full_text),
            }
        )
        offset += len(full_text)
    if not records or offset < len(raw_prompt):
        records.append(
            {
                "number": len(records) + 1,
                "content": raw_prompt[offset:],
                "full_text": raw_prompt[offset:],
                "start": offset,
                "content_end": len(raw_prompt),
                "end": len(raw_prompt),
            }
        )
    return records


def _source_line_for_offset(records: list[dict[str, Any]], offset: int) -> int:
    for record in records:
        if int(record["start"]) <= offset < int(record["end"]):
            return int(record["number"])
    return int(records[-1]["number"]) if records else 1


def _extract_format(
    raw_prompt: str,
    records: list[dict[str, Any]],
    first_section_offset: int | None,
) -> dict[str, Any]:
    preamble = raw_prompt[:first_section_offset] if first_section_offset is not None else raw_prompt

    duration_groups: list[list[tuple[Decimal, str, str, int]]] = []
    for pattern in (
        _CREATION_DURATION_RE,
        _LABELED_DURATION_RE,
        _HYPHENATED_DURATION_RE,
    ):
        group: list[tuple[Decimal, str, str, int]] = []
        seen_duration_spans: set[tuple[int, int]] = set()
        for match in pattern.finditer(preamble):
            span = match.span("duration")
            if span in seen_duration_spans:
                continue
            seen_duration_spans.add(span)
            group.append(
                (
                    _decimal(match.group("duration"), "Advertisement duration"),
                    match.group("duration"),
                    "authored_duration",
                    _source_line_for_offset(records, match.start("duration")),
                )
            )
        duration_groups.append(group)
    primary_duration_matches = duration_groups[0] + duration_groups[1]
    duration_matches = (
        primary_duration_matches if primary_duration_matches else duration_groups[2]
    )
    unique_durations = {item[0] for item in duration_matches}
    if len(unique_durations) > 1:
        rendered = ", ".join(str(value) for value in sorted(unique_durations))
        raise ValueError(f"Supplied treatment has conflicting master durations: {rendered} seconds.")
    if unique_durations:
        duration = next(iter(unique_durations))
        if not Decimal("0") < duration <= Decimal("60"):
            raise ValueError("Supplied treatment duration must be greater than 0 and at most 60 seconds.")
        duration_row = next(item for item in duration_matches if item[0] == duration)
        duration_text: str | None = duration_row[1]
        duration_kind = duration_row[2]
        duration_line: int | None = duration_row[3]
    else:
        duration = None
        duration_text = None
        duration_kind = "not_explicit"
        duration_line = None

    aspects: list[tuple[str, str, int, bool]] = []
    for match in _ASPECT_RE.finditer(preamble):
        width = int(match.group("width"))
        height = int(match.group("height"))
        divisor = _greatest_common_divisor(width, height)
        canonical = f"{width // divisor}:{height // divisor}"
        source_line = _source_line_for_offset(records, match.start())
        source_record = next(
            (record for record in records if int(record["number"]) == source_line), None
        )
        aspects.append(
            (
                canonical,
                match.group(0),
                source_line,
                bool(
                    source_record
                    and re.search(
                        r"\b(?:create|make|produce|deliver)\b",
                        str(source_record["content"]),
                        flags=re.IGNORECASE,
                    )
                ),
            )
        )
    selected_aspects = [item for item in aspects if item[3]] or aspects
    unique_aspects = {item[0] for item in selected_aspects}
    if len(unique_aspects) > 1:
        raise ValueError(
            "Supplied treatment has conflicting master aspect ratios: "
            + ", ".join(sorted(unique_aspects))
            + "."
        )
    if selected_aspects:
        aspect_ratio = selected_aspects[0][0]
        aspect_source_text: str | None = selected_aspects[0][1]
        aspect_source_kind = "authored_aspect_ratio"
        aspect_source_line: int | None = selected_aspects[0][2]
    else:
        aspect_ratio = None
        aspect_source_text = None
        aspect_source_kind = "not_explicit"
        aspect_source_line = None

    fps_matches: list[tuple[int, str, int, bool]] = []
    for match in _FPS_RE.finditer(preamble):
        fps_decimal = _decimal(match.group("fps"), "Advertisement fps")
        if fps_decimal != fps_decimal.to_integral_value():
            raise ValueError("Supplied treatment fps must be a whole-number frame rate.")
        fps_value = int(fps_decimal)
        if not 1 <= fps_value <= 240:
            raise ValueError("Supplied treatment fps must be from 1 to 240.")
        source_line = _source_line_for_offset(records, match.start())
        source_record = next(
            (record for record in records if int(record["number"]) == source_line), None
        )
        fps_matches.append(
            (
                fps_value,
                match.group(0),
                source_line,
                bool(
                    source_record
                    and re.search(
                        r"\b(?:create|make|produce|deliver)\b",
                        str(source_record["content"]),
                        flags=re.IGNORECASE,
                    )
                ),
            )
        )
    selected_fps_matches = [item for item in fps_matches if item[3]] or fps_matches
    unique_fps = {item[0] for item in selected_fps_matches}
    if len(unique_fps) > 1:
        raise ValueError(
            "Supplied treatment has conflicting master frame rates: "
            + ", ".join(str(value) for value in sorted(unique_fps))
            + " fps."
        )
    if selected_fps_matches:
        fps = selected_fps_matches[0][0]
        fps_source_text: str | None = selected_fps_matches[0][1]
        fps_source_kind = "authored_frame_rate"
        fps_source_line: int | None = selected_fps_matches[0][2]
    else:
        fps = DEFAULT_ADVERTISEMENT_FPS
        fps_source_text = None
        fps_source_kind = "advertisement_workflow_default"
        fps_source_line = None
    if fps != DEFAULT_ADVERTISEMENT_FPS:
        raise ValueError(
            "Advertisement supplied-treatment workflow requires an exact 24 fps master clock."
        )

    return {
        "duration_decimal": duration,
        "duration_seconds": _json_number(duration) if duration is not None else None,
        "duration_source_text": duration_text,
        "duration_source_kind": duration_kind,
        "duration_source_line": duration_line,
        "aspect_ratio": aspect_ratio,
        "aspect_source_text": aspect_source_text,
        "aspect_source_kind": aspect_source_kind,
        "aspect_source_line": aspect_source_line,
        "fps": fps,
        "fps_source_text": fps_source_text,
        "fps_source_kind": fps_source_kind,
        "fps_source_line": fps_source_line,
        "total_frames": _snap_frame(duration, fps) if duration is not None else None,
    }


def _greatest_common_divisor(first: int, second: int) -> int:
    while second:
        first, second = second, first % second
    return first


def _extract_sections(
    raw_prompt: str,
    records: list[dict[str, Any]],
    fps: int,
    explicit_duration: Decimal | None,
) -> tuple[dict[str, Any], list[tuple[Decimal, str]]]:
    headers: list[dict[str, Any]] = []
    for record_index, record in enumerate(records):
        match = _TIMED_SECTION_RE.fullmatch(str(record["content"]))
        if not match:
            continue
        headers.append(
            {
                "record_index": record_index,
                "record": record,
                "match": match,
                "start": _decimal(match.group("start"), "Section start"),
                "end": _decimal(match.group("end"), "Section end"),
            }
        )

    if not headers:
        return (
            {
                "mode": "director_authored_required",
                "section_count": 0,
                "source_contiguous": None,
                "frame_contiguous": None,
                "coverage_start_seconds": None,
                "coverage_end_seconds": None,
                "sections": [],
            },
            [],
        )

    boundary_inputs: list[tuple[Decimal, str]] = []
    sections: list[dict[str, Any]] = []
    previous_end: Decimal | None = None
    previous_end_frame: int | None = None
    for index, header in enumerate(headers, start=1):
        start: Decimal = header["start"]
        end: Decimal = header["end"]
        match: re.Match[str] = header["match"]
        record: dict[str, Any] = header["record"]
        if start < 0 or end <= start:
            raise ValueError(f"Authored timed section {index} must have an increasing non-negative range.")
        if previous_end is not None and start != previous_end:
            relation = "overlaps" if start < previous_end else "leaves a gap after"
            raise ValueError(
                f"Authored timed section {index} {relation} section {index - 1}; "
                "the supplied timeline must be contiguous and cannot be silently rewritten."
            )

        next_offset = len(raw_prompt)
        if index < len(headers):
            next_offset = int(headers[index]["record"]["start"])
        else:
            for later in records[int(header["record_index"]) + 1 :]:
                if _STRUCTURAL_HEADING_RE.fullmatch(str(later["content"])):
                    next_offset = int(later["start"])
                    break

        source_prompt = raw_prompt[int(record["start"]) : next_offset].rstrip("\r\n")
        source_body = raw_prompt[int(record["end"]) : next_offset].strip("\r\n")
        start_frame = _snap_frame(start, fps)
        end_frame = _snap_frame(end, fps)
        if end_frame <= start_frame:
            raise ValueError(
                f"Authored timed section {index} collapses to zero frames at {fps} fps."
            )
        if previous_end_frame is not None and start_frame != previous_end_frame:
            raise ValueError(
                f"Authored timed section {index} is not contiguous after {fps} fps quantization."
            )
        last_line = int(record["number"])
        for candidate in records:
            if int(record["start"]) <= int(candidate["start"]) < next_offset:
                last_line = int(candidate["number"])
        segment_id = f"section_{index:02d}"
        sections.append(
            {
                "index": index,
                "segment_id": segment_id,
                "title": match.group("title").strip(),
                "source_header": str(record["content"]),
                "source_start_text": match.group("start"),
                "source_end_text": match.group("end"),
                "start_seconds": _json_number(start),
                "end_seconds": _json_number(end),
                "start_frame": start_frame,
                "end_frame_exclusive": end_frame,
                "duration_frames": end_frame - start_frame,
                "source_prompt": source_prompt,
                "source_body": source_body,
                "source_line_start": int(record["number"]),
                "source_line_end": last_line,
                "source_char_start": int(record["start"]),
                "source_char_end_exclusive": next_offset,
            }
        )
        boundary_inputs.append((start, match.group("start")))
        boundary_inputs.append((end, match.group("end")))
        previous_end = end
        previous_end_frame = end_frame

    first_start: Decimal = headers[0]["start"]
    final_end: Decimal = headers[-1]["end"]
    if first_start != 0:
        raise ValueError("Authored timed sections must begin at 0 seconds.")
    if explicit_duration is not None and final_end != explicit_duration:
        raise ValueError(
            "Authored timed sections must end at the exact supplied master duration; "
            f"the source ends at {final_end} seconds but declares {explicit_duration} seconds."
        )

    return (
        {
            "mode": "authored_timed_sections",
            "section_count": len(sections),
            "source_contiguous": True,
            "frame_contiguous": True,
            "coverage_start_seconds": _json_number(first_start),
            "coverage_end_seconds": _json_number(final_end),
            "sections": sections,
        },
        boundary_inputs,
    )


def _section_for_line(timeline: Mapping[str, Any], line_number: int) -> dict[str, Any] | None:
    for section in timeline.get("sections", []):
        if int(section["source_line_start"]) <= line_number <= int(section["source_line_end"]):
            return section
    return None


def _previous_nonempty_line(records: list[dict[str, Any]], record_index: int) -> str:
    for candidate in reversed(records[:record_index]):
        text = str(candidate["content"]).strip()
        if text:
            return text
    return ""


def _copy_instruction(line_prefix: str, previous_line: str) -> str:
    prefix = line_prefix.strip()
    if prefix and _COPY_INSTRUCTION_RE.search(prefix):
        return prefix
    if _COPY_INSTRUCTION_RE.search(previous_line):
        return previous_line
    return ""


def _copy_row(
    *,
    index: int,
    text: str,
    source_text: str,
    source_kind: str,
    source_line: int,
    source_section: Mapping[str, Any] | None,
    instruction_source_text: str,
    source_context: str,
) -> dict[str, Any]:
    return {
        "index": index,
        "cue_id": f"copy_{index:02d}",
        "text": text,
        "source_text": source_text,
        "source_kind": source_kind,
        "language_candidate": "ja" if _JAPANESE_RE.search(text) else "und",
        "source_line": source_line,
        "source_section_id": (
            str(source_section["segment_id"]) if source_section is not None else None
        ),
        "start_frame": (
            int(source_section["start_frame"]) if source_section is not None else None
        ),
        "end_frame_exclusive": (
            int(source_section["end_frame_exclusive"]) if source_section is not None else None
        ),
        "instruction_source_text": instruction_source_text,
        "source_context": source_context,
    }


def _extract_copy(
    records: list[dict[str, Any]], timeline: Mapping[str, Any]
) -> dict[str, Any]:
    cues: list[dict[str, Any]] = []
    first_section_line = (
        int(timeline["sections"][0]["source_line_start"])
        if timeline.get("sections")
        else None
    )
    last_section_line = (
        int(timeline["sections"][-1]["source_line_end"])
        if timeline.get("sections")
        else None
    )
    blocked_after_timeline = False
    for record_index, record in enumerate(records):
        line = str(record["content"])
        line_number = int(record["number"])
        if last_section_line is not None and line_number > last_section_line:
            blocked_after_timeline = True
        section = _section_for_line(timeline, line_number)
        if blocked_after_timeline and section is None:
            continue
        previous = _previous_nonempty_line(records, record_index)
        matches = list(_DOUBLE_QUOTE_RE.finditer(line))
        for match in matches:
            source_text = match.group(0)
            text = source_text[1:-1]
            cues.append(
                _copy_row(
                    index=len(cues) + 1,
                    text=text,
                    source_text=source_text,
                    source_kind="quoted",
                    source_line=line_number,
                    source_section=section,
                    instruction_source_text=_copy_instruction(line[: match.start()], previous),
                    source_context=line,
                )
            )
        if matches:
            continue
        if not line.strip() or _TIMED_SECTION_RE.fullmatch(line) or _STRUCTURAL_HEADING_RE.fullmatch(line):
            continue
        # Standalone display copy needs an explicit immediately preceding
        # copy-label line.  A general visual-rule sentence that merely mentions
        # typography must not turn the following prose heading into copy.
        if not _STANDALONE_COPY_LABEL_RE.fullmatch(previous):
            continue
        text = line.strip()
        if len(text) > 300 or text.endswith(('.', '!', '?')) and len(text.split()) > 12:
            continue
        cues.append(
            _copy_row(
                index=len(cues) + 1,
                text=text,
                source_text=line,
                source_kind="standalone",
                source_line=line_number,
                source_section=section,
                instruction_source_text=previous,
                source_context=line,
            )
        )

    return {
        "authority": "source_exact_no_rewrite",
        "cue_count": len(cues),
        "cues": cues,
    }


def _candidate_row(
    index: int, value: str, source_kind: str, source_line: int, source_text: str
) -> dict[str, Any]:
    return {
        "index": index,
        "value": value.strip(),
        "source_kind": source_kind,
        "source_line": source_line,
        "source_text": source_text,
    }


def _add_unique_candidate(
    rows: list[dict[str, Any]], value: str, source_kind: str, source_line: int, source_text: str
) -> None:
    candidate = value.strip().strip("\"\u201c\u201d")
    if not candidate or any(str(row["value"]).casefold() == candidate.casefold() for row in rows):
        return
    rows.append(_candidate_row(len(rows) + 1, candidate, source_kind, source_line, source_text))


def _extract_candidates(records: list[dict[str, Any]]) -> dict[str, Any]:
    brand: list[dict[str, Any]] = []
    campaign: list[dict[str, Any]] = []
    for record_index, record in enumerate(records):
        line = str(record["content"])
        stripped = line.strip()
        upper = stripped.upper()
        line_number = int(record["number"])

        if upper == "THEME:":
            for later in records[record_index + 1 :]:
                theme_line = str(later["content"]).strip()
                if not theme_line:
                    continue
                parts = re.split(r"\s+[\u2013\u2014-]\s+", theme_line, maxsplit=1)
                if parts:
                    _add_unique_candidate(
                        brand,
                        parts[0],
                        "theme_brand_candidate",
                        int(later["number"]),
                        str(later["content"]),
                    )
                if len(parts) == 2:
                    _add_unique_candidate(
                        campaign,
                        parts[1],
                        "theme_campaign_candidate",
                        int(later["number"]),
                        str(later["content"]),
                    )
                break

        label_match = re.match(
            r"^\s*(?P<label>brand(?:\s+name)?|campaign(?:\s+idea|\s+name)?)\s*:\s*(?P<value>.+?)\s*$",
            line,
            flags=re.IGNORECASE,
        )
        if label_match:
            target = brand if label_match.group("label").casefold().startswith("brand") else campaign
            _add_unique_candidate(
                target,
                label_match.group("value"),
                "explicit_label",
                line_number,
                line,
            )

        for match in _BRANDED_PRODUCT_RE.finditer(line):
            _add_unique_candidate(
                brand,
                match.group("name"),
                "branded_product_phrase",
                line_number,
                line,
            )

    return {"brand": brand, "campaign": campaign}


def _block_after_heading(
    raw_prompt: str,
    records: list[dict[str, Any]],
    heading_names: tuple[str, ...],
) -> tuple[bool, str, int | None, int | None]:
    normalized_names = {name.casefold() for name in heading_names}
    for record_index, record in enumerate(records):
        match = re.fullmatch(r"\s*([^:]+)\s*:\s*", str(record["content"]))
        if not match or match.group(1).strip().casefold() not in normalized_names:
            continue
        start = int(record["end"])
        end = len(raw_prompt)
        end_line = int(records[-1]["number"]) if records else int(record["number"])
        for later in records[record_index + 1 :]:
            if _STRUCTURAL_HEADING_RE.fullmatch(str(later["content"])):
                end = int(later["start"])
                end_line = int(later["number"]) - 1
                break
        return (
            True,
            raw_prompt[start:end].strip("\r\n"),
            int(record["number"]) + 1,
            end_line,
        )
    return False, "", None, None


def _extract_avoid(raw_prompt: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    present, raw_text, line_start, line_end = _block_after_heading(
        raw_prompt, records, ("avoid", "do not")
    )
    directives: list[str] = []
    if present:
        for part in re.split(r"[,;\r\n]+", raw_text):
            value = part.strip().rstrip(".").strip()
            if value and value not in directives:
                directives.append(value)
    return {
        "present": present,
        "raw_text": raw_text,
        "source_line_start": line_start,
        "source_line_end": line_end,
        "directives": directives,
    }


def _extract_music(raw_prompt: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    present, raw_text, line_start, line_end = _block_after_heading(
        raw_prompt, records, ("music", "soundtrack")
    )
    bpm_candidates: list[dict[str, Any]] = []
    timing_cues: list[dict[str, Any]] = []
    if present and line_start is not None and line_end is not None:
        for record in records:
            line_number = int(record["number"])
            if not line_start <= line_number <= line_end:
                continue
            line = str(record["content"])
            for match in _BPM_RE.finditer(line):
                bpm_candidates.append(
                    {
                        "value": _json_number(_decimal(match.group("bpm"), "Music BPM")),
                        "source_text": match.group(0),
                        "source_line": line_number,
                    }
                )
            timing_match = _MUSIC_TIMING_RE.match(line)
            if timing_match:
                timing_cues.append(
                    {
                        "source_time_text": timing_match.group("time"),
                        "source_text": line,
                        "source_line": line_number,
                    }
                )
    return {
        "present": present,
        "raw_text": raw_text,
        "source_line_start": line_start,
        "source_line_end": line_end,
        "bpm_candidates": bpm_candidates,
        "timing_cues": timing_cues,
    }


def _extract_hold_cues(
    records: list[dict[str, Any]], timeline: Mapping[str, Any], fps: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        line = str(record["content"])
        for match in _HOLD_RE.finditer(line):
            seconds = _decimal(match.group("duration"), "Hold duration")
            if seconds <= 0:
                raise ValueError("Authored hold durations must be greater than zero.")
            frames = _snap_frame(seconds, fps)
            if frames < 1:
                raise ValueError(f"Authored hold duration collapses to zero frames at {fps} fps.")
            section = _section_for_line(timeline, int(record["number"]))
            start_frame: int | None = None
            end_frame: int | None = None
            if section is not None and re.search(r"\bfinal\s+frame\b", line, flags=re.IGNORECASE):
                end_frame = int(section["end_frame_exclusive"])
                start_frame = end_frame - frames
                if start_frame < int(section["start_frame"]):
                    raise ValueError("Authored final-frame hold is longer than its timed section.")
            snapped_seconds = Decimal(frames) / Decimal(fps)
            rows.append(
                {
                    "index": len(rows) + 1,
                    "hold_id": f"hold_{len(rows) + 1:02d}",
                    "source_text": line,
                    "source_duration_text": match.group("duration"),
                    "source_duration_seconds": _json_number(seconds),
                    "snapped_frame_count": frames,
                    "snapped_duration_seconds": _json_number(snapped_seconds),
                    "quantization_delta_seconds": _json_number(snapped_seconds - seconds),
                    "source_line": int(record["number"]),
                    "source_section_id": (
                        str(section["segment_id"]) if section is not None else None
                    ),
                    "start_frame": start_frame,
                    "end_frame_exclusive": end_frame,
                }
            )
    return rows


def _frame_quantization(
    boundary_inputs: list[tuple[Decimal, str]],
    hold_cues: list[dict[str, Any]],
    fps: int,
) -> dict[str, Any]:
    boundaries: list[dict[str, Any]] = []
    seen: set[Decimal] = set()
    for seconds, source_text in boundary_inputs:
        if seconds in seen:
            continue
        seen.add(seconds)
        frame = _snap_frame(seconds, fps)
        snapped_seconds = Decimal(frame) / Decimal(fps)
        boundaries.append(
            {
                "index": len(boundaries) + 1,
                "source_seconds_text": source_text,
                "source_seconds": _json_number(seconds),
                "snapped_frame": frame,
                "snapped_seconds": _json_number(snapped_seconds),
                "quantization_delta_seconds": _json_number(snapped_seconds - seconds),
            }
        )
    maximum_error = max(
        (abs(Decimal(str(row["quantization_delta_seconds"]))) for row in boundaries),
        default=Decimal(0),
    )
    return {
        "fps": fps,
        "policy": "nearest_frame_half_up",
        "boundary_semantics": "start_inclusive_end_exclusive",
        "source_values_preserved": True,
        "boundary_count": len(boundaries),
        "boundaries": boundaries,
        "hold_cue_count": len(hold_cues),
        "hold_cues": hold_cues,
        "maximum_absolute_boundary_error_seconds": _json_number(maximum_error),
    }


def _verify_contract(payload: Mapping[str, Any]) -> None:
    _validate_schema(payload)
    raw_prompt = str(payload.get("raw_prompt", ""))
    raw_sha = str(payload.get("raw_prompt_sha256", "")).casefold()
    if not _SHA256_RE.fullmatch(raw_sha) or _sha256_text(raw_prompt) != raw_sha:
        raise ValueError("Advertisement treatment raw_prompt_sha256 does not match the exact raw_prompt.")
    if int(payload.get("raw_prompt_chars", -1)) != len(raw_prompt):
        raise ValueError("Advertisement treatment raw_prompt_chars does not match the exact raw_prompt.")
    binding = payload.get("binding", {})
    if not isinstance(binding, Mapping) or binding.get("required_value") != raw_sha:
        raise ValueError("Advertisement treatment source binding does not match raw_prompt_sha256.")
    supplied_contract_sha = str(payload.get("source_contract_sha256", "")).casefold()
    identity = dict(payload)
    identity.pop("source_contract_sha256", None)
    expected_contract_sha = _sha256_text(_canonical_json(identity))
    if not _SHA256_RE.fullmatch(supplied_contract_sha) or supplied_contract_sha != expected_contract_sha:
        raise ValueError("Advertisement treatment source_contract_sha256 does not match canonical content.")
    timeline = payload["timeline"]
    if int(timeline["section_count"]) != len(timeline["sections"]):
        raise ValueError("Advertisement treatment timeline section_count is inconsistent.")
    copy = payload["copy"]
    if int(copy["cue_count"]) != len(copy["cues"]):
        raise ValueError("Advertisement treatment copy cue_count is inconsistent.")


def parse_advertisement_treatment_source_contract(value: Any) -> dict[str, Any]:
    """Parse and fully verify a serialized treatment-source contract."""

    payload = _strict_json_object(value, "Advertisement treatment source")
    _verify_contract(payload)
    return payload


def require_advertisement_treatment_source_binding(
    model_payload: Mapping[str, Any], source_payload: Mapping[str, Any]
) -> None:
    """Fail closed unless a later model envelope binds the exact source prompt."""

    _verify_contract(source_payload)
    required = str(source_payload["raw_prompt_sha256"])
    supplied = str(model_payload.get("source_raw_prompt_sha256", "")).casefold()
    if supplied != required:
        raise ValueError(
            "Model-populated advertisement treatment is not bound to the authoritative raw_prompt_sha256."
        )


def build_advertisement_treatment_source_contract(raw_prompt: Any) -> dict[str, Any]:
    if not isinstance(raw_prompt, str):
        raw_prompt = str(raw_prompt or "")
    if not raw_prompt.strip():
        raise ValueError("raw_prompt is required.")
    if "\x00" in raw_prompt:
        raise ValueError("raw_prompt cannot contain a NUL character.")
    if len(raw_prompt) > 20_000:
        raise ValueError("raw_prompt exceeds 20000 characters.")

    records = _line_records(raw_prompt)
    first_section_offset: int | None = None
    for record in records:
        if _TIMED_SECTION_RE.fullmatch(str(record["content"])):
            first_section_offset = int(record["start"])
            break

    format_internal = _extract_format(raw_prompt, records, first_section_offset)
    timeline, boundary_inputs = _extract_sections(
        raw_prompt,
        records,
        int(format_internal["fps"]),
        format_internal["duration_decimal"],
    )
    if format_internal["duration_decimal"] is None and timeline["sections"]:
        derived_duration = _decimal(
            str(timeline["coverage_end_seconds"]), "Authored timeline duration"
        )
        format_internal["duration_decimal"] = derived_duration
        format_internal["duration_seconds"] = _json_number(derived_duration)
        format_internal["duration_source_text"] = None
        format_internal["duration_source_kind"] = "authored_timeline_extent"
        format_internal["duration_source_line"] = int(timeline["sections"][-1]["source_line_start"])
        format_internal["total_frames"] = _snap_frame(
            derived_duration, int(format_internal["fps"])
        )

    hold_cues = _extract_hold_cues(records, timeline, int(format_internal["fps"]))
    raw_sha = _sha256_text(raw_prompt)
    contract: dict[str, Any] = {
        "schema": SOURCE_SCHEMA,
        "version": SOURCE_VERSION,
        "authority": "supplied_raw_prompt",
        "raw_prompt": raw_prompt,
        "raw_prompt_chars": len(raw_prompt),
        "raw_prompt_sha256": raw_sha,
        "source_contract_sha256": "",
        "binding": {
            "required_downstream_field": "source_raw_prompt_sha256",
            "required_value": raw_sha,
            "policy": "exact_match",
        },
        "candidates": _extract_candidates(records),
        "format": {
            key: value
            for key, value in format_internal.items()
            if key != "duration_decimal"
        },
        "timeline": timeline,
        "copy": _extract_copy(records, timeline),
        "avoid": _extract_avoid(raw_prompt, records),
        "music": _extract_music(raw_prompt, records),
        "frame_quantization": _frame_quantization(
            boundary_inputs, hold_cues, int(format_internal["fps"])
        ),
        "ready": True,
    }
    identity = dict(contract)
    identity.pop("source_contract_sha256", None)
    contract["source_contract_sha256"] = _sha256_text(_canonical_json(identity))
    _verify_contract(contract)
    return contract


class DiffusionGemmaAdvertisementTreatmentSourceV1:
    """Turn an exact supplied treatment into a typed, hash-bound source envelope."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "raw_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "dynamicPrompts": False,
                        "tooltip": (
                            "Paste the exact supplied advertisement treatment. The text is preserved "
                            "verbatim and remains authoritative downstream."
                        ),
                    },
                )
            }
        }

    RETURN_TYPES = (
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "FLOAT",
        "INT",
        "STRING",
        "INT",
        "BOOLEAN",
    )
    RETURN_NAMES = (
        "source_contract_json",
        "raw_prompt",
        "raw_prompt_sha256",
        "source_contract_sha256",
        "timeline_mode",
        "duration_seconds",
        "fps",
        "aspect_ratio",
        "section_count",
        "ready",
    )
    FUNCTION = "build"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Preserves a supplied advertisement prompt as the exact authority, extracts source-backed "
        "format/timeline/copy/music constraints, and reports deterministic frame quantization."
    )

    def build(self, raw_prompt: Any) -> tuple[Any, ...]:
        contract = build_advertisement_treatment_source_contract(raw_prompt)
        duration = contract["format"]["duration_seconds"]
        return (
            _canonical_json(contract),
            contract["raw_prompt"],
            contract["raw_prompt_sha256"],
            contract["source_contract_sha256"],
            contract["timeline"]["mode"],
            float(duration) if duration is not None else 0.0,
            int(contract["format"]["fps"]),
            str(contract["format"]["aspect_ratio"] or ""),
            int(contract["timeline"]["section_count"]),
            True,
        )


NODE_CLASS_MAPPINGS = {
    "DiffusionGemmaAdvertisementTreatmentSourceV1": DiffusionGemmaAdvertisementTreatmentSourceV1,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DiffusionGemmaAdvertisementTreatmentSourceV1": "DiffusionGemma Advertisement Supplied Treatment Source v1",
}


__all__ = [
    "SOURCE_SCHEMA",
    "SOURCE_VERSION",
    "DEFAULT_ADVERTISEMENT_FPS",
    "DiffusionGemmaAdvertisementTreatmentSourceV1",
    "build_advertisement_treatment_source_contract",
    "parse_advertisement_treatment_source_contract",
    "require_advertisement_treatment_source_binding",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
