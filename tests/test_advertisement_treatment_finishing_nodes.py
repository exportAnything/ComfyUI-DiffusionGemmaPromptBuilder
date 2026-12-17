from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
from unittest import mock

from jsonschema import Draft202012Validator
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import advertising_treatment_finishing_nodes as finishing
import advertising_treatment_nodes as source_nodes
import advertising_treatment_planning_nodes as planning


RAW_PROMPT = """Create a 15-second, 9:16, 24fps fashion advertisement.
THEME:
SOLVÉRA — KAWAII IS POWER
0–5s — KAWAII HOOK
Huge text slams in:
“KAWAII!”
Small Japanese text:
“かわいい、爆発。”
5–10s — BUILD
Text:
“SCALE UP”
Fade text:
“NOW”
10–15s — FINAL HERO
Text:
“SOLVÉRA”
Freeze final frame for 0.2s.
MUSIC:
Graphic fashion pop at 150 BPM.
AVOID:
identity drift, unreadable generated typography.
"""

FINAL_STACK_PROMPT = """Create a 15-second, 9:16, 24fps fashion advertisement.
0–13s — BUILD
Hold the exact campaign heroine.
13–15s — FINAL HERO
Huge white typography:
“KAWAII”
then
“IS POWER”
Then:
“かわいいは、強い。”
“SOLVÉRA”
“OUT NOW”
Freeze final frame for 0.2s.
MUSIC:
Graphic fashion pop at 150 BPM.
"""


def canonical(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def source_contract() -> dict:
    return source_nodes.build_advertisement_treatment_source_contract(RAW_PROMPT)


def treatment_contract(source: dict | None = None) -> dict:
    source = source or source_contract()
    cues = {row["text"]: row for row in source["copy"]["cues"]}
    authored = source["timeline"]["sections"]
    cue_specs = {
        1: [
            (cues["KAWAII!"], "slam", "Bold centered slam."),
            (cues["かわいい、爆発。"], "fade", "Clean Japanese fade."),
        ],
        2: [
            (cues["SCALE UP"], "scale", "Simple scale up."),
            (cues["NOW"], "hold", "Steady graphic hold."),
        ],
    }
    segments = []
    for index, section in enumerate(authored, start=1):
        start = int(section["start_frame"])
        end = int(section["end_frame_exclusive"])
        copy_cues = [
            {
                "source_copy_cue_id": row["cue_id"],
                "text": row["text"],
                "language": "ja" if row["language_candidate"] == "ja" else "en",
                "animation": animation,
                "start_frame": start,
                "end_frame_exclusive": end,
                "style": style,
            }
            for row, animation, style in cue_specs.get(index, [])
        ]
        segments.append(
            {
                "index": index,
                "start_frame": start,
                "end_frame_exclusive": end,
                "title": (
                    "SILENT BREAK — COMPLETE STOP"
                    if index == 3
                    else str(section["title"])
                ),
                "look_id": f"source-look-{index}",
                "visual_action": (
                    "Everything stops on a pure white hard reset."
                    if index == 3
                    else "Perform the exact source-authored campaign action."
                ),
                "camera": "A stabilized dolly push with explicit medium framing.",
                "environment": (
                    "Pure white background with complete silence."
                    if index == 3
                    else "A graphic source-authored fashion campaign environment."
                ),
                "foreground_motion": "Practical wardrobe and prop motion.",
                "background_motion": "Controlled graphic background motion.",
                "boundary_mode": (
                    "project_start" if index == 1 else "hard_cut" if index == 3 else "relay_continuity"
                ),
                "copy_cues": copy_cues,
                "audio_cues": [],
            }
        )
    return {
        "schema": "diffusiongemma.advertisement_treatment",
        "version": 1,
        "source_raw_prompt_sha256": source["raw_prompt_sha256"],
        "source_contract_sha256": source["source_contract_sha256"],
        "campaign": {
            "brand_name": "SOLVÉRA",
            "campaign_name": "KAWAII IS POWER",
            "audience": "Fashion-forward young adults.",
            "objective": "Execute the supplied campaign treatment exactly.",
            "theme": "Cute is power.",
            "style": "Premium graphic anime fashion advertising.",
        },
        "master": {
            "duration_seconds": 15,
            "fps": 24,
            "aspect_ratio": "9:16",
            "total_frames": 360,
        },
        "subject_authorities": [
            {
                "subject_tag": "<Subject 1>",
                "kind": "performer",
                "description": "The same adult campaign performer.",
                "retention": "Preserve face, anatomy, and identity.",
                "authorized_look_changes": True,
                "picture_tags": ["<Picture 1>", "<Picture 2>"],
            },
            {
                "subject_tag": "<Subject 2>",
                "kind": "fashion_collection",
                "description": "The exact campaign fashion collection.",
                "retention": "Preserve the collection design language.",
                "authorized_look_changes": True,
                "picture_tags": ["<Picture 3>"],
            },
        ],
        "asset_prompts": {
            "picture_1": "Primary performer identity authority.",
            "picture_2": "Same performer supplemental identity evidence.",
            "picture_3": "Campaign fashion collection evidence.",
        },
        "segments": segments,
        "soundtrack": {
            "content_mode": "instrumental",
            "genre_style": "Graphic fashion pop.",
            "mood": "Bold and playful.",
            "instrumentation": "Electronic drums and bright synth accents.",
            "bpm": 150,
            "time_signature": "4",
            "language": "instrumental",
            "lyrics": "",
            "arrangement_notes": "Honor the authored edit points.",
            "do_not_sound_like": "Generic nightclub EDM.",
        },
        "finishing": {
            "palette": {
                "background": "#13111A",
                "brand": "#FFFFFF",
                "accent": "#FF4FA3",
            },
            "retain_generated_tail": True,
            "final_hold_frames": 5,
            "unsupported_effects": [],
        },
        "negative_prompt": "identity drift, unreadable generated typography",
        "ready": True,
    }


def final_stack_contract() -> tuple[dict, dict]:
    source = source_nodes.build_advertisement_treatment_source_contract(
        FINAL_STACK_PROMPT
    )
    treatment = treatment_contract()
    treatment["source_raw_prompt_sha256"] = source["raw_prompt_sha256"]
    treatment["source_contract_sha256"] = source["source_contract_sha256"]
    source_cues = {
        row["source_section_id"]: [] for row in source["copy"]["cues"]
    }
    for row in source["copy"]["cues"]:
        source_cues.setdefault(row["source_section_id"], []).append(row)
    segments = []
    for index, section in enumerate(source["timeline"]["sections"], start=1):
        start = int(section["start_frame"])
        end = int(section["end_frame_exclusive"])
        copy_cues = []
        if index == 2:
            copy_cues = [
                {
                    "source_copy_cue_id": row["cue_id"],
                    "text": row["text"],
                    "language": "ja" if row["language_candidate"] == "ja" else "en",
                    "animation": "none",
                    "start_frame": start,
                    "end_frame_exclusive": end,
                    "style": "Exact source-authored final-card line.",
                }
                for row in source_cues.get(section["segment_id"], [])
            ]
        segments.append(
            {
                "index": index,
                "start_frame": start,
                "end_frame_exclusive": end,
                "title": str(section["title"]),
                "look_id": f"stack-look-{index}",
                "visual_action": "Hold the exact source-authored campaign composition.",
                "camera": "A static campaign frame with explicit centered composition.",
                "environment": "A governed graphic fashion campaign background.",
                "foreground_motion": "No foreground obstruction over exact copy.",
                "background_motion": "Controlled graphic background motion.",
                "boundary_mode": "project_start" if index == 1 else "relay_continuity",
                "copy_cues": copy_cues,
                "audio_cues": [],
            }
        )
    treatment["segments"] = segments
    return source, treatment


def plan_contract(treatment: dict) -> dict:
    def clock(frame: int) -> str:
        milliseconds = int(round(frame * 1000.0 / 24.0))
        minutes, remainder = divmod(milliseconds, 60_000)
        seconds, milliseconds = divmod(remainder, 1000)
        return f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"

    shots = []
    for segment in treatment["segments"]:
        timestamp = (
            ""
            if segment["index"] == 1
            else f"At {clock(int(segment['start_frame']))}, "
        )
        shots.append(
            f"[Shot {segment['index']}] {timestamp}{segment['visual_action']} "
            f"{segment['camera']} {segment['environment']}"
        )
    base_prompt = "\n\n".join(
        (
            "subject_definitions:\n<Subject 1>: exact source performer.\n"
            "<Picture 1>: primary identity authority.",
            "summary:\nExecute the exact supplied advertisement treatment.",
            "retention_analysis:\n<Picture 1>: strong_reference - retain performer identity.",
            "detailed_description:\n" + "\n".join(shots),
            "overall_soundscape:\n<Audio 1> is the sole timing authority.",
            "non_diegetic_music:\nUse only the supplied soundtrack.",
        )
    )
    return json.loads(
        planning.AdvertisementTreatmentH3PlannerV1().plan(
            canonical(treatment), base_prompt
        )[0]
    )


def audio(duration: float = 15.0, sample_rate: int = 240) -> dict:
    return {
        "waveform": torch.zeros((1, 2, round(duration * sample_rate))),
        "sample_rate": sample_rate,
    }


def gradient_master(height: int = 160, width: int = 96) -> torch.Tensor:
    values = torch.linspace(0.0, 0.7, 360).view(360, 1, 1, 1)
    return values.expand(360, height, width, 3).clone()


def rehash_source(source: dict) -> dict:
    source = copy.deepcopy(source)
    source["source_contract_sha256"] = ""
    identity = dict(source)
    identity.pop("source_contract_sha256")
    source["source_contract_sha256"] = sha_text(canonical(identity))
    return source


def test_master_assembler_trims_exact_retained_counts_and_locks_audio() -> None:
    treatment = treatment_contract()
    plan = plan_contract(treatment)
    assert [lane["retained_frame_count"] for lane in plan["lanes"]] == [240, 120]
    lane_1 = torch.full((243, 12, 8, 3), 0.2)
    lane_2 = torch.full((124, 12, 8, 3), 0.8)
    output = finishing.TreatmentMasterAssemblerV1().assemble(
        canonical(treatment), canonical(plan), audio(), lane_1, lane_2
    )
    master, locked_audio, report_text, _status, ready = output
    report = json.loads(report_text)
    assert ready is True
    assert master.shape == (360, 12, 8, 3)
    assert torch.allclose(master[:240], torch.full_like(master[:240], 0.2))
    assert torch.allclose(master[240:], torch.full_like(master[240:], 0.8))
    assert locked_audio["sample_rate"] == 240
    assert report["master_audio_alignment"] == {
        "action": "none",
        "delta_samples": 0,
        "expected_samples": 3600,
        "received_samples": 3600,
        "tolerance_samples": 10,
    }
    assert [row["discarded_padding_frame_count"] for row in report["lanes"]] == [3, 4]
    assert report["source_contract_sha256"] == treatment["source_contract_sha256"]
    assert report["treatment_contract_sha256"] == sha_text(canonical(treatment))


def test_master_assembler_pads_subframe_audio_shortfall_without_dtype_or_shape_drift() -> None:
    treatment = treatment_contract()
    plan = plan_contract(treatment)
    lanes = [
        torch.zeros((243, 8, 8, 3)),
        torch.zeros((124, 8, 8, 3)),
    ]
    waveform = torch.arange(660992, dtype=torch.float64).reshape(1, 1, 660992)
    source_audio = {
        "waveform": waveform,
        "sample_rate": 44100,
        "metadata": {"authority": "test"},
    }

    _master, locked_audio, report_text, _status, ready = (
        finishing.TreatmentMasterAssemblerV1().assemble(
            canonical(treatment), canonical(plan), source_audio, *lanes
        )
    )
    report = json.loads(report_text)

    assert ready is True
    assert locked_audio["waveform"].shape == (1, 1, 661500)
    assert locked_audio["waveform"].dtype == waveform.dtype
    assert locked_audio["waveform"].device == waveform.device
    assert torch.equal(locked_audio["waveform"][..., :660992], waveform)
    assert torch.count_nonzero(locked_audio["waveform"][..., 660992:]) == 0
    assert locked_audio["metadata"] == source_audio["metadata"]
    assert report["master_audio_sample_count"] == 661500
    assert report["master_audio_alignment"] == {
        "action": "pad_tail_silence",
        "delta_samples": -508,
        "expected_samples": 661500,
        "received_samples": 660992,
        "tolerance_samples": 1838,
    }


def test_master_assembler_trims_subframe_audio_overrun_without_dtype_or_shape_drift() -> None:
    treatment = treatment_contract()
    plan = plan_contract(treatment)
    lanes = [
        torch.zeros((243, 8, 8, 3)),
        torch.zeros((124, 8, 8, 3)),
    ]
    waveform = torch.arange(2 * 3 * 3609, dtype=torch.float64).reshape(2, 3, 3609)
    source_audio = {"waveform": waveform, "sample_rate": 240}

    _master, locked_audio, report_text, _status, ready = (
        finishing.TreatmentMasterAssemblerV1().assemble(
            canonical(treatment), canonical(plan), source_audio, *lanes
        )
    )
    report = json.loads(report_text)

    assert ready is True
    assert locked_audio["waveform"].shape == (2, 3, 3600)
    assert locked_audio["waveform"].dtype == waveform.dtype
    assert locked_audio["waveform"].device == waveform.device
    assert torch.equal(locked_audio["waveform"], waveform[..., :3600])
    assert report["master_audio_sample_count"] == 3600
    assert report["master_audio_alignment"] == {
        "action": "trim_tail",
        "delta_samples": 9,
        "expected_samples": 3600,
        "received_samples": 3609,
        "tolerance_samples": 10,
    }


def test_master_assembler_rejects_audio_difference_larger_than_one_frame() -> None:
    treatment = treatment_contract()
    plan = plan_contract(treatment)
    lanes = [
        torch.zeros((243, 8, 8, 3)),
        torch.zeros((124, 8, 8, 3)),
    ]
    too_short = {
        "waveform": torch.zeros((1, 2, 3589)),
        "sample_rate": 240,
    }
    with pytest.raises(ValueError, match="one-frame tolerance of 10 samples"):
        finishing.TreatmentMasterAssemblerV1().assemble(
            canonical(treatment), canonical(plan), too_short, *lanes
        )


def test_master_assembler_fails_closed_on_hash_drift() -> None:
    treatment = treatment_contract()
    plan = plan_contract(treatment)
    lanes = [
        torch.zeros((243, 8, 8, 3)),
        torch.zeros((124, 8, 8, 3)),
    ]
    changed = copy.deepcopy(treatment)
    changed["campaign"]["theme"] = "Tampered after planning."
    with pytest.raises(ValueError, match="different treatment"):
        finishing.TreatmentMasterAssemblerV1().assemble(
            canonical(changed), canonical(plan), audio(), *lanes
        )


def test_finisher_renders_exact_english_and_japanese_with_core_animations_and_freeze() -> None:
    source = source_contract()
    treatment = treatment_contract(source)
    master = gradient_master()
    finished, report_text, _status, ready = (
        finishing.AdvertisementTreatmentTimedGraphicsFinisherV1().finish(
            master, canonical(source), canonical(treatment)
        )
    )
    report = json.loads(report_text)
    assert ready is True
    assert finished.shape == master.shape
    assert [row["text"] for row in report["cues"]] == [
        "KAWAII!",
        "かわいい、爆発。",
        "SCALE UP",
        "NOW",
    ]
    assert [row["effective_animation"] for row in report["cues"]] == [
        "slam",
        "fade",
        "scale",
        "hold",
    ]
    assert [row["placement"] for row in report["cues"][:2]] == ["top", "center"]
    assert all(row["rendered_frame_hashes"] for row in report["cues"])
    assert report["final_freeze"]["frame_count"] == 5
    assert report["final_freeze"]["source_frame_index"] == 359
    for index in range(355, 360):
        assert torch.equal(finished[index], finished[359])
    assert torch.equal(finished[359], master[359])
    assert report["hero_tail_replaced"] is False
    assert report["duration_preserved"] is True
    assert report["dimensions_preserved"] is True
    assert report["unsupported_effects"] == []
    identity = dict(report)
    supplied_hash = identity.pop("report_sha256")
    assert supplied_hash == sha_text(canonical(identity))


def test_finisher_stacks_five_simultaneous_final_card_lines_deterministically() -> None:
    source, treatment = final_stack_contract()
    master = gradient_master()
    first = finishing.AdvertisementTreatmentTimedGraphicsFinisherV1().finish(
        master, canonical(source), canonical(treatment)
    )
    second = finishing.AdvertisementTreatmentTimedGraphicsFinisherV1().finish(
        master, canonical(source), canonical(treatment)
    )
    finished, report_text, _status, ready = first
    repeated, repeated_report_text, _repeated_status, repeated_ready = second
    report = json.loads(report_text)
    final_rows = [row for row in report["cues"] if row["start_frame"] == 312]

    assert ready is True
    assert repeated_ready is True
    assert torch.equal(finished, repeated)
    assert report_text == repeated_report_text
    assert [row["text"] for row in final_rows] == [
        "KAWAII",
        "IS POWER",
        "かわいいは、強い。",
        "SOLVÉRA",
        "OUT NOW",
    ]
    boxes = [tuple(row["maximum_pixel_box"]) for row in final_rows]
    assert [box[1] for box in boxes] == sorted(box[1] for box in boxes)
    for index, box in enumerate(boxes):
        assert not any(
            finishing._boxes_intersect(box, other) for other in boxes[index + 1 :]
        )
    safe = tuple(report["safe_area"]["pixel_box"])
    assert all(
        safe[0] <= box[0] < box[2] <= safe[2]
        and safe[1] <= box[1] < box[3] <= safe[3]
        for box in boxes
    )
    brand_safe = tuple(
        next(
            row["pixel_box"]
            for row in report["reserved_regions"]
            if row["id"] == "brand_logo_safe"
        )
    )
    assert all(not finishing._boxes_intersect(box, brand_safe) for box in boxes)


def test_finisher_stack_still_fails_for_a_full_width_interior_plate_blocker() -> None:
    source, treatment = final_stack_contract()
    master = gradient_master()
    plate = torch.zeros((1, 160, 96, 3))
    alpha = torch.zeros((1, 160, 96))
    alpha[:, 62:98, :] = 1.0
    with pytest.raises(ValueError, match="governed safe region"):
        finishing.AdvertisementTreatmentTimedGraphicsFinisherV1().finish(
            master,
            canonical(source),
            canonical(treatment),
            graphic_plate=plate,
            graphic_plate_alpha=alpha,
        )


def test_only_authored_unimplemented_effects_are_reported() -> None:
    source = source_contract()
    treatment = treatment_contract(source)
    treatment["finishing"]["unsupported_effects"] = list(finishing.UNSUPPORTED_EFFECTS)
    for segment in treatment["segments"]:
        segment["copy_cues"] = []
    _finished, report_text, _status, ready = (
        finishing.AdvertisementTreatmentTimedGraphicsFinisherV1().finish(
            gradient_master(height=48, width=32),
            canonical(source),
            canonical(treatment),
        )
    )
    assert ready is True
    assert json.loads(report_text)["unsupported_effects"] == list(
        finishing.UNSUPPORTED_EFFECTS
    )


def test_optional_rgba_graphic_plate_is_composited_and_reserved_from_copy() -> None:
    source = source_contract()
    treatment = treatment_contract(source)
    for segment in treatment["segments"]:
        segment["copy_cues"] = []
    master = gradient_master(height=48, width=32)
    plate = torch.ones((1, 48, 32, 3))
    alpha = torch.zeros((1, 48, 32))
    alpha[:, 38:44, 24:30] = 1.0
    finished, report_text, _status, ready = (
        finishing.AdvertisementTreatmentTimedGraphicsFinisherV1().finish(
            master,
            canonical(source),
            canonical(treatment),
            graphic_plate=plate,
            graphic_plate_alpha=alpha,
        )
    )
    report = json.loads(report_text)
    assert ready is True
    assert report["graphic_plate"]["alpha_pixel_box"] == [24, 38, 30, 44]
    assert "supplied_graphic_plate" in [row["id"] for row in report["reserved_regions"]]
    assert torch.all(finished[0, 38:44, 24:30] == 1.0)


def test_missing_japanese_glyph_coverage_fails_closed() -> None:
    source = source_contract()
    treatment = treatment_contract(source)
    arial = Path("C:/Windows/Fonts/arial.ttf")
    if not arial.is_file():
        pytest.skip("Arial fixture is unavailable on this host")
    with mock.patch.object(finishing, "_font_candidates", return_value=(arial,)):
        with pytest.raises(ValueError, match="missing exact-copy glyphs"):
            finishing.AdvertisementTreatmentTimedGraphicsFinisherV1().finish(
                gradient_master(), canonical(source), canonical(treatment)
            )


def test_exact_copy_that_cannot_fit_fails_closed() -> None:
    source = source_contract()
    treatment = treatment_contract(source)
    cue = next(row for row in source["copy"]["cues"] if row["text"] == "KAWAII!")
    long_copy = "W" * 300
    cue["text"] = long_copy
    cue["source_text"] = f"“{long_copy}”"
    cue["source_context"] = cue["source_text"]
    source = rehash_source(source)
    treatment["source_contract_sha256"] = source["source_contract_sha256"]
    target = treatment["segments"][0]["copy_cues"][0]
    target["text"] = long_copy
    with pytest.raises(ValueError, match="cannot fit"):
        finishing.AdvertisementTreatmentTimedGraphicsFinisherV1().finish(
            torch.zeros((360, 40, 24, 3)), canonical(source), canonical(treatment)
        )


def test_schema_and_comfy_surfaces_are_strict_and_widget_free() -> None:
    schema = json.loads(
        (ROOT / "schemas" / "advertisement_treatment_finish_v1.schema.json").read_text(
            encoding="utf-8"
        )
    )
    Draft202012Validator.check_schema(schema)
    source = source_contract()
    treatment = treatment_contract(source)
    _images, report_text, _status, _ready = (
        finishing.AdvertisementTreatmentTimedGraphicsFinisherV1().finish(
            gradient_master(), canonical(source), canonical(treatment)
        )
    )
    assert list(Draft202012Validator(schema).iter_errors(json.loads(report_text))) == []
    required = finishing.AdvertisementTreatmentTimedGraphicsFinisherV1.INPUT_TYPES()[
        "required"
    ]
    assert tuple(required) == ("master_images", "source_contract_json", "treatment_json")
    assert "font" not in required
    assert "color" not in required
    assert finishing.NODE_CLASS_MAPPINGS[
        "DiffusionGemmaTreatmentMasterAssemblerV1"
    ] is finishing.TreatmentMasterAssemblerV1
    assert finishing.NODE_CLASS_MAPPINGS[
        "DiffusionGemmaAdvertisementTreatmentTimedGraphicsFinisherV1"
    ] is finishing.AdvertisementTreatmentTimedGraphicsFinisherV1
