from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile

import pytest
import torch
from jsonschema import Draft202012Validator

import advertising_treatment_planning_nodes as planning


ROOT = Path(__file__).resolve().parents[1]
PLAN_SCHEMA_PATH = (
    ROOT / "schemas" / "advertisement_treatment_h3_plan_v1.schema.json"
)
RELAY_SCHEMA_PATH = (
    ROOT / "schemas" / "advertisement_treatment_relay_artifact_v1.schema.json"
)


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _clock(frame: int) -> str:
    milliseconds = int(round(frame * 1000.0 / 24.0))
    minutes, remainder = divmod(milliseconds, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def _treatment(
    boundaries: list[int],
    modes: list[str] | None = None,
    *,
    solvera_reset_segment: int | None = None,
) -> dict:
    assert boundaries[0] == 0
    assert len(boundaries) >= 2
    segment_count = len(boundaries) - 1
    if modes is None:
        modes = ["project_start", *(["relay_continuity"] * (segment_count - 1))]
    assert len(modes) == segment_count
    total_frames = boundaries[-1]
    segments = []
    for offset, (start, end, mode) in enumerate(
        zip(boundaries, boundaries[1:], modes),
        start=1,
    ):
        reset = offset == solvera_reset_segment
        segments.append(
            {
                "index": offset,
                "start_frame": start,
                "end_frame_exclusive": end,
                "title": "SILENT BREAK — COMPLETE STOP" if reset else f"Authored beat {offset}",
                "look_id": "silent-white-reset" if reset else f"look-{offset}",
                "visual_action": (
                    "Everything stops on the declared silent white hard reset."
                    if reset
                    else f"Perform the exact source-authored action for beat {offset}."
                ),
                "camera": (
                    "Locked camera on a pure white field."
                    if reset
                    else f"Authored stabilized camera treatment {offset}."
                ),
                "environment": (
                    "Pure white background with full silence."
                    if reset
                    else f"Source-authored campaign environment {offset}."
                ),
                "foreground_motion": "No motion." if reset else "Authored foreground motion.",
                "background_motion": "No motion." if reset else "Authored background motion.",
                "boundary_mode": mode,
                "copy_cues": [],
                "audio_cues": [],
            }
        )
    return {
        "schema": "diffusiongemma.advertisement_treatment",
        "version": 1,
        "source_raw_prompt_sha256": "a" * 64,
        "source_contract_sha256": "b" * 64,
        "campaign": {
            "brand_name": "SOLVÉRA",
            "campaign_name": "Cute Is Bold",
            "audience": "Fashion-forward young adults.",
            "objective": "Deliver the exact supplied treatment without rewriting it.",
            "theme": "Cute is bold.",
            "style": "Graphic fashion campaign with source-authored transitions.",
        },
        "master": {
            "duration_seconds": total_frames / 24.0,
            "fps": 24,
            "aspect_ratio": "9:16",
            "total_frames": total_frames,
        },
        "subject_authorities": [
            {
                "subject_tag": "<Subject 1>",
                "kind": "performer",
                "description": "The same source-authorized campaign performer.",
                "retention": "Keep performer identity stable across authorized looks.",
                "authorized_look_changes": True,
                "picture_tags": ["<Picture 1>", "<Picture 2>"],
            },
            {
                "subject_tag": "<Subject 2>",
                "kind": "fashion_collection",
                "description": "The source-authorized fashion collection.",
                "retention": "Keep the collection design language stable.",
                "authorized_look_changes": True,
                "picture_tags": ["<Picture 3>"],
            },
        ],
        "asset_prompts": {
            "picture_1": "Primary performer identity authority.",
            "picture_2": "Same-performer multi-look identity evidence.",
            "picture_3": "Campaign fashion collection evidence.",
        },
        "segments": segments,
        "soundtrack": {
            "content_mode": "instrumental",
            "genre_style": "Punchy source-authored fashion pop.",
            "mood": "Bold, playful, and precise.",
            "instrumentation": "Electronic drums, synth bass, and edit accents.",
            "bpm": 150,
            "time_signature": "4",
            "language": "instrumental",
            "lyrics": "",
            "arrangement_notes": "Honor all source-authored stops and returns.",
            "do_not_sound_like": "Generic nightclub EDM.",
        },
        "finishing": {
            "palette": {
                "background": "#FF4FA3",
                "brand": "#FFFFFF",
                "accent": "#2C7BFF",
            },
            "retain_generated_tail": True,
            "final_hold_frames": 0,
            "unsupported_effects": [],
        },
        "negative_prompt": "identity drift, dropped beats, duplicated beats, timing drift",
        "ready": True,
    }


def _base_h3_prompt(treatment: dict) -> str:
    shots = []
    for segment in treatment["segments"]:
        index = int(segment["index"])
        timestamp = "" if index == 1 else f"At {_clock(int(segment['start_frame']))}, "
        shots.append(
            f"[Shot {index}] {timestamp}source segment token {index}; "
            f"{segment['visual_action']} {segment['camera']} {segment['environment']}"
        )
    return "\n\n".join(
        (
            "subject_definitions:\n<Subject 1>: the exact supplied performer.\n"
            "<Picture 1>: primary performer identity authority.",
            "summary:\nExecute the exact source-bound advertisement treatment.",
            "retention_analysis:\n<Picture 1>: strong_reference - retain performer identity.",
            "detailed_description:\n" + "\n".join(shots),
            "overall_soundscape:\n<Audio 1> is the sole timing authority.",
            "non_diegetic_music:\nUse only the supplied soundtrack.",
        )
    )


def _plan(treatment: dict, prompt: str | None = None) -> tuple[dict, tuple]:
    rendered_treatment = _canonical_json(treatment)
    output = planning.AdvertisementTreatmentH3PlannerV1().plan(
        rendered_treatment,
        prompt if prompt is not None else _base_h3_prompt(treatment),
    )
    return json.loads(output[0]), output


def _assert_hashes(plan: dict, treatment: dict, prompt: str) -> None:
    assert plan["source_raw_prompt_sha256"] == treatment["source_raw_prompt_sha256"]
    assert plan["source_contract_sha256"] == treatment["source_contract_sha256"]
    assert plan["treatment_contract_sha256"] == _sha(_canonical_json(treatment))
    assert plan["base_h3_prompt_sha256"] == _sha(prompt.strip())
    plan_without_hash = dict(plan)
    asserted_hash = plan_without_hash.pop("plan_sha256")
    assert asserted_hash == _sha(_canonical_json(plan_without_hash))


def test_comfy_interface_exposes_four_h3_compatible_lane_groups() -> None:
    node = planning.AdvertisementTreatmentH3PlannerV1
    assert tuple(node.INPUT_TYPES()["required"]) == ("treatment_json", "base_h3_prompt")
    assert node.RETURN_NAMES[:4] == (
        "treatment_h3_plan_json",
        "status",
        "ready",
        "generation_lane_count",
    )
    for index in range(1, 5):
        offset = 4 + (index - 1) * 5
        assert node.RETURN_NAMES[offset : offset + 5] == (
            f"lane_{index}_prompt",
            f"lane_{index}_start",
            f"lane_{index}_duration",
            f"lane_{index}_frames",
            f"lane_{index}_ready",
        )
        assert node.RETURN_TYPES[offset : offset + 5] == (
            "STRING",
            "FLOAT",
            "FLOAT",
            "INT",
            "BOOLEAN",
        )
    artifact = planning.AdvertisementTreatmentRelayArtifactV1
    gate = planning.AdvertisementTreatmentRelayGateV1
    assert tuple(artifact.INPUT_TYPES()["required"]) == (
        "lane_images",
        "treatment_h3_plan_json",
        "treatment_json",
        "completed_lane_index",
        "next_lane_index",
        "max_megapixels",
    )
    assert artifact.RETURN_NAMES == (
        "relay_artifact_json",
        "artifact_id",
        "status",
        "ready",
    )
    assert tuple(gate.INPUT_TYPES()["required"]) == (
        "relay_artifact_json",
        "treatment_h3_plan_json",
        "treatment_json",
        "lane_index",
        "enabled",
    )
    assert gate.RETURN_NAMES == (
        "relay_reference",
        "relay_picture_tag",
        "status",
        "ready",
    )


def test_true_fifteen_second_treatment_remains_one_native_h3_pass() -> None:
    treatment = _treatment([0, 120, 240, 360])
    prompt = _base_h3_prompt(treatment)
    plan, output = _plan(treatment, prompt)

    assert output[2:4] == (True, 1)
    assert output[5:9] == (0.0, 15.0, 362, True)
    assert output[9:14] == ("", 0.0, 0.0, 0, False)
    assert plan["boundary_selection"]["selected_boundary_frames"] == [0, 360]
    assert plan["boundary_selection"]["selected_boundary_modes"] == ["project_start"]
    assert plan["effective_generation_lane_count"] == 1
    assert plan["lanes"][0]["source_segment_indices"] == [1, 2, 3]
    assert plan["lanes"][0]["retained_frame_count"] == 360
    assert plan["lanes"][0]["generated_h3_frames"] == 362
    assert "<Picture 4>" not in plan["lanes"][0]["prompt"]
    _assert_hashes(plan, treatment, prompt)


def test_solvera_silent_white_reset_prefers_exact_ten_plus_five_second_passes() -> None:
    boundaries = [0, 24, 53, 79, 106, 134, 163, 187, 216, 240, 269, 312, 360]
    modes = ["project_start", *(["relay_continuity"] * 8), "hard_cut", "relay_continuity", "relay_continuity"]
    treatment = _treatment(
        boundaries,
        modes,
        solvera_reset_segment=10,
    )
    treatment["segments"][8]["visual_action"] += (
        " At 9.9s, EVERYTHING suddenly stops inside this still-active beat."
    )
    plan, output = _plan(treatment)

    assert output[2:4] == (True, 2)
    assert output[5:9] == (0.0, 10.0, 243, True)
    assert output[10:14] == (10.0, 5.0, 124, True)
    assert plan["boundary_selection"]["selected_boundary_frames"] == [0, 240, 360]
    assert plan["boundary_selection"]["selected_boundary_modes"] == [
        "project_start",
        "hard_cut",
    ]
    assert plan["boundary_selection"]["preferred_hard_reset_selected"] is True
    assert plan["lanes"][0]["source_segment_indices"] == list(range(1, 10))
    assert plan["lanes"][1]["source_segment_indices"] == [10, 11, 12]
    assert plan["lanes"][0]["outgoing_boundary_mode"] == "hard_cut"
    assert plan["lanes"][1]["incoming_boundary_mode"] == "hard_cut"
    assert plan["lanes"][1]["relay_required"] is False
    assert "<Picture 4>" not in plan["lanes"][0]["prompt"]
    assert "<Picture 4>" not in plan["lanes"][1]["prompt"]
    assert "Match its opening composition" not in plan["lanes"][1]["prompt"]
    assert "Do not continuity-match the preceding lane" in plan["lanes"][1]["prompt"]
    flattened = [
        index
        for lane in plan["lanes"]
        for index in lane["source_segment_indices"]
    ]
    assert flattened == list(range(1, 13))


@pytest.mark.parametrize(
    ("mode", "opening_phrase", "exit_phrase"),
    (
        (
            "relay_continuity",
            "Relay-continuity opening",
            "Relay-continuity exit",
        ),
        (
            "practical_transition",
            "Practical-transition opening",
            "Practical-transition exit",
        ),
    ),
)
def test_relay_modes_inject_picture_four_only_into_incoming_lane(
    mode: str,
    opening_phrase: str,
    exit_phrase: str,
) -> None:
    treatment = _treatment([0, 240, 480], ["project_start", mode])
    plan, _output = _plan(treatment)
    first, second = plan["lanes"]

    assert first["outgoing_boundary_mode"] == mode
    assert second["incoming_boundary_mode"] == mode
    assert first["relay_required"] is False
    assert second["relay_required"] is True
    assert "<Picture 4>" not in first["prompt"]
    assert "<Picture 4>" not in first["reference_picture_tags"]
    assert exit_phrase in first["prompt"]
    assert "<Picture 4>" in second["prompt"]
    assert "<Picture 4>" in second["reference_picture_tags"]
    assert opening_phrase in second["prompt"]
    assert "<Subject 2>" not in second["prompt"]


def test_plan_validates_against_strict_schema_and_maps_each_segment_hash() -> None:
    treatment = _treatment(
        [0, 180, 360, 540, 720],
        [
            "project_start",
            "relay_continuity",
            "practical_transition",
            "hard_cut",
        ],
    )
    prompt = _base_h3_prompt(treatment)
    plan, _output = _plan(treatment, prompt)
    schema = json.loads(PLAN_SCHEMA_PATH.read_text(encoding="utf-8"))

    assert list(Draft202012Validator(schema).iter_errors(plan)) == []
    mapped = [mapping for lane in plan["lanes"] for mapping in lane["segments"]]
    assert [mapping["index"] for mapping in mapped] == [1, 2, 3, 4]
    for mapping, segment in zip(mapped, treatment["segments"]):
        assert mapping["start_frame"] == segment["start_frame"]
        assert mapping["end_frame_exclusive"] == segment["end_frame_exclusive"]
        assert mapping["treatment_segment_sha256"] == _sha(_canonical_json(segment))
    assert plan["boundary_selection"]["retimed_source_segments"] is False
    assert plan["boundary_selection"]["dropped_source_segments"] is False
    assert plan["boundary_selection"]["duplicated_source_segments"] is False
    _assert_hashes(plan, treatment, prompt)


def test_no_legal_authored_boundary_fails_instead_of_retiming() -> None:
    treatment = _treatment([0, 96, 384, 480])
    with pytest.raises(ValueError, match="No authored treatment-boundary plan") as exc_info:
        _plan(treatment)
    assert "No treatment segment was retimed" in str(exc_info.value)


def test_gap_and_native_timestamp_drift_are_rejected() -> None:
    treatment = _treatment([0, 240, 480])
    gapped = copy.deepcopy(treatment)
    gapped["segments"][1]["start_frame"] = 241
    with pytest.raises(ValueError, match="exact contiguous coverage requires 240"):
        _plan(gapped)

    prompt = _base_h3_prompt(treatment).replace("At 00:10.000", "At 00:09.000")
    with pytest.raises(ValueError, match="retiming is prohibited"):
        _plan(treatment, prompt)


def test_rejects_duplicate_json_keys_and_pre_authored_picture_four() -> None:
    treatment = _treatment([0, 360])
    rendered = _canonical_json(treatment)
    duplicate = rendered[:-1] + ',"ready":true}'
    with pytest.raises(ValueError, match="duplicate key 'ready'"):
        planning.AdvertisementTreatmentH3PlannerV1().plan(
            duplicate,
            _base_h3_prompt(treatment),
        )

    prompt = _base_h3_prompt(treatment).replace(
        "<Picture 1>: primary performer identity authority.",
        "<Picture 1>: primary performer identity authority.\n<Picture 4>: forbidden pre-authored relay.",
    )
    with pytest.raises(ValueError, match="must not pre-author Picture 4"):
        _plan(treatment, prompt)


@pytest.mark.parametrize("mode", ("relay_continuity", "practical_transition"))
def test_treatment_relay_artifact_and_gate_bind_every_contract_hash(mode: str) -> None:
    treatment = _treatment([0, 240, 480], ["project_start", mode])
    treatment_json = _canonical_json(treatment)
    plan, output = _plan(treatment)
    retained = int(plan["lanes"][0]["retained_frame_count"])
    images = torch.zeros((retained + 2, 8, 8, 3), dtype=torch.float32)
    images[retained - 1] = 0.375
    images[-1] = 0.875
    artifact = planning.AdvertisementTreatmentRelayArtifactV1()
    gate = planning.AdvertisementTreatmentRelayGateV1()

    with tempfile.TemporaryDirectory() as temporary:
        persisted = artifact.persist(
            images,
            output[0],
            treatment_json,
            1,
            2,
            artifact_root=temporary,
        )
        manifest = json.loads(persisted[0])
        schema = json.loads(RELAY_SCHEMA_PATH.read_text(encoding="utf-8"))
        assert list(Draft202012Validator(schema).iter_errors(manifest)) == []
        assert manifest["source_raw_prompt_sha256"] == plan["source_raw_prompt_sha256"]
        assert manifest["source_contract_sha256"] == plan["source_contract_sha256"]
        assert manifest["treatment_contract_sha256"] == plan["treatment_contract_sha256"]
        assert manifest["treatment_h3_plan_sha256"] == plan["plan_sha256"]
        assert manifest["incoming_boundary_mode"] == mode
        assert manifest["source_retained_frame_index"] == retained - 1
        assert Path(temporary, manifest["filename"]).is_file()
        assert gate.check_lazy_status(None, output[0], treatment_json, 2) == [
            "relay_artifact_json"
        ]
        assert gate.check_lazy_status(persisted[0], output[0], treatment_json, 2) == []
        loaded = gate.load(
            persisted[0],
            output[0],
            treatment_json,
            2,
            artifact_root=temporary,
        )
        assert torch.equal(loaded[0], images[retained - 1 : retained])
        assert loaded[1] == "<Picture 4>"
        assert loaded[3] is True

        for field in (
            "source_raw_prompt_sha256",
            "source_contract_sha256",
            "treatment_contract_sha256",
            "treatment_h3_plan_sha256",
        ):
            stale = dict(manifest)
            stale[field] = "c" * 64
            with pytest.raises(ValueError, match=rf"{field} binding mismatch"):
                gate.load(
                    _canonical_json(stale),
                    output[0],
                    treatment_json,
                    2,
                    artifact_root=temporary,
                )

        changed_treatment = copy.deepcopy(treatment)
        changed_treatment["campaign"]["objective"] += " Changed after planning."
        with pytest.raises(ValueError, match="canonical treatment"):
            gate.load(
                persisted[0],
                output[0],
                _canonical_json(changed_treatment),
                2,
                artifact_root=temporary,
            )


def test_hard_cut_creates_no_artifact_and_gate_never_parses_or_emits_picture_four() -> None:
    treatment = _treatment([0, 240, 480], ["project_start", "hard_cut"])
    treatment_json = _canonical_json(treatment)
    plan, output = _plan(treatment)
    images = torch.zeros((243, 8, 8, 3), dtype=torch.float32)
    artifact = planning.AdvertisementTreatmentRelayArtifactV1()
    gate = planning.AdvertisementTreatmentRelayGateV1()

    with tempfile.TemporaryDirectory() as temporary:
        persisted = artifact.persist(
            images,
            output[0],
            treatment_json,
            1,
            2,
            artifact_root=temporary,
        )
        assert persisted[0:2] == ("", "")
        assert persisted[3] is True
        assert list(Path(temporary).iterdir()) == []
        assert gate.check_lazy_status(None, output[0], treatment_json, 2) == []
        loaded = gate.load(
            '{"schema":"diffusiongemma.advertisement_relay_artifact"}',
            output[0],
            treatment_json,
            2,
            artifact_root=temporary,
        )
        assert loaded[0] is None
        assert loaded[1] == ""
        assert "hard cut" in loaded[2]
        assert loaded[3] is True
        assert plan["lanes"][1]["incoming_boundary_mode"] == "hard_cut"
        assert plan["lanes"][1]["relay_required"] is False


def test_treatment_relay_gate_rejects_old_product_advertisement_plan() -> None:
    treatment = _treatment([0, 240, 480])
    old_product_plan = _canonical_json(
        {
            "schema": "diffusiongemma.advertisement_h3_plan",
            "version": 1,
            "ready": True,
        }
    )
    with pytest.raises(ValueError, match="schema validation"):
        planning.AdvertisementTreatmentRelayGateV1().load(
            "",
            old_product_plan,
            _canonical_json(treatment),
            2,
        )
