#!/usr/bin/env python3
"""Build the prompt-authoritative Advertisement Treatment v1 sibling workflow.

The migration intentionally starts from the proven Advertisement v2 H3 and
MiniMax Music 3 implementation, then removes its fixed product campaign,
Director/CoT, project-master, end-card, and cutdown contracts.  The resulting
workflow is a new UUID whose only creative authority is an immutable supplied
treatment.  The source workflow is never written.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable


WORKFLOW_UUID = "b14d9e39-1728-4c1f-8e5f-d322bad70396"
LANE_SUBGRAPH_UUID = "783b3408-0364-4d9c-89af-daf85044ddf1"
SOURCE_LANE_SUBGRAPH_UUID = "87de84a2-fc24-4ce0-8ae3-39b034e77f43"
MARKER = "diffusiongemma.advertisement_treatment_workflow"
VERSION = 1

REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = (
    REPOSITORY
    / "examples"
    / "17_minimax_h3_ref2va_advertisement_music3_v2_organized.json"
)
DEFAULT_PRESET = REPOSITORY / "examples" / "presets" / "solvera_cute_is_bold_15s.txt"
DEFAULT_OUTPUT = (
    REPOSITORY
    / "examples"
    / "18_minimax_h3_ref2va_supplied_treatment_music3_v1_organized.json"
)

FORBIDDEN_NODE_TYPES = frozenset(
    {
        "DiffusionGemmaAdvertisementCampaignContract",
        "DiffusionGemmaAdvertisementReferenceContract",
        "DiffusionGemmaAdvertisementReferenceAssetPrep",
        "DiffusionGemmaAdvertisementMasterContract",
        "DiffusionGemmaAdvertisementMasterContractV2",
        "DiffusionGemmaAdvertisementPlanningDefaults",
        "DiffusionGemmaAdvertisementPlanningDefaultsV2",
        "DiffusionGemmaAdvertisementMultiShotPlanner",
        "DiffusionGemmaAdvertisementMultiShotPlannerV2",
        "DiffusionGemmaAdvertisementEndCardRenderer",
        "DiffusionGemmaAdvertisementEndCardRendererV2",
        "DiffusionGemmaAdvertisementMasterFinisher",
        "DiffusionGemmaAdvertisementCutdownRenderer",
        "DiffusionGemmaAdvertisementArtDirectionRequestV2",
        "DiffusionGemmaAdvertisementArtDirectionCompilerV2",
        "DiffusionGemmaAdvertisementDirectorPacketRepair",
        "DiffusionGemmaProjectMasterContract",
        "DiffusionGemmaCoTGenerator",
        "DiffusionGemmaJSONSplitter",
        "DiffusionGemmaBranchGenerationGate",
        "DiffusionGemmaH3ReferenceContext",
    }
)


class WorkflowError(RuntimeError):
    pass


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(str(value).encode("utf-8"))


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"


def _node(workflow: dict[str, Any], node_id: int) -> dict[str, Any]:
    matches = [
        node
        for node in workflow.get("nodes", [])
        if int(node.get("id", -1)) == int(node_id)
    ]
    if len(matches) != 1:
        raise WorkflowError(f"Expected one top-level node {node_id}; found {len(matches)}.")
    return matches[0]


def _input(node: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [item for item in node.get("inputs", []) if item.get("name") == name]
    if len(matches) != 1:
        raise WorkflowError(
            f"Expected one input {node.get('id')}:{name}; found {len(matches)}."
        )
    return matches[0]


def _output(node: dict[str, Any], slot: int) -> dict[str, Any]:
    try:
        return node["outputs"][int(slot)]
    except (KeyError, IndexError) as exc:
        raise WorkflowError(f"Node {node.get('id')} has no output slot {slot}.") from exc


def _properties(source: dict[str, Any], class_type: str, api_id: str) -> dict[str, Any]:
    properties = copy.deepcopy(source.get("properties", {}))
    properties["Node name for S&R"] = class_type
    properties["diffusiongemma_api_node_id"] = api_id
    return properties


def _port(name: str, port_type: str, *, optional: bool = False) -> dict[str, Any]:
    value: dict[str, Any] = {"name": name, "type": port_type, "link": None}
    if optional:
        value["shape"] = 7
    return value


def _out(name: str, port_type: str) -> dict[str, Any]:
    return {"name": name, "type": port_type, "links": []}


def _new_node(
    template: dict[str, Any],
    *,
    node_id: int,
    class_type: str,
    title: str,
    pos: list[float],
    size: list[float],
    inputs: Iterable[dict[str, Any]],
    outputs: Iterable[dict[str, Any]],
    widgets: list[Any],
    api_id: str,
    color: str | None = None,
    bgcolor: str | None = None,
) -> dict[str, Any]:
    node: dict[str, Any] = {
        "id": node_id,
        "type": class_type,
        "pos": pos,
        "size": size,
        "flags": {},
        "order": 0,
        "mode": 0,
        "inputs": list(inputs),
        "outputs": list(outputs),
        "title": title,
        "properties": _properties(template, class_type, api_id),
        "widgets_values": widgets,
    }
    if color is not None:
        node["color"] = color
    if bgcolor is not None:
        node["bgcolor"] = bgcolor
    return node


def _clear_topology(workflow: dict[str, Any]) -> None:
    workflow["links"] = []
    workflow["last_link_id"] = 0
    for node in workflow.get("nodes", []):
        for item in node.get("inputs", []):
            item["link"] = None
        for item in node.get("outputs", []):
            item["links"] = []


def _connect(
    workflow: dict[str, Any],
    origin_id: int,
    origin_slot: int,
    target_id: int,
    input_name: str,
) -> int:
    origin = _node(workflow, origin_id)
    target = _node(workflow, target_id)
    target_input = _input(target, input_name)
    if target_input.get("link") is not None:
        raise WorkflowError(f"Input {target_id}:{input_name} is already connected.")
    target_slot = next(
        index for index, item in enumerate(target.get("inputs", [])) if item is target_input
    )
    source = _output(origin, origin_slot)
    source_type = str(source.get("type", "*"))
    target_type = str(target_input.get("type", "*"))
    if source_type != "*" and target_type != "*" and source_type != target_type:
        raise WorkflowError(
            f"Cannot connect {origin_id}:{origin_slot} {source_type} to "
            f"{target_id}:{input_name} {target_type}."
        )
    link_id = int(workflow.get("last_link_id", 0)) + 1
    workflow["last_link_id"] = link_id
    workflow["links"].append(
        [link_id, origin_id, origin_slot, target_id, target_slot, source_type]
    )
    target_input["link"] = link_id
    source.setdefault("links", []).append(link_id)
    return link_id


def _treatment_source_node(template: dict[str, Any], raw_prompt: str) -> dict[str, Any]:
    return _new_node(
        template,
        node_id=143,
        class_type="DiffusionGemmaAdvertisementTreatmentSourceV1",
        title="1. SUPPLIED TREATMENT — exact prompt is the immutable authority",
        pos=[80.0, -10420.0],
        size=[1390.0, 650.0],
        inputs=[],
        outputs=[
            _out("source_contract_json", "STRING"),
            _out("raw_prompt", "STRING"),
            _out("raw_prompt_sha256", "STRING"),
            _out("source_contract_sha256", "STRING"),
            _out("timeline_mode", "STRING"),
            _out("duration_seconds", "FLOAT"),
            _out("fps", "INT"),
            _out("aspect_ratio", "STRING"),
            _out("section_count", "INT"),
            _out("ready", "BOOLEAN"),
        ],
        widgets=[raw_prompt],
        api_id="950",
        color="#522",
        bgcolor="#744",
    )


def _treatment_director_node(template: dict[str, Any]) -> dict[str, Any]:
    return _new_node(
        template,
        node_id=144,
        class_type="DiffusionGemmaAdvertisementTreatmentDirectorV1",
        title="3. DIFFUSIONGEMMA TREATMENT DIRECTOR — prompt-derived shots, assets, music + graphics",
        pos=[2080.0, -10160.0],
        size=[720.0, 500.0],
        inputs=[
            _port("model_config", "DG_MODEL_CONFIG"),
            _port("source_contract_json", "STRING"),
            _port("reference_asset_manifest_json", "STRING"),
            _port("director_reference_images", "IMAGE"),
        ],
        outputs=[
            _out("treatment_json", "STRING"),
            _out("minimax_h3_prompt", "STRING"),
            _out("director_final_json", "STRING"),
            _out("reference_manifest", "STRING"),
            _out("picture_1_asset_prompt", "STRING"),
            _out("picture_2_asset_prompt", "STRING"),
            _out("picture_3_asset_prompt", "STRING"),
            _out("music3_caption", "STRING"),
            _out("music3_bpm", "FLOAT"),
            _out("native_shot_count", "INT"),
            _out("music3_tagged_lyrics", "STRING"),
            _out("negative_prompt", "STRING"),
            _out("duration_seconds", "FLOAT"),
            _out("status", "STRING"),
            _out("ready", "BOOLEAN"),
        ],
        widgets=[26082501, 0.35, 8192, "reuse"],
        api_id="951",
        color="#233",
        bgcolor="#355",
    )


def _treatment_planner_node(template: dict[str, Any]) -> dict[str, Any]:
    outputs = [
        _out("treatment_h3_plan_json", "STRING"),
        _out("status", "STRING"),
        _out("ready", "BOOLEAN"),
        _out("generation_lane_count", "INT"),
    ]
    for index in range(1, 5):
        outputs.extend(
            [
                _out(f"lane_{index}_prompt", "STRING"),
                _out(f"lane_{index}_start", "FLOAT"),
                _out(f"lane_{index}_duration", "FLOAT"),
                _out(f"lane_{index}_frames", "INT"),
                _out(f"lane_{index}_ready", "BOOLEAN"),
            ]
        )
    return _new_node(
        template,
        node_id=145,
        class_type="DiffusionGemmaAdvertisementTreatmentH3PlannerV1",
        title="4. TREATMENT H3 PLAN — native 15s single pass or authored-boundary lanes 1–4",
        pos=[2920.0, -9950.0],
        size=[650.0, 650.0],
        inputs=[
            _port("treatment_json", "STRING"),
            _port("base_h3_prompt", "STRING"),
        ],
        outputs=outputs,
        widgets=[],
        api_id="952",
        color="#233",
        bgcolor="#355",
    )


def _assembler_node(template: dict[str, Any]) -> dict[str, Any]:
    return _new_node(
        template,
        node_id=146,
        class_type="DiffusionGemmaTreatmentMasterAssemblerV1",
        title="6. EXACT TREATMENT MASTER — lazy 1–4 lane assembly",
        pos=[7240.0, -10020.0],
        size=[570.0, 360.0],
        inputs=[
            _port("treatment_json", "STRING"),
            _port("treatment_h3_plan_json", "STRING"),
            _port("master_audio", "AUDIO"),
            _port("lane_1_images", "IMAGE", optional=True),
            _port("lane_2_images", "IMAGE", optional=True),
            _port("lane_3_images", "IMAGE", optional=True),
            _port("lane_4_images", "IMAGE", optional=True),
        ],
        outputs=[
            _out("assembled_master", "IMAGE"),
            _out("locked_master_audio", "AUDIO"),
            _out("assembly_report_json", "STRING"),
            _out("status", "STRING"),
            _out("ready", "BOOLEAN"),
        ],
        widgets=[],
        api_id="953",
        color="#253",
        bgcolor="#375",
    )


def _finisher_node(template: dict[str, Any]) -> dict[str, Any]:
    return _new_node(
        template,
        node_id=147,
        class_type="DiffusionGemmaAdvertisementTreatmentTimedGraphicsFinisherV1",
        title="7. TIMED GRAPHICS — exact copy + source-authored final hold, generated tail retained",
        pos=[7920.0, -10020.0],
        size=[610.0, 330.0],
        inputs=[
            _port("master_images", "IMAGE"),
            _port("source_contract_json", "STRING"),
            _port("treatment_json", "STRING"),
            _port("graphic_plate", "IMAGE", optional=True),
            _port("graphic_plate_alpha", "MASK", optional=True),
        ],
        outputs=[
            _out("finished_master", "IMAGE"),
            _out("treatment_finish_report_json", "STRING"),
            _out("status", "STRING"),
            _out("ready", "BOOLEAN"),
        ],
        widgets=[],
        api_id="954",
        color="#253",
        bgcolor="#375",
    )


def _create_video_node(template: dict[str, Any]) -> dict[str, Any]:
    return _new_node(
        template,
        node_id=148,
        class_type="CreateVideo",
        title="8. MUX EXACT PROMPT-DERIVED MASTER",
        pos=[8620.0, -10010.0],
        size=[430.0, 210.0],
        inputs=[_port("images", "IMAGE"), _port("audio", "AUDIO")],
        outputs=[_out("VIDEO", "VIDEO")],
        widgets=[24, 8],
        api_id="955",
    )


def _save_video_node(template: dict[str, Any]) -> dict[str, Any]:
    return _new_node(
        template,
        node_id=149,
        class_type="SaveVideo",
        title="SAVE REVIEW DRAFT — supplied-treatment master",
        pos=[9140.0, -10010.0],
        size=[560.0, 650.0],
        inputs=[_port("video", "VIDEO")],
        outputs=[_out("video", "VIDEO")],
        widgets=[
            "diffusiongemma_advertisement/supplied_treatment/review_drafts/master",
            "mp4",
            "auto",
        ],
        api_id="956",
    )


def _preview_node(
    template: dict[str, Any], node_id: int, title: str, pos: list[float], api_id: str
) -> dict[str, Any]:
    return _new_node(
        template,
        node_id=node_id,
        class_type="PreviewAny",
        title=title,
        pos=pos,
        size=[540.0, 120.0],
        inputs=[_port("source", "*")],
        outputs=[_out("STRING", "STRING")],
        widgets=[],
        api_id=api_id,
    )


def _trim_node(template: dict[str, Any]) -> dict[str, Any]:
    return _new_node(
        template,
        node_id=153,
        class_type="TrimAudioDuration",
        title="EXACT SOURCE-DURATION AUDIO — prompt master clock",
        pos=[4380.0, -6930.0],
        size=[470.0, 110.0],
        inputs=[
            _port("audio", "AUDIO"),
            {"name": "start_index", "type": "FLOAT", "widget": {"name": "start_index"}, "link": None},
            {"name": "duration", "type": "FLOAT", "widget": {"name": "duration"}, "link": None},
        ],
        outputs=[_out("AUDIO", "AUDIO")],
        widgets=[0, 60],
        api_id="960",
    )


def _seed_node(template: dict[str, Any], node_id: int, lane: int, seed: int) -> dict[str, Any]:
    return _new_node(
        template,
        node_id=node_id,
        class_type="SeedNode",
        title=f"H3 lane {lane} deterministic seed",
        pos=[5500.0, -9420.0 + (lane - 1) * 115.0],
        size=[430.0, 82.0],
        inputs=[],
        outputs=[_out("seed", "INT")],
        widgets=[seed, "fixed"],
        api_id=str(960 + lane),
    )


def _resolution_node(template: dict[str, Any]) -> dict[str, Any]:
    return _new_node(
        template,
        node_id=162,
        class_type="ResolutionSelector",
        title="H3 MASTER RESOLUTION — change megapixels; keep 9:16 + multiple 32",
        pos=[5520.0, -10120.0],
        size=[560.0, 150.0],
        inputs=[],
        outputs=[
            _out("width", "INT"),
            _out("height", "INT"),
        ],
        widgets=["9:16 (Portrait Widescreen)", 0.4, 32],
        api_id="972",
        color="#533",
        bgcolor="#755",
    )


def _note_node(template: dict[str, Any]) -> dict[str, Any]:
    text = """# Supplied Treatment Advertisement v1 — start here

1. Paste an authored commercial treatment into **SUPPLIED TREATMENT**. The shipped SOLVÉRA preset is a 15-second regression fixture, not a fixed campaign contract.
2. Load three distinct pre-generated assets: Picture 1 primary performer, Picture 2 same-performer look/contact sheet, and Picture 3 product, fashion collection, or campaign-object authority.
3. Set only **H3 MASTER RESOLUTION** megapixels for a quick quality/speed change (0.1 MP steps). Keep 9:16 and multiple 32 for this treatment; the proven default is 0.4 MP = 480×864.
4. DiffusionGemma derives the complete shot treatment, authorized look changes, dynamic palette, exact copy plan, soundtrack prompt, and one-to-four H3 generation lanes. There are no fixed GLOWBLOOM fields or manual color widgets.
5. **SOUNDTRACK SOURCE** defaults to MiniMax Music 3. Select **Upload song** when exact authored stops, isolated effects, or beat hits must match a pre-scored master precisely.
6. The H3 planner uses one native 15-second pass when legal. Longer treatments or authored hard resets use up to four lanes. Picture 4 is continuity-only and is never supplied across a hard cut.
7. Exact English/Japanese copy is rendered after H3. The finisher does not replace the hero tail; it applies the authored final freeze to the generated final hero frame.

Outputs remain review drafts until identity, copy legibility, and audio synchronization are visually checked."""
    node = _new_node(
        template,
        node_id=154,
        class_type="MarkdownNote",
        title="START HERE — prompt-authoritative treatment workflow",
        pos=[1540.0, -10430.0],
        size=[980.0, 570.0],
        inputs=[],
        outputs=[],
        widgets=[text],
        api_id="965",
    )
    node["properties"] = {}
    return node


def _clone_lane_subgraph(source: dict[str, Any]) -> dict[str, Any]:
    matches = [
        item
        for item in source.get("definitions", {}).get("subgraphs", [])
        if str(item.get("id")) == SOURCE_LANE_SUBGRAPH_UUID
    ]
    if len(matches) != 1:
        raise WorkflowError("Source workflow has no unique proven Advertisement v2 H3 lane subgraph.")
    lane = copy.deepcopy(matches[0])
    lane["id"] = LANE_SUBGRAPH_UUID
    lane["name"] = "Supplied-treatment H3 authored-boundary lanes v1"
    lane["revision"] = 1
    lane.setdefault("extra", {})[MARKER] = {
        "version": VERSION,
        "prompt_authority": "supplied_raw_prompt",
        "relay_policy": "plan_bound_and_hard_cut_excluded",
    }

    input_renames = {
        "advertisement_plan_json": "treatment_h3_plan_json",
        "campaign_id": "treatment_json",
    }
    for item in lane.get("inputs", []):
        name = str(item.get("name", ""))
        if name in input_renames:
            item["name"] = input_renames[name]
            item["localized_name"] = input_renames[name]

    internal = {int(node["id"]): node for node in lane.get("nodes", [])}
    for node in internal.values():
        for item in node.get("inputs", []):
            name = str(item.get("name", ""))
            if name in input_renames:
                item["name"] = input_renames[name]
        title = str(node.get("title", ""))
        title = title.replace("Advertisement H3", "Treatment H3")
        title = title.replace("Advertisement", "Treatment")
        title = title.replace("P3 product", "P3 campaign authority")
        node["title"] = title

    for node_id in (105, 107, 109):
        node = internal[node_id]
        node["type"] = "DiffusionGemmaAdvertisementTreatmentRelayArtifactV1"
        node["properties"] = _properties(
            node,
            "DiffusionGemmaAdvertisementTreatmentRelayArtifactV1",
            f"97{node_id}",
        )
        node["title"] = node["title"].replace(
            "Persist", "Persist only when the treatment plan requests"
        )
    for node_id in (106, 108, 110):
        node = internal[node_id]
        node["type"] = "DiffusionGemmaAdvertisementTreatmentRelayGateV1"
        node["properties"] = _properties(
            node,
            "DiffusionGemmaAdvertisementTreatmentRelayGateV1",
            f"97{node_id}",
        )
        node["title"] = node["title"].replace(
            "Verify", "Verify or omit across authored hard cut —"
        )

    return lane


def migrate(
    source: dict[str, Any], source_sha256: str, supplied_prompt: str
) -> dict[str, Any]:
    prompt = str(supplied_prompt).rstrip("\r\n")
    if not prompt:
        raise WorkflowError("The supplied-treatment preset is empty.")
    if str(source.get("id", "")) == WORKFLOW_UUID:
        raise WorkflowError("Source must be a distinct known-good Advertisement workflow.")

    source_snapshot = _json_bytes(source)
    workflow = copy.deepcopy(source)
    required_source = {
        1: "LoadImage",
        2: "DiffusionGemmaModelLoader",
        38: "VAELoader",
        39: "VAELoader",
        40: "UNETLoader",
        41: "CLIPLoader",
        52: "KSamplerSelect",
        53: "BasicScheduler",
        77: "LoraLoaderModelOnly",
        78: "MiniMaxH3SigmaShift",
        79: "LoadImage",
        80: "DiffusionGemmaUploadSong",
        81: "LoadImage",
        84: "DiffusionGemmaAdvertisementReferenceAssetPrep",
        87: "CLIPLoader",
        88: "UNETLoader",
        89: "VAELoader",
        90: "MiniMaxMusic3TextEncode",
        91: "ConditioningZeroOut",
        92: "EmptyMiniMaxMusic3LatentAudio",
        93: "KSampler",
        94: "VAEDecodeAudioTiled",
        95: "DiffusionGemmaAdvertisementSoundtrackSourceRouter",
        100: "DiffusionGemmaAdvertisementMemoryBarrier",
        118: "SaveVideo",
        124: "SaveAudio",
        125: "PreviewAudio",
        126: "SeedNode",
        127: "PrimitiveFloat",
        128: "PrimitiveStringMultiline",
        135: "MarkdownNote",
        136: SOURCE_LANE_SUBGRAPH_UUID,
        137: "fc1ac529-37be-4526-9d93-3c8924114be6",
        138: "EasyCache",
        139: "PathchSageAttentionKJ",
    }
    for node_id, expected_type in required_source.items():
        if _node(workflow, node_id).get("type") != expected_type:
            raise WorkflowError(
                f"Source node {node_id} is not the expected {expected_type}."
            )

    templates = {
        "custom": copy.deepcopy(_node(workflow, 84)),
        "preview": copy.deepcopy(_node(workflow, 123)),
        "trim": copy.deepcopy(_node(workflow, 97)),
        "create_video": copy.deepcopy(
            next(
                node
                for subgraph in workflow["definitions"]["subgraphs"]
                for node in subgraph.get("nodes", [])
                if node.get("type") == "CreateVideo"
            )
        ),
        "save_video": copy.deepcopy(_node(workflow, 118)),
        "seed": copy.deepcopy(_node(workflow, 7)),
        "note": copy.deepcopy(_node(workflow, 135)),
    }

    keep = {
        1,
        2,
        7,
        38,
        39,
        40,
        41,
        52,
        53,
        77,
        78,
        79,
        80,
        81,
        84,
        87,
        88,
        89,
        90,
        91,
        92,
        93,
        94,
        95,
        100,
        124,
        125,
        126,
        127,
        128,
        136,
        138,
        139,
    }
    workflow["nodes"] = [
        node for node in workflow["nodes"] if int(node.get("id", -1)) in keep
    ]

    workflow["id"] = WORKFLOW_UUID
    workflow["revision"] = 1
    workflow["definitions"]["subgraphs"] = [_clone_lane_subgraph(source)]

    image_titles = {
        1: "Picture 1 — primary performer / hero identity",
        79: "Picture 2 — same-performer look or contact sheet",
        81: "Picture 3 — product, fashion collection, or campaign asset",
    }
    image_defaults = {
        1: "diffusiongemma/solvera/solvera_p1_primary_hero_v1.png",
        79: "diffusiongemma/solvera/solvera_p2_same_identity_looks_v1.png",
        81: "diffusiongemma/solvera/solvera_p3_fashion_campaign_assets_v1.png",
    }
    for node_id, title in image_titles.items():
        image_node = _node(workflow, node_id)
        image_node["title"] = title
        image_node["widgets_values"] = [image_defaults[node_id], "image"]

    asset_prep = _node(workflow, 84)
    asset_prep["type"] = "DiffusionGemmaAdvertisementTreatmentAssetPrepV1"
    asset_prep["title"] = "2. TREATMENT ASSET PREP — dynamic P1/P2/P3 authorities, no product assumption"
    asset_prep["inputs"][0]["name"] = "picture_1_primary_subject"
    asset_prep["inputs"][1]["name"] = "picture_2_subject_look_sheet"
    asset_prep["inputs"][2]["name"] = "picture_3_campaign_asset"
    output_names = (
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
    for output, name in zip(asset_prep["outputs"], output_names):
        output["name"] = name
    asset_prep["properties"] = _properties(
        asset_prep, "DiffusionGemmaAdvertisementTreatmentAssetPrepV1", "949"
    )
    asset_prep["pos"] = [530.0, -9340.0]
    asset_prep["size"] = [720.0, 500.0]

    director_loader = _node(workflow, 2)
    director_loader["title"] = "DiffusionGemma treatment Director — unload before Music 3 and H3"
    director_loader["pos"] = [1550.0, -9760.0]

    router = _node(workflow, 95)
    router["title"] = "SOUNDTRACK SOURCE — prompt-derived MiniMax Music 3 or Upload song"
    router["widgets_values"] = ["MiniMax Music 3"]
    allowed_router_inputs = {
        "music3_candidate_count",
        "music3_expected_bpm",
        "music3_lyrics",
        "music3_duration_seconds",
        "music3_candidate_1",
        "music3_candidate_2",
        "music3_candidate_3",
        "music3_candidate_4",
        "uploaded_audio",
        "uploaded_duration_seconds",
        "uploaded_expected_bpm",
        "uploaded_lyrics",
        "uploaded_waveform_sha256",
        "uploaded_status",
        "uploaded_ready",
    }
    router["inputs"] = [
        item for item in router["inputs"] if item.get("name") in allowed_router_inputs
    ]

    _node(workflow, 80)["title"] = "UPLOAD SONG — choose in Soundtrack Source for frame-critical scored audio"
    _node(workflow, 90)["title"] = "MiniMax Music 3 — treatment-derived candidate conditioning"
    _node(workflow, 94)["title"] = "Decode prompt-derived MiniMax Music 3 candidate"
    _node(workflow, 100)["title"] = "Unload MiniMax Music 3 before native H3 generation"
    _node(workflow, 124)["title"] = "SAVE REVIEW DRAFT — exact supplied-treatment soundtrack"
    _node(workflow, 124)["widgets_values"] = [
        "diffusiongemma_advertisement/supplied_treatment/review_drafts/soundtrack_master"
    ]
    _node(workflow, 125)["title"] = "AUDITION exact supplied-treatment soundtrack"
    _node(workflow, 126)["title"] = "MiniMax Music 3 candidate count — one"
    _node(workflow, 126)["widgets_values"] = [1, "fixed"]
    _node(workflow, 127)["title"] = "Uploaded-song expected BPM — zero means unknown"
    _node(workflow, 128)["title"] = "Uploaded-song lyrics — optional"

    lane_node = _node(workflow, 136)
    lane_node["type"] = LANE_SUBGRAPH_UUID
    lane_node["title"] = "5. MINI MAX H3 — lazy supplied-treatment lanes 1–4"
    lane_node["pos"] = [6350.0, -10050.0]
    lane_node["size"] = [720.0, 1070.0]
    for item in lane_node["inputs"]:
        if item.get("name") == "advertisement_plan_json":
            item["name"] = "treatment_h3_plan_json"
        elif item.get("name") == "campaign_id":
            item["name"] = "treatment_json"
    lane_node["widgets_values"][7] = 480
    lane_node["widgets_values"][8] = 864

    workflow["nodes"].extend(
        [
            _treatment_source_node(templates["custom"], prompt),
            _treatment_director_node(templates["custom"]),
            _treatment_planner_node(templates["custom"]),
            _assembler_node(templates["custom"]),
            _finisher_node(templates["custom"]),
            _create_video_node(templates["create_video"]),
            _save_video_node(templates["save_video"]),
            _preview_node(
                templates["preview"],
                150,
                "TREATMENT FINISH REPORT — exact copy, freeze + unsupported effects",
                [7930.0, -9550.0],
                "957",
            ),
            _preview_node(
                templates["preview"],
                151,
                "TREATMENT DIRECTOR STATUS",
                [2080.0, -9500.0],
                "958",
            ),
            _preview_node(
                templates["preview"],
                152,
                "TREATMENT H3 PLAN STATUS",
                [2920.0, -9220.0],
                "959",
            ),
            _trim_node(templates["trim"]),
            _note_node(templates["note"]),
            _seed_node(templates["seed"], 155, 2, 347267244880143),
            _seed_node(templates["seed"], 156, 3, 347267244880144),
            _seed_node(templates["seed"], 157, 4, 347267244880145),
            _preview_node(
                templates["preview"],
                158,
                "PICTURE 1 ASSET PROMPT — generated from supplied treatment",
                [3640.0, -10100.0],
                "968",
            ),
            _preview_node(
                templates["preview"],
                159,
                "PICTURE 2 ASSET PROMPT — generated from supplied treatment",
                [3640.0, -9940.0],
                "969",
            ),
            _preview_node(
                templates["preview"],
                160,
                "PICTURE 3 ASSET PROMPT — dynamic campaign authority",
                [3640.0, -9780.0],
                "970",
            ),
            _preview_node(
                templates["preview"],
                161,
                "SOUNDTRACK SOURCE STATUS",
                [3580.0, -6740.0],
                "971",
            ),
            _resolution_node(templates["custom"]),
        ]
    )

    _node(workflow, 7)["title"] = "H3 lane 1 deterministic seed"
    _node(workflow, 7)["pos"] = [5500.0, -9420.0]

    _clear_topology(workflow)

    # Exact treatment and generic three-reference preparation.
    _connect(workflow, 1, 0, 84, "picture_1_primary_subject")
    _connect(workflow, 79, 0, 84, "picture_2_subject_look_sheet")
    _connect(workflow, 81, 0, 84, "picture_3_campaign_asset")
    _connect(workflow, 2, 0, 144, "model_config")
    _connect(workflow, 143, 0, 144, "source_contract_json")
    _connect(workflow, 84, 7, 144, "reference_asset_manifest_json")
    _connect(workflow, 84, 6, 144, "director_reference_images")
    _connect(workflow, 144, 0, 145, "treatment_json")
    _connect(workflow, 144, 1, 145, "base_h3_prompt")

    # Prompt-derived Music 3 branch and lazy uploaded-song route.
    _connect(workflow, 87, 0, 90, "clip")
    _connect(workflow, 144, 7, 90, "caption")
    _connect(workflow, 144, 10, 90, "lyrics")
    _connect(workflow, 143, 5, 90, "max_duration")
    _connect(workflow, 90, 0, 91, "conditioning")
    _connect(workflow, 88, 0, 93, "model")
    _connect(workflow, 90, 0, 93, "positive")
    _connect(workflow, 91, 0, 93, "negative")
    _connect(workflow, 90, 1, 92, "seconds")
    _connect(workflow, 92, 0, 93, "latent_image")
    _connect(workflow, 93, 0, 94, "samples")
    _connect(workflow, 89, 0, 94, "vae")
    _connect(workflow, 126, 0, 95, "music3_candidate_count")
    _connect(workflow, 144, 8, 95, "music3_expected_bpm")
    _connect(workflow, 144, 10, 95, "music3_lyrics")
    _connect(workflow, 143, 5, 95, "music3_duration_seconds")
    _connect(workflow, 94, 0, 95, "music3_candidate_1")
    _connect(workflow, 80, 0, 95, "uploaded_audio")
    _connect(workflow, 80, 1, 95, "uploaded_duration_seconds")
    _connect(workflow, 127, 0, 95, "uploaded_expected_bpm")
    _connect(workflow, 128, 0, 95, "uploaded_lyrics")
    _connect(workflow, 80, 2, 95, "uploaded_waveform_sha256")
    _connect(workflow, 80, 3, 95, "uploaded_status")
    _connect(workflow, 80, 4, 95, "uploaded_ready")
    _connect(workflow, 95, 0, 100, "value")
    _connect(workflow, 100, 0, 153, "audio")
    _connect(workflow, 143, 5, 153, "duration")

    # Proven MiniMax H3 model/sampler path.
    _connect(workflow, 40, 0, 77, "model")
    _connect(workflow, 77, 0, 139, "model")
    _connect(workflow, 139, 0, 138, "model")
    _connect(workflow, 138, 0, 78, "model")
    _connect(workflow, 78, 0, 53, "model")
    _connect(workflow, 153, 0, 136, "audio")
    _connect(workflow, 41, 0, 136, "clip")
    _connect(workflow, 38, 0, 136, "vae")
    _connect(workflow, 39, 0, 136, "audio_vae")
    _connect(workflow, 84, 0, 136, "ref_images.ref_image_0")
    _connect(workflow, 84, 1, 136, "ref_images.ref_image_1")
    _connect(workflow, 84, 2, 136, "ref_images.ref_image_2")
    _connect(workflow, 78, 0, 136, "model")
    _connect(workflow, 162, 0, 136, "width")
    _connect(workflow, 162, 1, 136, "height")
    _connect(workflow, 7, 0, 136, "noise_seed")
    _connect(workflow, 155, 0, 136, "noise_seed_1")
    _connect(workflow, 156, 0, 136, "noise_seed_2")
    _connect(workflow, 157, 0, 136, "noise_seed_3")
    _connect(workflow, 52, 0, 136, "sampler")
    _connect(workflow, 53, 0, 136, "sigmas")
    _connect(workflow, 145, 0, 136, "treatment_h3_plan_json")
    _connect(workflow, 144, 0, 136, "treatment_json")
    lane_inputs = (
        (4, "prompt"),
        (5, "start_index"),
        (6, "duration"),
        (7, "length"),
        (9, "prompt_1"),
        (10, "start_index_1"),
        (11, "duration_1"),
        (12, "length_1"),
        (14, "prompt_2"),
        (15, "start_index_2"),
        (16, "duration_2"),
        (17, "length_2"),
        (19, "prompt_3"),
        (20, "start_index_3"),
        (21, "duration_3"),
        (22, "length_3"),
    )
    for output_slot, input_name in lane_inputs:
        _connect(workflow, 145, output_slot, 136, input_name)

    # Exact lazy lane assembly and deterministic copy overlay.
    _connect(workflow, 144, 0, 146, "treatment_json")
    _connect(workflow, 145, 0, 146, "treatment_h3_plan_json")
    _connect(workflow, 153, 0, 146, "master_audio")
    for slot in range(4):
        _connect(workflow, 136, slot, 146, f"lane_{slot + 1}_images")
    _connect(workflow, 146, 0, 147, "master_images")
    _connect(workflow, 143, 0, 147, "source_contract_json")
    _connect(workflow, 144, 0, 147, "treatment_json")
    _connect(workflow, 147, 0, 148, "images")
    _connect(workflow, 146, 1, 148, "audio")
    _connect(workflow, 148, 0, 149, "video")

    # Review outputs and prompt-derived asset carriers.
    _connect(workflow, 147, 1, 150, "source")
    _connect(workflow, 144, 13, 151, "source")
    _connect(workflow, 145, 1, 152, "source")
    _connect(workflow, 144, 4, 158, "source")
    _connect(workflow, 144, 5, 159, "source")
    _connect(workflow, 144, 6, 160, "source")
    _connect(workflow, 95, 9, 161, "source")
    _connect(workflow, 153, 0, 124, "audio")
    _connect(workflow, 153, 0, 125, "audio")

    order = [
        143,
        154,
        1,
        79,
        81,
        84,
        2,
        144,
        151,
        158,
        159,
        160,
        145,
        152,
        80,
        126,
        127,
        128,
        87,
        88,
        89,
        90,
        91,
        92,
        93,
        94,
        95,
        161,
        100,
        153,
        124,
        125,
        38,
        39,
        40,
        41,
        77,
        139,
        138,
        78,
        52,
        53,
        7,
        155,
        156,
        157,
        162,
        136,
        146,
        147,
        150,
        148,
        149,
    ]
    if set(order) != {int(node["id"]) for node in workflow["nodes"]}:
        raise WorkflowError("Internal migration order list does not cover the final node set.")
    for index, node_id in enumerate(order):
        _node(workflow, node_id)["order"] = index

    workflow["last_node_id"] = max(order)
    workflow["groups"] = [
        {
            "id": 1,
            "title": "1. Supplied treatment + dynamic reference assets",
            "bounding": [30.0, -10480.0, 1460.0, 2240.0],
            "color": "#d66b3d",
            "flags": {},
        },
        {
            "id": 2,
            "title": "2. DiffusionGemma treatment, asset prompts + authored H3 plan",
            "bounding": [1500.0, -10480.0, 2720.0, 1520.0],
            "color": "#8064b4",
            "flags": {},
        },
        {
            "id": 3,
            "title": "3. Prompt-derived MiniMax Music 3 + lazy uploaded-song authority",
            "bounding": [20.0, -7900.0, 4880.0, 1480.0],
            "color": "#4f8cc9",
            "flags": {},
        },
        {
            "id": 4,
            "title": "4. Native MiniMax H3 treatment lanes + boundary-aware relay",
            "bounding": [4930.0, -10480.0, 2210.0, 1900.0],
            "color": "#b88632",
            "flags": {},
        },
        {
            "id": 5,
            "title": "5. Exact assembly, timed graphics, final hold + review master",
            "bounding": [7160.0, -10480.0, 2580.0, 1560.0],
            "color": "#4d9a75",
            "flags": {},
        },
    ]

    workflow.setdefault("extra", {})[MARKER] = {
        "version": VERSION,
        "workflow_uuid_is_fresh": True,
        "source_workflow_id": str(source.get("id", "")),
        "source_workflow_file_sha256": str(source_sha256).casefold(),
        "source_workflow_is_never_overwritten": True,
        "supplied_treatment_is_creative_authority": True,
        "default_preset": "examples/presets/solvera_cute_is_bold_15s.txt",
        "default_raw_prompt_sha256": _sha256_text(prompt),
        "asset_roles": [
            "primary_subject",
            "same_subject_look_sheet",
            "campaign_asset",
        ],
        "audio_sources": ["MiniMax Music 3", "Upload song"],
        "h3_resolution_control": "core_resolution_selector_0.1mp_steps_9x16_multiple_32",
        "h3_resolution_default": "0.4 MP = 480x864",
        "reference_prep_resolution_is_cache_stable": True,
        "h3_generation_lane_policy": "one_native_15_second_pass_or_one_to_four_authored_boundary_lanes",
        "relay_policy": "plan_bound_picture_4_for_continuity_or_practical_transition_never_hard_cut",
        "typography_owner": "deterministic_timed_graphics_finisher",
        "generated_tail_replaced": False,
        "fixed_campaign_palette": False,
        "fixed_product_contract": False,
    }
    workflow["extra"].pop("diffusiongemma.advertisement_music3_workflow", None)
    workflow["extra"]["workflow_note"] = (
        "Prompt-authoritative Advertisement Treatment v1: exact supplied source, dynamic DiffusionGemma "
        "treatment/assets/music/graphics, generic three-asset references, quick 0.1 MP H3 resolution control, "
        "native H3 one-to-four lane plan, "
        "timed typography, generated-tail hold, Music 3 or upload; known-good v2 untouched."
    )
    workflow["extra"]["ds"] = {
        "scale": 0.12,
        "offset": [2350.0, 11150.0],
    }

    if _json_bytes(source) != source_snapshot:
        raise AssertionError("Migration mutated the in-memory source workflow.")
    validate(workflow, source_sha256, prompt)
    return workflow


def _origin(
    workflow: dict[str, Any], target_id: int, input_name: str
) -> tuple[int, int]:
    target = _node(workflow, target_id)
    link_id = _input(target, input_name).get("link")
    matches = [link for link in workflow["links"] if int(link[0]) == int(link_id)]
    if len(matches) != 1:
        raise WorkflowError(f"Input {target_id}:{input_name} has no unique origin.")
    return int(matches[0][1]), int(matches[0][2])


def validate(
    workflow: dict[str, Any], source_sha256: str, supplied_prompt: str | None = None
) -> None:
    if workflow.get("id") != WORKFLOW_UUID or int(workflow.get("revision", 0)) != 1:
        raise WorkflowError("Treatment workflow identity/revision is stale.")
    marker = workflow.get("extra", {}).get(MARKER)
    if not isinstance(marker, dict) or marker.get("version") != VERSION:
        raise WorkflowError("Treatment workflow lineage marker is missing.")
    if str(marker.get("source_workflow_file_sha256", "")) != str(source_sha256).casefold():
        raise WorkflowError("Treatment workflow source hash lineage is stale.")
    if supplied_prompt is not None:
        prompt = str(supplied_prompt).rstrip("\r\n")
        if _node(workflow, 143).get("widgets_values") != [prompt]:
            raise WorkflowError("Treatment Source no longer contains the exact supplied prompt.")
        if marker.get("default_raw_prompt_sha256") != _sha256_text(prompt):
            raise WorkflowError("Treatment workflow prompt hash marker is stale.")

    ids = [int(node["id"]) for node in workflow.get("nodes", [])]
    if len(ids) != len(set(ids)):
        raise WorkflowError("Treatment workflow has duplicate node ids.")
    if int(workflow.get("last_node_id", 0)) < max(ids):
        raise WorkflowError("last_node_id is stale.")
    types = {str(node.get("type", "")) for node in workflow.get("nodes", [])}
    forbidden = sorted(types.intersection(FORBIDDEN_NODE_TYPES))
    if forbidden:
        raise WorkflowError("Old fixed Advertisement node types remain: " + ", ".join(forbidden))
    required_types = {
        "DiffusionGemmaAdvertisementTreatmentSourceV1",
        "DiffusionGemmaAdvertisementTreatmentAssetPrepV1",
        "DiffusionGemmaAdvertisementTreatmentDirectorV1",
        "DiffusionGemmaAdvertisementTreatmentH3PlannerV1",
        "DiffusionGemmaTreatmentMasterAssemblerV1",
        "DiffusionGemmaAdvertisementTreatmentTimedGraphicsFinisherV1",
        "DiffusionGemmaAdvertisementSoundtrackSourceRouter",
        "MiniMaxMusic3TextEncode",
        "DiffusionGemmaUploadSong",
        "ResolutionSelector",
        LANE_SUBGRAPH_UUID,
    }
    missing = sorted(required_types.difference(types))
    if missing:
        raise WorkflowError("Treatment workflow is missing nodes: " + ", ".join(missing))

    links = workflow.get("links", [])
    link_ids = [int(link[0]) for link in links]
    if len(link_ids) != len(set(link_ids)):
        raise WorkflowError("Treatment workflow has duplicate link ids.")
    by_id = {int(link[0]): link for link in links}
    for node in workflow["nodes"]:
        for slot, item in enumerate(node.get("inputs", [])):
            link_id = item.get("link")
            if link_id is None:
                continue
            link = by_id.get(int(link_id))
            if link is None or int(link[3]) != int(node["id"]) or int(link[4]) != slot:
                raise WorkflowError(f"Input topology is stale at node {node['id']} slot {slot}.")
        for slot, item in enumerate(node.get("outputs", [])):
            for link_id in item.get("links") or []:
                link = by_id.get(int(link_id))
                if link is None or int(link[1]) != int(node["id"]) or int(link[2]) != slot:
                    raise WorkflowError(f"Output topology is stale at node {node['id']} slot {slot}.")

    expected_origins = {
        (144, "source_contract_json"): (143, 0),
        (144, "reference_asset_manifest_json"): (84, 7),
        (145, "treatment_json"): (144, 0),
        (145, "base_h3_prompt"): (144, 1),
        (90, "caption"): (144, 7),
        (90, "lyrics"): (144, 10),
        (95, "music3_expected_bpm"): (144, 8),
        (95, "music3_candidate_1"): (94, 0),
        (95, "uploaded_audio"): (80, 0),
        (136, "treatment_h3_plan_json"): (145, 0),
        (136, "treatment_json"): (144, 0),
        (136, "width"): (162, 0),
        (136, "height"): (162, 1),
        (146, "treatment_h3_plan_json"): (145, 0),
        (147, "source_contract_json"): (143, 0),
        (147, "treatment_json"): (144, 0),
        (148, "images"): (147, 0),
        (148, "audio"): (146, 1),
    }
    for target, origin in expected_origins.items():
        if _origin(workflow, *target) != origin:
            raise WorkflowError(
                f"Treatment workflow wiring changed at {target[0]}:{target[1]}."
            )

    resolution = _node(workflow, 162)
    if resolution.get("widgets_values") != ["9:16 (Portrait Widescreen)", 0.4, 32]:
        raise WorkflowError("Treatment workflow H3 resolution defaults are stale.")
    asset_prep = _node(workflow, 84)
    if asset_prep.get("widgets_values", [])[:2] != [480, 864]:
        raise WorkflowError("Treatment reference-prep cache dimensions changed unexpectedly.")

    subgraphs = workflow.get("definitions", {}).get("subgraphs", [])
    if len(subgraphs) != 1 or subgraphs[0].get("id") != LANE_SUBGRAPH_UUID:
        raise WorkflowError("Treatment workflow must contain only its fresh H3 lane subgraph.")
    lane = subgraphs[0]
    lane_types = {str(node.get("type", "")) for node in lane.get("nodes", [])}
    if "DiffusionGemmaAdvertisementRelayArtifact" in lane_types or "DiffusionGemmaAdvertisementRelayGate" in lane_types:
        raise WorkflowError("Old campaign-bound relay nodes remain in the treatment lane subgraph.")
    if not {
        "DiffusionGemmaAdvertisementTreatmentRelayArtifactV1",
        "DiffusionGemmaAdvertisementTreatmentRelayGateV1",
    }.issubset(lane_types):
        raise WorkflowError("Treatment lane subgraph is missing hard-cut-aware relay nodes.")
    lane_inputs = {str(item.get("name", "")) for item in lane.get("inputs", [])}
    if "treatment_h3_plan_json" not in lane_inputs or "treatment_json" not in lane_inputs:
        raise WorkflowError("Treatment lane subgraph is not bound to the treatment/plan hashes.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate that the existing output is byte-identical to a fresh migration.",
    )
    args = parser.parse_args()
    source_path = args.source.resolve()
    output_path = args.output.resolve()
    preset_path = args.preset.resolve()
    if source_path == output_path:
        raise SystemExit("Refusing to overwrite the known-good source workflow.")
    source_bytes = source_path.read_bytes()
    source_sha256 = _sha256_bytes(source_bytes)
    source = json.loads(source_bytes.decode("utf-8"))
    prompt = preset_path.read_text(encoding="utf-8").rstrip("\r\n")
    migrated = migrate(source, source_sha256, prompt)
    encoded = _json_bytes(migrated)
    if args.check:
        if not output_path.is_file() or output_path.read_bytes() != encoded:
            raise SystemExit("Treatment workflow artifact is stale; rerun the migration.")
        return 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=output_path.parent, delete=False, prefix=".treatment_v1_"
    ) as handle:
        handle.write(encoded)
        temporary = Path(handle.name)
    os.replace(temporary, output_path)
    print(
        f"Wrote {output_path} ({_sha256_bytes(encoded)}) from immutable source "
        f"{source_sha256}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
