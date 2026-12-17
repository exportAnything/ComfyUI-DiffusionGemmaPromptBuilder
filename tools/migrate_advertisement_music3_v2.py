#!/usr/bin/env python3
"""Create an organized Advertisement v2 copy without mutating the v1 source.

The v2 graph separates an automatic 5-second native-shot cadence cap, a visible
10-second continuity-oriented pass target, and the hard 15-second H3 ceiling;
selects native-cut-aligned pass seams; raises continuity relay resolution; and
replaces editable colors with one automatic DiffusionGemma/product contract.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any


WORKFLOW_UUID = "8e11c55b-f395-486c-ad48-ce82be2e2240"
LANE_SUBGRAPH_UUID = "87de84a2-fc24-4ce0-8ae3-39b034e77f43"
FINISH_SUBGRAPH_UUID = "fc1ac529-37be-4526-9d93-3c8924114be6"
MARKER = "diffusiongemma.advertisement_music3_workflow"
VERSION = 2


class WorkflowError(RuntimeError):
    pass


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"


def _node(workflow: dict[str, Any], node_id: int) -> dict[str, Any]:
    matches = [node for node in workflow.get("nodes", []) if int(node.get("id", -1)) == node_id]
    if len(matches) != 1:
        raise WorkflowError(f"Expected one top-level node {node_id}; found {len(matches)}.")
    return matches[0]


def _output(node: dict[str, Any], slot: int) -> dict[str, Any]:
    try:
        return node["outputs"][slot]
    except (KeyError, IndexError) as exc:
        raise WorkflowError(f"Node {node.get('id')} has no output slot {slot}.") from exc


def _input(node: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [item for item in node.get("inputs", []) if item.get("name") == name]
    if len(matches) != 1:
        raise WorkflowError(
            f"Expected one input {node.get('id')}:{name}; found {len(matches)}."
        )
    return matches[0]


def _disconnect(workflow: dict[str, Any], target_id: int, input_name: str) -> None:
    target = _node(workflow, target_id)
    target_input = _input(target, input_name)
    link_id = target_input.get("link")
    if link_id is None:
        return
    matches = [link for link in workflow["links"] if int(link[0]) == int(link_id)]
    if len(matches) != 1:
        raise WorkflowError(f"Input {target_id}:{input_name} has an invalid link {link_id}.")
    link = matches[0]
    origin = _node(workflow, int(link[1]))
    origin_output = _output(origin, int(link[2]))
    origin_output["links"] = [
        value for value in (origin_output.get("links") or []) if int(value) != int(link_id)
    ]
    workflow["links"] = [
        value for value in workflow["links"] if int(value[0]) != int(link_id)
    ]
    target_input["link"] = None


def _connect(
    workflow: dict[str, Any],
    origin_id: int,
    origin_slot: int,
    target_id: int,
    input_name: str,
    target_slot: int,
) -> int:
    origin = _node(workflow, origin_id)
    target = _node(workflow, target_id)
    target_input = _input(target, input_name)
    if target_input.get("link") is not None:
        raise WorkflowError(f"Input {target_id}:{input_name} is already connected.")
    actual_target_slot = next(
        index for index, item in enumerate(target.get("inputs", [])) if item is target_input
    )
    if int(target_slot) != actual_target_slot:
        raise WorkflowError(
            f"Target slot mismatch for {target_id}:{input_name}; "
            f"requested {target_slot}, actual {actual_target_slot}."
        )
    source = _output(origin, origin_slot)
    source_type = str(source.get("type", "*"))
    target_type = str(target_input.get("type", "*"))
    if source_type != "*" and target_type != "*" and source_type != target_type:
        raise WorkflowError(
            f"Cannot connect {origin_id}:{origin_slot} {source_type} to {target_id}:{input_name} {target_type}."
        )
    link_id = int(workflow.get("last_link_id", 0)) + 1
    workflow["last_link_id"] = link_id
    workflow["links"].append(
        [link_id, origin_id, origin_slot, target_id, target_slot, source_type]
    )
    target_input["link"] = link_id
    source.setdefault("links", [])
    source["links"].append(link_id)
    return link_id


def _properties(source: dict[str, Any], class_type: str, api_id: str) -> dict[str, Any]:
    properties = copy.deepcopy(source.get("properties", {}))
    properties["Node name for S&R"] = class_type
    properties["diffusiongemma_api_node_id"] = api_id
    return properties


def _request_node(source: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": 140,
        "type": "DiffusionGemmaAdvertisementArtDirectionRequestV2",
        "pos": [2645.0, -10200.0],
        "size": [620.0, 230.0],
        "flags": {},
        "order": 93,
        "mode": 0,
        "inputs": [
            {"name": "campaign_contract_json", "type": "STRING", "link": None},
            {"name": "reference_contract_json", "type": "STRING", "link": None},
            {"name": "max_h3_native_shot_seconds", "type": "FLOAT", "link": None},
        ],
        "outputs": [
            {"name": "governed_director_brief", "type": "STRING", "links": []},
            {"name": "art_direction_request_json", "type": "STRING", "links": []},
            {"name": "status", "type": "STRING", "links": []},
            {"name": "ready", "type": "BOOLEAN", "links": []},
        ],
        "title": "AUTO DIRECTOR V2 — cadence, continuity + palette request",
        "properties": _properties(
            source, "DiffusionGemmaAdvertisementArtDirectionRequestV2", "903"
        ),
        "widgets_values": [],
        "color": "#233",
        "bgcolor": "#355",
    }


def _compiler_node(source: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": 141,
        "type": "DiffusionGemmaAdvertisementArtDirectionCompilerV2",
        "pos": [6220.0, -9575.0],
        "size": [610.0, 310.0],
        "flags": {},
        "order": 94,
        "mode": 0,
        "inputs": [
            {"name": "advertisement_contract_json", "type": "STRING", "link": None},
            {"name": "director_final_json", "type": "STRING", "link": None},
            {"name": "director_repair_report_json", "type": "STRING", "link": None},
            {"name": "art_direction_request_json", "type": "STRING", "link": None},
            {"name": "reference_asset_manifest_json", "type": "STRING", "link": None},
            {"name": "product_image", "type": "IMAGE", "shape": 7, "link": None},
        ],
        "outputs": [
            {"name": "art_direction_contract_json", "type": "STRING", "links": []},
            {"name": "status", "type": "STRING", "links": []},
            {"name": "ready", "type": "BOOLEAN", "links": []},
        ],
        "title": "AUTO ART DIRECTION V2 — Director palette / Product 3 fallback",
        "properties": _properties(
            source, "DiffusionGemmaAdvertisementArtDirectionCompilerV2", "904"
        ),
        "widgets_values": [],
        "color": "#233",
        "bgcolor": "#355",
    }


def _branch_status_node(source: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": 142,
        "type": "PreviewAny",
        "pos": [4674.0, -9036.0],
        "size": [581.0, 90.0],
        "flags": {},
        "order": 95,
        "mode": 0,
        "inputs": [{"name": "source", "type": "*", "link": None}],
        "outputs": [{"name": "STRING", "type": "STRING", "links": []}],
        "title": "H3 BRANCH STATUS — always visible, including blocked no-media runs",
        "properties": _properties(source, "PreviewAny", "905"),
        "widgets_values": [],
    }


def migrate(source: dict[str, Any], source_sha256: str) -> dict[str, Any]:
    workflow = copy.deepcopy(source)
    original_id = str(workflow.get("id", ""))
    if not original_id or original_id == WORKFLOW_UUID:
        raise WorkflowError("Source must be a distinct Advertisement v1 workflow.")
    required = {
        43: "DiffusionGemmaH3ReferenceContext",
        45: "DiffusionGemmaProjectMasterContract",
        82: "DiffusionGemmaAdvertisementCampaignContract",
        83: "DiffusionGemmaAdvertisementReferenceContract",
        84: "DiffusionGemmaAdvertisementReferenceAssetPrep",
        101: "DiffusionGemmaAdvertisementDirectorPacketRepair",
        102: "DiffusionGemmaAdvertisementMasterContract",
        103: "DiffusionGemmaAdvertisementPlanningDefaults",
        104: "DiffusionGemmaAdvertisementMultiShotPlanner",
        112: "DiffusionGemmaAdvertisementEndCardRenderer",
        129: "DiffusionGemmaAdvertisementWorkflowControls",
    }
    for node_id, class_type in required.items():
        if _node(workflow, node_id).get("type") != class_type:
            raise WorkflowError(f"Source node {node_id} is not the expected {class_type}.")

    workflow["id"] = WORKFLOW_UUID
    workflow["revision"] = 1
    workflow["last_node_id"] = max(int(workflow.get("last_node_id", 0)), 142)

    controls = _node(workflow, 129)
    controls["type"] = "DiffusionGemmaAdvertisementWorkflowControlsV2"
    controls["title"] = "ADVERTISEMENT CONTROLS V2 — 10s continuity target / automatic 5s native cap"
    controls["properties"] = _properties(
        controls, "DiffusionGemmaAdvertisementWorkflowControlsV2", "849"
    )
    controls["widgets_values"] = ["30 seconds", 8, "Natural / audio-led sync", 10.0]
    controls["size"] = [600.0, 535.0]
    controls["outputs"].append(
        {
            "name": "max_h3_native_shot_seconds",
            "type": "FLOAT",
            "links": [],
        }
    )
    controls["outputs"].append(
        {
            "name": "h3_generation_pass_target_seconds",
            "type": "FLOAT",
            "links": [],
        }
    )

    master = _node(workflow, 102)
    master["type"] = "DiffusionGemmaAdvertisementMasterContractV2"
    master["title"] = "ADVERTISEMENT MASTER V2 — 3-pass continuity preference + planner-owned seams"
    master["properties"] = _properties(
        master, "DiffusionGemmaAdvertisementMasterContractV2", "821"
    )
    master["size"] = [558.0, 370.0]
    master["inputs"].append(
        {
            "name": "max_h3_native_shot_seconds",
            "type": "FLOAT",
            "widget": {"name": "max_h3_native_shot_seconds"},
            "link": None,
        }
    )
    master["widgets_values"].append(5.0)
    master["inputs"].append(
        {
            "name": "h3_generation_pass_target_seconds",
            "type": "FLOAT",
            "widget": {"name": "h3_generation_pass_target_seconds"},
            "link": None,
        }
    )
    master["widgets_values"].append(10.0)

    defaults = _node(workflow, 103)
    defaults["type"] = "DiffusionGemmaAdvertisementPlanningDefaultsV2"
    defaults["title"] = "AUTO PRODUCT + RELAY POLICY V2 — no hand-authored seam state"
    defaults["properties"] = _properties(
        defaults, "DiffusionGemmaAdvertisementPlanningDefaultsV2", "822"
    )
    defaults["widgets_values"] = []
    defaults["size"] = [465.0, 170.0]
    defaults["outputs"][1]["name"] = "continuity_policy_json"

    planner = _node(workflow, 104)
    planner["type"] = "DiffusionGemmaAdvertisementMultiShotPlannerV2"
    planner["title"] = "ADVERTISEMENT H3 PLAN V2 — native-cut aligned 2–4 pass selection"
    planner["properties"] = _properties(
        planner, "DiffusionGemmaAdvertisementMultiShotPlannerV2", "823"
    )
    shot_metadata_input = _input(planner, "shot_metadata_json")
    shot_metadata_input.pop("widget", None)
    lane_state_input = _input(planner, "lane_states_json")
    lane_state_input["name"] = "continuity_policy_json"
    lane_state_input.pop("widget", None)
    old_planner_widgets = list(planner.get("widgets_values", []))
    performance_value = (
        old_planner_widgets[2]
        if len(old_planner_widgets) >= 3
        else "Natural / audio-led sync"
    )
    if performance_value not in (
        "Natural / audio-led sync",
        "Dance / music sync",
        "Lyrics + lip sync",
    ):
        raise WorkflowError("Advertisement v2 planner has an unsupported saved performance mode.")
    planner["widgets_values"] = [performance_value]
    planner["size"] = [465.0, 570.0]

    request = _request_node(controls)
    compiler = _compiler_node(controls)
    branch_status = _branch_status_node(_node(workflow, 133))
    workflow["nodes"].extend((request, compiler, branch_status))
    group_updates = {
        3: -10250.0,
        4: -9625.0,
    }
    groups = {int(group.get("id", -1)): group for group in workflow.get("groups", [])}
    for group_id, new_top in group_updates.items():
        group = groups.get(group_id)
        if group is None or len(group.get("bounding", [])) != 4:
            raise WorkflowError(f"Advertisement v2 requires organized group {group_id}.")
        left, old_top, width, height = (float(value) for value in group["bounding"])
        bottom = old_top + height
        if new_top >= bottom:
            raise WorkflowError(f"Advertisement v2 group {group_id} has invalid bounds.")
        group["bounding"] = [left, new_top, width, bottom - new_top]

    _disconnect(workflow, 43, "user_prompt")
    _disconnect(workflow, 45, "creative_brief")
    _connect(workflow, 82, 0, 140, "campaign_contract_json", 0)
    _connect(workflow, 83, 0, 140, "reference_contract_json", 1)
    _connect(workflow, 129, 18, 140, "max_h3_native_shot_seconds", 2)
    _connect(workflow, 140, 0, 43, "user_prompt", 0)
    _connect(workflow, 140, 0, 45, "creative_brief", 0)
    _connect(workflow, 129, 18, 102, "max_h3_native_shot_seconds", 9)
    _connect(workflow, 129, 19, 102, "h3_generation_pass_target_seconds", 10)

    _connect(workflow, 6, 1, 142, "source", 0)

    _connect(workflow, 102, 0, 141, "advertisement_contract_json", 0)
    _connect(workflow, 101, 0, 141, "director_final_json", 1)
    _connect(workflow, 101, 1, 141, "director_repair_report_json", 2)
    _connect(workflow, 140, 1, 141, "art_direction_request_json", 3)
    _connect(workflow, 84, 7, 141, "reference_asset_manifest_json", 4)
    _connect(workflow, 84, 2, 141, "product_image", 5)

    end_card = _node(workflow, 112)
    end_card["type"] = "DiffusionGemmaAdvertisementEndCardRendererV2"
    end_card["title"] = "AUTO END CARD V2 — governed Director / Product 3 palette"
    end_card["properties"] = _properties(
        end_card, "DiffusionGemmaAdvertisementEndCardRendererV2", "832"
    )
    width_input = _input(end_card, "width")
    height_input = _input(end_card, "height")
    end_card["inputs"] = [
        _input(end_card, "advertisement_contract_json"),
        {"name": "art_direction_contract_json", "type": "STRING", "link": None},
        width_input,
        height_input,
    ]
    for link in workflow["links"]:
        if int(link[3]) == 112 and int(link[0]) == int(width_input["link"]):
            link[4] = 2
        if int(link[3]) == 112 and int(link[0]) == int(height_input["link"]):
            link[4] = 3
    end_card["widgets_values"] = [720, 1280]
    end_card["size"] = [430.0, 220.0]
    _connect(workflow, 141, 0, 112, "art_direction_contract_json", 1)

    subgraphs = workflow.get("definitions", {}).get("subgraphs", [])
    if len(subgraphs) != 2:
        raise WorkflowError("Organized Advertisement v2 migration requires exactly two subgraphs.")
    old_lane_id = str(subgraphs[0].get("id", ""))
    old_finish_id = str(subgraphs[1].get("id", ""))
    subgraphs[0]["id"] = LANE_SUBGRAPH_UUID
    subgraphs[0]["name"] = "Advertisement H3 native-cut lanes v2"
    subgraphs[1]["id"] = FINISH_SUBGRAPH_UUID
    subgraphs[1]["name"] = "Advertisement deterministic finishing v2"
    for node in workflow["nodes"]:
        if node.get("type") == old_lane_id:
            node["type"] = LANE_SUBGRAPH_UUID
        elif node.get("type") == old_finish_id:
            node["type"] = FINISH_SUBGRAPH_UUID
    for node in subgraphs[0].get("nodes", []):
        if node.get("type") == "DiffusionGemmaAdvertisementRelayArtifact":
            widgets = list(node.get("widgets_values", []))
            if len(widgets) < 3:
                raise WorkflowError("Relay Artifact widgets are incomplete.")
            widgets[2] = 0.25
            node["widgets_values"] = widgets
            node["title"] = str(node.get("title", "")).replace(
                "Persist exact retained tail", "Persist 0.25 MP exact retained tail"
            )

    note = _node(workflow, 135)
    note["title"] = "START HERE — Advertisement v2 / automatic art direction + native-cut continuity"
    note["widgets_values"] = [
        "# DiffusionGemma Advertisement v2 — MiniMax Music 3 + MiniMax H3\n\n"
        "This is a new workflow UUID. The reliable Advertisement v1 and music-video V6 files remain untouched.\n\n"
        "1. ADVERTISEMENT CONTROLS V2 exposes one H3 generation-pass target. The 10s default prefers three passes for a 30s ad; 7.5s prefers four and 15s restores the faster two-pass mode. The hard H3 ceiling remains 15s, while the Director's native shots are automatically capped at 5s.\n"
        "2. DiffusionGemma receives the shot-cadence and unified-campaign contract. The v2 planner starts from the preferred pass count and uses only authored native cuts; it never splits or retimes a shot, and falls back to another 2–4-pass count only when the authored timestamps require it.\n"
        "3. Picture 4 is still continuity-only, but v2 retains it at 0.25 MP instead of 0.064 MP. Pictures 1–3 remain the performer/product authorities in every pass.\n"
        "4. End-card colors are automatic. The same Director pass writes one governed palette line into the H3 style opening; malformed/missing proposals fall back to a Product 3-derived accent with deterministic neutral contrast colors, then a safe accessible palette. There are no color widgets.\n"
        "5. MiniMax Music 3 remains the default soundtrack. Existing upload and ACE fallback branches are preserved. Saved files remain review drafts until QA has evidence."
    ]
    try:
        speed_node = _node(workflow, 138)
        speed_node["title"] = "EasyCache ACTIVE — user's reliable organized configuration retained"
    except WorkflowError:
        pass

    marker = dict(workflow.get("extra", {}).get(MARKER, {}))
    marker.update(
        {
            "version": VERSION,
            "source_workflow_id": original_id,
            "source_workflow_file_sha256": source_sha256,
            "source_workflow_is_never_overwritten": True,
            "workflow_uuid_is_fresh": True,
            "graph_form": "organized_two_subgraphs",
            "max_h3_native_shot_seconds_default": 5.0,
            "max_h3_generation_pass_seconds": 15.0,
            "preferred_h3_generation_pass_seconds_default": 10.0,
            "preferred_h3_generation_lane_count_default": 3,
            "generation_boundary_policy": "preferred_lane_count_then_director_native_shot_starts_only_no_retiming",
            "relay_max_megapixels": 0.25,
            "end_card_palette": "director_h3_prompt_carrier_then_product_accent_neutrals_then_safe_fallback",
        }
    )
    workflow.setdefault("extra", {})[MARKER] = marker
    workflow["extra"]["workflow_note"] = (
        "Advertisement v2: automatic Director-prompt/product palette; automatic 5s native-shot cap, visible "
        "10s pass target, and hard 15s ceiling; preferred-count native-cut-aligned plan; 0.25 MP Picture 4 relay; "
        "v1/V6 untouched."
    )
    validate(workflow, source_sha256)
    return workflow


def _origin(workflow: dict[str, Any], target_id: int, input_name: str) -> tuple[int, int]:
    target_input = _input(_node(workflow, target_id), input_name)
    link_id = target_input.get("link")
    match = next((link for link in workflow["links"] if int(link[0]) == int(link_id)), None)
    if match is None:
        raise WorkflowError(f"Missing link for {target_id}:{input_name}.")
    return int(match[1]), int(match[2])


def _overlap(first: dict[str, Any], second: dict[str, Any]) -> bool:
    first_x, first_y = (float(value) for value in first.get("pos", [0.0, 0.0])[:2])
    second_x, second_y = (float(value) for value in second.get("pos", [0.0, 0.0])[:2])
    first_width, first_height = (
        float(value) for value in first.get("size", [0.0, 0.0])[:2]
    )
    second_width, second_height = (
        float(value) for value in second.get("size", [0.0, 0.0])[:2]
    )
    return (
        first_x < second_x + second_width
        and second_x < first_x + first_width
        and first_y < second_y + second_height
        and second_y < first_y + first_height
    )


def validate(workflow: dict[str, Any], source_sha256: str) -> None:
    if workflow.get("id") != WORKFLOW_UUID or int(workflow.get("revision", 0)) != 1:
        raise WorkflowError("Advertisement v2 must keep its fresh revision-1 UUID.")
    expected_types = {
        102: "DiffusionGemmaAdvertisementMasterContractV2",
        103: "DiffusionGemmaAdvertisementPlanningDefaultsV2",
        104: "DiffusionGemmaAdvertisementMultiShotPlannerV2",
        112: "DiffusionGemmaAdvertisementEndCardRendererV2",
        129: "DiffusionGemmaAdvertisementWorkflowControlsV2",
        140: "DiffusionGemmaAdvertisementArtDirectionRequestV2",
        141: "DiffusionGemmaAdvertisementArtDirectionCompilerV2",
    }
    for node_id, class_type in expected_types.items():
        if _node(workflow, node_id).get("type") != class_type:
            raise WorkflowError(f"Advertisement v2 node {node_id} lost {class_type}.")
    controls = _node(workflow, 129)
    if controls.get("widgets_values") != ["30 seconds", 8, "Natural / audio-led sync", 10.0]:
        raise WorkflowError("Advertisement v2 controls lost the default 10-second pass target.")
    if _origin(workflow, 45, "max_h3_shot_seconds") != (129, 14):
        raise WorkflowError("Project Master must keep the internal 15-second generation-pass ceiling.")
    if _origin(workflow, 102, "max_h3_native_shot_seconds") != (129, 18):
        raise WorkflowError("Advertisement v2 Master lost the automatic native-shot cap.")
    if _origin(workflow, 102, "h3_generation_pass_target_seconds") != (129, 19):
        raise WorkflowError("Advertisement v2 Master lost the visible generation-pass target.")
    if _origin(workflow, 43, "user_prompt") != (140, 0) or _origin(workflow, 45, "creative_brief") != (140, 0):
        raise WorkflowError("Director and Project Master must consume the governed v2 brief.")
    if _origin(workflow, 142, "source") != (6, 1):
        raise WorkflowError("Advertisement v2 must expose the friendly H3 branch-gate status.")
    if _origin(workflow, 112, "art_direction_contract_json") != (141, 0):
        raise WorkflowError("Automatic art direction is not connected to the v2 end-card renderer.")
    planner = _node(workflow, 104)
    for input_name in ("shot_metadata_json", "continuity_policy_json"):
        if "widget" in _input(planner, input_name):
            raise WorkflowError(
                f"Advertisement v2 planner {input_name} retained a ghost JSON widget."
            )
    performance_input = _input(planner, "performance_mode")
    if performance_input.get("widget", {}).get("name") != "performance_mode":
        raise WorkflowError("Advertisement v2 planner lost its performance-mode combo widget.")
    if planner.get("widgets_values") not in (
        ["Natural / audio-led sync"],
        ["Dance / music sync"],
        ["Lyrics + lip sync"],
    ):
        raise WorkflowError("Advertisement v2 planner stored stale JSON widget values.")
    end_card = _node(workflow, 112)
    if any(name in {item.get("name") for item in end_card.get("inputs", [])} for name in ("background_color", "brand_color", "accent_color")):
        raise WorkflowError("Advertisement v2 end card still exposes manual color inputs.")
    if len(end_card.get("widgets_values", [])) != 2:
        raise WorkflowError("Advertisement v2 end card still stores manual palette widgets.")
    link_ids = [int(link[0]) for link in workflow.get("links", [])]
    if len(link_ids) != len(set(link_ids)):
        raise WorkflowError("Advertisement v2 has duplicate top-level link ids.")
    by_id = {int(node["id"]): node for node in workflow.get("nodes", [])}
    by_link = {int(link[0]): link for link in workflow.get("links", [])}
    for link_id, link in by_link.items():
        if len(link) != 6:
            raise WorkflowError(f"Advertisement v2 link {link_id} is malformed.")
        origin_id, origin_slot = int(link[1]), int(link[2])
        target_id, target_slot = int(link[3]), int(link[4])
        if origin_id not in by_id or target_id not in by_id:
            raise WorkflowError(f"Advertisement v2 link {link_id} references a missing node.")
        try:
            origin_output = by_id[origin_id]["outputs"][origin_slot]
            target_input = by_id[target_id]["inputs"][target_slot]
        except (KeyError, IndexError) as exc:
            raise WorkflowError(
                f"Advertisement v2 link {link_id} references an invalid socket slot."
            ) from exc
        if link_id not in [int(value) for value in (origin_output.get("links") or [])]:
            raise WorkflowError(f"Advertisement v2 link {link_id} lost its origin back-reference.")
        target_link = target_input.get("link")
        if target_link is None or int(target_link) != link_id:
            raise WorkflowError(f"Advertisement v2 link {link_id} lost its target back-reference.")
        origin_type = str(origin_output.get("type", "*"))
        target_type = str(target_input.get("type", "*"))
        link_type = str(link[5])
        for left_type, right_type in (
            (origin_type, link_type),
            (link_type, target_type),
        ):
            if left_type != "*" and right_type != "*" and left_type != right_type:
                raise WorkflowError(
                    f"Advertisement v2 link {link_id} has incompatible socket types: "
                    f"{origin_type} -> {link_type} -> {target_type}."
                )
    for node in workflow.get("nodes", []):
        for item in node.get("inputs", []):
            link_id = item.get("link")
            if link_id is not None and int(link_id) not in by_link:
                raise WorkflowError(
                    f"Advertisement v2 node {node.get('id')} input {item.get('name')} has a dangling link."
                )
        for item in node.get("outputs", []):
            for link_id in item.get("links") or []:
                if int(link_id) not in by_link:
                    raise WorkflowError(
                        f"Advertisement v2 node {node.get('id')} output {item.get('name')} has a dangling link."
                    )
    for new_id in (140, 141, 142):
        new_node = by_id[new_id]
        collisions = [
            int(node["id"])
            for node in workflow.get("nodes", [])
            if int(node["id"]) != new_id and _overlap(new_node, node)
        ]
        if collisions:
            raise WorkflowError(
                f"Advertisement v2 node {new_id} overlaps top-level node(s): {collisions}."
            )
    groups = {int(group.get("id", -1)): group for group in workflow.get("groups", [])}
    for node_id, group_id in ((140, 3), (141, 4), (142, 3)):
        node = by_id[node_id]
        group = groups.get(group_id)
        if group is None or len(group.get("bounding", [])) != 4:
            raise WorkflowError(f"Advertisement v2 organized group {group_id} is missing.")
        left, top, width, height = (float(value) for value in group["bounding"])
        x, y = (float(value) for value in node["pos"][:2])
        node_width, node_height = (float(value) for value in node["size"][:2])
        if not (
            left <= x
            and top <= y
            and x + node_width <= left + width
            and y + node_height <= top + height
        ):
            raise WorkflowError(
                f"Advertisement v2 node {node_id} is outside organized group {group_id}."
            )
    if int(workflow.get("last_node_id", -1)) != max(by_id):
        raise WorkflowError("Advertisement v2 last_node_id is stale.")
    if int(workflow.get("last_link_id", -1)) != max(by_link):
        raise WorkflowError("Advertisement v2 last_link_id is stale.")
    subgraphs = workflow.get("definitions", {}).get("subgraphs", [])
    subgraph_ids = [str(subgraph.get("id", "")) for subgraph in subgraphs]
    if subgraph_ids != [LANE_SUBGRAPH_UUID, FINISH_SUBGRAPH_UUID]:
        raise WorkflowError("Advertisement v2 organized subgraph UUIDs are stale or reordered.")
    if len({str(workflow.get("id", "")), *subgraph_ids}) != 3:
        raise WorkflowError("Advertisement v2 workflow/subgraph UUIDs must be distinct.")
    relay_values = [
        float(node.get("widgets_values", [0, 0, 0])[2])
        for node in subgraphs[0].get("nodes", [])
        if node.get("type") == "DiffusionGemmaAdvertisementRelayArtifact"
    ]
    if relay_values != [0.25, 0.25, 0.25]:
        raise WorkflowError("Advertisement v2 relay references must retain 0.25 MP.")
    relay_nodes = [
        node
        for node in subgraphs[0].get("nodes", [])
        if node.get("type") == "DiffusionGemmaAdvertisementRelayArtifact"
    ]
    relay_gates = [
        node
        for node in subgraphs[0].get("nodes", [])
        if node.get("type") == "DiffusionGemmaAdvertisementRelayGate"
    ]
    if [node.get("widgets_values") for node in relay_nodes] != [
        [1, 2, 0.25],
        [2, 3, 0.25],
        [3, 4, 0.25],
    ]:
        raise WorkflowError("Advertisement v2 relay artifacts lost their consecutive lane contract.")
    if [node.get("widgets_values") for node in relay_gates] != [
        [2, True],
        [3, True],
        [4, True],
    ]:
        raise WorkflowError("Advertisement v2 relay gates must remain enabled for lanes 2-4.")
    marker = workflow.get("extra", {}).get(MARKER, {})
    if marker.get("version") != VERSION or marker.get("source_workflow_file_sha256") != source_sha256:
        raise WorkflowError("Advertisement v2 source-lineage marker is incomplete.")


def _write_guarded(path: Path, payload: bytes, *, force: bool) -> str:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    if existed:
        current = path.read_bytes()
        if current == payload:
            return "verified"
        if not force:
            raise WorkflowError(f"Refusing to overwrite a different v2 workflow: {path}")
        try:
            parsed = json.loads(current.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WorkflowError(f"Refusing to replace unrecognized output: {path}") from exc
        marker = parsed.get("extra", {}).get(MARKER, {})
        if parsed.get("id") != WORKFLOW_UUID or marker.get("version") != VERSION:
            raise WorkflowError(f"Refusing to replace a workflow not owned by this v2 migration: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return "replaced" if existed else "created"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    source_path = args.source.resolve()
    source_bytes = source_path.read_bytes()
    try:
        source = json.loads(source_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WorkflowError("Source workflow is not valid UTF-8 JSON.") from exc
    source_sha256 = _sha256_bytes(source_bytes)
    migrated = migrate(source, source_sha256)
    payload = _json_bytes(migrated)
    summary = {
        "workflow_id": migrated["id"],
        "nodes": len(migrated["nodes"]),
        "links": len(migrated["links"]),
        "source_sha256": source_sha256,
        "sha256": _sha256_bytes(payload),
    }
    if args.check:
        print(json.dumps(summary, sort_keys=True))
        return 0
    if args.output is None:
        output_stem, replacement_count = re.subn(
            r"_v1(?=_|$)", "_v2", source_path.stem, count=1
        )
        if replacement_count == 0:
            output_stem = source_path.stem + "_v2"
        output = source_path.with_name(output_stem + source_path.suffix)
    else:
        output = args.output.resolve()
    if output.resolve() == source_path:
        raise WorkflowError("Advertisement v2 output must be different from its v1 source path.")
    summary["action"] = _write_guarded(output, payload, force=args.force)
    if source_path.read_bytes() != source_bytes:
        raise WorkflowError("Advertisement v1 source changed during v2 migration.")
    summary["path"] = str(output.resolve())
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
