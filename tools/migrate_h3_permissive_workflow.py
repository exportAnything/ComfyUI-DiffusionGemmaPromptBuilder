from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ACTIVE_RENDER_NODE_IDS = {
    1,
    2,
    4,
    7,
    8,
    9,
    10,
    11,
    12,
    16,
    17,
    18,
    19,
    20,
    27,
    352,
}


def _node(workflow: dict[str, Any], node_id: int) -> dict[str, Any]:
    for node in workflow.get("nodes", []):
        if node.get("id") == node_id:
            return node
    raise ValueError(f"workflow is missing expected node {node_id}")


def migrate(workflow: dict[str, Any]) -> dict[str, Any]:
    for node_id in ACTIVE_RENDER_NODE_IDS:
        _node(workflow, node_id)["mode"] = 0

    # These two legacy video nodes are disconnected, and DLSS remains a safe
    # optional bypass so the stable VHS output path does not depend on NGX.
    for node_id in (13, 14, 26):
        _node(workflow, node_id)["mode"] = 4

    target = _node(workflow, 332)
    if target.get("type") not in {
        "DiffusionGemmaTargetProfile",
        "DiffusionGemmaMiniMaxH3TargetProfile",
    }:
        raise ValueError("node 332 is not a supported DiffusionGemma target profile")
    target["type"] = "DiffusionGemmaMiniMaxH3TargetProfile"
    target.setdefault("properties", {})[
        "Node name for S&R"
    ] = "DiffusionGemmaMiniMaxH3TargetProfile"
    target["widgets_values"] = [
        "t2va",
        10,
        "auto_scene_audio",
        "",
        "auto",
        12,
        "auto",
        2,
        "",
        "auto",
        "",
        0,
    ]

    splitter = _node(workflow, 334)
    if splitter.get("type") != "DiffusionGemmaJSONSplitter":
        raise ValueError("node 334 is not DiffusionGemmaJSONSplitter")
    splitter["widgets_values"] = ["", 0.2, 32, "16:9 (Widescreen)"]
    outputs = splitter.get("outputs")
    if not isinstance(outputs, list) or len(outputs) < 16:
        raise ValueError("node 334 does not expose the expected splitter sockets")
    if outputs[13].get("name") != "minimax_h3_prompt":
        raise ValueError("node 334 output 13 is not minimax_h3_prompt")
    existing_links = outputs[13].get("links")
    if isinstance(existing_links, list):
        outputs[13]["links"] = [link for link in existing_links if link != 514] or None
    else:
        outputs[13]["links"] = None
    candidate_output = {
        "name": "candidate_minimax_h3_prompt",
        "type": "STRING",
        "links": [514],
    }
    if len(outputs) == 16:
        outputs.append(candidate_output)
    elif outputs[16].get("name") == "candidate_minimax_h3_prompt":
        outputs[16] = candidate_output
    else:
        raise ValueError("node 334 output 16 is already used by an unexpected socket")

    link = next((item for item in workflow.get("links", []) if item[0] == 514), None)
    if not isinstance(link, list) or len(link) < 6:
        raise ValueError("workflow is missing expected prompt link 514")
    if link[1] != 334 or link[3] != 351 or link[4] != 0:
        raise ValueError("prompt link 514 no longer joins splitter 334 to gate 351")
    link[2] = 16

    gate = _node(workflow, 351)
    if gate.get("type") != "DiffusionGemmaGenerationGate":
        raise ValueError("node 351 is not DiffusionGemmaGenerationGate")
    gate["widgets_values"] = ["warn_and_continue"]

    extra = workflow.setdefault("extra", {})
    existing_note = str(extra.get("workflow_note") or "").strip()
    migration_note = (
        "Permanent MiniMax-H3 workaround: deterministic T2VA syntax repair plus "
        "Generation Gate warn_and_continue on the preserved candidate H3 socket. "
        "Strict Grounding Guard and all non-H3 failures remain blocking. Render path "
        "enabled at 608x352; disconnected CreateVideo/SaveVideo and optional DLSS remain bypassed."
    )
    if migration_note not in existing_note:
        extra["workflow_note"] = " ".join(
            value for value in (existing_note, migration_note) if value
        )
    return workflow


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a permissive, render-enabled copy of a FastH3 T2VA workflow."
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    source = args.source.resolve()
    destination = args.destination.resolve()
    if source == destination:
        raise ValueError("destination must differ from source; the original is never overwritten")
    workflow = json.loads(source.read_text(encoding="utf-8"))
    migrated = migrate(workflow)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(migrated, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(destination)


if __name__ == "__main__":
    main()
