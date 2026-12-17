"""Copy the local ACE/LTX graph and prepend the official local Ideogram graph.

This writes an editable workflow. The installed ComfyUI frontend owns API export.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import uuid


APP = Path(__file__).resolve().parents[3]
BASE = APP / "user/default/workflows/14_ltx25_i2v+AUDIO_IN_PROCESS_SYNC.json"
OUT = APP / "output/diffusiongemma_official_sequence"
NAME = "DiffusionGemma_Official_AV_Sequence_8s.json"
COMMIT = "0bfbbbfa260e76f69137f5aa37b7553199c73bc0"
UPSTREAM = f"https://raw.githubusercontent.com/Comfy-Org/workflow_templates/{COMMIT}"
TEMPLATE_HASH = "3137e5d520fbb721d5ad6c40e6e68e41e3369d11b0ad5ff7ee4e8687a50b15f2"
BRIEF = (
    "Create an eight-second continuous cinematic rooftop performance at warm sunset. "
    "One adult female guitarist has shoulder-length dark wavy hair, a black leather jacket, "
    "a plain ivory top, dark jeans, and a red electric guitar. A city skyline and rooftop "
    "railings remain behind her. In the opening she stands with both hands naturally on "
    "the guitar; she begins a relaxed rhythmic strum, shifts her weight with the groove, "
    "then looks toward the skyline and settles into a held final pose. The camera makes "
    "one restrained smooth push from a medium-wide opening to a medium view. Preserve "
    "one performer, the guitar, wardrobe, setting, and sunset lighting throughout; no "
    "cuts, extra people, visible singing, text, captions, logos, or watermarks. The music "
    "is melodic guitar-led late-1990s/early-2000s alternative pop with a steady moderate "
    "groove and a clear hook; the rooftop setting does not change the requested genre. "
    "Instrumental only: no vocals, singing, speech, or authored sung lyrics."
)
STILL_INSTRUCTION = (
    "Author only the single opening image of this sequence, at time zero. Depict the "
    "guitarist poised before the first strum, both hands naturally positioned on the "
    "guitar, in the medium-wide opening composition. Translate future actions into "
    "this initial pose. The image caption contains only visible subjects, setting, "
    "composition, clothing, lighting, and photographic treatment. Omit music, audio, "
    "timing schedules, future movements, and camera travel from the image caption. "
    "No visible text, lettering, logos, or watermarks. Return the structured Ideogram "
    "caption requested by the image target profile."
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def source(path, url):
    if not path.is_file():
        with urlopen(url, timeout=30) as response:
            path.write_bytes(response.read())


def clone(node, node_id, title, position):
    result = copy.deepcopy(node)
    result.update(id=node_id, title=title, pos=list(position), mode=0)
    for item in result.get("inputs", []):
        item["link"] = None
    for item in result.get("outputs", []):
        item["links"] = []
    return result


def native_node(info, node_id, class_type, title, position, widgets):
    definition = info[class_type]
    inputs = []
    for section in ("required", "optional"):
        for name in definition.get("input_order", {}).get(section, []):
            dtype, options = definition["input"][section][name]
            kind = "COMBO" if isinstance(dtype, list) else dtype
            item = {"name": name, "type": kind, "link": None}
            if kind in {"STRING", "INT", "FLOAT", "BOOLEAN", "COMBO"} and not options.get("forceInput"):
                item["widget"] = {"name": name}
            inputs.append(item)
    outputs = [{"name": name, "type": dtype, "links": []} for name, dtype in
               zip(definition["output_name"], definition["output"])]
    return {"id": node_id, "type": class_type, "pos": list(position), "size": [470, 250],
            "flags": {}, "order": 0, "mode": 0, "inputs": inputs, "outputs": outputs,
            "title": title, "properties": {"cnr_id": "comfy-core", "Node name for S&R": class_type},
            "widgets_values": widgets}


def node(nodes, node_id):
    return next(item for item in nodes if item["id"] == node_id)


def connect(workflow, origin, slot, target, name, dtype):
    target_node = node(workflow["nodes"], target)
    index = next(i for i, item in enumerate(target_node["inputs"]) if item["name"] == name)
    link_id = max([item[0] for item in workflow["links"]] + [2000]) + 1
    workflow["links"].append([link_id, origin, slot, target, index, dtype])


def rebuild_links(workflow):
    nodes = {item["id"]: item for item in workflow["nodes"]}
    for item in nodes.values():
        for inp in item.get("inputs", []):
            inp["link"] = None
        for out in item.get("outputs", []):
            out["links"] = []
    for identifier, origin, origin_slot, target, target_slot, _ in workflow["links"]:
        nodes[origin]["outputs"][origin_slot]["links"].append(identifier)
        if nodes[target]["inputs"][target_slot]["link"] is not None:
            raise ValueError(f"Two links feed {target}:{target_slot}")
        nodes[target]["inputs"][target_slot]["link"] = identifier
    pending = set(nodes)
    position = 0
    while pending:
        ready = sorted(key for key in pending if all(link[1] not in pending for link in workflow["links"] if link[3] == key))
        if not ready:
            raise ValueError("Copied workflow contains a dependency cycle")
        for key in ready:
            nodes[key]["order"] = position
            position += 1
        pending.difference_update(ready)


def build(base_path, output_directory, brief, comfy_url):
    sources = output_directory / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    template_path = sources / "image_ideogram4_t2i.json"
    license_path = sources / "workflow_templates_LICENSE"
    source(template_path, UPSTREAM + "/templates/image_ideogram4_t2i.json")
    source(license_path, UPSTREAM + "/LICENSE")
    if sha(template_path) != TEMPLATE_HASH:
        raise ValueError("Official pinned template bytes changed")
    with urlopen(comfy_url.rstrip("/") + "/object_info", timeout=30) as response:
        info = json.load(response)
    write(sources / "object_info.json", info)
    original_hash = sha(base_path)
    (sources / "local_ace_ltx_source.json").write_bytes(base_path.read_bytes())
    workflow, official = read(base_path), read(template_path)
    workflow["id"] = str(uuid.uuid4())
    workflow["revision"] = 0
    nodes = workflow["nodes"]
    by_id = {item["id"]: item for item in nodes}
    by_id[177]["widgets_values"] = [brief]
    by_id[178]["widgets_values"] = [8]
    by_id[418]["widgets_values"] = [2601002, "fixed"]
    by_id[590]["widgets_values"] = [2601001, "fixed"]
    by_id[589]["widgets_values"] = ["Joint video-safe plan", 2]
    by_id[578]["widgets_values"][2] = "16:9"
    by_id[578]["widgets_values"][-1] = "Joint video-safe plan"
    by_id[556]["widgets_values"][1] = "Joint video-safe plan"
    by_id[591]["widgets_values"][1] = "Joint video-safe plan"
    by_id[510]["widgets_values"][7] = "Off"
    by_id[187]["widgets_values"] = ["", 0.35, 64, "16:9 (Widescreen)"]
    by_id[186]["widgets_values"] = [0.45, "cinematic", 0.65, "off", 2048, "reuse"]
    by_id[456]["widgets_values"][4] = 24
    by_id[481]["widgets_values"] = ["diffusiongemma_official_sequence/rooftop_av_8s", "auto", "auto"]
    by_id[624]["widgets_values"] = ["Use the selected ACE-Step excerpt as the exact soundtrack. Let the guitarist's strum, weight shift and final pose follow the measured rhythm and phrase energy. No visible singing or intelligible speech. The conditioning guide and final soundtrack share the same timing."]
    by_id[116]["widgets_values"] = ["# DiffusionGemma official image / audio / video sequence\n\nEdit the shared rooftop brief. DiffusionGemma writes the structured opening image, a joint video-safe full-song blueprint, then an audio-aware LTX caption. Local Ideogram 4 renders the opening image; one ACE-Step candidate provides the pristine soundtrack; LTX renders one continuous eight-second take. Native 193-frame sampling is trimmed to 192 frames at 24 fps for delivery.\n\nImage seed: 2601000. Song seed: 2601001. Video seed: 2601002. Music QC and generation gates remain active. This saved graph has not been executed or creatively approved. Source records and the upstream MIT notice accompany the output copy."]

    image = clone(node(official["nodes"], 98), 900, "01 · Official local Ideogram 4 · opening image", (-3850, -1700))
    image_definition = copy.deepcopy(next(item for item in official["definitions"]["subgraphs"] if item["id"] == image["type"]))
    image_id = str(uuid.uuid4())
    image["type"] = image_id
    image_definition["id"] = image_id
    # The current frontend resolves all nine promoted sockets from proxyWidgets.
    image["inputs"] = [{"name": item["name"], "type": item["type"], "widget": {"name": item["name"]}, "link": None} for item in image_definition["inputs"]]
    image["widgets_values"] = []
    for identifier, value in ((27, [768, "fixed"]), (28, [448, "fixed"]), (18, [2601000, "fixed"])):
        node(image_definition["nodes"], identifier)["widgets_values"] = value
    for identifier, filename in ((23, "ideogram4_fp8_scaled.safetensors"), (154, "ideogram4_unconditional_fp8_scaled.safetensors"), (14, "qwen3vl_8b_fp8_scaled.safetensors"), (9, "flux2-vae.safetensors")):
        selected = node(image_definition["nodes"], identifier)
        selected["widgets_values"][0] = filename
        role = {23: ("UNETLoader", "unet_name"), 154: ("UNETLoader", "unet_name"), 14: ("CLIPLoader", "clip_name"), 9: ("VAELoader", "vae_name")}[identifier]
        if filename not in info[role[0]]["input"]["required"][role[1]][0]:
            raise ValueError(f"Official image model is not installed: {filename}")
    # Clear the upstream sample caption so no fallback skateboard/text composition survives.
    node(image_definition["nodes"], 24)["widgets_values"] = [""]
    workflow["definitions"]["subgraphs"].append(image_definition)

    opening = native_node(info, 901, "StringConcatenate", "Shared brief → opening-frame instruction", (-6150, -2400), ["", STILL_INSTRUCTION, "\n\n"])
    context = clone(by_id[183], 902, "Image Director · text-only opening context", (-5600, -2400))
    context["widgets_values"] = [1, 60, 60, "trim", False, "", "video_recreation"]
    fixture = read(Path(__file__).resolve().parents[1] / "examples/11_ideogram4_strict_grounded_prompt.json")
    profile = clone(next(item for item in fixture["nodes"] if item["type"] == "DiffusionGemmaIdeogram4TargetProfile"), 903, "Ideogram 4 · structured cinematic still", (-5600, -1700))
    profile["widgets_values"] = ["16:9", "Photoreal cinematic rooftop opening frame at warm sunset; one adult guitarist, medium-wide composition, no visible text.", "", True, "auto", ""]
    guard = clone(by_id[185], 904, "Image Director · local generation settings", (-5600, -1100))
    guard["widgets_values"][3] = 2601000
    generator = clone(by_id[186], 905, "DiffusionGemma · author Ideogram JSON", (-5050, -2400))
    generator["widgets_values"] = [0.45, "cinematic", 0.65, "off", 2048, "reuse"]
    splitter = clone(by_id[187], 906, "Validated image caption + 832×448 canvas", (-4500, -2400))
    splitter["widgets_values"] = ["", 0.35, 64, "16:9 (Widescreen)"]
    gate = clone(next(item for item in fixture["nodes"] if item["type"] == "DiffusionGemmaGenerationGate"), 907, "Fail closed · image prompt gate", (-3950, -2400))
    save = clone(node(official["nodes"], 158), 908, "Save coordinated opening frame", (-3200, -1650))
    save["widgets_values"] = ["diffusiongemma_official_sequence/rooftop_opening"]
    previews = [clone(by_id[189], identifier, title, pos) for identifier, title, pos in
                ((909, "IMAGE PROMPT · gated structured JSON", (-3300, -2500)), (910, "IMAGE READY · validation flag", (-3300, -2250)), (911, "IMAGE METADATA · contract evidence", (-3300, -2000)))]
    # Keep the original image-source ID and every existing downstream image link.
    release = clone(by_id[483], 179, "Release image models · opening frame to song and video", (-3200, -1250))
    release["size"] = [420, 100]
    nodes[nodes.index(by_id[179])] = release
    nodes.extend([image, opening, context, profile, guard, generator, splitter, gate, save, *previews])
    for origin, slot, target, name, dtype in (
        (177, 0, 901, "string_a", "STRING"), (901, 0, 902, "user_prompt", "STRING"),
        (182, 0, 905, "model_config", "DG_MODEL_CONFIG"), (902, 0, 905, "gemma_context", "DG_CONTEXT"),
        (903, 0, 905, "target_profile_config", "DG_TARGET_PROFILE_CONFIG"), (904, 0, 905, "grounding_guard_config", "DG_GROUNDING_GUARD_CONFIG"),
        (905, 0, 906, "final_json", "STRING"), (902, 0, 906, "gemma_context", "DG_CONTEXT"),
        (903, 0, 906, "target_profile_config", "DG_TARGET_PROFILE_CONFIG"), (906, 1, 907, "prompt", "STRING"),
        (906, 12, 907, "ready_for_generation", "BOOLEAN"), (906, 4, 907, "metadata_json", "STRING"),
        (907, 0, 900, "text", "STRING"), (906, 10, 900, "value", "INT"), (906, 11, 900, "value_1", "INT"),
        (900, 0, 179, "anything", "IMAGE"), (900, 0, 908, "images", "IMAGE"),
        (907, 0, 909, "source", "STRING"), (906, 12, 910, "source", "BOOLEAN"), (906, 4, 911, "source", "STRING"),
    ):
        connect(workflow, origin, slot, target, name, dtype)

    vocal_mode = native_node(info, 913, "RegexExtract", "Song plan → vocal or instrumental QC", (3300, -2350),
        ["", r'(?<!\\)"vocal_mode"\s*:\s*"(vocal_hook|instrumental)"', "First Group", False, False, False, 1])
    nodes.append(vocal_mode)
    by_id[610]["inputs"].append({"name": "vocal_mode", "type": "STRING", "link": None})
    connect(workflow, 556, 0, 913, "string", "STRING")
    connect(workflow, 913, 0, 610, "vocal_mode", "STRING")

    ltx = next(item for item in workflow["definitions"]["subgraphs"] if item["id"] == by_id[456]["type"])
    new_ltx_id = str(uuid.uuid4())
    ltx["id"] = new_ltx_id
    by_id[456]["type"] = new_ltx_id
    # A new promoted seed socket changes the wrapper widget order. Retain the
    # child widget values and let the installed frontend promote them afresh.
    by_id[456]["properties"].pop("proxyWidgets", None)
    by_id[456]["widgets_values"] = []
    for identifier, values in (
        (421, ["ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "default"]),
        (424, ["ltx-2.5-video-vae-bf16.safetensors"]),
        (425, ["ltx-2.5-audio-vae-bf16.safetensors"]),
        (428, ["gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "ltxv", "default"]),
        (433, ["ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"]),
        (432, [24, "fixed"]),
        (357, [0.7, False]),
    ):
        node(ltx["nodes"], identifier)["widgets_values"] = values
    sigma_link = next(item for item in ltx["links"] if item["id"] == 921)
    sigma_link.update(origin_id=397, origin_slot=0)
    node(ltx["nodes"], 397)["mode"] = 0
    node(ltx["nodes"], 397)["outputs"][0]["links"] = [921]
    removed_links = {item["id"] for item in ltx["links"] if item["origin_id"] in {508, 583} or item["target_id"] in {508, 583}}
    ltx["nodes"] = [item for item in ltx["nodes"] if item["id"] not in {508, 583}]
    ltx["links"] = [item for item in ltx["links"] if item["id"] not in removed_links]
    for item in ltx["nodes"]:
        for output in item.get("outputs", []):
            if output.get("links"):
                output["links"] = [value for value in output["links"] if value not in removed_links]
    noise = node(ltx["nodes"], 431)
    noise["inputs"][0]["link"] = 922
    noise["widgets_values"] = [2601002, "fixed"]
    ltx["nodes"] = [item for item in ltx["nodes"] if item["id"] != 550]
    seed_link = next(item for item in ltx["links"] if item["id"] == 922)
    seed_link.update(target_id=431, target_slot=0, type="INT")
    node(ltx["nodes"], 432)["widgets_values"] = [24, "fixed"]
    trim = native_node(info, 900, "ImageFromBatch", "Exact delivery · 192 frames at 24 fps", (4920, 6420), [0, 192])
    trim["size"] = [400, 170]
    trim["inputs"][0]["link"] = 982
    trim["outputs"][0]["links"] = [1200]
    image_link = next(item for item in ltx["links"] if item["id"] == 982)
    image_link.update(target_id=900, target_slot=0)
    node(ltx["nodes"], 453)["inputs"][0]["link"] = 1200
    ltx["nodes"].append(trim)
    ltx["links"].append({"id": 1200, "origin_id": 900, "origin_slot": 0, "target_id": 453, "target_slot": 0, "type": "IMAGE"})
    ltx.setdefault("state", {}).update(lastNodeId=900, lastLinkId=1200)
    rebuild_links(workflow)
    workflow["last_node_id"] = max(item["id"] for item in nodes)
    workflow["last_link_id"] = max(item[0] for item in workflow["links"])
    workflow.setdefault("groups", []).append({"id": max([item.get("id", 0) for item in workflow.get("groups", [])] + [0]) + 1,
        "title": "Official local Ideogram 4 + DiffusionGemma opening-frame authoring", "bounding": [-6250, -2700, 3500, 1750], "color": "#3f789e", "flags": {}})
    workflow.setdefault("extra", {})["diffusiongemma_official_av_sequence"] = {"version": 1, "original_sha256": original_hash,
        "upstream_commit": COMMIT, "image_template_sha256": TEMPLATE_HASH, "duration_seconds": 8, "fps": 24,
        "delivery_frames": 192, "image_seed": 2601000, "song_seed": 2601001, "video_seed": 2601002,
        "license": license_path.read_text(encoding="utf-8"), "api_export": "Installed frontend graphToPrompt required", "executed": False}
    manifest = {"schema": "diffusiongemma.official_av_sequence.v1", "workflow_path": str(APP / "user/default/workflows" / NAME),
        "output_copy": str(output_directory / NAME), "source_workflow_path": str(base_path), "source_workflow_sha256": original_hash,
        "official_sources": [{"url": UPSTREAM + "/templates/image_ideogram4_t2i.json", "path": str(template_path), "sha256": sha(template_path)},
            {"url": UPSTREAM + "/LICENSE", "path": str(license_path), "sha256": sha(license_path), "license": "MIT"}],
        "generation": {"image_models": ["ideogram4_fp8_scaled.safetensors", "ideogram4_unconditional_fp8_scaled.safetensors", "qwen3vl_8b_fp8_scaled.safetensors", "flux2-vae.safetensors"],
            "image_recipe": "Official Default 20 steps / Euler / DualModelGuider / CFGOverride", "canvas": [832, 448],
            "audio": "One joint video-safe 90-second ACE song, exact 8-second QC-selected pristine excerpt", "video": "One continuous native LTX-2.5 take, native 193 to editorial 192 frames at 24 fps"},
        "fixed_in_copy": ["Visible video seed now reaches both samplers", "Wrapper promotion retains native model selections", "Official first-stage distilled sigmas and 0.7 I2V strength", "24 fps delivery", "Exact 192-frame delivery trim", "Removed dormant video preview output"],
        "queue_submitted": False, "api_export_verified": False, "creative_acceptance": "pending"}
    write(output_directory / NAME, workflow)
    write(APP / "user/default/workflows" / NAME, workflow)
    for filename, expected, role in (
        ("video_ltx2_5_i2v.json", "03b136ba0ad752c1e91e496a23fa4f4826ef881777d591dc9129c459922e7dac", "LTX-2.5 sampling recipe reference"),
        ("audio_ace_step_1_5_split_4b.json", "881a395d6fe6f19bd9679644802d0e829c53bd6c6ca92d9ad33a56647d74a031", "ACE-Step split 4B recipe reference"),
    ):
        reference = sources / filename
        url = UPSTREAM + "/templates/" + filename
        source(reference, url)
        if sha(reference) != expected:
            raise ValueError(f"Official reference digest changed: {filename}")
        manifest["official_sources"].append({"url": url, "path": str(reference), "sha256": expected, "role": role, "license": "MIT"})
    manifest["adaptations"] = ["ACE language-model temperature 0.72", "LTX frozen external ACE audio with the local MultimodalGuider", "Instrumental/vocal audio QC follows the validated DiffusionGemma song plan"]
    manifest["workflow_sha256"] = sha(output_directory / NAME)
    write(output_directory / "sources_manifest.json", manifest)
    if sha(base_path) != original_hash:
        raise ValueError("Original workflow changed during copy construction")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output-directory", type=Path, default=OUT)
    parser.add_argument("--brief", default=BRIEF)
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    args = parser.parse_args()
    manifest = build(args.base, args.output_directory, args.brief, args.comfy_url)
    print(json.dumps({key: manifest[key] for key in ("workflow_path", "workflow_sha256", "source_workflow_sha256", "queue_submitted")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
