"""Export the sequence with the installed frontend without submitting it."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from playwright.async_api import async_playwright


async def export(workflow_path, output_directory, comfy_url, replay=False):
    source = json.loads(workflow_path.read_text(encoding="utf-8-sig"))
    address = urlsplit(comfy_url)
    if address.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("This workflow exporter requires local ComfyUI")
    errors = []
    async with async_playwright() as runtime:
        browser = await runtime.chromium.launch(channel="msedge", headless=True)
        context = await browser.new_context(viewport={"width": 1600, "height": 1000})

        async def local_read_only(route):
            request = route.request
            target = urlsplit(request.url)
            if request.method not in {"GET", "HEAD", "OPTIONS"} or target.hostname not in {address.hostname, "localhost", "127.0.0.1", "::1"}:
                await route.abort("blockedbyclient")
            else:
                await route.continue_()

        await context.route("**/*", local_read_only)
        page = await context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)[:1000]))
        try:
            await page.goto(comfy_url, wait_until="domcontentloaded", timeout=60000)
            await page.wait_for_function("window.comfyAPI?.app?.app?.positionConversion && window.comfyAPI.app.app.rootGraph", timeout=60000)
            result = await page.evaluate("""async graph => {
                const app = window.comfyAPI.app.app;
                await app.loadGraphData(graph, true, false, null,
                    {skipAssetScans: true, silentAssetErrors: true, deferWarnings: true});
                return await app.graphToPrompt();
            }""", source)
            await page.screenshot(path=str(output_directory / "workflow.png"))
        finally:
            await context.close()
            await browser.close()
    graph = result["output"]
    with urlopen(comfy_url.rstrip("/") + "/object_info", timeout=30) as response:
        info = json.load(response)
    missing = sorted({node["class_type"] for node in graph.values()} - info.keys())
    hosted = [key for key, node in graph.items() if info.get(node["class_type"], {}).get("category", "").startswith("partner/")
              or any(info.get(node["class_type"], {}).get(flag) for flag in ("api_node", "is_api_node"))]
    audio_batches = {key: node["inputs"].get("batch_size") for key, node in graph.items() if node["class_type"] in {"LTXVEmptyLatentAudio", "EmptyAceStep1.5LatentAudio", "EmptyLTXVLatentVideo"}}
    video_noises = {key: node["inputs"].get("noise_seed") for key, node in graph.items() if node["class_type"] == "RandomNoise" and key.startswith("456:")}
    def constant_value(value):
        if isinstance(value, list) and len(value) == 2:
            upstream = graph[value[0]]
            if upstream["class_type"] == "SeedNode":
                return upstream["inputs"]["seed"]
            if upstream["class_type"] in {"PrimitiveInt", "PrimitiveFloat", "PrimitiveStringMultiline"}:
                return constant_value(upstream["inputs"]["value"])
        return value
    video_seeds = {key: constant_value(value) for key, value in video_noises.items()}
    trims = {key: node["inputs"] for key, node in graph.items() if node["class_type"] == "ImageFromBatch"}
    video = graph["456:453"]["inputs"]
    retained = graph[video["images"][0]]
    selections = {"transformer": graph["456:421"]["inputs"]["unet_name"],
                  "video_vae": graph["456:424"]["inputs"]["vae_name"],
                  "audio_vae": graph["456:425"]["inputs"]["vae_name"],
                  "encoder": graph["456:428"]["inputs"]["clip_name"],
                  "upscaler": graph["456:433"]["inputs"]["model_name"]}
    expected = {"transformer": "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
                "video_vae": "ltx-2.5-video-vae-bf16.safetensors", "audio_vae": "ltx-2.5-audio-vae-bf16.safetensors",
                "encoder": "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
                "upscaler": "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"}
    stage1 = graph["456:435"]["inputs"]["sigmas"]
    stage1_sigmas = graph[stage1[0]]["inputs"].get("sigmas")
    checks = {"installed_node_classes": not missing, "local_generation": not hosted,
              "single_audio_batch": bool(audio_batches) and all(value == 1 for value in audio_batches.values()),
              "visible_video_seed": bool(video_seeds) and all(value == 2601002 for value in video_seeds.values()),
              "exact_editorial_frame_trim": retained["class_type"] == "ImageFromBatch" and retained["inputs"].get("length") == 192 and retained["inputs"].get("batch_index") == 0,
              "frame_clock": constant_value(graph["456:432"]["inputs"]["value"]) == 24 and constant_value(graph["456:422" if replay else "178"]["inputs"]["value"]) == 8,
              "ltx_model_selections": selections == expected,
              "official_stage1_sigmas": stage1_sigmas is not None and [float(value) for value in stage1_sigmas.split(",")] == [1, .99375, .9875, .98125, .975, .909375, .725, .421875, 0],
              "guide_and_pristine_audio": graph["456:586"]["inputs"]["audio"] == ["611", 0] and video["audio"] == ["611", 1],
              "song_plan_controls_vocal_qc": replay or (graph["610"]["inputs"].get("vocal_mode") == ["913", 0] and graph["913"]["inputs"].get("string") == ["556", 0])}
    if replay:
        del checks["song_plan_controls_vocal_qc"]
        checks["replay_has_no_planning_or_song_generation"] = not any(node["class_type"] in {
            "DiffusionGemmaCoTGenerator", "DiffusionGemmaSplatStagePlanner", "TextEncodeAceStepAudio1.5",
            "EmptyAceStep1.5LatentAudio"} for node in graph.values())
        history = json.loads((output_directory.parent / "attempt_2_history.json").read_text(encoding="utf-8"))
        checks["replayed_director_prompts_match_source"] = (
            constant_value(graph["456:420"]["inputs"]["value"]) == history["outputs"]["549"]["text"][0]
            and constant_value(graph["456:509"]["inputs"]["value"]) == history["outputs"]["511"]["text"][0])
    canonical = json.dumps(graph, sort_keys=True, separators=(",", ":")).encode()
    report = {"exporter": "installed_frontend.loadGraphData+graphToPrompt", "frontend_version": result["workflow"].get("extra", {}).get("frontendVersion"),
              "queue_submitted": False, "execution_mode": "saved_input_replay" if replay else "dynamic_sequence", "api_sha256": hashlib.sha256(canonical).hexdigest(), "node_count": len(graph),
              "checks": checks, "missing_classes": missing, "hosted_nodes": hosted, "audio_batches": audio_batches,
              "video_noise_seeds": video_noises, "effective_video_seeds": video_seeds, "frame_trims": trims,
              "ltx_model_selections": selections, "stage1_sigmas": stage1_sigmas, "browser_errors": errors}
    for name, value in (("workflow_api.json", graph), ("workflow_exported.json", result["workflow"]), ("export_validation.json", report)):
        (output_directory / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    if not all(checks.values()):
        raise RuntimeError("Exported sequence failed its execution checks")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workflow", type=Path)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    parser.add_argument("--replay", action="store_true", help="Validate a render replay without regenerating Director or song outputs")
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    asyncio.run(export(args.workflow, args.output_directory, args.comfy_url, args.replay))


if __name__ == "__main__":
    main()
