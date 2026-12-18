from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = ROOT / "benchmarks" / "minimax_h3_film_director_v1"
REQUIRED_CASES = {
    "pilot_lantern_three_shot",
    "model_authored_native_h3_sections",
    "film_director_shot_count_mismatch",
    "ref2va_subject_usage_overrun",
    "guard_off_backend_options_leak",
}


def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read JSON artifact {path}: {exc}") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_corpus(corpus_dir: Path) -> tuple[dict, dict]:
    manifest = _json(corpus_dir / "manifest.json")
    if manifest.get("schema") != "diffusiongemma.minimax_h3_film_director_corpus.v1":
        raise ValueError("Unsupported MiniMax H3 Film Director corpus schema.")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or {item.get("id") for item in cases} != REQUIRED_CASES:
        raise ValueError("The corpus must contain its golden case and all four required adversarial cases.")
    fixtures: dict[str, dict] = {}
    for case in cases:
        relative = Path(case.get("fixture", ""))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Corpus fixture path must stay inside the corpus: {relative}")
        fixture = _json(corpus_dir / relative)
        if fixture.get("case_id") != case["id"]:
            raise ValueError(f"Fixture ID does not match manifest entry {case['id']}.")
        fixtures[case["id"]] = fixture
    golden = fixtures["pilot_lantern_three_shot"]
    if golden.get("schema") != "diffusiongemma.minimax_h3_film_director_golden_case.v1":
        raise ValueError("The golden pilot fixture has an unsupported schema.")
    if len(golden.get("shots", [])) != golden.get("shot_count"):
        raise ValueError("The golden pilot shot count does not match its saved shots.")
    return manifest, fixtures


def build_measurement(
    pilot_report_path: Path,
    failed_plan_path: Path,
    corpus_dir: Path = DEFAULT_CORPUS,
) -> tuple[dict, Path]:
    manifest, fixtures = _load_corpus(corpus_dir)
    pilot_report_path = pilot_report_path.resolve()
    failed_plan_path = failed_plan_path.resolve()
    report_sha = _sha256(pilot_report_path)
    failed_sha = _sha256(failed_plan_path)
    if report_sha != manifest["pilot"].get("report_sha256"):
        raise ValueError("Pilot report bytes differ from the run used to build the golden corpus.")
    if failed_sha != manifest["pilot"].get("failed_plan_sha256"):
        raise ValueError("Failed-plan bytes differ from the first failed attempt used by the corpus.")

    pilot = _json(pilot_report_path)
    plan_path = Path(pilot.get("plan_path", ""))
    if not plan_path.is_file():
        raise ValueError(f"Pilot report points to a missing film plan: {plan_path}")
    plan = _json(plan_path)
    if _sha256(plan_path) != manifest["pilot"].get("film_plan_sha256"):
        raise ValueError("Pilot film plan bytes differ from the golden corpus source.")
    if pilot.get("result") != "completed" or pilot.get("plan_identity") != plan.get("identity"):
        raise ValueError("Pilot report and saved Film Director plan do not describe the same completed run.")

    calls = int(pilot.get("director_model_calls", 0))
    plan_calls = int(plan.get("treatment", {}).get("director", {}).get("model_calls", 0))
    if calls != plan_calls or calls < 1:
        raise ValueError("Pilot report and plan disagree about Film Director model calls.")
    shot_count = len(plan.get("treatment", {}).get("shots", []))
    if shot_count != pilot.get("shot_count") or shot_count != len(fixtures["pilot_lantern_three_shot"]["shots"]):
        raise ValueError("Pilot shot counts do not match the golden fixture.")
    compile_check = pilot.get("sequence_compile_check", {})
    if not compile_check.get("passed") or compile_check.get("shots") != shot_count:
        raise ValueError("The pilot sequence compile check did not pass for the full plan.")

    timings = pilot.get("timings_seconds", {})
    queue_seconds = float(timings["queue_wall"])
    node_seconds = float(timings["film_director_node"])
    bridge_seconds = float(timings.get("modelopt_bridge_load", 0.0))
    if queue_seconds <= 0 or node_seconds <= 0 or bridge_seconds < 0:
        raise ValueError("Pilot timings must be positive and non-negative where applicable.")
    repair_calls = max(0, calls - 1)
    first_pass_accepted = calls == 1
    model_path_value = plan.get("provenance", {}).get("model_path")
    if not isinstance(model_path_value, str) or not model_path_value.strip():
        raise ValueError("Film plan does not record the model checkpoint directory.")
    model_path = Path(model_path_value)

    output_path = model_path.parent / "minimax_h3_film_director_measurement_v1.json"
    measurement = {
        "schema": "diffusiongemma.minimax_h3_film_director_measurement.v1",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "corpus": {
            "name": manifest["name"],
            "case_count": len(manifest["cases"]),
            "golden_case_count": 1,
            "adversarial_case_count": 4,
            "case_ids": [case["id"] for case in manifest["cases"]],
            "offline_contract_fixtures": "Executed by tests/test_minimax_h3_film_director_corpus.py; this report does not load the model.",
        },
        "pilot": {
            "result": pilot["result"],
            "prompt_id": pilot.get("prompt_id"),
            "plan_identity": plan["identity"],
            "report_sha256": report_sha,
            "film_plan_sha256": _sha256(plan_path),
            "failed_plan_sha256": failed_sha,
            "shot_count": shot_count,
            "sequence_compile_passed": bool(compile_check["passed"]),
            "review_status": pilot.get("review_status", {}),
        },
        "measurements": {
            "plan_count": 1,
            "first_pass_acceptance": {
                "accepted_plans": int(first_pass_accepted),
                "plans": 1,
                "rate": 1.0 if first_pass_accepted else 0.0,
                "basis": "Completed pilot with exactly one recorded Film Director model call; model_calls includes any repair calls.",
            },
            "repair_rate": {
                "plans_requiring_repair": int(repair_calls > 0),
                "plans": 1,
                "rate": 1.0 if repair_calls > 0 else 0.0,
                "repair_calls": repair_calls,
            },
            "model_calls_per_plan": calls,
            "timings_seconds": {
                "queue_wall": queue_seconds,
                "film_director_node": node_seconds,
                "modelopt_bridge_load": bridge_seconds,
                "outside_node_queue_overhead": queue_seconds - node_seconds,
                "node_time_share_of_queue": node_seconds / queue_seconds,
            },
        },
        "checkpoint": {
            "directory": str(model_path),
            "directory_exists": model_path.is_dir(),
            "measurement_output": str(output_path),
        },
        "comparison": {
            "old_path_baseline": None,
            "status": "No old-path comparison: this corpus establishes the first measured baseline.",
        },
    }
    return measurement, output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure the saved MiniMax H3 Film Director pilot against its golden corpus.")
    parser.add_argument("--pilot-report", required=True, type=Path, help="Path to pilot_run_report.json.")
    parser.add_argument("--failed-plan", required=True, type=Path, help="Path to the first failed_film_plan.json used for an adversarial fixture.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="Corpus directory (defaults to the checked-in v1 corpus).")
    parser.add_argument("--output", type=Path, help="Override the default output path next to the model checkpoint directory.")
    args = parser.parse_args(argv)
    try:
        measurement, default_output = build_measurement(args.pilot_report, args.failed_plan, args.corpus.resolve())
        output = (args.output or default_output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        measurement["checkpoint"]["measurement_output"] = str(output)
        output.write_text(json.dumps(measurement, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"MiniMax H3 Film Director measurement failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"measurement": str(output), "first_pass_acceptance_rate": measurement["measurements"]["first_pass_acceptance"]["rate"],
                      "repair_rate": measurement["measurements"]["repair_rate"]["rate"],
                      "model_calls_per_plan": measurement["measurements"]["model_calls_per_plan"],
                      "node_seconds": measurement["measurements"]["timings_seconds"]["film_director_node"],
                      "queue_seconds": measurement["measurements"]["timings_seconds"]["queue_wall"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
