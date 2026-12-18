"""Keeps the legacy Ref2VA widget fixture honest against the live node contract.

The front end migrates a twelve-value saved graph for
``DiffusionGemmaMiniMaxH3TargetProfile`` and the JavaScript suite proves the
migration behaves. This module proves the fixture itself still describes
reality: the widget names, their order, their defaults and the task strings the
front end may insert all come from ``INPUT_TYPES`` and from
``web/js/model_loader.js``. Without it a future inserted input would leave the
fixture, and the migration it validates, silently lying about where each value
sits.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import unittest
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = (
    ROOT
    / "benchmarks"
    / "minimax_h3_film_director_v1"
    / "fixtures"
    / "legacy_ref2va_target_profile_widgets.json"
)
MODEL_LOADER_JS = ROOT / "web" / "js" / "model_loader.js"
# The inputs this branch put between the legacy required block and the one
# optional widget a pre-branch graph could carry.
INSERTED_WIDGETS = ("ref2va_task", "transfer_scope", "prompt_profile")
LEGACY_OPTIONAL_TAIL = "shot_count_override"


def _load_nodes_module():
    """Import the package the way ComfyUI does, so relative imports resolve."""

    comfy_root = ROOT.parents[1]
    if str(comfy_root) not in sys.path:
        sys.path.append(str(comfy_root))
    package_name = f"diffusiongemma_legacy_layout_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(
        package_name,
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load DiffusionGemma Prompt Builder")
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    spec.loader.exec_module(package)
    return package.nodes


def _input_spec(node_class, name: str):
    spec = node_class.INPUT_TYPES()
    for group in ("required", "optional"):
        entry = (spec.get(group) or {}).get(name)
        if entry is not None:
            return entry
    raise AssertionError(f"{name} is not an input on the target profile")


def _positional_widget_names(node_class) -> list[str]:
    """Widget order as the front end restores it: required inputs, then optional."""

    spec = node_class.INPUT_TYPES()
    names: list[str] = []
    for group in ("required", "optional"):
        names.extend((spec.get(group) or {}).keys())
    return names


def _widget_options(node_class, name: str) -> tuple[str, ...]:
    entry = _input_spec(node_class, name)
    if not isinstance(entry[0], (list, tuple)):
        raise AssertionError(f"{name} is not a combo widget on the target profile")
    return tuple(entry[0])


def _widget_default(node_class, name: str):
    """The value a freshly created widget holds, which a short stored array leaves alone."""

    entry = _input_spec(node_class, name)
    config = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {}
    default = config.get("default")
    if isinstance(entry[0], (list, tuple)):
        options = list(entry[0])
        if isinstance(default, int) and not isinstance(default, bool):
            return options[default]
        return default
    return "" if default is None else default


def _migrated_task_strings() -> tuple[str, ...]:
    source = MODEL_LOADER_JS.read_text(encoding="utf-8")
    block = re.search(
        r"const MINIMAX_H3_REF2VA_TASKS = new Set\(\[(.*?)\]\);",
        source,
        re.DOTALL,
    )
    if block is None:
        raise AssertionError(
            "web/js/model_loader.js no longer declares MINIMAX_H3_REF2VA_TASKS, so the "
            "saved-graph migration and this test have drifted apart"
        )
    return tuple(re.findall(r'"([a-z0-9_]+)"', block.group(1)))


class LegacyH3TargetProfileLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nodes = _load_nodes_module()
        cls.profile = cls.nodes.DiffusionGemmaMiniMaxH3TargetProfile
        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_fixture_describes_the_current_widget_order(self) -> None:
        current = _positional_widget_names(self.profile)
        self.assertEqual(
            list(self.fixture["current_widget_names"]),
            current,
            "the fixture's widget order no longer matches INPUT_TYPES, so the saved-graph "
            "migration is being validated against a layout the node no longer has",
        )
        self.assertEqual(self.fixture["node_type"], "DiffusionGemmaMiniMaxH3TargetProfile")

    def test_fixture_declares_the_defaults_the_front_end_will_keep(self) -> None:
        declared = self.fixture["current_widget_defaults"]
        current = list(self.fixture["current_widget_names"])
        self.assertEqual(
            sorted(declared),
            sorted(current),
            "every widget needs a declared default, because a legacy stored array leaves "
            "the widgets it does not reach at exactly those values",
        )
        for name in current:
            self.assertEqual(
                declared[name],
                _widget_default(self.profile, name),
                f"the fixture's default for {name} no longer matches INPUT_TYPES, so the "
                "expected migrated layout would not be what a load actually produces",
            )

    def test_legacy_layout_is_the_current_one_minus_the_inserted_inputs(self) -> None:
        legacy = list(self.fixture["legacy_widget_names"])
        current = list(self.fixture["current_widget_names"])
        self.assertEqual(
            legacy,
            [name for name in current if name not in INSERTED_WIDGETS],
            "the saved-graph fixture must stay the widget set a pre-branch graph could "
            "serialize, in the order the front end restores it",
        )
        self.assertEqual(legacy[-1], LEGACY_OPTIONAL_TAIL)
        self.assertEqual(len(self.fixture["legacy_widgets_values"]), len(legacy))

    def test_expected_values_place_every_value_in_its_real_widget_slot(self) -> None:
        current = list(self.fixture["current_widget_names"])
        legacy_names = list(self.fixture["legacy_widget_names"])
        legacy_values = list(self.fixture["legacy_widgets_values"])
        declared = self.fixture["current_widget_defaults"]
        stored_by_name = dict(zip(legacy_names, legacy_values))
        derived = []
        for name in current:
            if name == "ref2va_task":
                derived.append("standard")
            elif name == LEGACY_OPTIONAL_TAIL:
                derived.append(stored_by_name[LEGACY_OPTIONAL_TAIL])
            elif name in stored_by_name:
                derived.append(stored_by_name[name])
            else:
                derived.append(declared[name])
        self.assertEqual(
            list(self.fixture["expected_widgets_values"]),
            derived,
            "the expected migrated layout must hold one value per current widget, with the "
            "rescued override in the override slot rather than in whatever sits next to it",
        )
        self.assertEqual(
            self.fixture["expected_widgets_values"][current.index(LEGACY_OPTIONAL_TAIL)],
            9,
        )

    def test_front_end_task_strings_match_the_node_contract(self) -> None:
        node_tasks = set(_widget_options(self.profile, "ref2va_task"))
        js_tasks = set(_migrated_task_strings())
        self.assertEqual(
            js_tasks,
            node_tasks,
            "the migration in web/js/model_loader.js recognises a different task set than "
            "the node offers, so a legacy value could be mistaken for an already migrated one",
        )
        self.assertEqual(_widget_default(self.profile, "ref2va_task"), "standard")
        self.assertNotIn(
            self.fixture["legacy_widgets_values"][-1],
            js_tasks,
            "the legacy final value must not look like a task string, otherwise the "
            "migration would skip a graph that still needs it",
        )

    def test_migration_derives_positions_instead_of_hardcoding_them(self) -> None:
        source = MODEL_LOADER_JS.read_text(encoding="utf-8")
        self.assertIn(
            'nodeData?.name === "DiffusionGemmaMiniMaxH3TargetProfile"',
            source,
            "the saved-graph migration is no longer wired to the profile that shifted",
        )
        self.assertIn("onConfigure", source)
        self.assertNotIn(
            "storedValues.length !== 12",
            source,
            "the migration went back to a hard-coded stored length, so it will miss the "
            "next inserted input instead of finding the task widget by name",
        )
        self.assertIn(
            'entry.name === "ref2va_task"',
            source,
            "the migration should locate the new task widget by name in the live widget list",
        )


if __name__ == "__main__":
    unittest.main()
