import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

let registeredExtension = null;
globalThis.window = {
  comfyAPI: {
    app: {
      app: {
        registerExtension(extension) {
          registeredExtension = extension;
        },
      },
    },
  },
};

await import(`../web/js/model_loader.js?test=${Date.now()}`);
assert.ok(registeredExtension, "the model-loader frontend extension should register");

class UnrelatedNode {}
await registeredExtension.beforeRegisterNodeDef(UnrelatedNode, { name: "OtherNode" });
assert.equal(
  UnrelatedNode.prototype.onNodeCreated,
  undefined,
  "unrelated node types should not be patched",
);

let createdCalls = 0;
let configuredCalls = 0;

class FakeLoaderNode {}
FakeLoaderNode.prototype.onNodeCreated = function () {
  createdCalls += 1;
};
FakeLoaderNode.prototype.onConfigure = function () {
  configuredCalls += 1;
};

await registeredExtension.beforeRegisterNodeDef(FakeLoaderNode, {
  name: "DiffusionGemmaModelLoader",
});

const hiddenWidgetNames = new Set([
  "backend",
  "dtype",
  "quantization",
  "local_files_only",
  "unload_policy",
  "max_memory_gb",
]);
const node = new FakeLoaderNode();
node.widgets = [
  { name: "model_path", value: "models/diffusiongemma" },
  { name: "temperature", value: "invalid" },
  ...[...hiddenWidgetNames].map((name) => ({ name, value: "advanced" })),
];
node.size = [520, 640];
node.computeSize = () => [360, 240];
node.setSize = (size) => {
  node.size = [...size];
};

node.onNodeCreated();
assert.equal(createdCalls, 1, "the original creation hook should still run");
assert.equal(
  node.widgets.find((entry) => entry.name === "temperature").value,
  0.45,
  "invalid saved temperatures should migrate to the stable default",
);
assert.deepEqual(node.size, [520, 240], "hiding widgets should preserve the user's width");

for (const entry of node.widgets) {
  if (hiddenWidgetNames.has(entry.name)) {
    assert.equal(entry.hidden, true, `${entry.name} should be hidden`);
    assert.equal(entry.__dgHidden, true, `${entry.name} should only be hidden once`);
    assert.deepEqual(entry.computeSize(), [0, -4]);
  } else {
    assert.notEqual(entry.hidden, true, `${entry.name} should remain visible`);
  }
}

node.widgets.find((entry) => entry.name === "temperature").value = 0.7;
node.size = [610, 700];
node.computeSize = () => [380, 260];
node.onConfigure({});
assert.equal(configuredCalls, 1, "the original configuration hook should still run");
assert.equal(node.widgets.find((entry) => entry.name === "temperature").value, 0.7);
assert.deepEqual(node.size, [610, 260], "configuration should keep the saved width");

test("migrates a legacy H3 target profile and preserves shot_count_override", async () => {
  const manifest = JSON.parse(
    await readFile(
      new URL(
        "../benchmarks/minimax_h3_film_director_v1/manifest.json",
        import.meta.url,
      ),
      "utf8",
    ),
  );
  const compatibilityFixture = manifest.compatibility_fixtures.find(
    (fixture) => fixture.id === "legacy_ref2va_profile_with_shot_count_override",
  );
  assert.ok(compatibilityFixture, "the corpus should register the saved-graph fixture");
  const fixture = JSON.parse(
    await readFile(
      new URL(
        `../benchmarks/minimax_h3_film_director_v1/${compatibilityFixture.fixture}`,
        import.meta.url,
      ),
      "utf8",
    ),
  );
  assert.equal(
    fixture.current_widget_names.length,
    Object.keys(fixture.current_widget_defaults).length,
    "the fixture should carry a default for every current widget",
  );
  assert.equal(fixture.legacy_widgets_values.length, 12);
  assert.equal(fixture.legacy_widgets_values[11], 9);
  assert.deepEqual(
    fixture.legacy_widget_names,
    fixture.current_widget_names.filter(
      (name) =>
        !["ref2va_task", "transfer_scope", "prompt_profile"].includes(name),
    ),
    "the legacy layout should stay the current contract minus the inputs this branch inserted",
  );

  class FakeH3TargetProfileNode {}
  FakeH3TargetProfileNode.prototype.onConfigure = function (info) {
    for (const [index, value] of info.widgets_values.entries()) {
      if (this.widgets[index]) this.widgets[index].value = value;
    }
  };

  await registeredExtension.beforeRegisterNodeDef(FakeH3TargetProfileNode, {
    name: fixture.node_type,
  });
  // ComfyUI creates every widget at its declared default, then restores the
  // stored array over them by position, so the model starts the same way.
  const h3Node = new FakeH3TargetProfileNode();
  h3Node.widgets = fixture.current_widget_names.map((name) => ({
    name,
    value: fixture.current_widget_defaults[name],
  }));
  const savedNode = { widgets_values: [...fixture.legacy_widgets_values] };
  h3Node.onConfigure(savedNode);

  assert.deepEqual(savedNode.widgets_values, fixture.expected_widgets_values);
  assert.equal(
    savedNode.widgets_values.length,
    fixture.current_widget_names.length,
    "a migrated graph must serialize one value for every widget the node has now",
  );
  assert.deepEqual(h3Node.widgets_values, fixture.expected_widgets_values);
  assert.equal(
    h3Node.widgets.find((entry) => entry.name === "ref2va_task").value,
    "standard",
  );
  assert.equal(
    h3Node.widgets.find((entry) => entry.name === "transfer_scope").value,
    "",
    "the rescued override value must not leak into the transfer scope slot",
  );
  assert.equal(
    h3Node.widgets.find((entry) => entry.name === "prompt_profile").value,
    "standard",
  );
  assert.equal(
    h3Node.widgets.find((entry) => entry.name === "shot_count_override").value,
    9,
  );
  assert.deepEqual(
    h3Node.widgets.map((entry) => entry.value),
    fixture.expected_widgets_values,
  );
});

test("does not reinterpret an already migrated H3 target profile", async () => {
  const fixture = JSON.parse(
    await readFile(
      new URL(
        "../benchmarks/minimax_h3_film_director_v1/fixtures/legacy_ref2va_target_profile_widgets.json",
        import.meta.url,
      ),
      "utf8",
    ),
  );

  class FakeH3TargetProfileNode {}
  FakeH3TargetProfileNode.prototype.onConfigure = function (info) {
    for (const [index, value] of info.widgets_values.entries()) {
      if (this.widgets[index]) this.widgets[index].value = value;
    }
  };

  await registeredExtension.beforeRegisterNodeDef(FakeH3TargetProfileNode, {
    name: "DiffusionGemmaMiniMaxH3TargetProfile",
  });

  const migrated = fixture.expected_widgets_values.map((value, index) =>
    fixture.current_widget_names[index] === "ref2va_task" ? "face_swap" : value,
  );
  const migratedNode = new FakeH3TargetProfileNode();
  migratedNode.widgets = fixture.current_widget_names.map((name) => ({
    name,
    value: fixture.current_widget_defaults[name],
  }));
  const savedMigrated = { widgets_values: [...migrated] };
  migratedNode.onConfigure(savedMigrated);

  assert.deepEqual(
    savedMigrated.widgets_values,
    migrated,
    "a graph that already carries the task selector should be left exactly as saved",
  );
  assert.equal(migratedNode.widgets[11].value, "face_swap");
  assert.equal(migratedNode.widgets[14].value, 9);

  // A twelve-value array is only legacy when its last value is not a task name.
  const currentShaped = migrated.slice(0, 12);
  const currentShapedNode = new FakeH3TargetProfileNode();
  currentShapedNode.widgets = fixture.current_widget_names.map((name) => ({
    name,
    value: fixture.current_widget_defaults[name],
  }));
  const savedCurrentShaped = { widgets_values: [...currentShaped] };
  currentShapedNode.onConfigure(savedCurrentShaped);

  assert.deepEqual(savedCurrentShaped.widgets_values, currentShaped);
  assert.equal(currentShapedNode.widgets[11].value, "face_swap");
  assert.equal(
    currentShapedNode.widgets[14].value,
    0,
    "with no legacy override to rescue, the override default should stand",
  );
});

console.log("DiffusionGemma model-loader UI checks passed");
