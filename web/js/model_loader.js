const { app } = window.comfyAPI.app;

const HIDDEN_LOADER_WIDGETS = new Set([
  "backend",
  "dtype",
  "quantization",
  "local_files_only",
  "unload_policy",
  "max_memory_gb",
]);

const MINIMAX_H3_REF2VA_TASKS = new Set([
  "standard",
  "character_swap",
  "face_swap",
  "custom",
]);

function widget(node, name) {
  return node.widgets?.find((w) => w.name === name);
}

function migrateValues(node) {
  const temp = widget(node, "temperature");
  if (!temp) return;

  const tempNumber = Number(temp.value);
  if (!Number.isFinite(tempNumber)) {
    temp.value = 0.45;
  }
}

function migrateLegacyMinimaxH3TargetProfile(node, info) {
  const storedValues = Array.isArray(info?.widgets_values)
    ? info.widgets_values
    : node.widgets_values;
  const widgets = (node.widgets ?? []).filter((entry) => !entry.options?.hidden);
  const taskIndex = widgets.findIndex((entry) => entry.name === "ref2va_task");
  // A graph saved before this input existed carries one value per widget that
  // existed then, so its length is the new task widget's position plus the one
  // optional widget it ended with. Deriving both from the live widget order keeps
  // the rule true if another control is ever inserted.
  const legacyLength = taskIndex < 0 ? -1 : taskIndex + 1;
  if (
    !Array.isArray(storedValues) ||
    legacyLength < 0 ||
    storedValues.length !== legacyLength ||
    MINIMAX_H3_REF2VA_TASKS.has(storedValues[taskIndex])
  ) {
    return;
  }

  const legacyShotCountOverride = storedValues[taskIndex];
  for (const [index, value] of storedValues.slice(0, taskIndex).entries()) {
    if (widgets[index]) widgets[index].value = value;
  }

  const taskWidget = widget(node, "ref2va_task");
  if (taskWidget) taskWidget.value = "standard";

  const shotCountOverrideWidget = widget(node, "shot_count_override");
  if (shotCountOverrideWidget) {
    shotCountOverrideWidget.value = legacyShotCountOverride;
  }

  // Rebuild from the live widgets so the stored array matches the widget set the
  // node has now, rather than the shorter shape this migration was written for.
  const migratedValues = widgets.map((entry) => entry.value);
  if (info) info.widgets_values = [...migratedValues];
  node.widgets_values = [...migratedValues];
}

function positiveNumber(value) {
  const number = Number(value);
  return Number.isFinite(number) && number > 0 ? number : null;
}

function hideWidgets(node, names) {
  const widthBeforeHide = positiveNumber(node.size?.[0]);
  for (const w of node.widgets || []) {
    if (!names.has(w.name) || w.__dgHidden) continue;
    w.__dgHidden = true;
    w.hidden = true;
    w.computeSize = () => [0, -4];
  }
  const computedSize = node.computeSize?.() || node.size;
  const width = widthBeforeHide || positiveNumber(computedSize?.[0]);
  const height = positiveNumber(computedSize?.[1]) || positiveNumber(node.size?.[1]);
  if (width && height) node.setSize?.([width, height]);
}

function simplifyLoader(node) {
  migrateValues(node);
  hideWidgets(node, HIDDEN_LOADER_WIDGETS);
}

app.registerExtension({
  name: "DiffusionGemmaPromptBuilder.ModelLoaderUI",

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name === "DiffusionGemmaMiniMaxH3TargetProfile") {
      const originalOnConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function (...args) {
        originalOnConfigure?.apply(this, args);
        migrateLegacyMinimaxH3TargetProfile(this, args[0]);
      };
      return;
    }

    if (nodeData?.name !== "DiffusionGemmaModelLoader") return;

    const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function (...args) {
      originalOnNodeCreated?.apply(this, args);
      simplifyLoader(this);
    };

    const originalOnConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (...args) {
      originalOnConfigure?.apply(this, args);
      simplifyLoader(this);
    };
  },
});
