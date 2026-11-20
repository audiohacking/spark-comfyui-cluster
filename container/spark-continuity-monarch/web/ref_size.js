// A video reference newly attached in Continuity's editor starts at the
// cluster's default reference size (SPARK_VIDEO_REF_SIZE, `match` unless set),
// not at the `max` Continuity's editor writes into every new reference. A
// picture keeps the editor's `max`.
//
// The server default only reaches a reference whose blob names no size, and the
// editor always names one. So this
// rewrites it in the browser, at the one point every edit goes through before
// the blob is written: the node body's commit (TimelineBody, which the
// full-screen strip and the card editors call back into) and the stand-alone
// editor's (CreatorEditor). Only a file that panel did not hold at its
// last commit is changed, so a saved workflow, the size toggle and a copied
// card keep the size they have. A preset that names `max` for a new file is
// changed as well. No Continuity file is edited, and when its classes or the
// status route are missing this does nothing.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TAG = "[spark] reference size:";
const DEPTH = 8;

function references(root) {
  const out = [];
  const visited = new Set();
  const walk = (node, depth) => {
    if (!node || typeof node !== "object" || depth > DEPTH || visited.has(node)) return;
    visited.add(node);
    if (Array.isArray(node)) {
      for (const item of node) walk(item, depth + 1);
      return;
    }
    if (node.role === "reference" && node.kind === "video" && typeof node.filename === "string") {
      out.push(node);
    }
    for (const value of Object.values(node)) {
      if (value && typeof value === "object") walk(value, depth + 1);
    }
  };
  walk(root, 0);
  return out;
}

// Per panel: the data object it showed last time, and the reference files in it.
const last = new WeakMap();

function apply(panel, root, wanted) {
  if (!root || typeof root !== "object") return;
  const refs = references(root);
  const before = last.get(panel);
  if (before && before.root === root) {
    for (const ref of refs) {
      const size = wanted[ref.kind];
      if (ref.ref_size === "max" && size && size !== "max" && !before.files.has(ref.filename)) {
        ref.ref_size = size;
        console.info(TAG, `@${ref.handle ?? "?"} ${ref.filename}: ${size}`);
      }
    }
  }
  // A panel seen for the first time, or pointed at another object (a workflow
  // loaded, a render's settings reloaded), is taken as it is.
  last.set(panel, { root, files: new Set(refs.map((ref) => ref.filename)) });
}

function wrap(cls, rootOf, wanted) {
  const proto = cls?.prototype;
  if (!proto || typeof proto.commit !== "function" || proto.commit.__sparkVideoRefSize) return false;
  const original = proto.commit;
  const commit = function (...args) {
    try {
      apply(this, rootOf(this), wanted);
    } catch (error) {
      console.warn(TAG, "skipped", error);
    }
    return original.apply(this, args);
  };
  commit.__sparkVideoRefSize = true;
  proto.commit = commit;
  // The panel as it first draws is its baseline, so a workflow opened with a
  // `max` clip keeps it even when the first commit adds a new one.
  if (typeof proto.render === "function" && !proto.render.__sparkVideoRefSize) {
    const render = proto.render;
    const draw = function (...args) {
      try {
        const root = rootOf(this);
        const before = last.get(this);
        if (!before || before.root !== root) apply(this, root, wanted);
      } catch (error) {
        console.warn(TAG, "skipped", error);
      }
      return render.apply(this, args);
    };
    draw.__sparkVideoRefSize = true;
    proto.render = draw;
  }
  return true;
}

async function continuityBase() {
  const response = await api.fetchApi("/extensions");
  const entries = response.ok ? await response.json() : [];
  return entries
    .map((entry) => /^(.*\/)creator\.js$/.exec(entry)?.[1])
    .filter(Boolean);
}

async function install() {
  const status = await api.fetchApi("/spark/continuity-monarch");
  const video = status.ok ? (await status.json()).video_ref_size : null;
  if (!video) return;  // the overlay not in place: Continuity's editor as it ships
  const wanted = { video };
  for (const base of await continuityBase()) {
    let timeline;
    let editor;
    try {
      [timeline, editor] = await Promise.all([
        import(api.fileURL(base + "creator/timeline.js")),
        import(api.fileURL(base + "creator/editor.js")),
      ]);
    } catch {
      continue;
    }
    if (!timeline?.TimelineBody && !editor?.CreatorEditor) continue;
    const body = wrap(timeline.TimelineBody, (panel) => panel.timeline, wanted);
    const stand = wrap(editor.CreatorEditor, (panel) => panel.state, wanted);
    console.info(TAG, `new video references start at ${wanted.video}`,
                 { timeline: body, editor: stand });
    return;
  }
  console.info(TAG, "Continuity's editor classes not found; its own default applies");
}

app.registerExtension({
  name: "spark.continuity.videoRefSize",
  async setup() {
    try {
      await install();
    } catch (error) {
      console.warn(TAG, "not installed", error);
    }
  },
});
