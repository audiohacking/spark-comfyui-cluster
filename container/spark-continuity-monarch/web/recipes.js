// Recipes: a tab in Continuity's preset library that builds a whole piece
// from a few answers, and a "Recipes…" row on the node's menu that opens it.
// A recipe is a JSON file (recipes/engine.js has the format, README.md
// "Recipes" the guide): the built-in ones in recipes/, and the user's own in
// ComfyUI's user data under spark-recipes/, added with the tab's Import
// button or by putting the file there.
//
// A recipe writes an ordinary Continuity piece into the node and the editor
// reloads it, so everything after that is Continuity as it always is: the
// cards are there to look at and change, and the node queues as before. No
// Continuity file is edited; its own modules (picker, trim window, probe,
// state) are imported from where its extension is served. When the library
// window or those modules are not what this expects, the tab is not added.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { compile, needed, problems, setVideoRefSize } from "./recipes/engine.js";
import { BUILT_IN, USER_DIR } from "./recipes/index.js";

const TAG = "[spark] recipes:";

api.fetchApi("/spark/continuity-monarch")
  .then((r) => (r.ok ? r.json() : null))
  .then((status) => setVideoRefSize(status?.video_ref_size))
  .catch(() => {});
const FIELDS = { MiniMaxH3Creator: "creator_data", MiniMaxH3Timeline: "timeline_data" };
const CONT = "../ComfyUI-Continuity/creator/";

let mods = null;
async function continuity() {
  if (!mods) {
    mods = Promise.all([
      import(CONT + "picker.js"), import(CONT + "trim.js"), import(CONT + "api.js"),
      import(CONT + "state.js"), import(CONT + "presetlib.js"),
    ]).then(([picker, trim, api, S, presetlib]) => ({ picker, trim, api, S, presetlib }))
      .catch((error) => { mods = null; throw error; });
  }
  return mods;
}

// ---- the recipes --------------------------------------------------------------

const userPath = (name) => `/userdata/${encodeURIComponent(`${USER_DIR}/${name}`)}`;

async function userNames() {
  const response = await api.fetchApi(`/userdata?dir=${encodeURIComponent(USER_DIR)}`);
  if (response.status === 404) return [];
  if (!response.ok) throw new Error(`user recipes: HTTP ${response.status}`);
  const names = await response.json();
  return (Array.isArray(names) ? names : []).filter((name) => /\.json$/i.test(name)).sort();
}

/** -> {recipes, broken}: the built-in ones, then the user's; a user recipe
 *  with a built-in one's id takes its place. `broken` lists files that could
 *  not be read, with why. */
async function loadRecipes() {
  const recipes = [];
  const broken = [];
  for (const name of BUILT_IN) {
    try {
      const response = await fetch(new URL(`./recipes/${name}`, import.meta.url));
      recipes.push(compile(await response.json(), "built-in"));
    } catch (error) {
      console.warn(TAG, `${name}:`, error);
    }
  }
  let names = [];
  try { names = await userNames(); } catch (error) { console.warn(TAG, error); }
  for (const name of names) {
    try {
      const response = await api.fetchApi(userPath(name));
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const recipe = compile(JSON.parse(await response.text()), "yours");
      recipe.file = name;
      const at = recipes.findIndex((other) => other.id === recipe.id);
      if (at >= 0 && recipes[at].origin === "built-in") recipes[at] = recipe;
      else if (at >= 0) broken.push({ name, why: `the id "${recipe.id}" is already used by ${recipes[at].file}` });
      else recipes.push(recipe);
    } catch (error) {
      broken.push({ name, why: String(error.message ?? error) });
    }
  }
  return { recipes, broken };
}

let x2Offered = null;
async function x2Available() {
  if (x2Offered === null) {
    try {
      const response = await api.fetchApi("/spark/x2-decode");
      const status = response.ok ? await response.json() : {};
      x2Offered = Boolean(status.installed && status.available);
    } catch { x2Offered = false; }
  }
  return x2Offered;
}

function download(name, text) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

// ---- which node a recipe applies to -------------------------------------

let lastNode = null;
let openOnRecipes = false;

const isPiece = (node) => !!FIELDS[node?.type ?? node?.comfyClass];

function pieceNodes() {
  const nodes = app.graph?._nodes ?? app.graph?.nodes ?? [];
  return nodes.filter(isPiece);
}

function nodeOf(element) {
  for (const node of pieceNodes()) {
    if (node.mmcHost?.contains?.(element)) return node;
    for (const widget of node.widgets ?? []) {
      const root = widget.element ?? widget.inputEl;
      if (root instanceof Element && root.contains(element)) return node;
    }
  }
  return null;
}

function targetNode() {
  const nodes = pieceNodes();
  if (lastNode && nodes.includes(lastNode)) return lastNode;
  const selected = Object.values(app.canvas?.selected_nodes ?? {}).filter(isPiece);
  if (selected.length === 1) return selected[0];
  return nodes.length === 1 ? nodes[0] : null;
}

function readPiece(node) {
  const widget = node.widgets?.find((w) => w.name === FIELDS[node.type ?? node.comfyClass]);
  try { return { widget, piece: JSON.parse(widget?.value || "{}") }; } catch { return { widget, piece: {} }; }
}

function hasContent(piece) {
  const segments = Array.isArray(piece?.segments) ? piece.segments : [piece ?? {}];
  return segments.some((s) => (s?.prompt || "").trim() || (s?.assets ?? []).length)
      || (piece?.assets ?? []).length > 0;
}

function writePiece(node, piece) {
  const { widget } = readPiece(node);
  if (!widget) throw new Error("this node has no piece to write");
  // X2 is the node's, not the piece's (x2_decode.js): a recipe that answers it
  // sets the node's property, as the resolution popup's row does.
  if ("spark_x2" in piece) {
    node.properties = node.properties ?? {};
    if (piece.spark_x2) node.properties.spark_x2 = true;
    else delete node.properties.spark_x2;
    delete piece.spark_x2;
  }
  widget.value = JSON.stringify(piece);
  node.mmcBody?.reload?.();
  try { node.setDirtyCanvas?.(true, true); } catch { /* cosmetic */ }
  try { app.graph?.change?.(); } catch { /* cosmetic */ }
  try { app.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.(); } catch { /* cosmetic */ }
}

// ---- the panel ------------------------------------------------------------

function h(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of [].concat(children)) if (child) node.append(child);
  return node;
}

const STYLE = `
.spark-rcp{display:flex;flex:1;min-height:0;gap:14px;padding:12px 4px 4px}
.spark-rcp-list{width:230px;flex:none;display:flex;flex-direction:column;gap:8px;overflow:auto}
.spark-rcp-item{all:unset;cursor:pointer;padding:10px 12px;border-radius:8px;border:1px solid var(--border-color,#444);display:block}
.spark-rcp-item[aria-selected=true]{border-color:var(--p-primary-color,#6aa0ff);background:rgba(106,160,255,.10)}
.spark-rcp-item b{display:block;font-size:14px;margin-bottom:4px}
.spark-rcp-item span{font-size:12px;opacity:.75;line-height:1.35}
.spark-rcp-form{flex:1;min-width:0;overflow:auto;display:flex;flex-direction:column;gap:12px;padding-right:6px}
.spark-rcp-head{font-size:12px;opacity:.75}
.spark-rcp-row{display:grid;grid-template-columns:150px 1fr;gap:10px;align-items:start}
.spark-rcp-row>label{padding-top:6px;font-size:13px}
.spark-rcp-row>label i{color:#e87;font-style:normal}
.spark-rcp-help{font-size:11.5px;opacity:.6;margin-top:4px}
.spark-rcp-file{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.spark-rcp-thumb{width:56px;height:56px;object-fit:cover;border-radius:6px;background:#0003}
.spark-rcp-name{font-size:12.5px;word-break:break-all}
.spark-rcp-seg{display:inline-flex;border:1px solid var(--border-color,#444);border-radius:6px;overflow:hidden}
.spark-rcp-seg button{all:unset;cursor:pointer;padding:5px 14px;font-size:13px}
.spark-rcp-seg button[aria-pressed=true]{background:var(--p-primary-color,#6aa0ff);color:#000}
.spark-rcp-text{width:100%;box-sizing:border-box;padding:6px 8px;border-radius:6px;border:1px solid var(--border-color,#444);background:transparent;color:inherit;font:inherit;font-size:13px}
.spark-rcp-foot{margin-top:auto;display:flex;gap:12px;align-items:center;padding-top:10px;border-top:1px solid var(--border-color,#4446)}
.spark-rcp-sum{flex:1;font-size:12.5px}
.spark-rcp-bad{color:#e87;font-size:12.5px}
.spark-rcp-item em{font-style:normal;font-size:10.5px;opacity:.7;border:1px solid currentColor;border-radius:4px;padding:0 4px;margin-left:6px}
.spark-rcp-tools{display:flex;gap:6px;flex-wrap:wrap;margin-top:4px}
.spark-rcp-broken{font-size:11.5px;color:#e87;line-height:1.35}
.spark-rcp-num{width:90px}
`;

function installStyle() {
  if (document.getElementById("spark-rcp-style")) return;
  document.head.append(h("style", { id: "spark-rcp-style" }, [STYLE]));
}

class RecipePanel {
  constructor(modal, close) {
    this.modal = modal;
    this.close = close;
    this.recipes = [];
    this.broken = [];
    this.recipe = null;
    this.answers = {};
    this.armed = false;
    this.root = h("div", { class: "spark-rcp" });
  }

  defaults(recipe) {
    const answers = {};
    for (const field of recipe.fields) if (field.default !== undefined) answers[field.key] = field.default;
    return answers;
  }

  pick(recipe) {
    this.recipe = recipe;
    this.answers = this.defaults(recipe);
    this.problem = null;
    this.render();
  }

  async load() {
    const [{ recipes, broken }, x2] = await Promise.all([loadRecipes(), x2Available()]);
    this.recipes = recipes;
    this.broken = broken;
    this.offers = { "x2-decode": x2 };
    const same = recipes.find((recipe) => recipe.id === this.recipe?.id);
    if (same) this.recipe = same; else { this.recipe = recipes[0] ?? null; this.answers = {}; }
  }

  async open() {
    await this.load();
    this.render();
  }

  visible(field) {
    if (field.needs && !this.offers?.[field.needs]) return false;
    if (field.show_if && !this.answers[field.show_if]) return false;
    return true;
  }

  importFile() {
    const input = h("input", { type: "file", accept: ".json,application/json", style: "display:none" });
    input.addEventListener("change", async () => {
      const file = input.files?.[0];
      input.remove();
      if (!file) return;
      let spec;
      try { spec = JSON.parse(await file.text()); } catch (error) {
        this.problem = `${file.name} is not JSON: ${error.message}`; this.render(); return;
      }
      const wrong = problems(spec);
      if (wrong.length) { this.problem = `${file.name}: ${wrong.join(" ")}`; this.render(); return; }
      const response = await api.fetchApi(`${userPath(`${spec.id}.json`)}?overwrite=true`, {
        method: "POST", body: JSON.stringify(spec, null, 2),
      }).catch((error) => ({ ok: false, statusText: String(error) }));
      if (!response.ok) { this.problem = `${file.name} could not be saved: ${response.statusText}`; this.render(); return; }
      console.info(TAG, `imported ${file.name} as ${USER_DIR}/${spec.id}.json`);
      this.recipe = { id: spec.id };
      this.answers = {};
      this.problem = null;
      await this.open();
    });
    document.body.append(input);
    input.click();
  }

  saveCopy() {
    const spec = structuredClone(this.recipe.spec);
    download(`${spec.id}.json`, `${JSON.stringify(spec, null, 2)}\n`);
  }

  async remove() {
    if (this.recipe?.origin !== "yours" || !this.recipe.file) return;
    if (!this.removing) {
      this.removing = true;
      this.render();
      setTimeout(() => { if (this.removing) { this.removing = false; this.render(); } }, 4000);
      return;
    }
    this.removing = false;
    const response = await api.fetchApi(userPath(this.recipe.file), { method: "DELETE" })
      .catch((error) => ({ ok: false, statusText: String(error) }));
    if (!response.ok) { this.problem = `could not remove ${this.recipe.file}: ${response.statusText}`; }
    this.answers = {};
    await this.open();
  }

  render() {
    if (!this.recipe) {
      this.root.replaceChildren(h("div", { class: "spark-rcp-form" }, [
        h("div", { text: "No recipes could be read." }),
        h("div", { class: "spark-rcp-tools" }, [
          h("button", { class: "mmc-organize", text: "Import…", onclick: () => this.importFile() })]),
        this.problem ? h("div", { class: "spark-rcp-bad", text: this.problem }) : null,
      ]));
      return;
    }
    if (!Object.keys(this.answers).length) this.answers = this.defaults(this.recipe);
    const list = h("div", { class: "spark-rcp-list" }, [
      ...this.recipes.map((recipe) => h("button", {
        class: "spark-rcp-item",
        "aria-selected": String(recipe === this.recipe),
        title: recipe.file ? `${USER_DIR}/${recipe.file}` : `built in (${recipe.id})`,
        onclick: () => this.pick(recipe),
      }, [h("b", {}, [recipe.name, recipe.origin === "yours" ? h("em", { text: "yours" }) : null]),
          h("span", { text: recipe.blurb })])),
      h("div", { class: "spark-rcp-tools" }, [
        h("button", { class: "mmc-organize", text: "Import…", title: "Add a recipe from a .json file",
                      onclick: () => this.importFile() }),
      ]),
      ...this.broken.map((item) => h("div", { class: "spark-rcp-broken",
                                              text: `${item.name} was not loaded: ${item.why}` })),
    ]);
    const node = targetNode();
    this.summary = h("div", { class: "spark-rcp-sum" });
    this.bad = h("div", { class: "spark-rcp-bad" });
    this.apply = h("button", { class: "mmc-upload", text: "Build the piece", onclick: () => this.build() });
    const form = h("div", { class: "spark-rcp-form" }, [
      h("div", { class: "spark-rcp-head", text: [
        this.recipe.proven,
        node ? `Builds into node #${node.id} (${node.title || node.type}), replacing its piece. `
             + "Its models and settings are kept." : "Select a Continuity node first.",
      ].filter(Boolean).join(" ") }),
      ...this.recipe.fields.filter((field) => this.visible(field)).map((field) => this.row(field)),
      h("div", { class: "spark-rcp-tools" }, [
        h("button", { class: "mmc-organize", text: "Save a copy",
                      title: "Download this recipe as JSON, to change and import as your own",
                      onclick: () => this.saveCopy() }),
        this.recipe.origin === "yours" ? h("button", {
          class: "mmc-organize", text: this.removing ? "Remove it?" : "Remove",
          title: `Delete ${USER_DIR}/${this.recipe.file}`, onclick: () => this.remove() }) : null,
      ]),
      h("div", { class: "spark-rcp-foot" }, [this.summary, this.bad, this.apply]),
    ]);
    this.root.replaceChildren(list, form);
    this.refresh();
  }

  refresh() {
    let text = "";
    try { text = this.recipe.summary(this.answers) ?? ""; } catch (error) { text = String(error.message ?? error); }
    this.summary.textContent = text;
    this.bad.textContent = this.problem ?? "";
    this.armed = false;
    this.apply.textContent = "Build the piece";
  }

  row(field) {
    const label = h("label", {}, [field.label, needed(field, this.answers) ? h("i", { text: " *" }) : null]);
    let control;
    if (["image", "video", "audio"].includes(field.type)) control = this.fileControl(field);
    else if (field.type === "choice") control = this.choiceControl(field);
    else if (field.type === "toggle") control = this.toggleControl(field);
    else if (field.type === "number") control = this.numberControl(field);
    else control = this.textControl(field);
    return h("div", { class: "spark-rcp-row" }, [label, h("div", {}, [
      control, field.help ? h("div", { class: "spark-rcp-help", text: field.help }) : null,
    ])]);
  }

  fileControl(field) {
    const value = this.answers[field.key];
    const wrap = h("div", { class: "spark-rcp-file" });
    const choose = h("button", { class: "mmc-organize", text: value ? "Change…" : `Choose ${field.type}…`,
                                 onclick: () => this.chooseFile(field) });
    if (value?.path) {
      if (field.type !== "audio") {
        wrap.append(h("img", { class: "spark-rcp-thumb", src: this.thumb(value.path), alt: "" }));
      }
      const trim = value.trim ? ` · ${value.trim.start.toFixed(2)} s → ${value.trim.end.toFixed(2)} s` : "";
      const length = Number.isFinite(value.duration) ? ` (${value.duration.toFixed(1)} s)` : "";
      wrap.append(h("div", { class: "spark-rcp-name", text: `${value.path}${length}${trim}` }));
    }
    wrap.append(choose);
    if (value?.path && field.trim) {
      wrap.append(h("button", { class: "mmc-organize", text: "Trim…", onclick: () => this.trimFile(field) }));
    }
    if (value?.path && !needed(field, this.answers)) {
      wrap.append(h("button", { class: "mmc-organize", text: "Remove",
                                onclick: () => { delete this.answers[field.key]; this.render(); } }));
    }
    return wrap;
  }

  thumb(path) {
    try { return this.mods.api.thumbUrl(path); } catch { return ""; }
  }

  async chooseFile(field) {
    const { picker, api } = this.mods;
    const chosen = await picker.openPicker({
      kinds: [field.type], kind: field.type, single: true,
      capacity: () => ({ used: 0, max: 1, filesLeft: 1 }),
    });
    const row = chosen?.[0];
    if (!row?.path) return;
    const info = await api.probe(row.path).catch(() => ({}));
    const answer = { path: row.path, width: info?.width ?? null, height: info?.height ?? null,
                     duration: info?.duration ?? null };
    if (field.trim && Number.isFinite(answer.duration)) {
      answer.trim = { start: 0, end: Math.round(answer.duration * 1000) / 1000 };
    }
    this.answers[field.key] = answer;
    this.problem = null;
    this.render();
    if (field.trim) this.trimFile(field);
  }

  async trimFile(field) {
    const value = this.answers[field.key];
    if (!value?.path) return;
    const result = await this.mods.trim.openTrim({
      path: value.path, kind: field.type, trim: value.trim ?? null,
      track: field.type === "video" ? "picture+sound" : undefined, showTrack: false,
      cardSeconds: field.type === "video" ? 10 : null,
    });
    if (!result) return;
    if (result.trim) value.trim = result.trim;
    else if (Number.isFinite(value.duration)) value.trim = { start: 0, end: value.duration };
    else delete value.trim;
    this.render();
  }

  choiceControl(field) {
    const seg = h("div", { class: "spark-rcp-seg" });
    for (const option of field.options) {
      seg.append(h("button", {
        "aria-pressed": String(this.answers[field.key] === option.value),
        text: option.label,
        onclick: () => { this.answers[field.key] = option.value; this.render(); },
      }));
    }
    return seg;
  }

  toggleControl(field) {
    const dependent = this.recipe.fields.some((other) => other.show_if === field.key);
    const box = h("input", { type: "checkbox", checked: this.answers[field.key] === true ? true : undefined,
                             onchange: (event) => {
                               this.answers[field.key] = event.target.checked;
                               if (dependent) this.render(); else this.refresh();
                             } });
    return h("label", { style: "display:flex;gap:8px;align-items:center;padding-top:5px" }, [box, field.label]);
  }

  numberControl(field) {
    return h("input", {
      class: "spark-rcp-text spark-rcp-num", type: "number", value: this.answers[field.key] ?? "",
      min: field.min, max: field.max, step: field.step ?? "any",
      onchange: (event) => {
        let value = Number(event.target.value);
        if (!Number.isFinite(value)) value = field.default;
        if (Number.isFinite(field.min)) value = Math.max(field.min, value);
        if (Number.isFinite(field.max)) value = Math.min(field.max, value);
        this.answers[field.key] = value;
        event.target.value = value;
        this.refresh();
      },
      onkeydown: (event) => event.stopPropagation(),
    });
  }

  textControl(field) {
    return h("input", {
      class: "spark-rcp-text", type: "text", value: this.answers[field.key] ?? "",
      placeholder: field.placeholder ?? "",
      oninput: (event) => { this.answers[field.key] = event.target.value; this.refresh(); },
      onkeydown: (event) => event.stopPropagation(),
    });
  }

  build() {
    const node = targetNode();
    if (!node) { this.problem = "Select the Continuity node to build into, then open Recipes again."; this.refresh(); return; }
    for (const field of this.recipe.fields.filter((f) => this.visible(f))) {
      const value = this.answers[field.key];
      if (needed(field, this.answers) && (value === undefined || value === "" || (typeof value === "object" && !value?.path))) {
        this.problem = `${field.label} is needed.`;
        this.refresh();
        return;
      }
    }
    const { piece: current } = readPiece(node);
    const answers = structuredClone(this.answers);
    for (const field of this.recipe.fields) {
      // A setting this machine does not offer is off, whatever its default.
      if (field.needs && !this.offers?.[field.needs]) answers[field.key] = false;
    }
    let piece;
    try {
      piece = this.recipe.build(answers, current, this.mods.S);
    } catch (error) {
      this.problem = String(error.message ?? error);
      this.refresh();
      return;
    }
    if (hasContent(current) && !this.armed) {
      this.armed = true;
      this.apply.textContent = "Replace the node's piece?";
      setTimeout(() => { if (this.armed) this.refresh(); }, 4000);
      return;
    }
    try {
      writePiece(node, piece);
    } catch (error) {
      this.problem = String(error.message ?? error);
      this.refresh();
      return;
    }
    console.info(TAG, `${this.recipe.id} built into node #${node.id}`);
    this.close();
  }
}

// ---- the tab in the library window -----------------------------------------

function addTab(modal) {
  const head = modal.querySelector(":scope > .mmc-modal-head");
  const closeButton = head?.querySelector(".mmc-close");
  if (!head || !closeButton || head.querySelector(".spark-rcp-tab")) return;
  installStyle();
  const own = [...head.querySelectorAll(":scope > .mmc-tab")];
  const content = [...modal.children].filter((child) => child !== head);
  const host = h("div", { class: "spark-rcp-host", style: "display:none;flex:1;min-height:0" });
  modal.append(host);
  let panel = null;
  let previous = null;

  const show = async () => {
    try {
      const loaded = await continuity();
      if (!panel) {
        panel = new RecipePanel(modal, () => closeButton.click());
        panel.mods = loaded;
        host.append(panel.root);
      }
    } catch (error) {
      console.warn(TAG, "Continuity's modules could not be loaded:", error);
      return;
    }
    previous = own.find((tab) => tab.getAttribute("aria-selected") === "true") ?? previous;
    for (const tab of own) tab.setAttribute("aria-selected", "false");
    tab.setAttribute("aria-selected", "true");
    for (const child of content) { child.dataset.sparkDisplay = child.style.display; child.style.display = "none"; }
    host.style.display = "flex";
    await panel.open();
  };
  const hide = (clicked) => {
    if (host.style.display === "none") return;
    host.style.display = "none";
    tab.setAttribute("aria-selected", "false");
    for (const child of content) child.style.display = child.dataset.sparkDisplay ?? "";
    // Continuity only redraws its tabs when the scope changes, so pressing the
    // tab that was already its scope has to be marked again here.
    if (clicked === previous) clicked.setAttribute("aria-selected", "true");
  };

  const tab = h("button", { class: "mmc-tab spark-rcp-tab", "aria-selected": "false", text: "Recipes",
                            title: "Build a whole piece from a few answers: lip sync, character swap…",
                            onclick: show });
  for (const other of own) other.addEventListener("click", () => hide(other), true);
  head.insertBefore(tab, closeButton);
  if (openOnRecipes) { openOnRecipes = false; show(); }
}

function watchLibrary() {
  const scan = (root) => {
    for (const modal of root.querySelectorAll?.(".mmc-overlay > .mmc-modal") ?? []) {
      if (modal.querySelector(".mmc-preset-grid")) addTab(modal);
    }
  };
  new MutationObserver((records) => {
    for (const record of records) {
      for (const added of record.addedNodes) {
        if (added instanceof Element && added.classList.contains("mmc-overlay")) scan(document.body);
      }
    }
  }).observe(document.body, { childList: true });
  scan(document.body);
}

// ---- registration -----------------------------------------------------------------

app.registerExtension({
  name: "spark.continuity.recipes",

  setup() {
    // The node a press lands in is the one the library was opened from.
    document.addEventListener("pointerdown", (event) => {
      const node = event.target instanceof Element ? nodeOf(event.target) : null;
      if (node) lastNode = node;
    }, true);
    watchLibrary();
    addMenuRow();
  },
});

// The "Recipes…" row, right under Continuity's "Presets…". Wrapped at setup,
// after every extension's beforeRegisterNodeDef has wrapped the menu, so this
// runs last and finds Continuity's rows already in `options`, the list the
// canvas shows (other wrappers' return values are not).
function addMenuRow() {
  for (const name of Object.keys(FIELDS)) {
    const type = globalThis.LiteGraph?.registered_node_types?.[name];
    const proto = type?.prototype;
    if (!proto || proto.__sparkRecipes) continue;
    const original = proto.getExtraMenuOptions;
    proto.getExtraMenuOptions = function (canvas, options) {
      const result = original?.apply(this, arguments);
      if (!Array.isArray(options)) return result;
      lastNode = this;
      const node = this;
      const row = {
        content: "Recipes…",
        callback: async () => {
          lastNode = node;
          try {
            const { presetlib } = await continuity();
            openOnRecipes = true;
            presetlib.openPresetLibrary({ target: node.mmcBody?.presetTarget?.() ?? null });
          } catch (error) {
            openOnRecipes = false;
            console.warn(TAG, "the preset library could not be opened:", error);
          }
        },
      };
      const at = options.findIndex((item) => item?.content === "Presets…");
      if (at >= 0) options.splice(at + 1, 0, row); else options.push(row);
      return result;
    };
    proto.__sparkRecipes = true;
  }
}
