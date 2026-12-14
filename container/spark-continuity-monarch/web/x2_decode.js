// "X2 decode" in Continuity's resolution popup, after ReDetail.
//
// The render samples as it always does and the X2 Detail VAE decodes it, the
// face pass included, at twice the width and height (x2_decode.py). The choice
// is the node's, kept in `node.properties.spark_x2` so it saves with the
// workflow. The server reads it off the queued workflow and adds
// `"spark_x2": true` to that node's blob (x2_decode.on_prompt); off, the prompt
// is what Continuity built.
//
// It and ReDetail are one or the other: picking X2 picks the plain pass row
// (Continuity's own button, so its own code changes the mode), and picking
// ReDetail clears X2. The popover redraws its option rows on every change,
// so the row is put back after each redraw. No Continuity file is edited;
// when the status route or the popover's shape is missing this does nothing.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TAG = "[spark] X2 decode:";
const KEY = "spark_x2";
const FIELDS = { MiniMaxH3Creator: "creator_data", MiniMaxH3Timeline: "timeline_data" };
const ROW = "spark-x2-row";

let status = null;
let lastPress = null;

function continuityNodes() {
  const nodes = app.graph?._nodes ?? app.graph?.nodes ?? [];
  return nodes.filter((node) => FIELDS[node.type ?? node.comfyClass]);
}

// The node whose pill opened the popover: the one whose body holds the press,
// else the one selected, else the only one there is.
function nodeFor(element) {
  const nodes = continuityNodes();
  if (element) {
    for (const node of nodes) {
      for (const widget of node.widgets ?? []) {
        const root = widget.element ?? widget.inputEl;
        if (root instanceof Element && root.contains(element)) return node;
      }
    }
  }
  const selected = Object.values(app.canvas?.selected_nodes ?? {})
    .filter((node) => FIELDS[node.type ?? node.comfyClass]);
  if (selected.length === 1) return selected[0];
  return nodes.length === 1 ? nodes[0] : null;
}

function changed(node) {
  try { node.setDirtyCanvas?.(true, true); } catch { /* cosmetic */ }
  try { app.graph?.change?.(); } catch { /* cosmetic */ }
  try { app.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.(); } catch { /* cosmetic */ }
}

function setX2(node, on) {
  node.properties = node.properties ?? {};
  if (on) node.properties[KEY] = true;
  else delete node.properties[KEY];
  changed(node);
}

const isOn = (node) => node?.properties?.[KEY] === true;

function el(tag, attrs = {}, children = []) {
  const out = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") out.textContent = v;
    else if (k === "class") out.className = v;
    else if (k.startsWith("on")) out.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) out.setAttribute(k, v === true ? "" : String(v));
  }
  out.append(...children);
  return out;
}

// The size the pass is decoded at, off the first mode row's own sub-line
// ("768 × 1024, as sampled", "... refined up to 768 × 1024", "one pass at ...").
function passSize(section) {
  const sub = section.querySelector("button.mmc-opt:not(." + ROW + ") .mmc-opt-sub");
  const all = [...(sub?.textContent ?? "").matchAll(/(\d+)\s*×\s*(\d+)/g)];
  const last = all[all.length - 1];
  return last ? { width: Number(last[1]), height: Number(last[2]) } : null;
}

function decorate(pop, node) {
  const section = pop.children[1];
  if (!section || section.querySelector("." + ROW)) return;
  const modes = [...section.querySelectorAll("button.mmc-opt")];
  // With a backend served, ReDetail is the last option row (pills.js).
  const redetail = modes.length >= 2 ? modes[modes.length - 1] : null;
  const isRedetail = redetail && /redetail/i.test(redetail.textContent ?? "");
  const on = isOn(node);
  const size = passSize(section);
  let sub;
  let disabled = false;
  if (!node) {
    sub = "select the Continuity node first";
    disabled = true;
  } else if (!status.available) {
    sub = `needs ${status.file} in models/vae on every Spark (recipe ${status.recipe})`;
    disabled = true;
  } else if (isRedetail && redetail.disabled) {
    sub = "not while the strip carries a clip, which is not decoded";
    disabled = true;
  } else {
    sub = size
      ? `×2 to ${size.width * 2} × ${size.height * 2}: the same samples and face pass, decoded at twice the size`
      : "×2: the same samples and face pass, decoded at twice the size";
  }
  const row = el("button", {
    class: "mmc-opt " + ROW, disabled, "aria-checked": String(on && !disabled),
    title: "MiniMax-H3-X2-Detail decodes the render, face pass included, at twice the "
      + "width and height. Nothing is sampled at the larger size.",
    onclick: (event) => {
      event.stopPropagation();
      const next = !isOn(node);
      setX2(node, next);
      if (next && isRedetail && redetail.getAttribute("aria-checked") === "true") {
        modes[0].click();          // Continuity's own row: its code leaves ReDetail
      } else {
        section.querySelector("." + ROW)?.remove();
        decorate(pop, node);
      }
    },
  }, [
    el("span", { class: "mmc-opt-label mmc-opt-col" }, [
      el("span", { text: "X2 decode" }),
      el("span", { class: "mmc-opt-sub", text: sub }),
    ]),
    el("span", { class: "mmc-radio" }),
  ]);
  if (isRedetail) {
    redetail.after(row);
    // Under native the first row is "no finish"; with X2 on it is not the one picked.
    if (modes.length === 2 && on && !disabled) modes[0].setAttribute("aria-checked", "false");
  } else if (modes.length) {
    modes[modes.length - 1].after(row);
  } else {
    section.prepend(row);
    if (!section.className) section.className = "mmc-twopass";
  }
}

function watch(pop) {
  const section = pop.children[1];
  const node = nodeFor(lastPress);
  // Picking ReDetail, or under native the plain row, ends X2.
  section.addEventListener("click", (event) => {
    const button = event.target.closest?.("button.mmc-opt");
    if (!button || button.classList.contains(ROW) || button.disabled || !isOn(node)) return;
    const modes = [...section.querySelectorAll("button.mmc-opt:not(." + ROW + ")")];
    const last = modes[modes.length - 1];
    const isRedetail = modes.length >= 2 && /redetail/i.test(last.textContent ?? "");
    if ((isRedetail && button === last) || (isRedetail && modes.length === 2 && button === modes[0])) {
      setX2(node, false);
    }
  }, true);
  decorate(pop, node);
  new MutationObserver(() => {
    if (!pop.isConnected) return;
    decorate(pop, node);
  }).observe(section, { childList: true });
}

function isResolutionPop(element) {
  return element instanceof HTMLElement && element.classList.contains("mmc-pop")
    && element.classList.contains("mmc-slider") && element.children.length === 2
    && element.querySelector(".mmc-edge");
}

async function install() {
  const response = await api.fetchApi("/spark/x2-decode");
  if (!response.ok) return;  // the overlay not in place: Continuity as it ships
  status = await response.json();
  if (!status.installed) {
    // Never offered where the server would not act on it: a render asked for X2
    // and written at the stock size would be a choice that silently did nothing.
    console.warn(TAG, "not offered:", status.reason);
    return;
  }
  document.addEventListener("pointerdown", (event) => { lastPress = event.target; }, true);
  new MutationObserver((records) => {
    for (const record of records) {
      for (const added of record.addedNodes) {
        if (isResolutionPop(added)) {
          try { watch(added); } catch (error) { console.warn(TAG, "row not added", error); }
        }
      }
    }
  }).observe(document.body, { childList: true });
  console.info(TAG, status.available ? "offered in the resolution popup" : "offered, file missing");
}

app.registerExtension({
  name: "spark.continuity.x2Decode",
  async setup() {
    try {
      await install();
    } catch (error) {
      console.warn(TAG, "not installed", error);
    }
  },
});
