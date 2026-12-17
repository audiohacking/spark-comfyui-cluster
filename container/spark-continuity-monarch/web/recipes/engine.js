// Recipes are JSON: a form and a description of the piece it makes. This file
// turns one into what the Recipes tab runs (`compile`) and says what is wrong
// with one that cannot run (`problems`). Nothing here touches the page, so a
// recipe can be checked outside the browser. The format is in README.md
// ("Recipes"); lipsync.json and swap.json are complete examples.

import { FEATHER, OVERLAP_S, TRAINED_MIN_S, freshPiece, nearestAspect, renderedSeconds, secs,
         turboOn } from "./common.js";

export const FORMAT = 1;
const FILE_TYPES = ["image", "video", "audio"];
const FIELD_TYPES = [...FILE_TYPES, "choice", "text", "toggle", "number"];

// ---- values ------------------------------------------------------------------

const isFile = (field) => FILE_TYPES.includes(field?.type);
const filled = (value) => value !== undefined && value !== null && value !== "" && value !== false
  && !(typeof value === "object" && !value.path);

/** A value in the recipe: a literal, `{"field": key}` for an answer, or
 *  `{"if": key, "then": a, "else": b}` on whether that answer is given. */
function resolve(value, answers) {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    if ("if" in value) return resolve(filled(answers[value.if]) ? value.then : value.else, answers);
    if ("field" in value) return answers[value.field];
  }
  return value;
}

/** The answers with every field its `show_if` hides left out, so a hidden
 *  field feeds neither the prompt nor the references. */
export function effective(spec, answers) {
  const out = { ...answers };
  for (const field of spec.fields) {
    if (field.show_if && !filled(answers[field.show_if])) delete out[field.key];
  }
  return out;
}

/** Whether a field must be answered: `required`, or `required_with` a field
 *  that is answered. */
export function needed(field, answers) {
  return Boolean(field.required || (field.required_with && filled(answers[field.required_with])));
}

/** The answers as the prompt reads them: text trimmed, an empty text field
 *  standing in for its `fallback`. */
function words(spec, answers) {
  const out = { ...answers };
  for (const field of spec.fields) {
    if (field.type !== "text") continue;
    const text = String(answers[field.key] ?? "").trim();
    out[field.key] = text || field.fallback || "";
  }
  return out;
}

const FILTERS = {
  sentence: (text) => text.trim().replace(/\.?$/, "."),   // ends with one full stop
  clause: (text) => text.trim().replace(/\.$/, ""),        // ends without one
};

/** `{{key}}`, `{{key|sentence}}`, `{{key|clause}}`; `{{#key}}…{{/key}}` kept
 *  when the answer is given, `{{^key}}…{{/key}}` when it is not. */
export function fill(template, answers) {
  const sections = /\{\{([#^])(\w+)\}\}([\s\S]*?)\{\{\/\2\}\}/g;
  let text = template;
  for (let pass = 0; pass < 4 && sections.test(text); pass += 1) {
    sections.lastIndex = 0;
    text = text.replace(sections, (_, kind, key, body) => (filled(answers[key]) === (kind === "#") ? body : ""));
  }
  return text.replace(/\{\{(\w+)(?:\|(\w+))?\}\}/g, (_, key, filter) => {
    const raw = answers[key];
    const value = raw && typeof raw === "object" ? raw.path ?? "" : String(raw ?? "");
    return filter && FILTERS[filter] ? FILTERS[filter](value) : value;
  });
}

// ---- scenes ------------------------------------------------------------------

/**
 * The scenes for `length` seconds: the first plays all of its frames, every
 * later one all but the 22 it re-renders of the scene in front. A remainder
 * worth a scene (2 s or more) gets one shorter last scene, never below H3's
 * trained minimum; less than that is left out. -> [whole seconds]
 */
export function planScenes(length, scene) {
  const full = renderedSeconds(scene);
  const durations = [scene];
  let covered = full;
  while (length - covered >= full - OVERLAP_S - 0.25) {
    durations.push(scene);
    covered += full - OVERLAP_S;
  }
  const rest = length - covered;
  if (rest >= 2) {
    let last = scene;
    for (let d = Math.ceil(TRAINED_MIN_S); d < scene; d += 1) {
      if (renderedSeconds(d) >= TRAINED_MIN_S && renderedSeconds(d) - OVERLAP_S >= rest) { last = d; break; }
    }
    durations.push(last);
  }
  return durations;
}

/** Seconds a plan covers, as rendered. */
export const plannedSeconds = (durations) =>
  durations.reduce((sum, d, i) => sum + renderedSeconds(d) - (i ? OVERLAP_S : 0), 0);

/** The chosen stretch of a file answer: its trim, else all of it. */
function window(answer) {
  if (!answer?.path) return null;
  const start = Number(answer.trim?.start ?? 0);
  const end = Number(answer.trim?.end ?? answer.duration ?? NaN);
  return Number.isFinite(end) && end > start ? { start, end } : null;
}

/** Where each scene starts, in seconds from the first one's start: a later
 *  scene starts where the one in front ends, less the frames it re-renders. */
export function sceneStarts(durations) {
  const starts = [];
  let at = 0;
  durations.forEach((d, i) => {
    if (i) at -= OVERLAP_S;
    starts.push(at);
    at += renderedSeconds(d);
  });
  return starts;
}

/** -> {durations, start, length, wanted, field, limit} for the scenes block.
 *  `within` lists other trimmed fields the scenes must also fit in (a video
 *  the song is matched to): the piece is as long as the shortest of them. */
function plan(spec, answers) {
  const scenes = spec.scenes;
  const key = scenes.split ?? scenes.one;
  const field = spec.fields.find((f) => f.key === key);
  const span = window(answers[key]);
  if (!span) return null;
  const wanted = span.end - span.start;
  let length = wanted;
  let limit = null;
  for (const other of [].concat(scenes.within ?? [])) {
    const room = window(answers[other]);
    if (room && room.end - room.start < length) {
      length = room.end - room.start;
      limit = spec.fields.find((f) => f.key === other);
    }
  }
  if (scenes.split) {
    const scene = Number(resolve(scenes.length, answers)) || 10;
    return { durations: planScenes(length, scene), start: span.start, length, wanted, field, limit };
  }
  const min = Number(scenes.min ?? 2);
  const max = Number(scenes.max ?? 10);
  return { durations: [Math.max(min, Math.min(max, Math.floor(length)))], start: span.start, length, wanted,
           field, limit };
}

// ---- the piece ---------------------------------------------------------------

const round3 = (value) => Math.round(value * 1000) / 1000;
const lower = (field) => String(field?.label ?? field?.key ?? "").replace(/\s*\(.*\)$/, "").toLowerCase();

// The size a video reference starts at when its recipe names none: the
// cluster's default, as a clip attached in the editor gets (web/ref_size.js).
let videoRefSize = "match";
export function setVideoRefSize(size) { if (size === "match" || size === "max") videoRefSize = size; }

function asset(ref, field, answer, answers) {
  const out = { handle: ref.handle, kind: ref.kind ?? field.type, role: "reference", filename: answer.path };
  if (out.kind === "video") out.ref_size = videoRefSize;
  for (const [key, value] of Object.entries(ref)) {
    if (["handle", "field", "on", "kind"].includes(key)) continue;
    const resolved = resolve(value, answers);
    if (resolved !== undefined && resolved !== null) out[key] = resolved;
  }
  if (field.trim) {
    const span = window(answer);
    if (span) out.trim = { start: round3(span.start), end: round3(span.end) };
  }
  return out;
}

function build(spec, given, base, S) {
  const answers = effective(spec, given);
  for (const field of spec.fields) {
    if (needed(field, answers) && !filled(answers[field.key]) && field.type !== "toggle") {
      throw new Error(`${field.label} is needed.`);
    }
  }
  const shape = plan(spec, answers);
  if (!shape) throw new Error(`Choose the ${lower(spec.fields.find((f) => f.key === (spec.scenes.split ?? spec.scenes.one)))}.`);
  const p = spec.piece ?? {};
  const piece = freshPiece(base);

  const from = answers[p.aspect_from];
  piece.aspect = p.aspect ?? nearestAspect(from?.width, from?.height, base?.aspect || "3:4");
  piece.aspect_source = "pill";
  piece.short_edge = p.short_edge ?? piece.short_edge ?? 768;
  piece.audio_tail_s = p.audio_tail_s ?? 1;
  if (p.face) {
    const on = Boolean(resolve(p.face.on, answers));
    const face = { on, canvas: Number(resolve(p.face.canvas, answers)) || 768,
                   denoise: Number(resolve(p.face.denoise, answers)) || 0.45 };
    piece.face = S?.parseFace ? S.parseFace(face) : face;
    if (!on) delete piece.face;
  }

  const pool = [];
  const shot = [];
  const cut = [];
  for (const ref of spec.references ?? []) {
    const field = spec.fields.find((f) => f.key === ref.field);
    const answer = answers[ref.field];
    if (!field || !answer?.path) continue;
    if (ref.cut === "scenes") cut.push(asset(ref, field, answer, answers));
    else (ref.on === "piece" ? pool : shot).push(asset(ref, field, answer, answers));
  }
  piece.assets = pool;
  // A reference cut per scene: every scene gets the stretch of it that plays
  // under that scene, the frames it re-renders of the one in front included.
  const starts = sceneStarts(shape.durations);
  const cutFor = (index) => cut.map((ref) => {
    const out = structuredClone(ref);
    const from = Number(ref.trim?.start ?? 0);
    const until = Number(ref.trim?.end ?? Infinity);
    const start = from + starts[index];
    out.trim = { start: round3(start), end: round3(Math.min(until, start + renderedSeconds(shape.durations[index]))) };
    return out;
  });

  const prompt = fill([].concat(spec.prompt ?? "").join("\n"), words(spec, answers));
  const scenes = spec.scenes;
  piece.segments = shape.durations.map((duration, index) => {
    const segment = { prompt, assets: [...structuredClone(shot), ...cutFor(index)], loras: [],
                      duration_s: duration };
    if (scenes.checkpoint) segment.checkpoint = scenes.checkpoint;
    if (index) {
      segment.continue = true;
      if (scenes.continue_audio !== false) segment.continue_audio = true;
      segment.feather = scenes.feather ?? FEATHER;
    }
    return segment;
  });

  if (resolve(p.turbo, answers)) turboOn(piece, S);
  if (p.x2 !== undefined) {
    piece.spark_x2 = Boolean(resolve(p.x2, answers));
    if (piece.spark_x2 && piece.upscale === "redetail") delete piece.upscale;   // one or the other
  }
  return piece;
}

function summary(spec, given) {
  const answers = effective(spec, given);
  const files = spec.fields.filter((f) => isFile(f) && f.required);
  const missing = files.filter((f) => !answers[f.key]?.path);
  if (missing.length) return `Choose the ${files.map(lower).join(" and ")}.`;
  const shape = plan(spec, answers);
  if (!shape) return "";
  const n = shape.durations.length;
  const parts = [];
  if (spec.scenes.split) {
    const covered = Math.min(plannedSeconds(shape.durations), shape.length);
    parts.push(`${n} scene${n > 1 ? "s" : ""} (${shape.durations.join(" + ")} s)`,
               `${secs(covered)} of the ${lower(shape.field)}, from ${secs(shape.start)}`);
    const left = shape.wanted - plannedSeconds(shape.durations);
    if (shape.limit && left > 0.05) {
      parts.push(`the ${lower(shape.limit)} is ${secs(shape.length)}, so the last ${secs(left)} of the ${lower(shape.field)} is left out`);
    }
  } else {
    parts.push(`1 scene of ${shape.durations[0]} s, from ${secs(shape.start)} of the ${lower(shape.field)}`);
  }
  const p = spec.piece ?? {};
  if (p.face && resolve(p.face.on, answers)) {
    parts.push(`face pass ${resolve(p.face.canvas, answers)} / ${resolve(p.face.denoise, answers)}`);
  }
  if (p.x2 !== undefined && resolve(p.x2, answers)) parts.push("X2 decode");
  const est = spec.estimate;
  if (est?.minutes_per_scene && (!est.when || resolve({ field: est.when }, answers))) {
    parts.push(`about ${Math.round(n * est.minutes_per_scene)} min on the cluster`);
  }
  return parts.join(" · ");
}

// ---- checking and compiling ----------------------------------------------------

/** What is wrong with a recipe, as sentences; empty when it can run. */
export function problems(spec) {
  const out = [];
  if (!spec || typeof spec !== "object" || Array.isArray(spec)) return ["It is not a JSON object."];
  if (spec.recipe !== FORMAT) out.push(`"recipe" must be ${FORMAT}.`);
  if (!/^[a-z0-9][a-z0-9_-]{0,63}$/.test(spec.id ?? "")) out.push('"id" must be a short name: a-z, 0-9, - and _.');
  if (!String(spec.name ?? "").trim()) out.push('"name" is missing.');
  const fields = Array.isArray(spec.fields) ? spec.fields : null;
  if (!fields?.length) { out.push('"fields" must list the form.'); return out; }
  const keys = new Set();
  for (const field of fields) {
    if (!/^\w+$/.test(field?.key ?? "")) out.push(`a field has no usable "key".`);
    else if (keys.has(field.key)) out.push(`field "${field.key}" is listed twice.`);
    keys.add(field?.key);
    if (!FIELD_TYPES.includes(field?.type)) out.push(`field "${field?.key}": type must be one of ${FIELD_TYPES.join(", ")}.`);
    if (field?.type === "choice" && !(Array.isArray(field.options) && field.options.length)) {
      out.push(`field "${field.key}": a choice needs "options".`);
    }
  }
  const scenes = spec.scenes;
  const key = scenes?.split ?? scenes?.one;
  const target = fields.find((f) => f.key === key);
  if (!target || !["video", "audio"].includes(target.type)) {
    out.push('"scenes" must name a video or audio field: {"split": key} or {"one": key}.');
  }
  for (const other of [].concat(scenes?.within ?? [])) {
    if (!["video", "audio"].includes(fields.find((f) => f.key === other)?.type)) {
      out.push(`"scenes.within": "${other}" must name a video or audio field.`);
    }
  }
  const handles = new Set();
  for (const ref of spec.references ?? []) {
    if (!/^[A-Za-z]+-\d+$/.test(ref?.handle ?? "")) out.push(`reference "${ref?.handle}": a handle is letters, a dash and a number, like ref-1.`);
    if (handles.has(ref?.handle)) out.push(`reference "${ref.handle}" is listed twice.`);
    handles.add(ref?.handle);
    const field = fields.find((f) => f.key === ref?.field);
    if (!isFile(field)) out.push(`reference "${ref?.handle}": "field" must name a picture, video or audio field.`);
    if (ref?.cut === "scenes" && !(scenes?.split && field?.trim)) {
      out.push(`reference "${ref?.handle}": "cut": "scenes" needs split scenes and a field with "trim".`);
    }
  }
  if (!spec.prompt) out.push('"prompt" is missing.');
  return out;
}

/** A recipe as the Recipes tab runs it. Throws with the problems when it cannot. */
export function compile(spec, origin = "built-in") {
  const wrong = problems(spec);
  if (wrong.length) throw new Error(wrong.join(" "));
  return {
    id: spec.id,
    name: spec.name,
    blurb: spec.blurb ?? "",
    proven: spec.proven ?? "",
    fields: spec.fields,
    origin,
    spec,
    summary: (answers) => summary(spec, answers),
    build: (answers, base, S) => build(spec, answers, base, S),
  };
}
