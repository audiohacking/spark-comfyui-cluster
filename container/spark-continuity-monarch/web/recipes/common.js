// Helpers shared by the recipes. Nothing here touches the page: a recipe's
// `build` is a plain function from the form's answers to a Continuity piece,
// so it can be checked outside the browser.

/** H3 renders 24 frames a second, and a continuation re-renders this many
 *  frames of the shot in front of it (the 22-frame blend measured on the
 *  cluster). */
export const FPS = 24;
export const FEATHER = 22;
export const OVERLAP_S = FEATHER / FPS;

/** What a shot of `seconds` really runs on H3: its frame count snaps to the
 *  family's grid (5 + 17 k frames, families/h3/declare.py), so 10 s renders
 *  243 frames, 10.125 s. */
export function renderedSeconds(seconds) {
  const k = Math.max(0, Math.round((seconds * FPS - 5) / 17));
  return (5 + 17 * k) / FPS;
}

/** H3's trained range: 124 to 362 frames. */
export const TRAINED_MIN_S = 124 / FPS;

/** The turbo LoRA every proven recipe render used. */
export const TURBO_LORA = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors";

/** H3's aspects (families/h3/declare.py). */
export const ASPECTS = {
  "16:9": 16 / 9, "21:9": 21 / 9, "3:2": 3 / 2, "4:3": 4 / 3, "5:4": 5 / 4, "1:1": 1,
  "4:5": 4 / 5, "3:4": 3 / 4, "2:3": 2 / 3, "9:16": 9 / 16, "9:21": 9 / 21,
};

/** The aspect nearest a picture's own shape, or `fallback` when its size is
 *  unknown. Compared in log space, so 2:1 and 1:2 are equally far from 1:1. */
export function nearestAspect(width, height, fallback = "3:4") {
  if (!(width > 0 && height > 0)) return fallback;
  const target = Math.log(width / height);
  let best = fallback;
  let distance = Infinity;
  for (const [name, ratio] of Object.entries(ASPECTS)) {
    const d = Math.abs(Math.log(ratio) - target);
    if (d < distance) { best = name; distance = d; }
  }
  return best;
}

const KEEP = ["version", "family", "models", "models_spare", "sampling", "sampling_spare",
              "turbo", "loras", "short_edge", "upscale", "guide"];

/** A new piece that keeps the node's machine settings (weights, sampler,
 *  turbo, LoRAs, resolution) and nothing of what the old piece said or held. */
export function freshPiece(base) {
  const piece = {};
  const source = base && typeof base === "object" ? base : {};
  for (const key of KEEP) {
    if (source[key] !== undefined) piece[key] = structuredClone(source[key]);
  }
  piece.version = piece.version ?? 2;
  piece.loras = Array.isArray(piece.loras) ? piece.loras : [];
  piece.sampling = piece.sampling && typeof piece.sampling === "object" ? piece.sampling : {};
  piece.render = "chained";
  piece.prompt = "";
  piece.assets = [];
  piece.segments = [];
  return piece;
}

/**
 * Turbo on, as Continuity's own switch does it (turbo.js `throwOn`): the LoRA
 * in the stack at its strength, the sampler row saved and replaced by the
 * LoRA's own. `S` is Continuity's state module.
 */
export function turboOn(piece, S) {
  const family = S.pieceFamily(piece);
  const turbo = piece.turbo && typeof piece.turbo === "object" ? piece.turbo : {};
  turbo.lora = turbo.lora || TURBO_LORA;
  turbo.quality = turbo.quality || "good";
  piece.turbo = turbo;
  const entry = S.findLora(piece, turbo.lora);
  if (entry) {
    entry.enabled = true;
    if (Math.round((Number(entry.strength) || 0) * 100) === 0) {
      entry.strength = S.turboStrength(turbo.lora, family);
    }
  } else {
    const added = S.addLora(piece, turbo.lora, []);
    if (added) added.strength = S.turboStrength(turbo.lora, family);
  }
  const sampling = piece.sampling;
  if (!turbo.on) {
    turbo.saved = {
      steps: Number(sampling.steps ?? S.TURBO_RESET.steps),
      sampler_name: String(sampling.sampler_name ?? S.TURBO_RESET.sampler_name),
      scheduler: String(sampling.scheduler ?? S.TURBO_RESET.scheduler),
      shift_video: Number(sampling.shift_video ?? S.TURBO_RESET.shift_video),
      shift_audio: Number(sampling.shift_audio ?? S.TURBO_RESET.shift_audio),
    };
  }
  turbo.on = true;
  const steps = S.turboSteps(turbo.lora, family, false);
  const row = S.turboRow(turbo.lora, family, false);
  const preset = S.turboPreset(turbo.lora, family, false);
  sampling.steps = steps[turbo.quality] ?? steps.medium ?? S.TURBO_STEPS.medium;
  sampling.sampler_name = row.sampler_name;
  sampling.scheduler = row.scheduler;
  sampling.shift_video = preset.shift_video;
  sampling.shift_audio = preset.shift_audio;
  return piece;
}

/** "27.6 s" */
export const secs = (value) => `${Number(value).toFixed(1)} s`;
