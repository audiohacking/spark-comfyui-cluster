#!/usr/bin/env bash
# =============================================================================
#  spark-comfyui.sh — ComfyUI on NVIDIA DGX Spark (GB10 Grace Blackwell)
#  Version 2026.10.10.1 | License: MIT
# =============================================================================
#  Runs ComfyUI in a hardened container tuned for the Spark's aarch64 CPU,
#  sm_121 GPU and 128 GB unified memory. One script for the whole lifecycle;
#  the image holds everything reproducible, your content lives in data/
#  next to this script and is bind-mounted in.
#
#  Commands:
#    install                   One-shot setup: checks docker + the NVIDIA
#                              Container Toolkit, seeds the config templates,
#                              builds the image (ComfyUI, cu130 torch, native
#                              sm_121 SageAttention, GPU onnxruntime, GB10
#                              mods baked in). No venv, no sudo. About 5 min
#                              from scratch, less on rebuilds.
#    run [args...]             Start ComfyUI in the container, foreground
#                              (Ctrl-C stops). Extra args pass to main.py.
#                              Every start re-verifies the live GPU kernel
#                              gates, installs any Comfy Registry nodes
#                              listed in comfyui-nodes.list, and installs
#                              custom-node requirements.
#    service [args] | --disable
#                              Same, detached with a docker restart policy:
#                              survives crashes and reboots. Extra args pass
#                              to main.py and stay until the service is
#                              recreated. --disable removes it.
#    stop                      Stop ComfyUI (container, service or a stray
#                              process).
#    update [--torch|--rollback|--keep[=NAME]]
#                              Self-update this tool, then rebuild the image
#                              on current ComfyUI master (cached layers make
#                              that minutes, not a full build). The replaced
#                              image stays tagged :previous; --rollback
#                              swaps back to it instantly. --torch forces
#                              fresh cu130 torch wheels (SageAttention
#                              rebuilds on top). --keep also pins the image
#                              you are leaving as :keep-NAME (default:
#                              today's date), which survives every later
#                              update and 'prune' — that is how you snapshot
#                              a build you know is good. Optional:
#                              PRs/branches in comfyui-patches.list
#                              (pr:<N> | branch:<name> | remote:<url>
#                              <branch>) are merged on top of upstream
#                              inside the image build.
#    doctor [--cold]           Health check: self/update probe, host (driver,
#                              docker runtime, image age, drift, swap,
#                              backups), then the live GPU gates (torch CUDA,
#                              SageAttention sm_121 kernel, GPU onnxruntime,
#                              NVFP4) run inside a throwaway container.
#                              --cold adds the cold-build canary: rebuild the
#                              ComfyUI stage against upstream master as it is
#                              right now, which is what a NEW install would
#                              get. Your cached layers hide that path, so it
#                              is the one failure nobody here can see. Adds
#                              about 3 min; opt-in for that reason.
#    status [--watch|-w [SEC]] One-page glance: process, GPU, memory, image.
#                              --watch shows a live dashboard (sparkline
#                              timeseries: temp/power/clock/util/RAM/CPU,
#                              every 5s or SEC) and appends every sample to
#                              thermal_monitor.log — the evidence trail for
#                              diagnosing silent hard-reboots survives them.
#    tune [--clock-cap MHZ] [--persist] | tune --revert
#                              Host-side stability: disable swap (prevents
#                              unified-memory freezes), persistence mode,
#                              optional clock cap (~2100 fixes overcurrent
#                              hard-reboots). --persist survives reboots.
#                              --revert puts all of it back: swap on, clocks
#                              unlocked, persistence off, the boot unit and
#                              the sysctl line removed. For sharing the box
#                              with something else, or ruling the tuning out
#                              while chasing a problem.
#    recipe list|show|check|install|capture
#                              Everything a workflow needs, as data: the
#                              workflow, its custom nodes, and every model
#                              with a destination, size and sha256.
#                              'install' downloads what is missing (resumable,
#                              hash-verified), merges the nodes into
#                              comfyui-nodes.list and drops the workflow in.
#                              'capture' authors one from a workflow that
#                              already runs here. Recipes live in recipes/
#                              and are tracked, so a recipe is shareable.
#    cluster init|worker|push|status|dgxm|models
#                              Split renders across several Sparks with
#                              dgx-monarch. Off until spark-cluster.toml
#                              exists ('cluster init' seeds it); then the
#                              image gains dgx-monarch (pinned to its latest
#                              release, moved by 'update', rolled back with
#                              everything else) and the containers use the
#                              host network. 'worker [--restart|--disable]'
#                              runs this Spark's worker container; 'push
#                              [--no-restart] [HOST...]' streams this image to
#                              the other Sparks so every rank runs identical
#                              bytes; 'status' compares them; 'dgxm ARGS'
#                              runs dgxm doctor/status/top in the container.
#                              'models list [--missing] [PATTERN...]' shows
#                              which model files each Spark has; 'models
#                              sync [--from HOST] [--to HOST] [--dry-run]
#                              PATTERN...' copies the matching ones that are
#                              missing (rsync over ssh; never overwrites).
#    backup [--with-output] [FILE]
#                              Archive the small precious state: workflows,
#                              settings, inputs, patch and node lists,
#                              and a manifest of your models (listed, never
#                              copied — they are huge). --with-output also
#                              archives generated images. Safe while running.
#    restore FILE              Rebuild from a backup archive: builds the
#                              image if needed, merges content into data/,
#                              re-clones custom nodes (their requirements
#                              install at next start), and lists which
#                              models you still need to fetch separately.
#    prune [--yes]             Reclaim disk: drop leftover image tags and
#                              trim the BuildKit cache to its age/size
#                              limits. Keeps :latest, :previous and every
#                              keep-* pin, so nothing you can still run or
#                              roll back to is removed, and never rebuilds.
#                              Shows exactly what goes before it goes.
#    reset [--yes]             Remove the container, every image tag and the
#                              cache volume, then rebuild from scratch. The
#                              nuclear option; your content (data/) is
#                              never touched. Unlike prune, this DOES drop
#                              keep-* pins.
#    shell                     Open a bash shell inside the RUNNING container
#                              (docker exec). For poking at the venv or a
#                              custom node; the image itself is immutable, so
#                              nothing you change here survives a restart.
#
#  Global options:
#    --mounts PATH             Use PATH as the mounts config for this
#                              invocation instead of spark-mounts.conf.
#                              Works with any command, so several setups
#                              can be tested side by side. Equivalent to
#                              MOUNTS_CONF=PATH. The file must exist.
#    --no-bf16-vae             Keep the bf16 fast path for the unet and text
#                              encoder but run the VAE at default precision.
#                              Required for LTX-2.3 audio workflows, whose
#                              audio VAE fails under --bf16-vae. Equivalent
#                              to SPARK_BF16_VAE=0.
#
#  Upgrading from a pre-container (native) install: 'install' detects the
#  old layout and prints the move commands (five renames into data/).
#
#  Mounts: data/ holds models, user, input, output, custom_nodes. Override
#  per-entry paths or add extra mounts (e.g. a NAS share) in
#  spark-mounts.conf — a commented template is seeded on install, and
#  'status' always shows the resolved table. Point --mounts at another
#  file to switch the whole set for one invocation. Custom-node code runs
#  confined: non-root, no capabilities, nothing mounted but your content.
#
#  Typical day: install once -> run (or service) -> update now and then.
#  Something feels wrong? -> doctor tells you what and how to fix it.
#  Re-running install is safe: completed steps are skipped or refreshed.
# =============================================================================
set -euo pipefail

# Date versioning (CalVer): YYYY.MM.DD, with .N appended for a second
# behavior-changing release on the same day. Bumped in the same push as any
# behavior change (pushing to main IS releasing); docs-only pushes don't bump.
VERSION="2026.10.10.1"

# ----------------------------- Configuration --------------------------------
# Everything is self-contained under the directory this script lives in, so
# you can drop spark-comfyui.sh into any folder and it installs/runs there.
# Resolve the real location even if invoked via a symlink or a relative path.
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
BASE_DIR="${BASE_DIR:-$(dirname "$SELF")}"

# Per-folder overrides: spark-comfyui.env next to the script (gitignored).
# The default names below are upstream's (container and image
# 'spark-comfyui', cache volume 'spark-comfyui-cache'), so a checkout next to
# a stock install collides with it on every one of them unless it is told
# otherwise. (The port default already differs: 8182, see PORT.) Writing
# that once here beats remembering a prefix on every command:
#   CONTAINER_NAME=spark-comfyui-cluster
#   CONTAINER_IMAGE=spark-comfyui-cluster
#   PORT=8182
# Plain KEY=VALUE lines, parsed rather than sourced (nothing in it runs), and
# the environment still wins, so a one-off PORT=... on the command line keeps
# working. 'cluster push' passes the names to the other Sparks explicitly.
SPARK_ENV_FILE="${SPARK_ENV_FILE:-$BASE_DIR/spark-comfyui.env}"
if [[ -f "$SPARK_ENV_FILE" ]]; then
  while IFS= read -r _l || [[ -n "$_l" ]]; do
    _l="${_l#"${_l%%[![:space:]]*}"}"; _l="${_l%"${_l##*[![:space:]]}"}"
    [[ -z "$_l" || "$_l" == \#* ]] && continue
    [[ "$_l" =~ ^(export[[:space:]]+)?([A-Z_][A-Z0-9_]*)=(.*)$ ]] \
      || { printf '[error] %s: not a KEY=VALUE line: %s\n' "$SPARK_ENV_FILE" "$_l" >&2; exit 1; }
    _k="${BASH_REMATCH[2]}" _v="${BASH_REMATCH[3]}"
    case "$_k" in
      PATH|HOME|IFS|ENV|BASH_ENV|SHELLOPTS|LD_*|BASE_DIR|SELF|SPARK_ENV_FILE)
        printf '[error] %s: %s cannot be set here\n' "$SPARK_ENV_FILE" "$_k" >&2; exit 1 ;;
    esac
    [[ "$_v" =~ ^\"(.*)\"$ || "$_v" =~ ^\'(.*)\'$ ]] && _v="${BASH_REMATCH[1]}"
    [[ -n "${!_k+x}" ]] || export "$_k=$_v"
  done < "$SPARK_ENV_FILE"
  unset _l _k _v
fi

# All overridable via environment if you want them elsewhere.
# Pinned, not tracking thu-ml/SageAttention's default branch: 3.x showed
# mosaic artifacts on GB10 (a visual regression the live kernel test can't
# catch — it checks shape/finiteness, not output correctness). This is the
# exact commit field-verified on GB10 sm_121 (38 commits past the v2.2.0
# tag, still pre-3.0). Bump deliberately, not automatically.
SAGE_REF="${SAGE_REF:-d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5}"
REPO_URL="${REPO_URL:-https://github.com/Comfy-Org/ComfyUI.git}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
# The torch trio, pinned. torch was the last input here that floated, and on
# 2026-09-05 a remote PyTorch release broke every cold build with no change on
# our side. Pinned is not frozen: 'update --torch' passes these EMPTY, which
# restores the floating behaviour, and 'doctor' says when a newer torch exists
# so the bump is a decision rather than an accident. See container/Dockerfile.
TORCH_VERSION="${TORCH_VERSION:-2.14.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.29.0}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.11.0}"
# GPU onnxruntime for the preprocessor nodes. The official PyPI wheel, since
# PyPI GPU packages became CUDA 13 builds in 1.27 and aarch64 wheels came with
# them; before 2026-08-29 this was a community sm_121 build hosted by one
# person on HuggingFace, with no fallback if it ever disappeared. The
# #sha256= fragment pins the exact bytes: pip verifies it before installing,
# so a substituted file fails loudly instead of installing silently.
# Overriding ORT_WHEEL_URL replaces the pin too — re-add a fragment for your
# own wheel if you want the same guarantee.
ORT_WHEEL_URL="${ORT_WHEEL_URL:-https://files.pythonhosted.org/packages/fa/96/1be0b9711a614861fbf5c0c85c4da3aa2321f9da0b4734a717eb606f70ab/onnxruntime_gpu-1.29.0-cp312-cp312-manylinux_2_34_aarch64.whl#sha256=545d2966dd11208bbc98e67be4d92e54ecd793acc45c0532cc7bfd36f50692fa}"
# 8182, not upstream's 8188: this fork is meant to run on Sparks that also
# carry a stock spark-comfyui, and its UI must not land on the stock port.
# Only the host side moves; inside the container ComfyUI still listens on
# 8188 (the image's EXPOSE and health check), except in cluster mode, where
# the host network has no port map and main.py binds PORT itself.
PORT="${PORT:-8182}"
# Host interface the UI port is published on. Empty is docker's own default:
# every interface, which is what a headless Spark reached from a laptop needs,
# and is why the default cannot change without silently breaking every
# existing install. Set it to keep the UI off the LAN:
#   BIND_ADDR=127.0.0.1 ./spark-comfyui.sh service   # this box only
# The container always passes --listen 0.0.0.0 to main.py, and that stays
# right: it is scoped to the container's own network namespace and exposes
# nothing by itself (container/entrypoint.sh says so at the launch line). The
# publish flag in _container_run_args is the only thing that decides what the
# network can reach.
BIND_ADDR="${BIND_ADDR:-}"

# (pip network resilience used to be exported here. It never reached anything
# after the container cut — no host-side pip exists, and docker forwards
# neither build nor run environment — so it lives in container/Dockerfile now,
# where the pip calls actually are.)

# Optional patch list: one entry per line, applied on top of fresh upstream
# master onto a local 'spark-patched' branch on every install/update.
#   pr:9876                          # a ComfyUI GitHub pull request
#   branch:some-upstream-branch      # a branch on origin
#   remote:https://github.com/u/ComfyUI.git their-branch   # a fork's branch
# Lines starting with # and blank lines are ignored.
PATCH_LIST="${PATCH_LIST:-$BASE_DIR/comfyui-patches.list}"

# Comfy Registry nodes installed on every container start. The run-time
# counterpart to the patch list above: patches are a build input baked into
# the image, custom nodes live in the bind-mounted custom_nodes dir and so
# can only be reconciled at launch. Mounted read-only into the container and
# read by the entrypoint, which shells out to Manager's own cm-cli.
#   some-node-id                       # latest release
#   some-node-id@1.2.3                 # pinned version
#   https://github.com/u/repo.git      # direct clone
# Lines starting with # and blank lines are ignored.
NODES_LIST="${NODES_LIST:-$BASE_DIR/comfyui-nodes.list}"

# Recipes: everything a workflow needs to run, as data. Unlike the two lists
# above these are TRACKED in the repo, because a recipe is meant to be shared:
# it is the executable form of "here is how I got this workflow working".
RECIPES_DIR="${RECIPES_DIR:-$BASE_DIR/recipes}"

# GB10 mods live in mods/<name>/run.sh and are applied through a small
# contract (see mods/README.md). They run inside the image: build-time ones
# in container/build-mods.sh, launch-time ones from container/entrypoint.sh.
# There is no host-side mod pass and no off switch; a mod that does not
# apply fails the image build loudly.
MODS_DIR="${MODS_DIR:-$BASE_DIR/mods}"

# Container runtime: image and container name, both overridable.
CONTAINER_IMAGE="${CONTAINER_IMAGE:-spark-comfyui}"
CONTAINER_NAME="${CONTAINER_NAME:-spark-comfyui}"
# /dev/shm ceiling inside the container. Docker's own default is 64 MB, which
# is far too small for torch; this used to be 1g. The DGX Spark guidance is
# 16g, to stop bus errors on the large tensor transfers the unified fabric
# makes routine. Raising it is close to free: /dev/shm is a tmpfs, so this
# caps what MAY be used, and unused capacity costs no memory at all. The
# ceiling is real though — swap is off by design (see 'tune'), so anything
# that actually fills 16 GB of shm spends it out of the unified pool.
SHM_SIZE="${SHM_SIZE:-16g}"
# BuildKit cache retention. Each ComfyUI commit bump writes a fresh set of
# ~11 GB layers into the build cache and nothing on the docker driver ever
# collects them (field-found 2026-08-02: 96 GB reclaimable, all of it last
# used within 6 days). 'update' trims after every build.
#
# Two limits, applied as two separate passes. Age bounds staleness when
# rebuilds are rare, but it reclaims nothing at a daily cadence: 'until'
# filters on LAST USED, and a near-daily rebuild keeps re-using every layer
# (measured 2026-08-02: a 7-day pass over a 96 GB cache freed 0 B). The size
# ceiling is therefore the limit that actually does the work. Eviction is
# least-recently-used and the costliest stages (the torch download and the
# SageAttention compile) are re-used by every build, so the ceiling reaches
# them last, not first. Either limit set to 0 disables that pass.
CACHE_KEEP_DAYS="${CACHE_KEEP_DAYS:-7}"
CACHE_MAX_GB="${CACHE_MAX_GB:-40}"
# Container-only layout: all user content under one
# data/ directory, mount overrides in spark-mounts.conf next to the script.
# A DATA_DIR that is SET (environment or spark-comfyui.env) is existing
# content, typically another install's data/ shared on purpose, and is
# treated as precious: it must already exist, and neither it nor anything in
# it is ever created. A typo or an unmounted disk then fails loudly instead
# of growing an empty skeleton the containers would happily run on.
DATA_DIR_GIVEN="${DATA_DIR:+1}"
DATA_DIR="${DATA_DIR:-$BASE_DIR/data}"
MOUNTS_CONF="${MOUNTS_CONF:-$BASE_DIR/spark-mounts.conf}"

# Clustering with dgx-monarch (https://github.com/Deen-Media/dgx-monarch).
# The FILE is the switch: with no spark-cluster.toml every command behaves
# exactly as a stand-alone install always has (image target 'runtime', bridge
# network, port publish). With it, the image gains the 'cluster' stage and the
# containers run on the host network so Monarch and NCCL can reach the fabric.
# SPARK_CLUSTER=0 forces stand-alone even with the file present. The file IS
# dgx-monarch's cluster.toml, mounted read-only where dgxm looks for it;
# 'cluster init' seeds a container-mode template.
CLUSTER_CONF="${CLUSTER_CONF:-$BASE_DIR/spark-cluster.toml}"
# --- The validated stack ------------------------------------------------------
# What every Spark of this cluster builds and runs unless spark-comfyui.env (or
# the environment) says otherwise: the exact sources the dgx-monarch patches in
# container/ were written against and the cluster's renders were verified on
# (latent hashes, cross-rank identity, the Continuity overlay). Set
# COMFY_REF=master, MONARCH_REF=main or CONTINUITY_REF= (empty) to follow
# upstream instead; the build then fails loudly if a patch no longer applies.
: "${COMFY_REF=v0.43.0}"
: "${CONTINUITY_REF=00a9a8fe699232704b65d835ebaf80111c27fb99}"
: "${MONARCH_REF=14d7e902ecc21f8b7c4d42f59e76323b008de507}"
# Full-precision VAE: the validated renders decode with it.
export SPARK_BF16_VAE="${SPARK_BF16_VAE-0}"

# Which dgx-monarch to bake in. Empty means the newest vX.Y.Z release tag,
# resolved at every build like ComfyUI master is, so 'update' moves it and
# :previous / keep-* snapshot it. Any ref works (MONARCH_REF=main follows the
# branch head). Resolved to a commit before the build, never passed as a
# branch name, so the build cache key is the exact source.
MONARCH_REPO="${MONARCH_REPO:-https://github.com/Deen-Media/dgx-monarch.git}"
MONARCH_REF="${MONARCH_REF:-}"
# Which ComfyUI to build: empty follows upstream master (resolved at every
# build, so 'update' moves it); COMFY_REF pins a full commit sha, a tag or a
# branch. Same resolution as MONARCH_REF.
COMFY_REF="${COMFY_REF:-}"
# Which Continuity every container holds, as a commit, tag or branch of
# roadmaus/ComfyUI-Continuity. The pack lives in custom_nodes, not in the
# image, so the entrypoint moves its existing git checkout there on each start
# (never clones, never touches a checkout with local edits). Empty: left as is.
CONTINUITY_REF="${CONTINUITY_REF:-}"
# The worker container on this Spark. Named after the driver container so an
# alternate CONTAINER_NAME (a test install) gets an alternate worker too.
WORKER_NAME="${WORKER_NAME:-${CONTAINER_NAME:-spark-comfyui}-worker}"
# This script's path on the OTHER Sparks, for 'cluster push' to restart their
# workers over ssh. Default: the same path as here.
SPARK_REMOTE_SCRIPT="${SPARK_REMOTE_SCRIPT:-}"
# cluster.toml's 'python'. dgx-monarch runs its per-host probes with that one
# path on every host: inside the driver container it is a symlink baked into
# the image, on the host it is a shim into the worker container that
# 'cluster worker' installs. '~' is expanded by dgx-monarch, per side. Named
# after the fork, so the host side never lands in a path the stock install
# could own.
readonly MONARCH_PY_REL=".local/share/spark-comfyui-cluster/python"
# The ssh identity the DRIVER container uses for dgx-monarch's per-host
# probes, mounted read-only as its ~/.ssh. A dedicated directory and not your
# ~/.ssh on purpose: custom nodes run in that same container, and the
# confinement promise is that they cannot read your keys. 'cluster init'
# creates it with a fresh cluster-only key and a copy of your known_hosts.
# Per instance, like every other host-side name.
CLUSTER_SSH_DIR="${CLUSTER_SSH_DIR:-$HOME/.ssh/$CONTAINER_NAME}"
# dgx-monarch's host-side state (actor ledger, generation marker, memos),
# shared by this instance's driver and worker containers only. The containers
# see it at dgx-monarch's own fixed paths.
CLUSTER_STATE_DIR="${CLUSTER_STATE_DIR:-$HOME/.local/state/$CONTAINER_NAME}"
# The boot-time tuning unit. The default install keeps its historical name;
# any other instance gets its own, so persisting or reverting from one never
# rewrites or removes the other's unit.
if [[ "$CONTAINER_NAME" == spark-comfyui ]]; then
  TUNE_UNIT=comfyui-tune.service
else
  TUNE_UNIT="$CONTAINER_NAME-tune.service"
fi

# User content inside the ComfyUI tree: what reset holds aside while it
# wipes and reinstalls everything else. backup/restore cover the same set
# (each entry with its own rules, so they don't loop over this list).
readonly USER_CONTENT=(models user input output custom_nodes extra_model_paths.yaml)

log()  { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[warn] %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31m[error] %s\033[0m\n' "$*" >&2; exit 1; }
ok()   { printf '  \033[1;32m[PASS]\033[0m %s\n' "$*"; PASS=$((PASS+1)); }
bad()  { printf '  \033[1;31m[FAIL]\033[0m %s\n' "$*"; FAIL=$((FAIL+1)); }
info() { printf '  \033[1;36m[info]\033[0m %s\n' "$*"; }
hdr()  { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }

# ASCII banner (figlet 'slant', 76 cols) — printed once by the dispatch on
# every invocation except --version, which stays a bare parseable line.
banner() {
  printf '\033[1;32m'
  cat <<'ART'
                          __                              ____            _
   _________  ____ ______/ /__      _________  ____ ___  / __/_  ____  __(_)
  / ___/ __ \/ __ `/ ___/ //_/_____/ ___/ __ \/ __ `__ \/ /_/ / / / / / / /
 (__  ) /_/ / /_/ / /  / ,< /_____/ /__/ /_/ / / / / / / __/ /_/ / /_/ / /
/____/ .___/\__,_/_/  /_/|_|      \___/\____/_/ /_/ /_/_/  \__, /\__,_/_/
    /_/                                                   /____/
ART
  printf '\033[0m  \033[1mv%s\033[0m — ComfyUI on the NVIDIA DGX Spark (GB10 Grace Blackwell)\n' "$VERSION"
}

usage() { awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "$0"; }

# This script sources nothing from mods/ or container/, by design as of
# 2026-08-08. It used to source mods/_lib/mod_common.sh, but its only real
# use of that library was sage_fallback_counts (below), a grep over a log
# file. Everything else in there needs the venv's python with torch,
# sageattention and onnxruntime importable, none of which exists on the host,
# so the host could never have called any of it. Those live in
# container/gb10.sh now and are sourced inside the image.
#
# Count per-call SageAttention runtime fallbacks in a ComfyUI log. ComfyUI
# catches SageAttention exceptions per call and silently uses PyTorch
# attention instead (comfy/ldm/modules/attention.py), so the launch-time
# kernel gate cannot see these. Prints "<total> <benign>", where benign =
# 'Unsupported head_dim' cases (a model-architecture limit, not a fault);
# total > benign means something real is broken (e.g. Triton's JIT shim
# failing), up to ~18x slower sampling. Both greps end '|| true': grep exits
# 1 when it matches nothing, which under 'set -euo pipefail' would take
# doctor down on a perfectly healthy log.
sage_fallback_counts() {
  local log="$1" total benign
  total="$(grep -c 'Error running sage attention' "$log" 2>/dev/null || true)"
  benign="$(grep -c 'Error running sage attention.*Unsupported head_dim' "$log" 2>/dev/null || true)"
  echo "${total:-0} ${benign:-0}"
}

# Seed a self-documenting patch-list template (all comments = empty list).
# The container build COPYs this file into the image and merges its entries
# there (container/build-patches.sh).
seed_patch_list() {
  [[ -f "$PATCH_LIST" ]] && return 0
  cat > "$PATCH_LIST" <<'TPL'
# comfyui-patches.list — PRs/branches merged on top of upstream master on
# every install/update (rebuilt fresh each time on the 'spark-patched'
# branch; master stays pristine). Formats:
#   pr:12345
#   branch:some-origin-branch
#   remote:https://github.com/user/ComfyUI.git their-branch
#
# As of 2026-07: the big Spark PRs (async offload #10953/#11069/#11171/#13221,
# audio VAE #13486) are MERGED upstream — tracking master needs no patches.
#
# Optional experiment — UMA mmap loading + LoRA memory-doubling fix (fork,
# unreviewed; features are opt-in via: run --fast-mmap-load --cuda-uma):
# remote:https://github.com/stardust7700/ComfyUI.git master
TPL
  echo "Seeded patch-list template: $PATCH_LIST (empty — all comments)"
}

# Seed the node list. Unlike the patch-list template this one ships a LIVE
# entry, so a fresh install pulls one third-party node from the registry.
# That is a deliberate default (README security notes say so); commenting the
# line out is all it takes to opt back out.
seed_nodes_list() {
  [[ -f "$NODES_LIST" ]] && return 0
  cat > "$NODES_LIST" <<'TPL'
# comfyui-nodes.list — Comfy Registry nodes installed on every container
# start, one per line, in order. Formats:
#   some-node-id                       latest release
#   some-node-id@1.2.3                 pinned version
#   some-node-id@nightly               git HEAD
#   https://github.com/user/repo.git   direct clone
#
# Already-installed nodes are skipped, so a start with nothing to do costs
# nothing. Removing a line stops future installs; it does NOT uninstall a
# node that is already there.
#
# Browse ids at https://registry.comfy.org.

comfyui-workflow-models-downloader
TPL
  echo "Seeded node list: $NODES_LIST (1 entry: comfyui-workflow-models-downloader)"
}


install_self() {
  # The script anchors all paths to its own location (BASE_DIR), so wherever
  # it lives IS the install root — no need to copy it elsewhere. Just make
  # sure it stays executable, since a clone that lost the mode bit would
  # break every later invocation, including self-update's re-exec.
  chmod +x "$SELF" 2>/dev/null || true
}

# Self-update: pull the spark-comfyui repo itself (script + mods) before
# updating anything else, so updater fixes and new mods take effect in this
# very run. Acts ONLY when all of these hold: BASE_DIR is a git clone with
# an upstream branch, the remote is strictly ahead (fast-forwardable), and
# the user hasn't diverged (local commits) — otherwise it warns or silently
# skips and the update continues on the current version. After a successful
# pull it re-execs the fresh script exactly once (SPARK_SELF_UPDATED guard):
# bash reads scripts incrementally, so the running copy must never continue
# executing from a file that just changed underneath it.
# Opt out entirely with SPARK_SELF_UPDATE=0.
self_update() {
  [[ "${SPARK_SELF_UPDATE:-1}" == "1" ]] || return 0
  [[ -z "${SPARK_SELF_UPDATED:-}" ]] || return 0   # already updated this run
  [[ -d "$BASE_DIR/.git" ]] || return 0            # not installed via git clone
  local local_rev upstream_rev
  if ! timeout 30 git -C "$BASE_DIR" fetch -q origin 2>/dev/null; then
    warn "self-update: could not reach the spark-comfyui repo (offline?) —
continuing with the current version"
    return 0
  fi
  local_rev="$(git -C "$BASE_DIR" rev-parse HEAD 2>/dev/null)" || return 0
  upstream_rev="$(git -C "$BASE_DIR" rev-parse '@{u}' 2>/dev/null)" || return 0
  [[ "$local_rev" == "$upstream_rev" ]] && return 0  # already current
  if ! git -C "$BASE_DIR" merge-base --is-ancestor "$local_rev" "$upstream_rev"; then
    warn "spark-comfyui's own repo has local commits that diverge from upstream —
not self-updating. Reconcile manually: git -C $BASE_DIR pull"
    return 0
  fi
  log "Updating spark-comfyui itself: ${local_rev:0:8} -> ${upstream_rev:0:8}"
  if git -C "$BASE_DIR" merge -q --ff-only "$upstream_rev" 2>/dev/null; then
    echo "Re-running update with the new version..."
    SPARK_SELF_UPDATED=1 exec "$SELF" update "$@"
  else
    warn "self-update could not fast-forward (uncommitted local edits in
$BASE_DIR?) — continuing with the current version. To update manually:
  git -C $BASE_DIR pull"
  fi
  return 0
}

# =============================================================================
#  tune — system-level stability & performance (field-validated on GB10)
# =============================================================================
# The inverse of cmd_tune, step for step, ordered by risk rather than by
# mirroring: the persisted unit goes FIRST so that a failure anywhere below
# leaves a box that at least stops re-applying the tuning on next boot, and
# swap goes LAST because re-enabling it is the one step that puts the freeze
# risk back, so its warning should be the last thing on screen. Same
# skip-if-already-in-the-target-state rule as tune, so a second --revert asks
# for no password it does not need.
_tune_revert() {
  # Tuning is host-wide, shared by every install on this Spark, and the
  # unit name is the same for all of them.
  local others
  others="$(_other_instances)"
  [[ -z "$others" || "${SPARK_TUNE_SHARED:-0}" == 1 ]] \
    || die "another install shares this Spark's tuning ($others); revert it from there, or SPARK_TUNE_SHARED=1 to do it from here"
  log "Reverting DGX Spark system tuning"

  # 1) The persisted unit, if --persist ever wrote one.
  local unit="/etc/systemd/system/$TUNE_UNIT"
  if [[ -f "$unit" ]]; then
    sudo systemctl disable --now "$TUNE_UNIT" >/dev/null 2>&1 || true
    sudo rm -f "$unit"
    sudo systemctl daemon-reload
    echo "  $TUNE_UNIT removed (tuning no longer re-applies at boot)"
  else
    echo "  no persisted tuning unit"
  fi

  # 2) GPU clocks. NOTHING reports an -lgc lock range: the clocks_event_reasons
  #    fields cover the applications-clocks lever and the power cap, not this
  #    one, and GB10 reports N/A for most of the clock block anyway. So this
  #    resets unconditionally instead of pretending to detect. -rgc on a GPU
  #    that was never locked is a no-op, which is what makes that honest.
  if sudo nvidia-smi -rgc >/dev/null 2>&1; then
    echo "  GPU clocks unlocked (reset to the driver default)"
  else
    warn "could not reset GPU clocks — 'sudo nvidia-smi -rgc' failed"
  fi

  # 3) Persistence mode. This one IS queryable, so it skips cleanly.
  if [[ "$(nvidia-smi --query-gpu=persistence_mode --format=csv,noheader 2>/dev/null)" == "Enabled" ]]; then
    sudo nvidia-smi -pm 0 >/dev/null && echo "  persistence mode: off"
  else
    echo "  persistence mode: already off"
  fi

  # 4) Swappiness. tune appends one fixed line, so deleting that exact line is
  #    a complete undo of the file. The live value it displaced was never
  #    recorded anywhere, so this restores the kernel default rather than
  #    inventing a number the box may never have had.
  if grep -q '^vm\.swappiness=10$' /etc/sysctl.conf 2>/dev/null; then
    sudo sed -i '/^vm\.swappiness=10$/d' /etc/sysctl.conf
    echo "  vm.swappiness=10 removed from /etc/sysctl.conf"
    # The live value is reset only because OUR line was there. Without that
    # proof a swappiness of 10 is somebody else's setting — a drop-in under
    # /etc/sysctl.d, a distro default — and overwriting it would be this
    # command reaching past what it put there.
    if [[ "$(sysctl -n vm.swappiness 2>/dev/null)" == "10" ]]; then
      sudo sysctl -w vm.swappiness=60 >/dev/null
      echo "  vm.swappiness=60 (the kernel default)"
    fi
  else
    echo "  no vm.swappiness line of ours in /etc/sysctl.conf"
  fi

  # 5) Swap. 'swapoff -a' never touched /etc/fstab, so 'swapon -a' restores
  #    exactly what the box shipped with. A box with no swap entry has nothing
  #    to restore, and that is a fact to report, not a failure.
  local swap_back=0
  if [[ -n "$(swapon --noheadings 2>/dev/null)" ]]; then
    echo "  swap already enabled"; swap_back=1
  else
    sudo swapon -a 2>/dev/null || true
    if [[ -n "$(swapon --noheadings 2>/dev/null)" ]]; then
      echo "  swap re-enabled from /etc/fstab"; swap_back=1
    else
      echo "  no swap entry in /etc/fstab — nothing to re-enable"
    fi
  fi
  # Only warn when swap is actually back on: on a box that has none, saying
  # so would be a false alarm about a state that does not exist.
  (( swap_back )) && warn "swap is on again. On unified memory a workload that
approaches the limit thrashes instead of getting a clean OOM kill, and the box
can freeze with no logs — re-run '$0 tune' before the next heavy generation."
  return 0
}

cmd_tune() {
  local clock_cap="" persist=0 revert=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --clock-cap) clock_cap="${2:?--clock-cap needs a MHz value, e.g. 2100}"; shift 2 ;;
      --persist)   persist=1; shift ;;
      --revert)    revert=1; shift ;;
      *) die "Unknown tune option: $1 (use --clock-cap MHZ, --persist or --revert)" ;;
    esac
  done
  if (( revert )); then
    [[ -z "$clock_cap" && "$persist" -eq 0 ]] \
      || die "--revert undoes the tuning, so it cannot be combined with
--clock-cap or --persist — run it on its own"
    _tune_revert
    return 0
  fi
  # Validate up front: a bad value would otherwise die mid-run on nvidia-smi's
  # error, skipping the remaining tune steps. 300 is the -lgc floor used below.
  if [[ -n "$clock_cap" ]]; then
    [[ "$clock_cap" =~ ^[0-9]+$ ]] && (( clock_cap >= 300 && clock_cap <= 4000 )) \
      || die "--clock-cap needs a MHz value between 300 and 4000, e.g. 2100 (got: $clock_cap)"
  fi

  log "Applying DGX Spark system tuning"

  # 1) Swap off. On unified memory, approaching the limit doesn't OOM-kill
  #    cleanly — it thrashes swap, saturates the bus and silently freezes
  #    the whole box. No swap = clean OOM kill instead. Each sudo step below
  #    is skipped if the system's already in the target state, so re-running
  #    tune (e.g. after a reboot without --persist) doesn't ask for a
  #    password it doesn't need.
  if [[ -n "$(swapon --noheadings 2>/dev/null)" ]]; then
    sudo swapoff -a
    echo "  swap disabled"
  else
    echo "  swap already disabled"
  fi
  if [[ "$(sysctl -n vm.swappiness 2>/dev/null)" != "10" ]]; then
    sudo sysctl -w vm.swappiness=10 >/dev/null
  fi
  if grep -q '^vm.swappiness=10' /etc/sysctl.conf 2>/dev/null; then
    echo "  vm.swappiness=10 (already set in /etc/sysctl.conf)"
  else
    echo 'vm.swappiness=10' | sudo tee -a /etc/sysctl.conf >/dev/null
    echo "  vm.swappiness=10 (written to /etc/sysctl.conf — survives reboot on its own)"
  fi

  # 2) Driver persistence mode: avoids re-init latency between runs.
  if [[ "$(nvidia-smi --query-gpu=persistence_mode --format=csv,noheader 2>/dev/null)" == "Enabled" ]]; then
    echo "  persistence mode: already on"
  else
    sudo nvidia-smi -pm 1 >/dev/null && echo "  persistence mode: on"
  fi

  # 3) Optional clock cap. GB10 idles ~14W and spikes to ~85W instantly when
  #    denoising starts; on some units that trips overcurrent protection ->
  #    instant hard reboot with NO logs. Capping to ~2100 MHz holds ~50W and
  #    eliminated the crashes in community testing (power limit via
  #    'nvidia-smi -pl' is N/A on GB10, so clocks are the only lever).
  if [[ -n "$clock_cap" ]]; then
    sudo nvidia-smi -lgc 300,"$clock_cap" \
      && echo "  GPU clocks locked to 300-${clock_cap} MHz"
  else
    echo "  (no clock cap requested — if you get silent hard reboots under"
    echo "   heavy video generation, re-run: $0 tune --clock-cap 2100)"
  fi

  # 4) Optionally persist across reboots (swapoff and -lgc do not survive).
  if [[ "$persist" -eq 1 ]]; then
    local unit="/etc/systemd/system/$TUNE_UNIT" lgc_line=""
    if [[ -n "$clock_cap" ]]; then
      lgc_line="ExecStart=/usr/bin/nvidia-smi -lgc 300,$clock_cap"
    elif [[ -f "$unit" ]]; then
      # Rewriting the unit without --clock-cap must not silently drop a
      # previously persisted cap: losing it re-exposes the overcurrent
      # hard-reboot the cap exists to prevent. Carry the old line over.
      lgc_line="$(grep -m1 '^ExecStart=.*nvidia-smi -lgc' "$unit" 2>/dev/null || true)"
      [[ -n "$lgc_line" ]] \
        && echo "  keeping previously persisted clock cap (${lgc_line##*-lgc })"
    fi
    sudo tee "$unit" >/dev/null <<UNIT
[Unit]
Description=DGX Spark tuning for ComfyUI (swap off, persistence mode, clocks)
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/usr/sbin/swapoff -a
ExecStart=/usr/bin/nvidia-smi -pm 1
$lgc_line

[Install]
WantedBy=multi-user.target
UNIT
    sudo systemctl daemon-reload
    sudo systemctl enable "$TUNE_UNIT" >/dev/null
    echo "  tuning persisted across reboots ($TUNE_UNIT)"
  else
    warn "the swap-off and clock-cap settings do NOT survive a reboot on their
own (vm.swappiness above already does) — add --persist to make all of it permanent"
  fi
}

# =============================================================================
#  status — one-page health overview
# =============================================================================
# One row of the --watch dashboard: label, current value+unit with a trend
# arrow, a sparkline of the sample window, and the window's min–max and mean.
# The series is a space-joined list of numbers in which "-" marks a missed
# sample. When warn/crit thresholds are given (absolute values, "" = off),
# every glyph — and the current reading — is heat-colored green/yellow/red by
# its own value; unthresholded rows render in a single accent color. Colors
# wrap the *padded* value text so escape bytes never skew the column widths.
# The bar glyphs are split into an array (not indexed with substr) so this
# renders identically under gawk (char-based substr) and mawk (byte-based).
_watch_row() {
  awk -v label="$1" -v cur="$2" -v unit="$3" -v s="$4" \
      -v warn="${5:-}" -v crit="${6:-}" -v extra="${7:-}" '
  function heat(x) {
    if (warn == "") return "\033[36m"
    if (crit != "" && x + 0 >= crit + 0) return "\033[31m"
    if (x + 0 >= warn + 0) return "\033[33m"
    return "\033[32m"
  }
  # Rows with thresholds keep hue as the health signal, untouched. Rows
  # without one have no honest "bad" value, so they ramp BRIGHTNESS with the
  # sample position in the window instead: magnitude reads at a glance and
  # hue still means only one thing.
  function glyphcol(x, lvl) {
    if (warn != "") return heat(x)
    # Dead-band, same idea as the trend arrow: the ramp is normalised to the
    # window min/max, which has no notion of whether that span means
    # anything. Without this a 0.9% wobble strobes dim-to-bright exactly like
    # a full-scale sweep, and at --watch 1 it flickers every second.
    if (flatish) return "\033[36m"
    if (lvl >= 6) return "\033[1;36m"
    if (lvl >= 3) return "\033[36m"
    return "\033[2;36m"
  }
  BEGIN {
    split("▁ ▂ ▃ ▄ ▅ ▆ ▇ █", bar, " ")
    d = "\033[2m"; b = "\033[1m"; r = "\033[0m"
    n = split(s, v, " "); lo = 1e30; hi = -1e30; sum = 0; cnt = 0
    prev = ""; last = ""
    for (i = 1; i <= n; i++) if (v[i] != "-") {
      x = v[i] + 0
      if (x < lo) lo = x
      if (x > hi) hi = x
      sum += x; cnt++
      prev = last; last = x
    }
    # span worth colouring? mean of 0 only happens when every sample is 0,
    # which hi > lo already excludes below.
    avg = (cnt > 0) ? sum / cnt : 0
    ref = (avg < 0) ? -avg : avg
    flatish = (hi > lo && ref > 0 && (hi - lo) / ref < 0.05)
    out = ""; pc = ""
    for (i = 1; i <= n; i++) {
      if (v[i] == "-") { out = out " "; continue }
      x = v[i] + 0
      # A metric that never moved draws a flat rule rather than a mid-height
      # bar, so "steady" and "mid-range" stop looking identical.
      if (hi > lo) { lvl = int((x - lo) / (hi - lo) * 7 + 0.5); g = bar[lvl + 1] }
      else { lvl = 4; g = "─" }
      c = glyphcol(x, lvl)
      if (c != pc) { out = out c; pc = c }
      out = out g
    }
    if (pc != "") out = out r
    # Trend arrow: last sample vs the one before, dead-banded to 5% of the
    # window span so steady-state noise does not flicker.
    arrow = " "
    if (prev != "" && hi > lo) {
      if (last - prev > (hi - lo) * 0.05) arrow = "↗"
      else if (prev - last > (hi - lo) * 0.05) arrow = "↘"
    }
    if (cur == "-") { curtxt = sprintf("%9s", "·"); curcol = d }
    else { curtxt = sprintf("%9s", cur unit); curcol = b heat(cur) }
    stats = ""
    if (cnt > 0) stats = sprintf("%.4g–%.4g ~%.4g", lo, hi, sum / cnt)
    if (extra != "") stats = stats " " extra
    acol = (cur == "-") ? d : heat(cur)
    printf "  %-8s%s%s%s %s%s%s %s  %s%s%s", \
      label, curcol, curtxt, r, acol, arrow, r, out, d, stats, r
  }'
}

# Row-visibility tests for the sample series (passed as "${h_x[@]}"; "$*"
# joins to a scalar first — ${arr[*]//pat/} substitutes per-element and
# re-adds the joining spaces, so it can never yield an empty string).
# _series_nonzero: any real nonzero sample. _series_any: any sample at all.
_series_nonzero() { local j="$*"; [[ -n "${j//[ .0-]/}" ]]; }
_series_any()     { local j="$*"; [[ -n "${j//[ -]/}" ]]; }

# A dim "─ NAME ────…" section rule, sized to the dashboard width.
# (sed, not tr: tr is byte-oriented and would shred the multibyte ─ glyph.)
_watch_hdr() {
  local name="$1" width="$2" fill n
  n=$(( width - ${#name} - 5 )); (( n < 1 )) && n=1
  fill="$(printf '%*s' "$n" '' | sed 's/ /─/g')"
  printf '  \033[2m─ %s %s\033[0m' "$name" "$fill"
}

# Generation telemetry, straight from a running ComfyUI's own HTTP API
# (all stock endpoints — /history, /queue, /internal/logs/raw):
#   - duration of the newest *finished* prompt (an errored one says so),
#     elapsed time of any in-flight one (in-flight = execution_start with no
#     terminal message yet, or a non-empty running queue)
#   - that prompt's node-cache hit rate: nodes listed in its
#     execution_cached message vs the prompt's total node count — high means
#     repeat submissions properly reuse static inputs (prompt embeds, VAE…)
#   - live sampling speed: the newest tqdm "N.NNit/s" (or s/it, inverted) in
#     the server's terminal ring buffer, only while a prompt is in flight
#   - queue depth + the running/pending prompt ids (the watch loop timestamps
#     ids on first sight to measure true submission→saved latency)
# Prints nine tab-separated fields:
#   <last gen s|-> <in-flight s|-> <ok|err|cancel|-> <finished HH:MM:SS|->
#   <finished id|-> <cache hit %|-> <queue depth|-> <it/s|-> <qids csv|(empty)>
_watch_comfy() {
  python3 -c '
import json, re, sys, time, urllib.request
port = sys.argv[1]
def get(path):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%s%s" % (port, path), timeout=1) as r:
            return json.loads(r.read())
    except Exception:
        return None
TERMINAL = ("execution_success", "execution_error", "execution_interrupted")
hist = get("/history?max_items=8") or {}
last = None
run_start = None
for hid, item in hist.items():
    ts = {}
    cached = None
    for name, payload in item.get("status", {}).get("messages", []):
        if isinstance(payload, dict):
            if "timestamp" in payload:
                ts[name] = payload["timestamp"]
            if name == "execution_cached":
                cached = payload.get("nodes")
    start = ts.get("execution_start")
    if start is None:
        continue
    ends = [ts[k] for k in TERMINAL if k in ts]
    if ends:
        if last is None or max(ends) > last[1]:
            try:
                total = len(item["prompt"][2])
            except Exception:
                total = 0
            pct = 100.0 * len(cached) / total if cached is not None and total else None
            # ComfyUI reports status_str "error" for a cancellation too, so
            # read the terminal message instead: a run the user stopped is
            # not a failure and must not raise an alarm on the dashboard.
            if "execution_success" in ts:
                state = "ok"
            elif "execution_interrupted" in ts:
                state = "cancel"
            else:
                state = "err"
            last = (start, max(ends), state, hid, pct)
    elif run_start is None or start > run_start:
        run_start = start
q = get("/queue") or {}
run = [x[1] for x in q.get("queue_running", []) if isinstance(x, list) and len(x) > 1]
pend = [x[1] for x in q.get("queue_pending", []) if isinstance(x, list) and len(x) > 1]
depth = len(run) + len(pend) if q else "-"
gen = act = flag = fin = fid = cache = its = "-"
if last:
    gen = "%.1f" % ((last[1] - last[0]) / 1000.0)
    flag = last[2]
    fin = time.strftime("%H:%M:%S", time.localtime(last[1] / 1000.0))
    fid = last[3]
    if last[4] is not None:
        cache = "%.0f" % last[4]
if run_start is not None:
    act = "%.0f" % (time.time() - run_start / 1000.0)
elif run:
    act = "0"
if act != "-":
    logs = get("/internal/logs/raw") or {}
    txt = "".join(e.get("m", "") for e in logs.get("entries", [])[-60:])
    hits = re.findall(r"([0-9.]+)\s*(it/s|s/it)", txt)
    if hits:
        v, u = hits[-1]
        try:
            its = "%.2f" % (float(v) if u == "it/s" else (1.0 / float(v)))
        except (ValueError, ZeroDivisionError):
            pass
print("\t".join(str(x) for x in (gen, act, flag, fin, fid, cache, depth, its, ",".join(run + pend))))
' "$1" 2>/dev/null
}

# ComfyUI server pids that belong to THIS instance, python first. Container
# processes sit in the host process table, so a bare pgrep also finds every
# other install's container on this Spark (the stock spark-comfyui next to
# this fork, say), and status, monitor and stop must never act on those. Our
# own container is asked by name; with it down, only host processes count:
# anything inside some container's cgroup belongs to someone else.
_own_comfy_pids() {
  local pid
  if command -v docker >/dev/null 2>&1 \
     && [[ -n "$(docker ps -q -f "name=^${CONTAINER_NAME}$" 2>/dev/null)" ]]; then
    docker top "$CONTAINER_NAME" -eo pid,args 2>/dev/null \
      | awk 'NR > 1 && /main\.py --listen/ {print ($2 ~ /python/ ? "0 " : "1 ") $1}' \
      | sort -n | cut -d' ' -f2
    return 0
  fi
  for pid in $(pgrep -f 'main.py --listen' 2>/dev/null); do
    grep -qE 'docker|containerd|libpod' "/proc/$pid/cgroup" 2>/dev/null && continue
    [[ "$(cat "/proc/$pid/comm" 2>/dev/null)" == python* ]] && echo "0 $pid" || echo "1 $pid"
  done | sort -n | cut -d' ' -f2
  return 0
}

# One pid's command line, for flag checks (use-sage-attention).
_pid_args() { tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null || true; }

# Other spark-comfyui installs on this host, by image repository. They share
# the docker builder's BuildKit cache and the host-wide tuning with this one.
_other_instances() {
  docker images --filter label=org.spark-comfyui.comfy-sha --format '{{.Repository}}' 2>/dev/null \
    | grep -vx -e "$CONTAINER_IMAGE" -e '<none>' | sort -u | paste -sd' ' || true
}

cmd_status() {
  # --watch: live dashboard (sparkline timeseries per metric) + an append-only
  # log line per sample. The LOG is the actual point: it survives the silent
  # hard-reboots this exists to diagnose (a power spike as the final sample
  # = overcurrent -> fix with: tune --clock-cap 2100). The dashboard is just
  # the live view of the same samples; when stdout isn't a terminal (redirect,
  # journal), it drops away and plain log lines are emitted instead.
  if [[ "${1:-}" == "--watch" || "${1:-}" == "-w" ]]; then
    local interval=5 logfile="$BASE_DIR/thermal_monitor.log"
    [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] && interval="$2"
    # Rotate once per watch start when the log outgrows 50 MB (an always-on
    # watch appends ~4 MB/day at the 5s default, more at 1s): the previous
    # evidence survives in .1, and the box never fills up from telemetry.
    if [[ -f "$logfile" ]] \
       && (( "$(stat -c %s "$logfile" 2>/dev/null || echo 0)" > 52428800 )); then
      mv -f "$logfile" "$logfile.1"
      echo "rotated: previous $(basename "$logfile") -> $(basename "$logfile").1"
    fi
    local i tick=0 cols win width
    # Sparkline window adapts to the terminal (label+value+stats ≈ 44 cols).
    cols="$(tput cols 2>/dev/null || echo "${COLUMNS:-100}")"
    win=$(( cols - 44 )); (( win < 24 )) && win=24; (( win > 64 )) && win=64
    width=$(( win + 42 ))
    local -a h_temp h_pwr h_clk h_util h_thr h_ram h_swap
    local -a h_cpu h_io h_gen h_its h_lat h_q h_hit
    # Pre-fill the ring buffers so the sparkline width is constant from tick 1.
    for ((i = 0; i < win; i++)); do
      h_temp[i]='-' h_pwr[i]='-' h_clk[i]='-' h_util[i]='-'
      h_thr[i]='-' h_ram[i]='-' h_swap[i]='-' h_cpu[i]='-'
      h_io[i]='-' h_gen[i]='-' h_its[i]='-' h_lat[i]='-' h_q[i]='-' h_hit[i]='-'
    done
    local gpu_csv t p c u pst thr evt evt_val mem_used mem_tot mem_cache
    local swap_used swap_tot cpu_pct load1 io_now io_rate now_ts prev_io='' prev_ts=''
    local prev_idle=0 prev_tot=0 pid rss gen_hdr
    local gself gother state_bad
    local -a lines
    # Session A/B aggregates (see the fin_id accounting in the loop): g_durs
    # holds the duration of every successful gen finished under this watch,
    # in order; the render distills them into the "session:" summary line.
    local g_base='' g_init=0 g_err=0 gsum
    local -a g_durs=() its_hist=()
    local gen_s act_s gen_flag gen_fin gen_extra fin_id cache_hit qdepth its qids qid
    # Submission→saved latency: prompt ids are timestamped when first seen in
    # the queue; when one finishes, latency = now - first-seen. Only covers
    # jobs submitted while the watch is running (resolution = one interval).
    local -A seen=()
    local -a qarr
    local last_lat='-' lat_done=''
    local BLD=$'\033[1m' DIM=$'\033[2m' RED=$'\033[31m' RST=$'\033[0m'
    # Probe once for the extended GPU fields (pstate, clock-event flags).
    # Older drivers that reject them fall back to the minimal set — the
    # P-state tag on the sm-clk row and the throttle row then never render.
    # (utilization.memory was evaluated and dropped: the counter reads a
    # constant 0 on GB10 even at 90W full load.)
    local qgpu="temperature.gpu,power.draw,clocks.sm,utilization.gpu"
    if nvidia-smi --query-gpu="$qgpu,pstate,clocks_event_reasons.active" \
         --format=csv,noheader,nounits >/dev/null 2>&1; then
      qgpu="$qgpu,pstate,clocks_event_reasons.active"
    fi
    local drv; drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
    # Unified-memory heat thresholds: yellow at 85% of the pool, red at 95%.
    local mem_warn mem_crit
    read -r mem_warn mem_crit <<<"$(awk '/^MemTotal:/ {printf "%.0f %.0f", $2*0.85/1048576, $2*0.95/1048576; exit}' /proc/meminfo)"
    local tty=0
    if [[ -t 1 ]]; then tty=1; printf '\033[2J\033[?25l'; trap 'printf "\033[?25h\n"' EXIT
    else log "Logging every ${interval}s to $logfile (Ctrl-C to stop)"; fi
    while true; do
      # ---- sample everything once per tick --------------------------------
      gpu_csv="$(nvidia-smi --query-gpu="$qgpu" \
                   --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')"
      IFS=',' read -r t p c u pst evt <<<"$gpu_csv"
      [[ "${t:-}"   =~ ^[0-9.]+$ ]] || t='-'
      [[ "${p:-}"   =~ ^[0-9.]+$ ]] || p='-'
      [[ "${c:-}"   =~ ^[0-9.]+$ ]] || c='-'
      [[ "${u:-}"   =~ ^[0-9.]+$ ]] || u='-'
      [[ "${pst:-}" =~ ^P[0-9]+$ ]] || pst='-'
      evt_val=0
      [[ "${evt:-}" =~ ^0x[0-9a-fA-F]+$ ]] && evt_val=$(( 16#${evt#0x} )) || evt='-'
      # Serious clock-event flags only. sw-power-cap (0x4) is benign/constant
      # on GB10 even at idle, so it stays in the log's raw EVT hex but never
      # in the dashboard; the slowdown bits are the overcurrent/thermal story.
      state_bad=''
      (( evt_val & 0x08 ))  && state_bad+=' HW-SLOWDOWN'
      (( evt_val & 0x20 ))  && state_bad+=' SW-THERMAL'
      (( evt_val & 0x40 ))  && state_bad+=' HW-THERMAL'
      (( evt_val & 0x80 ))  && state_bad+=' HW-POWER-BRAKE'
      # Count of serious slowdown bits (0 = healthy; any spike is forensic gold)
      thr='-'; [[ "$evt" != '-' ]] && thr="$(wc -w <<<"$state_bad")"
      read -r mem_used mem_tot mem_cache swap_used swap_tot <<<"$(awk '
        /^MemTotal:/ {mt=$2} /^MemAvailable:/ {ma=$2}
        /^Buffers:/ {bu=$2} /^Cached:/ {ca=$2}
        /^SwapTotal:/ {st=$2} /^SwapFree:/ {sf=$2}
        END {printf "%.1f %.0f %.1f %.1f %.0f", (mt-ma)/1048576, mt/1048576, (bu+ca)/1048576, (st-sf)/1048576, st/1048576}
        ' /proc/meminfo)"
      # Whole-box CPU% from the /proc/stat delta (first tick has no delta yet)
      read -r cpu_pct prev_idle prev_tot <<<"$(awk -v pi="$prev_idle" -v pt="$prev_tot" '
        /^cpu / {idle = $5 + $6; tot = 0
                 for (f = 2; f <= NF; f++) tot += $f
                 pct = (pt > 0 && tot > pt) ? 100 * (1 - (idle - pi) / (tot - pt)) : -1
                 printf "%.0f %d %d", pct, idle, tot; exit}' /proc/stat)"
      [[ "$cpu_pct" == "-1" ]] && cpu_pct='-'
      read -r load1 _ </proc/loadavg
      # Disk throughput (MB/s, read+write) over real block devices, from the
      # /proc/diskstats sector-count delta — model loads show up here.
      io_now="$(awk '$3 ~ /^(nvme[0-9]+n[0-9]+|sd[a-z]+)$/ {s += ($6 + $10) * 512}
                     END {printf "%.0f", s}' /proc/diskstats)"
      now_ts="${EPOCHREALTIME/,/.}"   # decimal separator is locale-dependent
      io_rate="$(awk -v a="$prev_io" -v b="$io_now" -v t0="$prev_ts" -v t1="$now_ts" \
        'BEGIN { if (a == "" || t1 - t0 <= 0) { print "-"; exit }
                 printf "%.1f", (b - a) / (t1 - t0) / 1048576 }')"
      prev_io="$io_now"; prev_ts="$now_ts"
      # Prefer the actual python server over wrapper shells whose command
      # line merely contains the launch string (bash -c, script(1), sudo…).
      pid="$(_own_comfy_pids | head -1)"
      rss='-'
      if [[ -n "$pid" ]]; then
        rss="$(awk '/^VmRSS:/ {printf "%.1f", $2/1048576}' "/proc/$pid/status" 2>/dev/null || true)"
        [[ -n "$rss" ]] || rss='-'
        # The attention backend is the classic A/B dimension, so it lives in
        # the section header as run context.
        if [[ "$(_pid_args "$pid")" == *use-sage-attention* ]]
        then gen_hdr="GENERATION · SageAttention"
        else gen_hdr="GENERATION · SDPA"; fi
      else
        gen_hdr="GENERATION · ComfyUI not running"
      fi
      # Who holds the unified pool: ComfyUI's own CUDA allocation vs the sum
      # of every co-resident process (vLLM…) — the latter explains "why is
      # generation suddenly offloading". Log-only since 2026.07.15.1 (CGPU/
      # OGPU fields); no dashboard row.
      gself='-' gother='-'
      IFS=$'\t' read -r gself gother <<<"$(nvidia-smi \
        --query-compute-apps=pid,used_memory \
        --format=csv,noheader,nounits 2>/dev/null | awk -F', *' -v comfy="${pid:-x}" '
          { gb = $2 / 1024
            if ($1 == comfy) self += gb; else other += gb }
          END { printf "%.1f\t%.1f", self, other }')"
      [[ -n "$gself" ]]  || gself='-'
      [[ -n "$gother" ]] || gother='-'
      # No pid -> "ComfyUI's own allocation" is not a number, it's a non-fact
      # (the awk above still prints 0.0 with zero compute apps resident).
      [[ -n "$pid" ]] || gself='-'
      # Generation telemetry from ComfyUI's own API (see _watch_comfy). A gen
      # in flight at the moment of a silent reboot is the smoking gun the log
      # exists for, so the numbers go into the evidence line too.
      gen_s='-' act_s='-' gen_flag='-' gen_fin='-' fin_id='-' cache_hit='-' qdepth='-' its='-' qids=''
      [[ -n "$pid" ]] && IFS=$'\t' read -r gen_s act_s gen_flag gen_fin fin_id cache_hit qdepth its qids \
        <<<"$(_watch_comfy "$PORT")"
      [[ -n "$gen_s" ]]     || gen_s='-'
      [[ -n "$act_s" ]]     || act_s='-'
      [[ -n "$gen_flag" ]]  || gen_flag='-'
      [[ -n "$gen_fin" ]]   || gen_fin='-'
      [[ -n "$fin_id" ]]    || fin_id='-'
      [[ -n "$cache_hit" ]] || cache_hit='-'
      [[ -n "$qdepth" ]]    || qdepth='-'
      [[ -n "$its" ]]       || its='-'
      gen_extra=''
      [[ "$gen_fin" != '-' ]]    && gen_extra="at $gen_fin"
      [[ "$gen_flag" == 'err' ]]    && gen_extra+=" ${RED}ERROR${RST}"
      [[ "$gen_flag" == 'cancel' ]] && gen_extra+=" ${DIM}CANCELLED${RST}"
      [[ "$act_s" != '-' ]]      && gen_extra+="${gen_extra:+ · }now ${act_s}s…"
      # Session A/B aggregates: every gen that *finishes while the watch is
      # running* is recorded exactly once — whatever fin_id says on the first
      # tick is only a baseline, so history predating this watch never skews
      # a bench run. One watch session per A/B condition = one summary line.
      if (( ! g_init )); then
        g_base="$fin_id"; g_init=1
      elif [[ "$fin_id" != '-' && "$fin_id" != "$g_base" ]]; then
        g_base="$fin_id"
        if [[ "$gen_flag" == 'err' ]]; then (( g_err++ )) || true
        elif [[ "$gen_flag" == 'cancel' ]]; then :   # stopped by hand: not a
          # failure, and its duration is meaningless, so it skews neither stat
        elif [[ "$gen_s" != '-' ]]; then g_durs+=("$gen_s"); fi
      fi
      [[ "$its" != '-' ]] && its_hist+=("$its")
      # Latency check MUST run before the populate/prune below: on the very
      # tick a gen finishes the queue is already empty and idle, and pruning
      # first would wipe the finished id's first-seen timestamp.
      if [[ "$fin_id" != '-' && "$fin_id" != "$lat_done" && -n "${seen[$fin_id]:-}" ]]; then
        last_lat=$(( EPOCHSECONDS - seen[$fin_id] ))
        lat_done="$fin_id"
        unset "seen[$fin_id]"
      fi
      if [[ -n "$qids" ]]; then
        IFS=',' read -ra qarr <<<"$qids"
        for qid in "${qarr[@]}"; do
          [[ -n "${seen[$qid]:-}" ]] || seen[$qid]="$EPOCHSECONDS"
        done
      elif [[ "$act_s" == '-' ]]; then
        seen=()   # queue drained and idle: forget cancelled/stale ids
      fi
      h_temp=("${h_temp[@]:1}" "$t");        h_pwr=("${h_pwr[@]:1}" "$p")
      h_clk=("${h_clk[@]:1}" "$c");          h_util=("${h_util[@]:1}" "$u")
      h_thr=("${h_thr[@]:1}" "$thr");        h_ram=("${h_ram[@]:1}" "$mem_used")
      h_swap=("${h_swap[@]:1}" "$swap_used"); h_cpu=("${h_cpu[@]:1}" "$cpu_pct")
      h_io=("${h_io[@]:1}" "$io_rate");      h_gen=("${h_gen[@]:1}" "$gen_s")
      h_its=("${h_its[@]:1}" "$its");        h_lat=("${h_lat[@]:1}" "$last_lat")
      h_q=("${h_q[@]:1}" "$qdepth");         h_hit=("${h_hit[@]:1}" "$cache_hit")

      # ---- durable evidence line (always) ----------------------------------
      printf '%(%F %T)T GPU=%s°C PWR=%sW SM=%sMHz UTIL=%s%% RAM=%s/%sG SWAP=%sG CPU=%s%% CACHE=%sG LOAD=%s IO=%sMB/s RSS=%sG CGPU=%sG OGPU=%sG PST=%s EVT=%s GEN=%ss ACT=%ss ITS=%s LAT=%ss Q=%s HIT=%s%%\n' \
        -1 "$t" "$p" "$c" "$u" "$mem_used" "$mem_tot" "$swap_used" "$cpu_pct" \
        "$mem_cache" "$load1" "$io_rate" "$rss" "$gself" "$gother" "$pst" "$evt" \
        "$gen_s" "$act_s" "$its" "$last_lat" "$qdepth" "$cache_hit" >>"$logfile"

      # ---- live view --------------------------------------------------------
      # Quiet-when-healthy: rows whose healthy state is a flat line of zeros
      # or n/a earn their spot only when they have a story — throttle after
      # any slowdown bit in the window, swap only when it exists at all,
      # gen telemetry only with data. Ring buffers always advance, so a row
      # appears with its window history intact. The log line is NOT
      # conditional — it always carries every field (incl. RSS and the
      # per-process GPU split, which have no dashboard row anymore).
      if (( tty )); then
        (( tick++ )) || true
        # The A/B line: first gen carries the model load, steady excludes it
        # — compare "steady" between two watch sessions run under different
        # conditions (flags, clock caps, co-resident load…).
        gsum=''
        if (( ${#g_durs[@]} + g_err )); then
          gsum="$(awk -v d="${g_durs[*]}" -v e="$g_err" -v its="${its_hist[*]}" 'BEGIN {
            n = split(d, v, " ")
            out = sprintf("session: %d gen%s", n + e, (n + e == 1) ? "" : "s")
            if (n >= 1) out = out sprintf(" · first %.1fs", v[1])
            if (n >= 2) {
              sum = 0; lo = 1e30; hi = -1e30
              for (i = 2; i <= n; i++) {
                sum += v[i]
                if (v[i] < lo) lo = v[i]
                if (v[i] > hi) hi = v[i]
              }
              out = out sprintf(" · steady ~%.1fs (%.4g–%.4g)", sum / (n - 1), lo, hi)
            }
            m = split(its, w, " ")
            if (m) { s = 0; for (i = 1; i <= m; i++) s += w[i]
                     out = out sprintf(" · ~%.2f it/s", s / m) }
            if (e) out = out sprintf(" · %d errored", e)
            print out }')"
        fi
        lines=(
          "${BLD}spark-comfyui v$VERSION${RST} — $(hostname)${drv:+ · driver $drv} — every ${interval}s, window $((win * interval))s — Ctrl-C stops"
          "${DIM}log: $logfile${RST}"
          ""
          "$(_watch_hdr "GPU" "$width")"
          "$(_watch_row "temp"   "$t" "°C"  "${h_temp[*]}" 70 80)"
          "$(_watch_row "power"  "$p" "W"   "${h_pwr[*]}"  60 80)"
          "$(_watch_row "sm clk" "$c" "MHz" "${h_clk[*]}"  "" "" "${pst/#-/}")"
          "$(_watch_row "gpu"    "$u" "%"   "${h_util[*]}")"
        )
        _series_nonzero "${h_thr[@]}" && lines+=(
          "$(_watch_row "throttle" "$thr" "" "${h_thr[*]}" 1 1 "${state_bad# }")")
        lines+=(
          "$(_watch_hdr "SYSTEM" "$width")"
          "$(_watch_row "unified" "$mem_used" "G" "${h_ram[*]}" "$mem_warn" "$mem_crit" "of ${mem_tot}G")"
        )
        [[ "$swap_tot" != "0" ]] && lines+=(
          "$(_watch_row "swap" "$swap_used" "G" "${h_swap[*]}" 0.1 1 "of ${swap_tot}G ${RED}ENABLED — run tune!${RST}")")
        lines+=(
          "$(_watch_row "cpu"     "$cpu_pct" "%"    "${h_cpu[*]}" 85 95)"
          "$(_watch_row "disk io" "$io_rate" "MB/s" "${h_io[*]}")"
          "$(_watch_hdr "$gen_hdr" "$width")"
        )
        { _series_any "${h_gen[@]}" || [[ "$act_s" != '-' ]]; } && lines+=(
          "$(_watch_row "gen" "$gen_s" "s" "${h_gen[*]}" "" "" "$gen_extra")")
        _series_any "${h_its[@]}" && lines+=(
          "$(_watch_row "it/s" "$its" "" "${h_its[*]}")")
        _series_any "${h_lat[@]}" && lines+=(
          "$(_watch_row "latency" "$last_lat" "s" "${h_lat[*]}")")
        _series_nonzero "${h_q[@]}" && lines+=(
          "$(_watch_row "queue" "$qdepth" "" "${h_q[*]}")")
        _series_any "${h_hit[@]}" && lines+=(
          "$(_watch_row "hit rate" "$cache_hit" "%" "${h_hit[*]}")")
        [[ -n "$gsum" ]] && lines+=("  ${DIM}${gsum}${RST}")
        lines+=(
          ""
          "  ${DIM}samples: $tick · elapsed: $((SECONDS / 60))m$(printf '%02d' $((SECONDS % 60)))s${RST}"
        )
        printf '\033[H'
        printf '%s\033[K\n' "${lines[@]}"
        printf '\033[J'
      else
        tail -1 "$logfile"
      fi
      sleep "$interval"
    done
  fi

  hdr "Process"
  local pid
  pid="$(_own_comfy_pids | head -1)"
  if [[ -n "$pid" ]]; then
    local where=""
    if command -v docker >/dev/null 2>&1 \
       && [[ -n "$(docker ps -q -f "name=^${CONTAINER_NAME}$" 2>/dev/null)" ]]; then
      where=", containerized"
      # Quiet when healthy: a serving container is what the line above already
      # implies. The other two states are the ones a process check cannot see
      # — alive but not answering, or not up yet.
      case "$(_container_health)" in
        starting)  where+=", still starting (not serving yet)" ;;
        unhealthy) where+=", NOT ANSWERING" ;;
      esac
    fi
    echo "  ComfyUI RUNNING (pid $pid$where) -> $(_published_url)"
    # A service keeps its args across reboots, so this is the only place a
    # flag passed weeks ago is visible. Quiet when there are none.
    if [[ -n "$where" ]]; then
      local cargs
      cargs="$(docker inspect -f '{{join .Args " "}}' "$CONTAINER_NAME" 2>/dev/null || true)"
      [[ -z "$cargs" ]] || echo "  extra args: $cargs"
    fi
    [[ "$(_pid_args "$pid")" == *use-sage-attention* ]] \
      && echo "  attention: SageAttention" || echo "  attention: PyTorch SDPA"
  else
    echo "  ComfyUI not running (start: $0 run)"
  fi
  hdr "GPU"
  nvidia-smi --query-gpu=name,temperature.gpu,power.draw,clocks.sm,memory.used,memory.total \
    --format=csv,noheader 2>/dev/null | sed 's/^/  /' || echo "  nvidia-smi unavailable"

  hdr "System"
  free -g | awk '/Mem:/  {printf "  unified memory: %s/%s GB used\n", $3, $2}
                 /Swap:/ {printf "  swap: %s GB total %s\n", $2, ($2==0 ? "(disabled — good)" : "(ENABLED — run tune!)")}'

  hdr "Versions"
  echo "  spark-comfyui: $VERSION"
  echo "  instance: container $CONTAINER_NAME, image $CONTAINER_IMAGE, port $PORT$([[ -f "$SPARK_ENV_FILE" ]] && echo " (from $(basename "$SPARK_ENV_FILE"))")"
  if command -v docker >/dev/null 2>&1 \
       && docker image inspect "$CONTAINER_IMAGE:latest" >/dev/null 2>&1; then
    # The image label carries the commit (no host checkout exists).
    local csha built
    csha="$(docker image inspect -f '{{index .Config.Labels "org.spark-comfyui.comfy-sha"}}' "$CONTAINER_IMAGE:latest" 2>/dev/null || true)"
    built="$(docker image inspect -f '{{.Created}}' "$CONTAINER_IMAGE:latest" | cut -dT -f1)"
    echo "  ComfyUI: ${csha:0:12} (image $CONTAINER_IMAGE:latest, built $built)"
    local msha
    msha="$(docker image inspect -f '{{index .Config.Labels "org.spark-comfyui.monarch-sha"}}' "$CONTAINER_IMAGE:latest" 2>/dev/null || true)"
    [[ -z "$msha" ]] || echo "  dgx-monarch: ${msha:0:12}"
    if cluster_mode; then
      echo "  cluster: $CLUSTER_CONF, worker $(docker inspect -f '{{.State.Status}}{{if .State.Health}} ({{.State.Health.Status}}){{end}}' \
             "$WORKER_NAME" 2>/dev/null || echo "not created") (details: $0 cluster status)"
    fi
  else
    echo "  ComfyUI: no image built yet (run: $0 install)"
  fi
  local nent
  if [[ -f "$PATCH_LIST" ]] && grep -qE '^[^#[:space:]]' "$PATCH_LIST"; then
    nent="$(grep -cE '^[^#[:space:]]' "$PATCH_LIST")"
    echo "  patch list: $nent entr$( ((nent==1)) && echo y || echo ies) in $PATCH_LIST"
  fi
  if [[ -f "$NODES_LIST" ]] && grep -qE '^[^#[:space:]]' "$NODES_LIST"; then
    nent="$(grep -cE '^[^#[:space:]]' "$NODES_LIST")"
    echo "  node list: $nent entr$( ((nent==1)) && echo y || echo ies) in $NODES_LIST"
  fi
  # The Manager config lives under the resolved user mount.
  resolve_mounts
  local cfg="" ci
  for ci in "${!RESOLVED_ENTRIES[@]}"; do
    [[ "${RESOLVED_ENTRIES[$ci]}" == user ]] && cfg="${RESOLVED_PATHS[$ci]}/__manager/config.ini"
  done
  [[ -f "$cfg" ]] && grep -q 'network_mode *= *personal_cloud' "$cfg" \
    && echo "  Manager: network_mode = personal_cloud" \
    || echo "  Manager: personal_cloud NOT set"

  # Where the container will find content. Always shown: it is the answer to
  # "which paths am I actually using", and with MOUNTS_CONF pointing at a
  # profile it is the only way to confirm which profile is in effect.
  # resolve_mounts already ran above, so the arrays are populated.
  hdr "Mounts"
  for ci in "${!RESOLVED_ENTRIES[@]}"; do
    printf '%s\t%s\n' "${RESOLVED_ENTRIES[$ci]}" "${RESOLVED_PATHS[$ci]}"
  done | expand -t 26 | sed 's/^/  /'
  local cm
  for cm in "${EXTRA_MOUNTS[@]}"; do
    echo "  extra: $cm"
  done
  [[ -f "$MOUNTS_CONF" ]] \
    && echo "  (config: $MOUNTS_CONF)" \
    || echo "  (no config file — everything under $DATA_DIR)"
}

# =============================================================================
#  stop
# =============================================================================
cmd_stop() {
  local pids
  if command -v docker >/dev/null 2>&1 \
       && [[ -n "$(docker ps -q -f "name=^${CONTAINER_NAME}$" 2>/dev/null)" ]]; then
    # docker stop, never pkill — the container python matches the pkill
    # pattern below (host-visible process), and killing pid 1 of a
    # service-mode container would only make the restart policy relaunch
    # it.
    docker stop "$CONTAINER_NAME" >/dev/null
    echo "container stopped"
  elif pids="$(_own_comfy_pids)" && [[ -n "$pids" ]]; then
    # Only our own host processes: a pkill on the pattern would also hit
    # another install's container on this Spark.
    # shellcheck disable=SC2086
    kill $pids
    echo "ComfyUI process stopped"
  else
    echo "ComfyUI is not running"
  fi
}

# =============================================================================
#  backup / restore — the small precious state, without the models
# =============================================================================
# The archive holds what took human effort (workflows, settings, inputs, the
# custom-node set, config files) plus a manifest of the models — never the
# model files themselves (74+ GB; restore prints what to re-download instead).
# Safe to run while ComfyUI is serving.
cmd_backup() {
  local with_output=0 out=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --with-output) with_output=1; shift ;;
      -*) die "Unknown backup option: $1 (use --with-output and/or FILE)" ;;
      *)  [[ -z "$out" ]] || die "backup takes at most one FILE argument"
          out="$1"; shift ;;
    esac
  done
  resolve_mounts
  local mp_models mp_user mp_input mp_output mp_nodes mp_yaml
  mp_models="$(_mount_path models)"       mp_user="$(_mount_path user)"
  mp_input="$(_mount_path input)"         mp_output="$(_mount_path output)"
  mp_nodes="$(_mount_path custom_nodes)"  mp_yaml="$(_mount_path extra_model_paths.yaml)"
  if [[ -z "$out" ]]; then
    mkdir -p "$BASE_DIR/backups"
    out="$BASE_DIR/backups/spark-backup-$(date +%Y%m%d-%H%M%S).tgz"
  fi
  case "$out" in /*) ;; *) out="$PWD/$out" ;; esac

  # The ComfyUI commit comes from the image label.
  local ccommit
  ccommit="$(docker image inspect \
    -f '{{index .Config.Labels "org.spark-comfyui.comfy-sha"}}' \
    "$CONTAINER_IMAGE:latest" 2>/dev/null || true)"
  [[ -n "$ccommit" ]] || ccommit=unknown

  log "Staging backup"
  local stage; stage="$(mktemp -d)"
  # ${stage:-} not $stage: this trap can fire while the function scope is
  # unwinding from a set -e exit, and an unset local would make the trap
  # itself die under set -u, masking the real error with a bash message.
  trap 'rm -rf "${stage:-}"' EXIT
  {
    echo "format=1"
    echo "version=$VERSION"
    echo "date=$(date -Is)"
    echo "host=$(hostname)"
    echo "comfyui_commit=$ccommit"
  } > "$stage/meta"

  [[ -f "$PATCH_LIST" ]] && cp -a "$PATCH_LIST" "$stage/comfyui-patches.list"
  [[ -f "$NODES_LIST" ]] && cp -a "$NODES_LIST" "$stage/comfyui-nodes.list"
  [[ -f "$mp_yaml" ]] && cp -a "$mp_yaml" "$stage/extra_model_paths.yaml"

  # Custom nodes: git clones become manifest lines (url + commit, re-cloned on
  # restore); non-git entries are copied whole. "User-installed" = not tracked
  # by ComfyUI's own git (stock files like websocket_image_save.py are).
  : > "$stage/custom-nodes.manifest"
  local entry name url sha
  if [[ -d "$mp_nodes" ]]; then
    while IFS= read -r entry; do
      name="$(basename "$entry")"
      [[ "$name" == "__pycache__" ]] && continue
      if [[ -d "$entry/.git" ]]; then
        url="$(git -C "$entry" remote get-url origin 2>/dev/null || echo unknown)"
        sha="$(git -C "$entry" rev-parse HEAD 2>/dev/null || echo unknown)"
        printf '%s\t%s\t%s\n' "$name" "$url" "$sha" >> "$stage/custom-nodes.manifest"
      else
        mkdir -p "$stage/custom_nodes_plain"
        cp -a "$entry" "$stage/custom_nodes_plain/$name"
      fi
    done < <(find "$mp_nodes" -mindepth 1 -maxdepth 1 2>/dev/null)
  fi

  # Models are manifested (size + relative path), never copied.
  if [[ -d "$mp_models" ]]; then
    find "$mp_models" -type f -printf '%s\t%P\n' | sort -k2 > "$stage/models.manifest"
  else
    : > "$stage/models.manifest"
  fi

  # user/, input/ and output/ are tarred straight from the live tree (no
  # staging copy of possibly-large dirs): tar excludes the logs and caches,
  # --ignore-failed-read plus tolerating exit 1 (a file changed or vanished
  # mid-read) is what makes "safe while ComfyUI is serving" true. They
  # enter the archive through stage-dir symlinks with -h (dereference), so
  # a per-entry mount override still lands under its entry name. Symlinks
  # INSIDE the dirs are dereferenced too as a side effect; for
  # settings/workflow trees that is acceptable.
  local members=(-C "$stage" meta models.manifest custom-nodes.manifest)
  [[ -f "$stage/comfyui-patches.list" ]]   && members+=(comfyui-patches.list)
  [[ -f "$stage/comfyui-nodes.list" ]]     && members+=(comfyui-nodes.list)
  [[ -f "$stage/extra_model_paths.yaml" ]] && members+=(extra_model_paths.yaml)
  [[ -d "$stage/custom_nodes_plain" ]]     && members+=(custom_nodes_plain)
  if [[ -d "$mp_user" ]]; then
    ln -s "$mp_user" "$stage/user"; members+=(user)
  fi
  if [[ -d "$mp_input" && -n "$(find "$mp_input" -mindepth 1 -print -quit)" ]]; then
    ln -s "$mp_input" "$stage/input"; members+=(input)
  fi
  if [[ "$with_output" -eq 1 && -d "$mp_output" ]]; then
    ln -s "$mp_output" "$stage/output"; members+=(output)
  fi
  local rc=0
  tar -czhf "$out" --exclude='__pycache__' --exclude='*.log' \
    --ignore-failed-read "${members[@]}" || rc=$?
  [[ "$rc" -le 1 ]] || die "tar failed (exit $rc) writing $out"
  [[ "$rc" -eq 1 ]] && warn "some files changed while being archived (ComfyUI serving?) — they may be stale in this backup"
  rm -rf "$stage"
  trap - EXIT

  log "Backup written"
  echo "  $out ($(du -h "$out" | cut -f1))"
  echo "  models manifested, not archived — restore lists what to re-download"
}

cmd_restore() {
  local archive="${1:-}"
  [[ -n "$archive" ]] || die "usage: $0 restore FILE"
  [[ -f "$archive" && -r "$archive" ]] || die "cannot read backup archive: $archive"
  case "$archive" in /*) ;; *) archive="$PWD/$archive" ;; esac

  log "Unpacking $archive"
  local stage; stage="$(mktemp -d)"
  # ${stage:-} not $stage: this trap can fire while the function scope is
  # unwinding from a set -e exit, and an unset local would make the trap
  # itself die under set -u, masking the real error with a bash message.
  trap 'rm -rf "${stage:-}"' EXIT
  # Explicit, because set -e would otherwise abort inside tar before the
  # format check below could produce its much clearer message. Anything that
  # is not a readable gzip tar fails here with the file named.
  tar -xzf "$archive" -C "$stage" 2>/dev/null \
    || die "not a readable .tgz archive: $archive
(a spark-comfyui backup is gzipped tar, as written by '$0 backup')"
  grep -qx 'format=1' "$stage/meta" 2>/dev/null \
    || die "not a spark-comfyui backup (meta lacks format=1): $archive"
  sed 's/^/  /' "$stage/meta"

  resolve_mounts
  need_docker
  check_legacy_layout
  if ! docker image inspect "$CONTAINER_IMAGE:latest" >/dev/null 2>&1; then
    log "No container image — building first"
    cmd_build
  fi
  stop_container

  # Archive members carry entry names; each restores into its RESOLVED
  # host path, so per-entry mount overrides are honored.
  log "Merging user state"
  local d mp
  for d in user input output; do
    [[ -d "$stage/$d" ]] || continue
    mp="$(_mount_path "$d")"
    _content_mkdir "$mp" "$d"
    cp -a "$stage/$d/." "$mp/"
    echo "  merged $d/"
  done
  local src dst
  for d in extra_model_paths.yaml comfyui-patches.list comfyui-nodes.list; do
    src="$stage/$d"
    [[ -f "$src" ]] || continue
    case "$d" in
      extra_model_paths.yaml) dst="$(_mount_path extra_model_paths.yaml)" ;;
      comfyui-patches.list)   dst="$PATCH_LIST" ;;
      comfyui-nodes.list)     dst="$NODES_LIST" ;;
      *) continue ;;   # a list entry without a case arm must not reuse $dst
    esac
    if [[ -f "$dst" ]] && ! cmp -s "$src" "$dst"; then
      cp -a "$dst" "$dst.bak"
      warn "live $(basename "$dst") differed from the archive — saved aside as $(basename "$dst").bak"
    fi
    cp -a "$src" "$dst"
    echo "  restored $(basename "$dst")"
  done

  log "Restoring custom nodes"
  local nodes_dir
  nodes_dir="$(_mount_path custom_nodes)"
  _content_mkdir "$nodes_dir" custom_nodes
  local entry name url sha ndir
  if [[ -d "$stage/custom_nodes_plain" ]]; then
    while IFS= read -r entry; do
      name="$(basename "$entry")"
      if [[ -e "$nodes_dir/$name" ]]; then
        echo "  = $name (present)"
      else
        cp -a "$entry" "$nodes_dir/$name"
        echo "  + $name (plain copy)"
      fi
    done < <(find "$stage/custom_nodes_plain" -mindepth 1 -maxdepth 1)
  fi
  if [[ -f "$stage/custom-nodes.manifest" ]]; then
    while IFS=$'\t' read -r name url sha; do
      [[ -n "$name" ]] || continue
      # The name lands in a path below custom_nodes/; a tampered archive
      # must not be able to point it elsewhere. (Plain-copy names above come
      # from basename and can't carry a path.)
      case "$name" in
        .|..|*/*)
          warn "manifest names invalid node '$name' — skipped"; continue ;;
      esac
      ndir="$nodes_dir/$name"
      if [[ -e "$ndir" ]]; then
        echo "  = $name (present)"
        continue
      fi
      echo "  + $name (cloning $url)"
      # </dev/null: a prompting clone (ssh host key, credentials) must not
      # eat the manifest lines this loop is reading from stdin.
      if ! GIT_TERMINAL_PROMPT=0 git clone "$url" "$ndir" </dev/null; then
        warn "could not clone $name from $url — skipped"
        continue
      fi
      # Detached checkout of the archived commit; a miss (force-pushed
      # upstream, shallow mirror) is a warning, not a failed restore.
      if [[ -n "$sha" && "$sha" != "unknown" ]] \
         && ! git -C "$ndir" checkout -q "$sha" 2>/dev/null; then
        warn "$name: could not check out $sha — staying on clone HEAD"
      fi
    done < "$stage/custom-nodes.manifest"
  fi

  # The entrypoint installs every node's requirements and verifies torch on
  # each start, so a restore is content-only by design.
  info "node requirements and the torch guard run in the container entrypoint at next start"

  log "Models check (against the archive's manifest)"
  local models_dir
  models_dir="$(_mount_path models)"
  local missing_count=0 missing_bytes=0 size relpath
  if [[ -f "$stage/models.manifest" ]]; then
    while IFS=$'\t' read -r size relpath; do
      [[ -n "$relpath" ]] || continue
      # A corrupt manifest line must not kill the restore via the size
      # arithmetic below (set -e); treat the size as unknown instead.
      [[ "$size" =~ ^[0-9]+$ ]] || size=0
      [[ -f "$models_dir/$relpath" ]] && continue
      printf '  missing: %s (%s)\n' "$relpath" "$(numfmt --to=iec "$size" 2>/dev/null || echo "${size}B")"
      missing_count=$((missing_count + 1))
      missing_bytes=$((missing_bytes + size))
    done < "$stage/models.manifest"
    if [[ "$missing_count" -gt 0 ]]; then
      warn "$missing_count models missing, $(numfmt --to=iec "$missing_bytes" 2>/dev/null || echo "${missing_bytes}B"): download or rsync them separately"
    else
      echo "  all manifested models present"
    fi
  fi
  rm -rf "$stage"
  trap - EXIT

  log "Restore complete"
  echo "  Start ComfyUI:  $0 run"
}

# =============================================================================
#  the containerized runtime
# =============================================================================
# The image holds everything reproducible (ComfyUI at a pinned commit, venv
# with cu130 torch, native sm_121 SageAttention, GPU onnxruntime, build-time
# mods); the USER_CONTENT set is bind-mounted from data/. The build has no
# GPU, so the live kernel gates run in the container entrypoint on every
# start (container/entrypoint.sh), not at build time.

# Mount resolution. Per entry: a
# spark-mounts.conf key wins, else DATA_DIR/<entry>. Fills
# RESOLVED_ENTRIES/RESOLVED_PATHS (parallel arrays) and EXTRA_MOUNTS
# (HOST:CONTAINER[:ro] strings, validated).
# A config file is not shell, so '~' in it is a literal character. Expand a
# leading ~ or ~/ here: writing 'models = ~/big/models' is the natural thing
# to do, and without this it resolved to a literal '~' directory next to the
# config file, which then got auto-created and mounted EMPTY.
_expand_tilde() {
  # SC2088 fires on the ~ patterns below. It is the point: these MATCH a
  # literal tilde that came from a file (where the shell never expands it)
  # and substitute $HOME by hand.
  # shellcheck disable=SC2088
  case "$1" in
    "~")   printf '%s\n' "$HOME" ;;
    "~/"*) printf '%s\n' "$HOME/${1#\~/}" ;;
    *)     printf '%s\n' "$1" ;;
  esac
}

# The precious-DATA_DIR rule (see DATA_DIR_GIVEN). Checked on every resolve,
# so no launch, worker, doctor or restore gets past a missing data folder.
_guard_data_dir() {
  [[ -n "$DATA_DIR_GIVEN" ]] || return 0
  [[ -d "$DATA_DIR" ]] \
    || die "DATA_DIR is set to $DATA_DIR but that folder does not exist.
It is used as existing content and is never created. Mount or restore it,
or fix DATA_DIR (spark-comfyui.env or the environment)."
}

# mkdir -p for a content path, except inside a precious DATA_DIR, where a
# missing entry is reported instead of created: nothing is added to a
# folder this install does not own.
_content_mkdir() {
  local path="$1" entry="$2"
  [[ -d "$path" ]] && return 0
  if [[ -n "$DATA_DIR_GIVEN" && "$path/" == "$DATA_DIR/"* ]]; then
    die "'$entry' is missing in the shared data folder: $path
DATA_DIR is used as existing content and nothing is created in it. Create it
yourself if that is intended, or point '$entry' elsewhere in $MOUNTS_CONF."
  fi
  mkdir -p "$path" 2>/dev/null
}

resolve_mounts() {
  _guard_data_dir
  RESOLVED_ENTRIES=() RESOLVED_PATHS=() EXTRA_MOUNTS=()
  local -A conf=()
  local line key val known entry
  if [[ -f "$MOUNTS_CONF" ]]; then
    local conf_dir
    conf_dir="$(dirname "$(readlink -f "$MOUNTS_CONF")")"
    while IFS= read -r line; do
      line="${line%%#*}"
      line="${line#"${line%%[![:space:]]*}"}"
      line="${line%"${line##*[![:space:]]}"}"
      [[ -z "$line" ]] && continue
      [[ "$line" == *=* ]] \
        || die "$MOUNTS_CONF: not a KEY = PATH line: '$line'"
      key="${line%%=*}"; key="${key%"${key##*[![:space:]]}"}"
      val="${line#*=}";  val="${val#"${val%%[![:space:]]*}"}"
      [[ -n "$val" ]] || die "$MOUNTS_CONF: empty path for '$key'"
      if [[ "$key" == "mount" ]]; then
        [[ "$val" == *:/opt/ComfyUI/* ]] \
          || die "$MOUNTS_CONF: mount must be HOST:CONTAINER[:ro] with the
container path under /opt/ComfyUI — got: '$val'"
        local mhost="${val%%:*}"
        local mrest="${val#*:}"
        mhost="$(_expand_tilde "$mhost")"
        val="$mhost:$mrest"
        [[ -e "$mhost" ]] \
          || die "$MOUNTS_CONF: mount host path does not exist: $mhost
(refusing to invent an empty dir — a typo must not silently shadow your data)"
        EXTRA_MOUNTS+=("$val")
        continue
      fi
      known=0
      for entry in "${USER_CONTENT[@]}"; do
        [[ "$key" == "$entry" ]] && known=1
      done
      [[ "$known" == 1 ]] \
        || die "$MOUNTS_CONF: unknown key '$key' (valid: ${USER_CONTENT[*]}, mount)"
      val="$(_expand_tilde "$val")"
      [[ "$val" == /* ]] || val="$conf_dir/$val"
      # An explicitly configured path must be real or creatable. If neither
      # it nor its parent exists it is a typo or an unmounted share, and
      # mounting it would auto-create an empty dir that silently shadows the
      # content the user meant to use — the failure the 'mount =' rule above
      # exists to prevent. Unconfigured entries keep auto-creating: that is
      # how the data/ skeleton appears on a fresh install.
      [[ -e "$val" || -d "$(dirname "$val")" ]] \
        || die "$MOUNTS_CONF: '$key' points at $val
but neither it nor its parent directory exists (typo, or a share that is not
mounted?). Create the parent first, or fix the path."
      conf["$key"]="$val"
    done < "$MOUNTS_CONF"
  fi
  for entry in "${USER_CONTENT[@]}"; do
    RESOLVED_ENTRIES+=("$entry")
    if [[ -n "${conf[$entry]:-}" ]]; then
      RESOLVED_PATHS+=("${conf[$entry]}")
    else
      RESOLVED_PATHS+=("$DATA_DIR/$entry")
    fi
  done
}

# A native-era layout (pre-container) has a ComfyUI checkout where data/
# should be. The move is five renames, so the gate carries the
# instructions itself. Without it, install would create an empty data/
# and silently shadow the user's content.
check_legacy_layout() {
  [[ -d "$BASE_DIR/ComfyUI/.git" && ! -d "$DATA_DIR" ]] || return 0
  die "a native-era install layout was detected (ComfyUI checkout, no data/).
This version keeps all content in data/. Move yours first (instant
renames; run from $BASE_DIR):
  mkdir -p data
  mv ComfyUI/models ComfyUI/user ComfyUI/input ComfyUI/output \\
     ComfyUI/custom_nodes data/ 2>/dev/null
  mv ComfyUI/extra_model_paths.yaml data/ 2>/dev/null
then re-run: $0 install
The old ComfyUI/, comfyui-env/ and SageAttention/ trees are reproducible;
delete them once you are satisfied."
}

# Resolved host path for one USER_CONTENT entry (resolve_mounts must have
# run in this shell). backup/restore go through this, so per-entry
# spark-mounts.conf overrides are honored: the archive always uses entry
# names, wherever the entries live on the host.
_mount_path() {
  local i
  for i in "${!RESOLVED_ENTRIES[@]}"; do
    if [[ "${RESOLVED_ENTRIES[$i]}" == "$1" ]]; then
      echo "${RESOLVED_PATHS[$i]}"
      return 0
    fi
  done
  return 1
}

seed_mounts_conf() {
  [[ -f "$MOUNTS_CONF" ]] && return 0
  cat > "$MOUNTS_CONF" <<'EOF'
# spark-mounts.conf — where the container finds your content.
# Uncommented lines are KEY = PATH. Absolute paths are used as given, ~ is
# expanded, and relative paths resolve against this file's directory. The
# path itself may be missing (it gets created), but its parent must exist,
# so a typo or an unmounted share fails loudly instead of mounting empty.
# Without overrides everything lives under data/ next to the script.
# 'status' always shows the resolved table.
#
# Per-entry overrides (keys match the content set exactly):
# models = /mnt/fast-ssd/models
#
# Another install already has the models? Share them instead of downloading
# again (README: 'Sharing an existing data folder'):
# models = ~/spark-comfyui/data/models
# output = /mnt/nas/comfyui-output
# user = data/user
# input = data/input
# custom_nodes = data/custom_nodes
# extra_model_paths.yaml = data/extra_model_paths.yaml
#
# Additional bind mounts, repeatable: HOST:CONTAINER[:ro]. The container
# path must be under /opt/ComfyUI and the host path must already exist.
# Pair extra model locations with entries in extra_model_paths.yaml, which
# sees the CONTAINER paths:
# mount = /mnt/nas/sdxl-models:/opt/ComfyUI/models/nas:ro
EOF
  info "seeded mount config template: $MOUNTS_CONF"
}

need_docker() {
  command -v docker >/dev/null 2>&1 \
    || die "docker not found — DGX OS ships it; otherwise install Docker and
the NVIDIA Container Toolkit, then re-run."
  docker info 2>/dev/null | grep -q "nvidia" \
    || warn "the nvidia runtime is not visible in 'docker info' — GPU
passthrough may fail (install/configure the NVIDIA Container Toolkit)"
}

# The ComfyUI commit to build (COMFY_REF, default master), or empty if unreachable. The '|| true' is
# load-bearing: under 'set -euo pipefail' a failed ls-remote would otherwise
# take the caller down at the assignment, before it could print its own
# message. Callers decide what empty means — cmd_build dies, the cold-build
# check just skips.
_resolve_comfy_master() {
  _resolve_git_ref "$REPO_URL" "${COMFY_REF:-master}" "${1:-30}"
}

# A commit for REF in REPO, or empty: a full sha as is, else the peeled tag,
# a lightweight tag or a branch, in that order. An abbreviated sha cannot be
# looked up remotely, so it resolves to nothing and the caller says so.
_resolve_git_ref() {
  local repo="$1" ref="$2" out
  [[ "$ref" =~ ^[0-9a-f]{40}$ ]] && { echo "$ref"; return 0; }
  out="$(timeout "${3:-30}" git ls-remote "$repo" \
           "refs/tags/$ref^{}" "refs/tags/$ref" "refs/heads/$ref" 2>/dev/null || true)"
  { grep -m1 '\^{}$' <<<"$out" || head -1 <<<"$out"; } | awk '{print $1}' || true
}

# The build-arg set, in one place, because two callers must build the SAME
# image configuration: cmd_build, and the cold-build check in doctor. If they
# drifted, the check would quietly be testing something other than what we
# ship. Takes the resolved ComfyUI sha; fills IMG_BUILD_ARGS.
_image_build_args() {
  IMG_BUILD_ARGS=(
    # --provenance=false: buildx otherwise attaches a provenance attestation
    # stamped with the build time, giving every build a fresh manifest digest
    # even when all layers are cached and the content is identical — which
    # breaks cmd_update's changed-vs-current comparison
    # (field-diagnosed 2026-07-20: two builds, same config timestamp,
    # different "image IDs").
    --provenance=false
    -f "$BASE_DIR/container/Dockerfile"
    --build-arg TORCH_INDEX="$TORCH_INDEX"
    --build-arg TORCH_VERSION="$TORCH_VERSION"
    --build-arg TORCHVISION_VERSION="$TORCHVISION_VERSION"
    --build-arg TORCHAUDIO_VERSION="$TORCHAUDIO_VERSION"
    --build-arg REPO_URL="$REPO_URL"
    --build-arg COMFY_SHA="$1"
    --build-arg SAGE_REF="$SAGE_REF"
    --build-arg ORT_WHEEL_URL="$ORT_WHEEL_URL"
    --build-arg SPARK_INSTANCE="$CONTAINER_IMAGE"
  )
  # The monarch pair only when a sha was resolved. It is consumed by the
  # 'cluster' stage alone, so passing it to a runtime build would change
  # nothing but the build log.
  [[ -z "${2:-}" ]] || IMG_BUILD_ARGS+=(
    --build-arg MONARCH_REPO="$MONARCH_REPO"
    --build-arg MONARCH_SHA="$2"
  )
}

# Is this install clustered? The file is the switch (see CLUSTER_CONF).
cluster_mode() {
  [[ "${SPARK_CLUSTER:-1}" != "0" && -f "$CLUSTER_CONF" ]]
}

# The dgx-monarch commit to build, or empty if unreachable. MONARCH_REF empty
# means the newest vX.Y.Z tag: --sort=-v:refname orders tags by version, and
# the peeled ^{} line of an annotated tag is the commit itself, so it is
# preferred over the tag object. Same '|| true' contract as
# _resolve_comfy_master.
_resolve_monarch_ref() {
  local ref="$MONARCH_REF" out tag
  if [[ -z "$ref" ]]; then
    tag="$(timeout "${1:-30}" git -c versionsort.suffix=- ls-remote --tags --refs \
             --sort=-v:refname "$MONARCH_REPO" 'v[0-9]*' 2>/dev/null \
           | awk 'NR==1{sub("refs/tags/","",$2); print $2}' || true)"
    [[ -n "$tag" ]] || return 0
    ref="$tag"
  fi
  # A full sha needs no lookup (and ls-remote could not find one anyway).
  _resolve_git_ref "$MONARCH_REPO" "$ref" "${1:-30}"
}

cmd_build() {
  need_docker
  seed_mounts_conf
  log "Resolving upstream ComfyUI ${COMFY_REF:-master}"
  local comfy_sha
  comfy_sha="$(_resolve_comfy_master)"
  [[ -n "$comfy_sha" ]] \
    || die "could not resolve ComfyUI ${COMFY_REF:-master} from $REPO_URL (offline,
unreachable, or no such ref; a commit pin must be the full 40-character sha)"
  # The target is chosen here and not in _image_build_args, because the
  # cold-build check shares those args and passes its own --target.
  local target=runtime monarch_sha="" monarch_note=""
  if cluster_mode; then
    monarch_sha="$(_resolve_monarch_ref)"
    [[ -n "$monarch_sha" ]] \
      || die "could not resolve dgx-monarch ${MONARCH_REF:-latest release} from
$MONARCH_REPO (offline, unreachable, or no such ref) — check and re-run"
    target=cluster
    monarch_note=", dgx-monarch ${MONARCH_REF:-latest release} ${monarch_sha:0:12}"
  fi
  log "Building $CONTAINER_IMAGE:latest (ComfyUI ${comfy_sha:0:12}, SageAttention ${SAGE_REF:0:12}$monarch_note)"
  echo "  First build downloads ~4 GB and compiles SageAttention; about"
  echo "  5 min on a Spark, longer on a slow link. Rebuilds reuse every"
  echo "  layer that didn't change."
  # "$@" stays AFTER the shared args so a caller's override wins: that is how
  # 'update --torch' hands back empty TORCH_* args to unpin the trio.
  _image_build_args "$comfy_sha" "$monarch_sha"
  docker build \
    --target "$target" \
    "${IMG_BUILD_ARGS[@]}" \
    -t "$CONTAINER_IMAGE:latest" \
    "$@" \
    "$BASE_DIR"
  log "Image ready: $CONTAINER_IMAGE:latest"
  echo "  Launch it: $0 run"
}

# The torch version the IMAGE actually has, read from package metadata so it
# costs no torch import. Reality, not the TORCH_VERSION we asked for: the two
# differ the moment someone builds with 'update --torch' or an override.
_image_torch_version() {
  docker run --rm --entrypoint python "$CONTAINER_IMAGE:latest" \
    -c 'import importlib.metadata as m; print(m.version("torch"))' 2>/dev/null || true
}

# Newest torch on the configured index for this image's platform (cp312
# aarch64). wget, not curl: curl is priority=optional on DGX OS and only
# present because something else pulled it in, which is why the recipe
# downloader avoids it too. Empty output means "could not tell", never
# "nothing newer" — the caller must stay quiet on it (golden rule 5).
#
# The trailing '|| true' is load-bearing, same lesson as _orphan_tags: under
# 'set -euo pipefail' an offline box makes wget fail, or grep match nothing,
# and the failing pipeline would take doctor down mid-run instead of simply
# reporting that it could not tell. Caught by the offline test, not by review.
_newest_torch_on_index() {
  timeout 15 wget -qO- "${TORCH_INDEX%/}/torch/" 2>/dev/null \
    | grep -oE 'torch-[0-9]+\.[0-9]+\.[0-9]+(%2B|\+)cu[0-9]+-cp312-cp312-manylinux[^"]*aarch64\.whl' \
    | sed -E 's/^torch-([0-9]+\.[0-9]+\.[0-9]+).*/\1/' \
    | sort -Vu | tail -1 || true
}

# Only :latest and :previous are tool-managed, and only keep-* tags are
# deliberate (made by 'update --keep'). Everything else under
# $CONTAINER_IMAGE is accumulation. Until 2026.08.02 every build also
# stamped a :YYYY.MM.DD tag that nothing ever read, so an install that has
# been updated for a while pins one full ~11 GB image per build day.
# Returns 0 with empty output when there is nothing to reclaim: grep exits 1
# when it filters everything out, and under 'set -euo pipefail' that would
# take the caller down with it (field-hit 2026-08-02: prune and the tail of
# update died silently on a tidy box).
_orphan_tags() {
  docker images "$CONTAINER_IMAGE" --format '{{.Tag}}' 2>/dev/null \
    | grep -vx -e latest -e previous -e '<none>' \
    | grep -v '^keep-' | sort -u || true
}

# Untagged leftovers are invisible to a repository filter, so match them by
# our own image label rather than running a global 'docker image prune',
# which would also reap other projects' images on this host. comfy-sha alone
# is not ours: every spark-comfyui install sets it, the stock one beside this
# fork included, so the instance label (CONTAINER_IMAGE at build time) must
# match too. Untagged images from before that label are left alone.
_orphan_dangling() {
  local id
  docker images -f dangling=true -q 2>/dev/null | sort -u | while read -r id; do
    [[ "$(docker image inspect -f \
      '{{index .Config.Labels "org.spark-comfyui.instance"}}' "$id" 2>/dev/null)" == "$CONTAINER_IMAGE" ]] \
      && echo "$id"
  done
  return 0
}

# The builder our cache actually lives in. 'docker build' always uses the
# current context's default builder (named after the context) unless
# BUILDX_BUILDER says otherwise, while 'buildx du' and 'builder prune' follow
# whatever 'docker buildx use' last selected. On 2026-10-10 that was another
# project's stopped docker-container builder: du failed, which took doctor,
# prune and the tail of update down under set -e, and every trim had been
# aimed at the wrong cache while ours grew to 209 GB.
_builder() { echo "${BUILDX_BUILDER:-$(docker context show 2>/dev/null || echo default)}"; }

# Reclaimable BuildKit cache, in GB (integer, 0 when buildx is unavailable).
# The trailing '|| true' is load-bearing, same lesson as _orphan_tags.
_build_cache_gb() {
  docker buildx du --builder "$(_builder)" 2>/dev/null \
    | awk '/^Reclaimable:/ {v=$2
        if (v ~ /GB$/) {sub(/GB$/,"",v); printf "%d", v}
        else if (v ~ /TB$/) {sub(/TB$/,"",v); printf "%d", v*1024}
        else print 0
        found=1}
      END {if (!found) print 0}' || true
}

# Trim the build cache to its age and size limits (see the
# CACHE_KEEP_DAYS/CACHE_MAX_GB rationale in the configuration block).
#
# TWO SEPARATE PASSES, never one call with both flags: --filter restricts
# which records --max-used-space is even allowed to consider, so combining
# them makes the ceiling apply only within the aged-out set and reclaim
# nothing (field-verified 2026-08-02 on a 96 GB cache: combined call freed
# 0 B, the ceiling alone freed 39.6 GB).
#
# --max-used-space, not --keep-storage: the latter is gone in buildx 0.27+.
# The ceiling will not always land exactly on the limit — records still
# referenced by a live image cannot be released — so this reports what was
# actually freed rather than asserting the target.
#
# Never fatal: a failed trim costs disk, not a working install, and must not
# sink an otherwise good update.
prune_build_cache() {
  local before after others
  before="$(_build_cache_gb)"
  (( before > 0 )) || return 0
  # The cache belongs to the docker builder, not to this install: an LRU
  # trim from here evicts the other install's layers too. Leave it to that
  # install's own update unless told otherwise.
  others="$(_other_instances)"
  if [[ -n "$others" && "${CACHE_TRIM_SHARED:-0}" != 1 ]]; then
    info "build cache is shared with: $others — not trimming it from here (CACHE_TRIM_SHARED=1 to do it anyway)"
    return 0
  fi
  # Pass 1: drop what has not been touched in CACHE_KEEP_DAYS. Bounds
  # staleness when rebuilds are rare; reclaims nothing at a daily cadence,
  # where every layer keeps getting re-used.
  if [[ "$CACHE_KEEP_DAYS" =~ ^[0-9]+$ ]]; then
    (( CACHE_KEEP_DAYS > 0 )) \
      && { docker builder prune -f --builder "$(_builder)" --filter "until=$((CACHE_KEEP_DAYS * 24))h" >/dev/null 2>&1 || true; }
  else
    warn "CACHE_KEEP_DAYS is not a number — skipping the age pass"
  fi
  # Pass 2: evict least-recently-used down to the ceiling. This is the pass
  # that actually bites at a fast rebuild cadence. The expensive stages
  # (torch, SageAttention) are re-used by every build, so LRU reaches them
  # last.
  if [[ "$CACHE_MAX_GB" =~ ^[0-9]+$ ]]; then
    (( CACHE_MAX_GB > 0 )) \
      && { docker builder prune -f --builder "$(_builder)" --max-used-space "$((CACHE_MAX_GB * 1024 * 1024 * 1024))" >/dev/null 2>&1 || true; }
  else
    warn "CACHE_MAX_GB is not a number — skipping the size pass"
  fi
  after="$(_build_cache_gb)"
  (( before > after )) \
    && log "Build cache: reclaimed $((before - after)) GB (${after} GB kept, limits: ${CACHE_KEEP_DAYS}d / ${CACHE_MAX_GB} GB)"
  return 0
}

# Shared docker-run argument assembly for cmd_run (foreground,
# --rm) and cmd_service (detached, restart policy). Fills the
# CRUN_ARGS array: hardening flags (no capabilities, no privilege
# escalation, only the GPU), the cache volume, and the resolved content
# mounts. Dirs are created if missing; the yaml entry is a file and only
# mounted when it exists (docker would create a dir).
_container_run_args() {
  docker image inspect "$CONTAINER_IMAGE:latest" >/dev/null 2>&1 \
    || die "image $CONTAINER_IMAGE:latest not found — run: $0 install"
  resolve_mounts
  # Catch a malformed size here rather than after the mounts are resolved:
  # docker's own error is fine but arrives further into the launch.
  [[ "$SHM_SIZE" =~ ^[0-9]+[bkmgBKMG]?$ ]] \
    || die "SHM_SIZE must be a docker size like 16g, 512m or a byte count (got: $SHM_SIZE)"
  # Shape check only. An address that does not exist on this box, or a name
  # that does not resolve, is docker's to reject and it does so loudly at
  # launch. This catches the typo that would otherwise be swallowed into the
  # publish string, where it reads as part of the port mapping.
  [[ -z "$BIND_ADDR" ]] \
    || [[ "$BIND_ADDR" =~ ^[A-Za-z0-9._%-]+$ ]] \
    || [[ "$BIND_ADDR" =~ ^\[?[0-9A-Fa-f:]+\]?$ ]] \
    || die "BIND_ADDR must be a host IP or hostname, e.g. 127.0.0.1 (got: $BIND_ADDR)"
  # The container runs as the CALLER, every launch. This is the whole of the
  # uid story: the image bakes no identity (see the Dockerfile header), and the
  # bind-mounted content is owned by whoever ran this script, because the host
  # shell is what created it below. One source of truth, so the two can never
  # disagree. The image trees are group-0 writable, which is what lets an
  # arbitrary uid write the venv, so --group-add 0 is not optional.
  #
  # Before 2026-08-23 the image baked uid 1000 and the tool passed no --user,
  # so every box whose user was not uid 1000 failed with permission errors on
  # its own content (field-reported on a GX10 whose owner was uid 1001).
  [[ "$(id -u)" != "0" ]] \
    || die "run this as your normal user, not as root — the container runs as
the calling uid, and root would write root-owned files into your content"
  # Role: 'driver' (the default, ComfyUI itself) or 'worker' (a dgx-monarch
  # worker loop from 'cluster worker'). Everything below is shared except the
  # name, the network block and the role env.
  local role="${1:-driver}" name="$CONTAINER_NAME"
  [[ "$role" == worker ]] && name="$WORKER_NAME"
  CRUN_ARGS=(
    --name "$name"
    --user "$(id -u):$(id -g)"
    --group-add 0
    --gpus all
    # A tiny init as PID 1. Without it the entrypoint execs python as PID 1,
    # the kernel drops SIGTERM for a PID 1 with no handler, and every 'stop'
    # waited out docker's 10s grace and ended in SIGKILL (exit 137).
    --init
    --shm-size "$SHM_SIZE"
    --cap-drop ALL
    --security-opt no-new-privileges
    -v "$CONTAINER_IMAGE-cache:/home/comfy/.cache"
    -e SPARK_BF16
    -e SPARK_BF16_VAE
    -e SPARK_STATIC_VRAM
    -e SPARK_ASSETS
    -e SPARK_RESERVE_VRAM
    -e SPARK_ATTENTION
  )
  [[ -z "$CONTINUITY_REF" ]] || CRUN_ARGS+=(-e "SPARK_CONTINUITY_REF=$CONTINUITY_REF")
  if cluster_mode; then
    _cluster_run_args "$role"
  else
    CRUN_ARGS+=(-p "$(_bind_host)${BIND_ADDR:+:}$PORT:8188")
  fi
  # The node list is a script-adjacent config file like the patch list, not
  # user content, so it is mounted directly rather than going through the
  # mount contract. Read-only: the entrypoint reads it, nothing writes it.
  # Absent is a valid state (an install that predates it, or a deleted file);
  # the entrypoint says so and moves on.
  [[ -f "$NODES_LIST" ]] \
    && CRUN_ARGS+=(-v "$NODES_LIST:/opt/spark/comfyui-nodes.list:ro")
  _content_mount_args
  CRUN_ARGS+=("${CMOUNT_ARGS[@]}")
}

# The cluster-mode half of _container_run_args, appended to CRUN_ARGS. Only
# reached when spark-cluster.toml exists; a stand-alone launch never sees it.
#
# Host network AND host pid namespace, both load-bearing:
#  - network: Monarch actors and NCCL bind the fabric IP and dial back on
#    dynamic ports, and RoCE needs the real interfaces. A port map cannot do
#    either.
#  - pid: before EVERY attach the driver checks each worker by reading
#    /proc/net/tcp, the owner pid of the LISTEN socket and the actor ledger the
#    loop wrote with its own pid (dgx-monarch cli/listener_generation.py). The
#    remote half of that runs on the HOST through the shim, so the pid the
#    loop records must be the host's pid.
# The confinement that stays: non-root, every capability dropped,
# no-new-privileges, nothing mounted but content and the state below.
# /dev/infiniband plus an unlimited memlock is what ibverbs (NCCL over RoCE)
# needs to register memory without CAP_IPC_LOCK.
_cluster_run_args() {
  local role="$1" dir
  docker image inspect -f '{{index .Config.Labels "org.spark-comfyui.monarch-sha"}}' \
      "$CONTAINER_IMAGE:latest" 2>/dev/null | grep -q . \
    || die "spark-cluster.toml is present but $CONTAINER_IMAGE:latest has no dgx-monarch —
build the cluster image first: $0 update   (or SPARK_CLUSTER=0 to run stand-alone)"
  CRUN_ARGS+=(--network host --pid host --ulimit memlock=-1:-1)
  [[ -d /dev/infiniband ]] \
    && CRUN_ARGS+=(--device /dev/infiniband) \
    || warn "no /dev/infiniband on this host — NCCL cannot use RoCE (is the ConnectX driver loaded?)"
  # dgx-monarch state that must outlive the container and be shared by the
  # driver and worker containers on this host: the actor ledger and generation
  # marker (state), consent and model-family memos (cache).
  for dir in .local/state/dgx-monarch .cache/dgx-monarch; do
    mkdir -p "$CLUSTER_STATE_DIR/$dir"
    CRUN_ARGS+=(-v "$CLUSTER_STATE_DIR/$dir:/home/comfy/$dir")
  done
  CRUN_ARGS+=(
    -v "$CLUSTER_CONF:/home/comfy/.config/dgx-monarch/cluster.toml:ro"
    -e SPARK_MONARCH=1
  )
  # Continuity's H3 renders sample on the cluster by default in this mode
  # (the image's spark-continuity-monarch overlay); 0 keeps them on this card.
  [[ -z "${SPARK_CONTINUITY_MONARCH:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_CONTINUITY_MONARCH=$SPARK_CONTINUITY_MONARCH")
  [[ -z "${SPARK_MONARCH_SLAB:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_MONARCH_SLAB=$SPARK_MONARCH_SLAB")
  [[ -z "${SPARK_MONARCH_NOTICES:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_MONARCH_NOTICES=$SPARK_MONARCH_NOTICES")
  [[ -z "${SPARK_MONARCH_PREVIEW_FRAMES:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_MONARCH_PREVIEW_FRAMES=$SPARK_MONARCH_PREVIEW_FRAMES")
  [[ -z "${SPARK_MONARCH_UNLOAD_AFTER:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_MONARCH_UNLOAD_AFTER=$SPARK_MONARCH_UNLOAD_AFTER")
  [[ -z "${SPARK_MONARCH_RELEASE_ON_SWITCH:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_MONARCH_RELEASE_ON_SWITCH=$SPARK_MONARCH_RELEASE_ON_SWITCH")
  [[ -z "${SPARK_MONARCH_FREE_BEFORE:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_MONARCH_FREE_BEFORE=$SPARK_MONARCH_FREE_BEFORE")
  [[ -z "${SPARK_MONARCH_ATTENTION:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_MONARCH_ATTENTION=$SPARK_MONARCH_ATTENTION")
  [[ -z "${SPARK_ENCODE_REUSE:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_ENCODE_REUSE=$SPARK_ENCODE_REUSE")
  [[ -z "${SPARK_TE_CACHE:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_TE_CACHE=$SPARK_TE_CACHE")
  [[ -z "${SPARK_TE_COMPUTE:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_TE_COMPUTE=$SPARK_TE_COMPUTE")
  [[ -z "${SPARK_TE_CACHE_MB:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_TE_CACHE_MB=$SPARK_TE_CACHE_MB")
  [[ -z "${SPARK_VAE_CACHE:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_VAE_CACHE=$SPARK_VAE_CACHE")
  [[ -z "${SPARK_VAE_CACHE_MB:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_VAE_CACHE_MB=$SPARK_VAE_CACHE_MB")
  [[ -z "${DGXM_H3_BLOCK_FUSE:-}" ]] \
    || CRUN_ARGS+=(-e "DGXM_H3_BLOCK_FUSE=$DGXM_H3_BLOCK_FUSE")
  [[ -z "${DGXM_FRAME_INTERP:-}" ]] \
    || CRUN_ARGS+=(-e "DGXM_FRAME_INTERP=$DGXM_FRAME_INTERP")
  [[ -z "${SPARK_VIDEO_REF_SIZE:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_VIDEO_REF_SIZE=$SPARK_VIDEO_REF_SIZE")
  [[ -z "${SPARK_SEAM_AUDIO:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_SEAM_AUDIO=$SPARK_SEAM_AUDIO")
  [[ -z "${SPARK_FACE_ON_CLUSTER:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_FACE_ON_CLUSTER=$SPARK_FACE_ON_CLUSTER")
  if [[ "$role" == worker ]]; then
    CRUN_ARGS+=(
      -e SPARK_ROLE=worker
      -e "SPARK_WORKER_ADDRESS=$SPARK_WORKER_ADDRESS"
      --health-cmd /opt/spark/worker-health.sh
      --health-interval 30s --health-timeout 5s --health-retries 3
      --health-start-period 600s
    )
    return 0
  fi
  # Driver: ssh for dgx-monarch's per-host probes, from the dedicated
  # cluster key directory (CLUSTER_SSH_DIR says why it is not ~/.ssh).
  # Read-only; cluster.toml's ssh_key = "~/.ssh/id_ed25519" resolves here.
  if [[ -d "$CLUSTER_SSH_DIR" ]]; then
    CRUN_ARGS+=(-v "$CLUSTER_SSH_DIR:/home/comfy/.ssh:ro")
  else
    warn "no $CLUSTER_SSH_DIR — the driver cannot probe the worker hosts and
every attach will refuse. Create it with: $0 cluster init"
  fi
  # Without -p the host's BIND_ADDR/PORT have to reach main.py itself, and the
  # image's health check (127.0.0.1:8188) has to follow them.
  local listen="${BIND_ADDR#[}"; listen="${listen%]}"
  local probe="${listen:-127.0.0.1}"
  [[ "$probe" == 0.0.0.0 ]] && probe=127.0.0.1
  [[ "$probe" == *:* ]] && probe="[$probe]"
  # The overlay's cluster repair restarts every worker over ssh, the way
  # 'cluster push' does: this command on this Spark, the remote one elsewhere.
  local worker_env=(env "CONTAINER_IMAGE=$CONTAINER_IMAGE" "CONTAINER_NAME=$CONTAINER_NAME")
  CRUN_ARGS+=(
    -e "SPARK_WORKER_NAME=$WORKER_NAME"
    -e "SPARK_WORKER_RESTART_LOCAL=$(printf '%q ' "${worker_env[@]}" "$SELF" cluster worker --restart)"
    -e "SPARK_WORKER_RESTART_REMOTE=$(printf '%q ' "${worker_env[@]}" \
        "${SPARK_REMOTE_SCRIPT:-$SELF}" cluster worker --restart)"
  )
  [[ -z "${SPARK_CLUSTER_HEAL:-}" ]] \
    || CRUN_ARGS+=(-e "SPARK_CLUSTER_HEAL=$SPARK_CLUSTER_HEAL")
  CRUN_ARGS+=(
    -e "SPARK_LISTEN=${listen:-0.0.0.0}"
    -e "SPARK_PORT=$PORT"
    --health-cmd "python -c \"import urllib.request; urllib.request.urlopen('http://$probe:$PORT/system_stats', timeout=4)\""
    --health-interval 30s --health-timeout 5s --health-retries 3
    --health-start-period 600s
  )
}

# BIND_ADDR in the form docker's -p and a URL both want: a bare IPv6 address
# needs brackets, everything else passes through untouched. Empty stays empty,
# which is docker's "every interface".
_bind_host() {
  case "$BIND_ADDR" in
    ""|\[*\])  echo "$BIND_ADDR" ;;
    *:*)        echo "[$BIND_ADDR]" ;;
    *)          echo "$BIND_ADDR" ;;
  esac
}

# The URL to open, derived from the CURRENT environment. For 'install' and the
# two launch commands that is exactly right, because they are the invocation
# that publishes the port. A wildcard binding has no single answer, so the
# box's own LAN address is the useful one.
_ui_url() {
  local h; h="$(_bind_host)"
  case "$h" in
    ""|0.0.0.0|"[::]") h="$(hostname -I 2>/dev/null | awk '{print $1}')" ;;
  esac
  echo "http://${h:-<spark-ip>}:$PORT"
}

# The URL of the RUNNING container, asked of docker rather than re-derived
# from the environment. Those two disagree the moment a service was started
# with a BIND_ADDR that this shell does not have set, and then the derived
# answer is a confidently printed URL that does not work. Falls back to the
# derived one when nothing is running, which is the only honest answer then.
_published_url() {
  local m
  m="$(docker port "$CONTAINER_NAME" 8188/tcp 2>/dev/null | head -1 || true)"
  [[ -n "$m" ]] || { _ui_url; return; }
  case "$m" in
    0.0.0.0:*|"[::]:"*) echo "http://$(hostname -I 2>/dev/null \
                          | awk '{print $1}'):${m##*:}" ;;
    *)                  echo "http://$m" ;;
  esac
}

# The content mounts on their own, as docker -v flags in CMOUNT_ARGS: the
# resolved USER_CONTENT set plus any extra mounts, and nothing else. Split out
# of _container_run_args so doctor can mount exactly what a launch mounts
# without also taking the container name, the port binding and the GPU.
# Requires resolve_mounts to have run.
_content_mount_args() {
  CMOUNT_ARGS=()
  local entry host i m
  for i in "${!RESOLVED_ENTRIES[@]}"; do
    entry="${RESOLVED_ENTRIES[$i]}" host="${RESOLVED_PATHS[$i]}"
    if [[ "$entry" == *.yaml ]]; then
      [[ -f "$host" ]] && CMOUNT_ARGS+=(-v "$host:/opt/ComfyUI/$entry:ro")
    else
      _content_mkdir "$host" "$entry" \
        || die "cannot create the '$entry' mount path: $host
(permission denied, or a parent that is not writable) — check $MOUNTS_CONF"
      CMOUNT_ARGS+=(-v "$host:/opt/ComfyUI/$entry")
    fi
  done
  for m in "${EXTRA_MOUNTS[@]}"; do
    CMOUNT_ARGS+=(-v "$m")
  done
}

# Refuse to start onto a port another install already holds. Docker would
# fail too, but only after creating the container, and with a bind error
# that does not say WHICH install is in the way; in cluster mode (host
# network) main.py would instead die inside a healthy-looking container.
# Called after our own leftover container is removed, so any listener on
# PORT is somebody else's.
_port_guard() {
  local who
  who="$(docker ps --filter "publish=$PORT" --format '{{.Names}}' 2>/dev/null \
    | grep -vx "$CONTAINER_NAME" | head -1 || true)"
  if [[ -z "$who" ]] && command -v ss >/dev/null 2>&1 \
     && [[ -n "$(ss -Hltn "sport = :$PORT" 2>/dev/null)" ]]; then
    who="another process"
  fi
  [[ -z "$who" ]] || die "port $PORT is already in use by ${who} — give this install its own:
PORT=<n> $0 ..., or PORT=<n> in $SPARK_ENV_FILE"
}

cmd_run() {
  need_docker
  if [[ -n "$(docker ps -q -f "name=^${CONTAINER_NAME}$")" ]]; then
    die "container $CONTAINER_NAME is already running — stop it first: $0 stop
(or watch it: docker logs -f $CONTAINER_NAME)"
  fi
  # A STOPPED leftover with the same name blocks the new run: 'service'
  # containers are not --rm, so 'service' then 'stop' then 'run' would fail
  # on the name. A running one was handled above, so removing here is safe.
  # Same guard 'service' carries.
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  _port_guard
  _container_run_args
  log "Launching containerized ComfyUI on $(_ui_url) (Ctrl-C stops it)"
  # --rm: every launch starts from the immutable image; runtime pip state
  # lives at most until the container exits, and the cache volume keeps
  # downloads and compiled sm_121 kernels fast across recreation.
  exec docker run --rm "${CRUN_ARGS[@]}" "$CONTAINER_IMAGE:latest" "$@"
}

# The container-world 'service': a detached container with a docker restart
# policy instead of a systemd unit. The docker daemon restarts it after
# crashes and reboots; no user lingering, no unit files.
cmd_service() {
  need_docker
  if [[ "${1:-}" == "--disable" ]]; then
    if [[ -n "$(docker ps -aq -f "name=^${CONTAINER_NAME}$")" ]]; then
      docker rm -f "$CONTAINER_NAME" >/dev/null
      log "Service disabled and container removed"
    else
      info "no service container to disable"
    fi
    return 0
  fi
  # Everything else passes to main.py, the same contract as 'run'. Docker
  # stores the args in the container config, so the restart policy keeps them
  # across crashes and reboots until the service is recreated.
  if [[ -n "$(docker ps -q -f "name=^${CONTAINER_NAME}$")" ]]; then
    (( $# == 0 )) || die "container $CONTAINER_NAME is already running — stop it first so the new args take effect: $0 stop"
    info "container $CONTAINER_NAME is already running ($0 stop to stop it)"
    return 0
  fi
  # A stopped leftover with the same name (e.g. a previously disabled
  # service after a reboot) blocks the new run; a RUNNING one was handled
  # above, so removing here is safe.
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  _port_guard
  _container_run_args
  log "Starting containerized ComfyUI as a service (docker restart policy)"
  docker run -d --restart unless-stopped "${CRUN_ARGS[@]}" \
    "$CONTAINER_IMAGE:latest" "$@" >/dev/null
  echo "  Serving on $(_ui_url); survives crashes and reboots."
  (( $# == 0 )) || echo "  Extra args: $* (kept until the service is recreated)"
  echo "  Health:  docker ps shows 'healthy' once it is actually serving"
  echo "  Logs:    docker logs -f $CONTAINER_NAME"
  echo "  Stop:    $0 stop   (docker restarts it on next boot)"
  echo "  Disable: $0 service --disable"
}

# Container-world install: no venv, no apt, no sudo. Preflight, seed the
# config templates, create data/, build the image. Idempotent.
cmd_install() {
  need_docker
  check_legacy_layout
  install_self
  seed_mounts_conf
  seed_patch_list
  seed_nodes_list
  # A set DATA_DIR is existing content: checked, never created.
  if [[ -n "$DATA_DIR_GIVEN" ]]; then _guard_data_dir; else mkdir -p "$DATA_DIR"; fi
  cmd_build
  log "Done!"
  cat <<EOF

  Content root:     $DATA_DIR   (mounts: $MOUNTS_CONF)
  Start ComfyUI:    $0 run     (foreground)
        or:         $0 service (background, survives reboots)
  Health check:     $0 doctor
  Update later:     $0 update
  Web UI:           $(_ui_url)
  Models go in:     $DATA_DIR/models/checkpoints (etc.)
EOF
}

# Container-world reset: content is outside by design, so reset only
# removes what is reproducible (containers, every image tag, the cache
# volume) and rebuilds from scratch. data/ is never touched.
cmd_reset() {
  need_docker
  local yes=0
  [[ "${1:-}" == "--yes" ]] && yes=1
  if [[ "$yes" != 1 ]]; then
    [[ -t 0 ]] || die "stdin is not a terminal — re-run with: $0 reset --yes"
    echo "  This removes the container, ALL $CONTAINER_IMAGE image tags and the"
    echo "  cache volume, then rebuilds the image from scratch (no cache,"
    echo "  including the SageAttention compile; about 5 min total)."
    echo "  ALL tags means keep-* pins too — use '$0 prune' if you only"
    echo "  want the disk back."
    echo "  Your content is not touched."
    local answer
    read -r -p "  Proceed? [y/N] " answer
    [[ "$answer" == y || "$answer" == Y ]] || die "aborted — nothing removed"
  fi
  stop_container
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  # A cluster worker runs the same image; leaving it would pin the old image.
  docker rm -f "$WORKER_NAME" >/dev/null 2>&1 || true
  local ids
  ids="$(docker images "$CONTAINER_IMAGE" -q | sort -u)"
  if [[ -n "$ids" ]]; then
    # shellcheck disable=SC2086
    docker rmi -f $ids >/dev/null
    log "Removed all $CONTAINER_IMAGE images"
  fi
  docker volume rm "$CONTAINER_IMAGE-cache" >/dev/null 2>&1 \
    && log "Removed cache volume" || true
  cmd_build --no-cache
}

# Reclaim disk without touching anything the tool still needs: leftover
# image tags (:latest, :previous and keep-* pins are never candidates) and
# aged build cache. The counterpart to 'reset', which is the nuclear option;
# prune is the routine one and never triggers a rebuild.
cmd_prune() {
  need_docker
  local yes=0 arg
  for arg in "$@"; do
    case "$arg" in
      --yes|-y) yes=1 ;;
      *) die "Unknown prune option: $arg (usage: $0 prune [--yes])" ;;
    esac
  done

  local tags dangling cache_gb tag id n=0
  tags="$(_orphan_tags)"
  dangling="$(_orphan_dangling)"
  cache_gb="$(_build_cache_gb)"

  if [[ -z "$tags" && -z "$dangling" ]] && (( cache_gb == 0 )); then
    log "Nothing to reclaim — no leftover image tags and no build cache"
    return 0
  fi

  echo
  if [[ -n "$tags" ]]; then
    echo "  Leftover image tags (nothing references these):"
    while read -r tag; do
      [[ -n "$tag" ]] || continue
      printf '    %-46s %s\n' "$CONTAINER_IMAGE:$tag" \
        "$(docker images "$CONTAINER_IMAGE:$tag" --format '{{.Size}}' 2>/dev/null | head -1)"
      n=$((n + 1))
    done <<< "$tags"
  fi
  if [[ -n "$dangling" ]]; then
    echo "  Untagged $CONTAINER_IMAGE images (matched by image label):"
    while read -r id; do
      [[ -n "$id" ]] || continue
      printf '    %-46s %s\n' "$id" \
        "$(docker images -f dangling=true --format '{{.ID}} {{.Size}}' | awk -v i="$id" '$1==i{print $2}')"
      n=$((n + 1))
    done <<< "$dangling"
  fi
  (( cache_gb > 0 )) \
    && echo "  Build cache: $cache_gb GB reclaimable, trimming to ${CACHE_KEEP_DAYS}d / ${CACHE_MAX_GB} GB"
  echo
  echo "  Kept: $CONTAINER_IMAGE:latest, :previous, and every keep-* pin."
  echo "  Your content (data/) and the run-time cache volume are not touched."
  echo

  if (( ! yes )); then
    [[ -t 0 ]] || die "stdin is not a terminal — re-run with: $0 prune --yes"
    local answer
    read -r -p "  Remove the above? [y/N] " answer
    [[ "$answer" == y || "$answer" == Y ]] || die "aborted — nothing removed"
  fi

  # Remove by tag, not by image id: an id shared with :latest would take the
  # live image down with it. Untagging is enough; docker drops the image once
  # its last reference goes.
  while read -r tag; do
    [[ -n "$tag" ]] || continue
    docker rmi "$CONTAINER_IMAGE:$tag" >/dev/null 2>&1 \
      || warn "could not remove $CONTAINER_IMAGE:$tag (in use by a container?)"
  done <<< "$tags"
  while read -r id; do
    [[ -n "$id" ]] || continue
    docker rmi "$id" >/dev/null 2>&1 \
      || warn "could not remove untagged image $id (in use by a container?)"
  done <<< "$dangling"
  (( n > 0 )) && log "Removed $n leftover image(s)"
  prune_build_cache
  # The ceiling cannot reach layers the live images still reference, so a
  # cache resting above CACHE_MAX_GB is normal, not a failed trim. Say that
  # here rather than let the number look like the limit was ignored.
  cache_gb="$(_build_cache_gb)"
  if (( cache_gb > CACHE_MAX_GB )); then
    info "build cache is $cache_gb GB, above the ${CACHE_MAX_GB} GB ceiling: the
  remainder is layers :latest and :previous still reference, which only
  'reset' releases"
  fi
  echo "  Disk now: $(df -h "$BASE_DIR" | awk 'NR==2 {print $4" free of "$2" ("$5" used)"}')"
}

# Health of the running container, from the image's HEALTHCHECK:
# healthy | unhealthy | starting, or EMPTY when there is nothing to read —
# no container, or one started from an image built before the healthcheck
# existed (an older :previous, a keep-* pin). Empty means "no information",
# never "bad": callers stay silent on it instead of inventing a failure.
_container_health() {
  docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{end}}' \
    "$CONTAINER_NAME" 2>/dev/null || true
}

# The host<->image contract, defined ONCE and consumed twice: by doctor's live
# gate block and by _image_contract below. Keeping two copies of this list is
# how the original bug would come back — doctor could be changed to look in one
# place while the checker still tolerated two, and the checker would pass while
# doctor broke.
#
# GATE_LIBS is ordered: newest layout first, older fallbacks after. gb10.sh
# since 2026-08-08; mods/_lib/mod_common.sh is where these lived before that,
# and images built then are still valid rollback targets.
readonly GATE_LIBS="/opt/spark/gb10.sh /opt/spark/mods/_lib/mod_common.sh"
readonly GATE_FUNCS="sage_kernel_ok onnx_gpu_ok kitchen_nvfp4_ok torch_cuda_diag"

# The host<->image contract.
#
# The host reaches INTO the image in a handful of fixed places, and until
# 2026-08-09 nothing declared that interface or checked it. That is not
# theoretical: renaming the gate library on the host side (mod_common.sh ->
# gb10.sh) silently broke doctor for every image built before the rename, and
# the break only surfaces after 'update --rollback' — the exact moment a user
# is already worried and needs doctor to be trustworthy. It was found by
# reading the diff, not by any gate, because every gate we had only ever
# exercised the image it had just built.
#
# So this checks the INTERFACE, not the hardware: no GPU, no model, a couple of
# seconds. It answers one question about any image, including old ones: "if the
# user rolled back to this, would this host script still work with it?"
#
# Not checked on purpose: the ComfyUI-Manager model-list.json that 'recipe
# capture' reads, because that path already degrades gracefully to an empty
# catalogue, and /opt/spark/comfyui-nodes.list, because it is a mount target
# docker creates rather than something the image must provide.
_image_contract() {
  # -i is load-bearing: `bash -s` reads the script from stdin, and without -i
  # docker attaches no stdin, so bash gets an EMPTY script and exits 0. That
  # turns this into a gate that passes everything, which is worse than having
  # no gate at all. Caught only because the negative tests were re-run after a
  # refactor; the positive tests were perfectly happy.
  docker run --rm -i --entrypoint bash "$1" -s -- "$GATE_LIBS" "$GATE_FUNCS" <<'CONTRACT'
    fail=0
    say() { printf "    %s\n" "$*"; }
    [[ -x /opt/spark/entrypoint.sh ]]     || { say "no executable /opt/spark/entrypoint.sh (container cannot start)"; fail=1; }
    [[ -r /opt/ComfyUI/main.py ]]         || { say "no /opt/ComfyUI/main.py (mounts land under /opt/ComfyUI)"; fail=1; }
    [[ -x /opt/comfyui-env/bin/python ]]  || { say "no venv python at /opt/comfyui-env/bin/python"; fail=1; }
    # Cluster images only: what 'cluster' and the entrypoint's worker role
    # reach for. A stand-alone image has no monarch-paths.yaml and skips this.
    if [[ -f /opt/spark/monarch-paths.yaml ]]; then
      [[ -x /opt/comfyui-env/bin/dgxm ]]      || { say "cluster image without dgxm in the venv"; fail=1; }
      [[ -x /opt/spark/worker-health.sh ]]    || { say "cluster image without /opt/spark/worker-health.sh"; fail=1; }
    fi
    lib=""
    for c in $1; do
      [[ -r "$c" ]] && { lib="$c"; break; }
    done
    if [[ -z "$lib" ]]; then
      say "no gate library (neither gb10.sh nor mods/_lib/mod_common.sh) — doctor cannot run its gates"
      fail=1
    else
      # Sourcing it is the real test. The library is a fragment that assumes
      # the caller provides these, exactly as doctor and the entrypoint do.
      log() { :; }; warn() { :; }; die() { :; }; info() { :; }
      # shellcheck disable=SC1090
      source "$lib" 2>/dev/null || { say "gate library $lib failed to source"; fail=1; }
      for f in $2; do
        declare -F "$f" >/dev/null 2>&1 || { say "gate function $f missing from $lib"; fail=1; }
      done
    fi
    exit "$fail"
CONTRACT
}

stop_container() {
  need_docker
  if [[ -n "$(docker ps -q -f "name=^${CONTAINER_NAME}$")" ]]; then
    log "Stopping container $CONTAINER_NAME"
    docker stop "$CONTAINER_NAME" >/dev/null
    echo "Stopped."
  else
    info "container $CONTAINER_NAME is not running"
  fi
}

cmd_shell() {
  need_docker
  docker exec -it "$CONTAINER_NAME" bash \
    || die "could not exec into $CONTAINER_NAME — is it running? ($0 run)"
}

cmd_update() {
  local rollback=0 torch=0 keep="" arg
  for arg in "$@"; do
    case "$arg" in
      --rollback) rollback=1 ;;
      --torch)    torch=1 ;;
      --keep)     keep="$(date +%Y.%m.%d)" ;;
      --keep=*)   keep="${arg#*=}"
                  [[ "$keep" =~ ^[A-Za-z0-9._-]+$ ]] \
                    || die "--keep name may only contain letters, digits, dot, dash and underscore: $keep" ;;
      *) die "Unknown update option: $arg" ;;
    esac
  done
  need_docker
  check_legacy_layout

  if (( rollback )); then
    docker image inspect "$CONTAINER_IMAGE:previous" >/dev/null 2>&1 \
      || die "no $CONTAINER_IMAGE:previous image — nothing to roll back to
(the tag appears after the first 'update' that changes the image)"
    local cur prev
    cur="$(docker image inspect -f '{{.Id}}' "$CONTAINER_IMAGE:latest" 2>/dev/null || true)"
    prev="$(docker image inspect -f '{{.Id}}' "$CONTAINER_IMAGE:previous")"
    if [[ "$cur" == "$prev" ]]; then
      info "latest and previous are the same image — nothing to roll back"
      return 0
    fi
    docker tag "$CONTAINER_IMAGE:previous" "$CONTAINER_IMAGE:latest"
    [[ -n "$cur" ]] && docker tag "$cur" "$CONTAINER_IMAGE:previous"
    log "Rolled back: $CONTAINER_IMAGE:latest is now ${prev:7:12}"
    echo "  (:previous now holds the image you rolled back FROM, so running"
    echo "  'update --rollback' again toggles forward.)"
    echo "  Restart to pick it up: $0 stop && $0 run"
    cluster_mode && echo "  Cluster: keep the ranks identical: $0 cluster push"
    return 0
  fi

  # Seed the node list here too, not just in install: existing boxes upgrade
  # with 'update' and would otherwise never see the file. It announces itself
  # when written, and 'status' shows the entry count, so the third-party
  # default never arrives silently.
  seed_nodes_list

  # Self-update the tool first; its re-exec lands back in this update.
  self_update "$@"

  # Hold a temp tag on the current image through the build: the rebuild
  # moves :latest and the date tag to the new image, and the containerd
  # image store garbage-collects a tagless image INSTANTLY (field-hit
  # 2026-07-20: tagging :previous after the build found the old image
  # already gone). Promote the temp tag to :previous only on a real change,
  # so an unchanged rebuild never clobbers an older rollback point.
  # --torch: bust exactly the torch stage (fresh cu130 wheels); the
  # SageAttention stage sits on top of it and rebuilds automatically, same
  # semantic as the native update --torch. Since 2026-09-05 the trio is
  # pinned, so --torch must ALSO drop the pin, otherwise busting the cache
  # would just reinstall the same versions and the flag would mean nothing.
  # Passing the args empty is what the Dockerfile's ${VAR:+==${VAR}} form
  # reads as "unpinned", so this is the one supported way to float.
  local build_args=()
  (( torch )) && build_args+=(
    --no-cache-filter=torch
    --build-arg TORCH_VERSION=
    --build-arg TORCHVISION_VERSION=
    --build-arg TORCHAUDIO_VERSION=
  )
  local before after
  before="$(docker image inspect -f '{{.Id}}' "$CONTAINER_IMAGE:latest" 2>/dev/null || true)"
  [[ -n "$before" ]] && docker tag "$before" "$CONTAINER_IMAGE:pre-update"
  # --keep pins the image you are LEAVING, under a keep-* name. :previous
  # already holds it, but the next update overwrites that; a pin survives
  # every update and 'prune' leaves it alone, which is the whole point of
  # snapshotting a build you know is good.
  if [[ -n "$keep" ]]; then
    if [[ -z "$before" ]]; then
      warn "--keep: no current image to pin (nothing built yet) — ignoring"
      keep=""
    else
      docker tag "$before" "$CONTAINER_IMAGE:keep-$keep"
      log "Pinned the current image as $CONTAINER_IMAGE:keep-$keep"
    fi
  fi
  cmd_build "${build_args[@]}"
  after="$(docker image inspect -f '{{.Id}}' "$CONTAINER_IMAGE:latest")"
  if [[ "$before" == "$after" ]]; then
    [[ -n "$before" ]] && docker rmi "$CONTAINER_IMAGE:pre-update" >/dev/null
    log "Already current — the rebuild produced the same image"
  else
    if [[ -n "$before" ]]; then
      docker tag "$CONTAINER_IMAGE:pre-update" "$CONTAINER_IMAGE:previous"
      docker rmi "$CONTAINER_IMAGE:pre-update" >/dev/null
      log "Updated. The old image stays as $CONTAINER_IMAGE:previous"
      echo "  Roll back with: $0 update --rollback"
    else
      log "Updated (first image — nothing previous to keep)"
    fi
  fi
  # Be concrete: CONTAINER_IMAGE is a repository name and every call site
  # appends ':latest', so there is no env var that selects a pin. Re-tagging
  # is the supported way, and it is one command.
  [[ -n "$keep" ]] && echo "  Pinned build: '$0 run' still runs :latest. To go back to the pin:
    docker tag $CONTAINER_IMAGE:keep-$keep $CONTAINER_IMAGE:latest && $0 stop && $0 run"
  prune_build_cache
  local orphans; orphans="$(_orphan_tags)"
  [[ -n "$orphans" ]] \
    && info "$(printf '%s\n' "$orphans" | wc -l) leftover image tag(s) are holding disk — reclaim with: $0 prune"
  if [[ -n "$(docker ps -q -f "name=^${CONTAINER_NAME}$")" ]]; then
    warn "the running container still uses the old image — restart to pick up
the update: $0 stop && $0 run"
  fi
  # Cluster: every rank must run these same bytes, and the local worker too.
  if cluster_mode && [[ "$before" != "$after" ]]; then
    warn "cluster mode: send the new image to the other Sparks and restart the
workers, or attaches will refuse on mismatched sources:
  $0 cluster push && $0 cluster worker --restart"
  fi
}

# The cold-build canary. Our image and a NEW USER'S image are not the same
# build: BuildKit keeps our layers, so a stage that consumes a MOVING input
# gets reused here and rebuilt from scratch there. ComfyUI master is that
# moving input BY DESIGN (cmd_build resolves it fresh every build, because
# tracking it is the point of the tool), so the gap is permanent and no
# release-time gate closes it — nothing in our repo moves when upstream does.
# Field-proven 2026-09-05, when a remote PyTorch release broke every cold
# build and reached a forum reporter before it reached us, purely because our
# torch layer had been cached since before that release existed.
#
# It rebuilds the ONE stage that consumes the moving inputs: the ComfyUI clone
# at current master, the patch list merge, ComfyUI's requirements, the onnx
# wheel, and the build-time mod pass — which is where a moved get_free_memory
# anchor surfaces as skipped:anchor-not-found and fails the build loudly.
#
# Cheap ONLY because torch is pinned. With torch floating this meant a full
# torch plus SageAttention rebuild every run; now 'final' is the only stage
# that can move, about 3.5 min with torch and sage cached.
#
# The result is never tagged (only the exit code is the answer) and is deleted
# by image id afterwards. Both halves matter: this host runs docker's
# OVERLAYFS store, not the containerd one, so an untagged build result is NOT
# garbage-collected the way :pre-update works around elsewhere — it lingers as
# a dangling image, once per run. It reports ~35 GB but frees almost nothing
# when removed, because the build cache still holds those layers; the reason
# to clean it up anyway is that 'prune' trims that cache, and then these
# records would be the only thing keeping 35 GB alive. Measured 2026-09-05
# after the first three canary runs. Do not "simplify" the cleanup away on the
# assumption that a tagless image reaps itself: on this driver it does not.
cold_build_check() {
  hdr "cold build (what a fresh install would get)"
  local sha
  sha="$(_resolve_comfy_master)"
  if [[ -z "$sha" ]]; then
    info "upstream ComfyUI unreachable — cold-build check skipped"
    return 0
  fi
  local isha
  isha="$(docker image inspect \
    -f '{{index .Config.Labels "org.spark-comfyui.comfy-sha"}}' \
    "$CONTAINER_IMAGE:latest" 2>/dev/null || true)"
  if [[ -n "$isha" && "$isha" != "$sha" ]]; then
    info "your image is at ${isha:0:12}; testing current master ${sha:0:12}"
  else
    info "testing current master ${sha:0:12}"
  fi
  echo "  rebuilding the ComfyUI stage from scratch, about 3 min..."
  _image_build_args "$sha"
  local blog; blog="$(mktemp)"
  if docker build --target final --no-cache-filter=final \
       -t "$CONTAINER_IMAGE:cold-check" \
       "${IMG_BUILD_ARGS[@]}" "$BASE_DIR" >"$blog" 2>&1; then
    ok "a fresh install builds against current ComfyUI ${COMFY_REF:-master}"
    rm -f "$blog"
  else
    # Loud on purpose. This does NOT mean the running install is broken; it
    # means the front door is, which is the failure nobody here can see.
    bad "a fresh install would FAIL against current ComfyUI ${COMFY_REF:-master} (${sha:0:12})
  your existing install is unaffected — this is the new-user path"
    echo "  last lines of the build:"
    tail -15 "$blog" | sed 's/^/    /'
    echo "  full log kept at: $blog"
  fi
  # Drop the throwaway tag. Removing by TAG rather than by image id is not a
  # style choice: --iidfile writes the MANIFEST digest under this BuildKit,
  # which is a different value from the local image id, so 'docker rmi' on it
  # silently matches nothing and the image lingers (measured 2026-09-05:
  # iidfile said 204cfdb43c09, the dangling image was 6828fa0b352f). A tag is
  # unambiguous, and if this ever dies before cleaning up, ':cold-check' is
  # not :latest/:previous/keep-* so 'prune' already treats it as an orphan and
  # reclaims it. That is the one exception to "never tag a build anything but
  # :latest": this tag is written and deleted in the same function, never
  # write-only.
  docker rmi "$CONTAINER_IMAGE:cold-check" >/dev/null 2>&1 || true
}

cmd_doctor() {
  local cold=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --cold) cold=1; shift ;;
      *) die "Unknown doctor option: $1 (valid: --cold)" ;;
    esac
  done
  need_docker
  # ok/bad increment these shared counters.
  PASS=0; FAIL=0

  # Version first: doctor output doubles as a bug report. The pending-update
  # probe lives here (and only here) on purpose — it needs a network fetch,
  # which has no business on the run/stop/status hot paths. warn, not bad: a
  # pending release is not a health failure.
  hdr "spark-comfyui (self)"
  if [[ -d "$BASE_DIR/.git" ]]; then
    info "git revision $(git -C "$BASE_DIR" rev-parse --short HEAD 2>/dev/null)"
  else
    info "not a git clone — self-update unavailable"
  fi
  if [[ -d "$BASE_DIR/.git" ]] && timeout 5 git -C "$BASE_DIR" fetch -q origin 2>/dev/null; then
    local self_local self_up remote_ver
    self_local="$(git -C "$BASE_DIR" rev-parse HEAD 2>/dev/null)"
    self_up="$(git -C "$BASE_DIR" rev-parse '@{u}' 2>/dev/null || echo "$self_local")"
    if [[ "$self_local" == "$self_up" ]]; then
      info "up to date with the published repo"
    elif git -C "$BASE_DIR" merge-base --is-ancestor "$self_local" "$self_up" 2>/dev/null; then
      remote_ver="$(git -C "$BASE_DIR" show '@{u}:spark-comfyui.sh' 2>/dev/null \
        | sed -n 's/^VERSION="\([^"]*\)".*/\1/p' | head -1)"
      warn "a newer spark-comfyui is published (v${remote_ver:-?}) — get it: $0 update"
    else
      info "local clone has diverged from the published repo (local commits)"
    fi
  fi

  hdr "container host"
  local drv
  drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
  if [[ -n "$drv" ]]; then
    ok "NVIDIA driver $drv"
  else
    bad "nvidia-smi not working on the host — the container cannot get a GPU"
  fi
  if docker info 2>/dev/null | grep -q nvidia; then
    ok "docker daemon up, nvidia runtime registered"
  else
    bad "nvidia runtime missing from docker — install the NVIDIA Container Toolkit"
  fi
  if docker image inspect "$CONTAINER_IMAGE:latest" >/dev/null 2>&1; then
    local csha created
    csha="$(docker image inspect -f '{{index .Config.Labels "org.spark-comfyui.comfy-sha"}}' "$CONTAINER_IMAGE:latest" 2>/dev/null || true)"
    created="$(docker image inspect -f '{{.Created}}' "$CONTAINER_IMAGE:latest" | cut -dT -f1)"
    ok "image $CONTAINER_IMAGE:latest (built $created, ComfyUI ${csha:0:12})"
    # Cluster mode: the image must carry dgx-monarch, and the config must fit
    # container mode. dgx-monarch's own doctor covers the fabric and the
    # hosts: '$0 cluster dgxm doctor'.
    if cluster_mode; then
      local msha mup cl
      msha="$(docker image inspect -f '{{index .Config.Labels "org.spark-comfyui.monarch-sha"}}' "$CONTAINER_IMAGE:latest" 2>/dev/null || true)"
      if [[ -z "$msha" ]]; then
        bad "cluster mode ($CLUSTER_CONF) but the image has no dgx-monarch — run: $0 update"
      else
        ok "cluster image, dgx-monarch ${msha:0:12}"
        mup="$(_resolve_monarch_ref 10)"
        if [[ -z "$mup" ]]; then
          info "dgx-monarch ${MONARCH_REF:-latest release} unreachable — staleness unknown"
        elif [[ "$mup" != "$msha" ]]; then
          info "dgx-monarch ${MONARCH_REF:-latest release} has moved (now ${mup:0:12}) — $0 update && $0 cluster push"
        fi
      fi
      # The literal ~ is the point: it is compared against the config text.
      # shellcheck disable=SC2088
      while IFS= read -r cl; do
        [[ "$cl" == WARN$'\t'* ]] && bad "spark-cluster.toml: ${cl#WARN$'\t'}"
      done < <(_cluster_read check "~/$MONARCH_PY_REL" 2>&1 || true)
      info "fabric and hosts: $0 cluster dgxm doctor"
    fi
    # Through the helper for its '|| true': this line used to inline the same
    # pipeline without it, so on an offline box 'set -euo pipefail' killed
    # doctor here (exit 128) and the "unreachable" branch below could never
    # actually run. Found 2026-09-05 by the cold-check negative control, not
    # by reading it. Keeps the short 10s timeout; a health check should not
    # sit on a hung network for 30.
    local upsha
    upsha="$(_resolve_comfy_master 10)"
    if [[ -z "$upsha" ]]; then
      info "upstream ComfyUI unreachable — image staleness unknown"
    elif [[ "$upsha" == "$csha" ]]; then
      info "image is at upstream ComfyUI ${COMFY_REF:-master}"
    else
      info "upstream ComfyUI ${COMFY_REF:-master} has moved (now ${upsha:0:12}) — a rebuild picks it up: $0 update"
    fi
    # torch drift, the same shape as the ComfyUI check above and for the same
    # reason: the trio is pinned, so without this the pin would quietly go
    # stale and nobody would know a newer torch existed. Reports what the
    # image HAS against what the index offers, so it states reality rather
    # than intent. An unreachable index is missing information, not an alarm.
    local itorch ntorch
    itorch="$(_image_torch_version)"
    if [[ -n "$itorch" ]]; then
      ntorch="$(_newest_torch_on_index)"
      if [[ -z "$ntorch" ]]; then
        info "torch ${itorch} (index unreachable — newer-version check skipped)"
      elif [[ "${itorch%%+*}" == "$ntorch" ]]; then
        info "torch ${itorch} is the newest on the index"
      else
        info "torch ${itorch}; ${ntorch} is now on the index — try it with: $0 update --torch
  (that ignores the pin; if it passes doctor and a generation, move
   TORCH_VERSION in container/Dockerfile)"
      fi
    fi
    docker image inspect "$CONTAINER_IMAGE:previous" >/dev/null 2>&1 \
      && info "rollback point present ($CONTAINER_IMAGE:previous)" \
      || info "no rollback point yet (:previous appears after the first changing update)"
    # Every image you could still land on must work with THIS host script.
    # :latest is covered by the live gates below; these are the ones nothing
    # else ever exercises, which is precisely why they broke unnoticed once.
    local rb rb_out
    for rb in previous $(docker images "$CONTAINER_IMAGE" --format '{{.Tag}}' 2>/dev/null \
                           | grep '^keep-' | sort -u || true); do
      docker image inspect "$CONTAINER_IMAGE:$rb" >/dev/null 2>&1 || continue
      if rb_out="$(_image_contract "$CONTAINER_IMAGE:$rb")"; then
        ok "rollback target :$rb still satisfies the host contract"
      else
        bad "rollback target :$rb does NOT work with this version of the tool —
  'update --rollback' onto it would leave doctor unable to check it:"
        printf '%s\n' "$rb_out"
      fi
    done
    # Disk accounting: leftover tags and build cache are the two things that
    # grow silently here, and a full root filesystem stops a rebuild dead.
    local pins orphans cache_gb
    pins="$(docker images "$CONTAINER_IMAGE" --format '{{.Tag}}' 2>/dev/null | grep '^keep-' | sort -u || true)"
    [[ -n "$pins" ]] && info "pinned build(s): $(printf '%s' "$pins" | tr '\n' ' ')"
    orphans="$(_orphan_tags)"
    cache_gb="$(_build_cache_gb)"
    # Only leftover tags are flagged: they are always fully reclaimable. The
    # build cache is reported, never alarmed on — part of it is layers the
    # live images reference, so it has a floor prune cannot cross and a
    # threshold here would be a permanent false alarm (golden rule 5).
    if [[ -n "$orphans" ]]; then
      bad "$(printf '%s\n' "$orphans" | wc -l) leftover image tag(s) holding disk — reclaim with: $0 prune"
    else
      ok "image tags tidy (only :latest, :previous and any keep-* pins)"
    fi
    info "build cache $cache_gb GB (trimmed by update to ${CACHE_KEEP_DAYS}d / ${CACHE_MAX_GB} GB)"
    docker volume inspect "$CONTAINER_IMAGE-cache" >/dev/null 2>&1 \
      && info "cache volume $CONTAINER_IMAGE-cache present (pip + compiled CUDA
  kernels; safe to delete at the cost of a slower next start)" \
      || info "no cache volume yet (created on first run)"
  else
    bad "image $CONTAINER_IMAGE:latest missing — run: $0 install"
  fi

  # The container runs as the caller and the content is the caller's, so this
  # passes by construction. What it catches is the one case the design cannot
  # prevent: content owned by somebody else. That is a shared export, or files
  # an image from before 2026-08-23 wrote as uid 1000 on a host whose user is
  # not 1000. A real write through the real mounts, never a uid comparison
  # (golden rule 3), because only a write knows about ACLs, read-only exports
  # and full filesystems.
  hdr "content mounts"
  if docker image inspect "$CONTAINER_IMAGE:latest" >/dev/null 2>&1; then
    resolve_mounts
    _content_mount_args
    local probe_out probe_rc=0 me
    me="$(id -u):$(id -g)"
    probe_out="$(docker run --rm --user "$me" --group-add 0 \
      "${CMOUNT_ARGS[@]}" --entrypoint bash "$CONTAINER_IMAGE:latest" -c '
        rc=0
        for e in "$@"; do
          d="/opt/ComfyUI/$e"
          [[ -d "$d" ]] || continue
          if (umask 002; : > "$d/.spark-probe") 2>/dev/null; then
            rm -f "$d/.spark-probe"
          else
            printf "%s %s\n" "$e" "$(stat -c %u:%g "$d")"
            rc=1
          fi
        done
        exit $rc' _ "${RESOLVED_ENTRIES[@]}" 2>/dev/null)" || probe_rc=$?
    if (( probe_rc == 0 )); then
      ok "every mounted content dir is writable as $me"
    else
      local pe powner
      while read -r pe powner; do
        [[ -n "$pe" ]] || continue
        bad "content dir '$pe' is not writable: it is owned by $powner and you are $me
  fix it with: sudo chown -R $me $(_mount_path "$pe" || echo "$DATA_DIR/$pe")"
      done <<< "$probe_out"
    fi
    # Writable dir, foreign files inside: the exact residue of a pre-2026.08.23
    # image on a non-1000 host, and invisible to the write test above.
    local ce ch cforeign
    for ce in "${RESOLVED_ENTRIES[@]}"; do
      [[ "$ce" == *.yaml ]] && continue
      ch="$(_mount_path "$ce")"
      [[ -d "$ch" ]] || continue
      cforeign="$(find "$ch" ! -uid "$(id -u)" -printf '%U' -quit 2>/dev/null || true)"
      [[ -n "$cforeign" ]] \
        && bad "'$ce' holds files owned by uid $cforeign, not you ($(id -u)) — an
  older image wrote them as a different user; fix with: sudo chown -R $me $ch"
    done
  else
    info "no image yet — mount writability is checked once one is built"
  fi
  local cid
  cid="$(docker ps -q -f "name=^${CONTAINER_NAME}$")"
  if [[ -n "$cid" ]]; then
    local running_img latest_img
    running_img="$(docker inspect -f '{{.Image}}' "$cid")"
    latest_img="$(docker image inspect -f '{{.Id}}' "$CONTAINER_IMAGE:latest" 2>/dev/null || true)"
    if [[ -n "$latest_img" && "$running_img" != "$latest_img" ]]; then
      bad "running container uses an outdated image — restart: $0 stop && $0 run"
    else
      ok "container running ($(docker ps -f "id=$cid" --format '{{.Status}}'))"
    fi
    # The image's HEALTHCHECK turns "the process is up" into "the server
    # answers", which is the distinction 'service' mode cannot make on its own:
    # a docker restart policy only ever reacts to an exit, never to a hang.
    # No arm matches on an image built before the healthcheck existed.
    case "$(_container_health)" in
      healthy)   ok "container answers on /system_stats" ;;
      unhealthy) bad "container is up but not answering on /system_stats — hung
  or failed after launch; read: docker logs $CONTAINER_NAME" ;;
      starting)  info "container is inside its health start window (custom-node
  requirements and the GPU gates run before main.py binds the port)" ;;
    esac
  else
    info "container not running"
  fi
  # Real per-call SageAttention fallbacks. The launch-time gate proves the
  # kernel runs on a synthetic shape, but ComfyUI silently swaps in PyTorch
  # attention per call when a specific runtime shape fails — visible only in
  # the live server's logs. total > benign (benign = 'Unsupported head_dim', a
  # model-architecture limit) means a real regression (e.g. Triton's JIT shim
  # broken), up to ~18x slower sampling. Warn, not fail: the install isn't
  # broken, this session's sampling is just degraded.
  if [[ -n "$cid" ]]; then
    local _sflog sfc total benign
    _sflog="$(mktemp)"
    docker logs "$cid" >"$_sflog" 2>&1 || true
    sfc="$(sage_fallback_counts "$_sflog")"
    total="${sfc%% *}"; benign="${sfc##* }"
    rm -f "$_sflog"
    if (( total > benign )); then
      warn "SageAttention fell back to PyTorch on $((total - benign)) real call(s) this session — degraded sampling (docker logs $CONTAINER_NAME)"
    else
      ok "SageAttention: no degraded fallbacks in the running container's logs"
    fi
  fi
  if [[ -n "$(swapon --noheadings 2>/dev/null)" ]]; then
    warn "swap is ENABLED on the host — heavy workloads can freeze the box ($0 tune)"
  else
    ok "swap disabled on the host"
  fi
  # Informational, not pass/fail: when the newest backup was taken. The -d
  # gate covers the never-backed-up install; the || true covers a nonzero
  # find/head pipeline status under pipefail. Both are load-bearing.
  local newest_line="" newest_backup backup_age age_txt
  [[ -d "$BASE_DIR/backups" ]] && newest_line="$(find "$BASE_DIR/backups" \
    -maxdepth 1 -name 'spark-backup-*.tgz' -printf '%T@ %p\n' 2>/dev/null \
    | sort -rn | head -1 || true)"
  if [[ -n "$newest_line" ]]; then
    newest_backup="${newest_line#* }"
    backup_age=$(( ($(date +%s) - ${newest_line%%.*}) / 86400 ))
    age_txt="$backup_age days old"
    [[ "$backup_age" -eq 0 ]] && age_txt="today"
    [[ "$backup_age" -eq 1 ]] && age_txt="1 day old"
    info "Backup: $(basename "$newest_backup") ($age_txt)"
  else
    info "Backup: none in backups/ (run: $0 backup)"
  fi

  docker image inspect "$CONTAINER_IMAGE:latest" >/dev/null 2>&1 \
    || die "image missing — the GPU gates need it; run: $0 install"
  log "Running the GPU gates inside a throwaway container"
  # Same live gates the native doctor runs, executed in the image itself:
  # what passes here is exactly what the entrypoint will see at launch.
  local gate_rc=0
  docker run --rm -i --gpus all --entrypoint bash "$CONTAINER_IMAGE:latest" \
    -s -- "$GATE_LIBS" <<'EOS' || gate_rc=$?
set -uo pipefail
ok()   { printf '  \033[1;32m[PASS]\033[0m %s\n' "$*"; }
bad()  { printf '  \033[1;31m[FAIL]\033[0m %s\n' "$*"; fails=$((fails+1)); }
log()  { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }
fails=0
# The gate library moved from mods/_lib/mod_common.sh to gb10.sh on
# 2026-08-08, and THIS BLOCK RUNS INSIDE WHATEVER IMAGE IS TAGGED :latest,
# which after 'update --rollback' is an older one that has only the old path.
# Sourcing the new name unconditionally left every gate undefined and made
# doctor report a healthy rolled-back image as broken — a false alarm at the
# exact moment the user is already worried (golden rule 5). Try both.
gate_lib=""
for c in $1; do [[ -r "$c" ]] && { gate_lib="$c"; break; }; done
[[ -n "$gate_lib" ]] || { echo "  no gate library in this image (looked in: $1)"; exit 1; }
source "$gate_lib"

log "entrypoint"
# doctor runs with --entrypoint bash, so it overrides the image's own
# ENTRYPOINT and would pass every gate on an image that cannot start at all.
# A non-executable entrypoint used to reach users that way (see the Dockerfile
# --chmod note); check it explicitly from inside the container we already have.
if [[ -x /opt/spark/entrypoint.sh ]]; then ok "/opt/spark/entrypoint.sh is executable"
else bad "/opt/spark/entrypoint.sh is not executable — the container cannot start; rebuild the image (spark-comfyui.sh update)"; fi

log "torch / CUDA"
if python - <<'PY'
import torch
print(f"  torch {torch.__version__} | compiled CUDA {torch.version.cuda}")
assert (torch.version.cuda or "").startswith("13")
assert torch.cuda.is_available()
cap = torch.cuda.get_device_capability(0)
print(f"  device: {torch.cuda.get_device_name(0)} | sm_{cap[0]}{cap[1]}")
PY
then ok "torch is the cu130 CUDA build and sees the GPU"
else torch_cuda_diag; bad "torch cannot use the GPU — the diag lines above name the cause"
fi

log "SageAttention (live kernel)"
if sage_kernel_ok; then ok "sm_121 kernel runs"
else bad "kernel failed — rebuild the image (spark-comfyui.sh update)"; fi

log "onnxruntime GPU"
if onnx_gpu_ok; then ok "CUDAExecutionProvider available"
else bad "GPU provider missing — rebuild the image (spark-comfyui.sh update)"; fi

log "NVFP4 (comfy-kitchen forced cuda backend)"
if kitchen_nvfp4_ok; then ok "forced NVFP4 quantize+matmul passed"
else bad "NVFP4 gate failed on the cuda backend"; fi

echo
if [[ "$fails" -eq 0 ]]; then echo "All container gates passed."
else echo "$fails gate(s) FAILED."; exit 1; fi
EOS
  # Last, because it is the only slow check here and everything above should
  # have reported before you wait three minutes for this one.
  if (( cold )); then cold_build_check; fi
  echo
  if [[ "$FAIL" -eq 0 && "$gate_rc" -eq 0 ]]; then
    echo "Host checks: $PASS passed. Everything healthy."
  else
    echo "Host checks: $PASS passed, $FAIL failed; GPU gates $( [[ $gate_rc -eq 0 ]] && echo passed || echo FAILED )."
    return 1
  fi
}

# =============================================================================
#  cluster — dgx-monarch across several Sparks, in containers
# =============================================================================
# Upstream dgx-monarch is a bare-metal install: a checkout in custom_nodes,
# workers as systemd user units, and 'dgxm up/down/setup/update' driving them
# over ssh. Here the image carries dgx-monarch (the 'cluster' Dockerfile
# stage), every Spark runs a worker CONTAINER with a docker restart policy, and
# the image moves between Sparks whole, so every rank runs identical source,
# which dgx-monarch's attach insists on. dgxm's read-only commands (doctor,
# status, top) run inside the containers; its lifecycle commands assume the
# bare-metal layout and are refused with the container equivalent.

_cluster_read() {
  python3 "$LIB_DIR/cluster_read.py" "$CLUSTER_CONF" "$@"
}

_need_cluster() {
  [[ -f "$CLUSTER_CONF" ]] \
    || die "no cluster config at $CLUSTER_CONF — create one with: $0 cluster init"
  [[ "${SPARK_CLUSTER:-1}" != "0" ]] \
    || die "SPARK_CLUSTER=0 forces stand-alone mode; unset it to use the cluster commands"
}

# ssh destination for one [[hosts]] row, honouring its ssh_user.
_cluster_dest() { echo "${2:+$2@}$1"; }

# BatchMode: a host without key auth must fail, not sit at a password prompt
# halfway through a 15 GB image stream.
_cluster_ssh() {
  local dest="$1"; shift
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$dest" "$@"
}

# This Spark's own [[hosts]] row as "name<TAB>address", or nothing.
_cluster_local_row() {
  # shellcheck disable=SC2046
  _cluster_read local $(hostname -I 2>/dev/null) 2>/dev/null || true
}

# The non-local [[hosts]] rows, "name<TAB>address<TAB>ssh_user" each.
_cluster_remote_rows() {
  local local_name rows
  local_name="$(_cluster_local_row | cut -f1)"
  rows="$(_cluster_read hosts)" || die "cannot read $CLUSTER_CONF (see above)"
  awk -F'\t' -v me="$local_name" '$1 != me' <<<"$rows"
}

cmd_cluster() {
  local sub="${1:-}"
  shift || true
  case "$sub" in
    init)   cluster_init "$@" ;;
    worker) cluster_worker "$@" ;;
    push)   cluster_push "$@" ;;
    status) cluster_status "$@" ;;
    dgxm)   cluster_dgxm "$@" ;;
    models) cluster_models "$@" ;;
    *) die "usage: $0 cluster init | worker [--restart|--disable] | push [--no-restart] [HOST...] | status | dgxm ARGS... | models list|sync ..." ;;
  esac
}

# The driver container's ssh identity: a key that exists only for the
# cluster, so the custom nodes sharing that container see this key and
# nothing else of yours. known_hosts starts as a copy of yours, because
# BatchMode ssh refuses unknown hosts and you have usually reached the
# workers from here already. Idempotent: an existing directory is kept.
_cluster_init_ssh() {
  if [[ ! -f "$CLUSTER_SSH_DIR/id_ed25519" ]]; then
    command -v ssh-keygen >/dev/null 2>&1 || die "ssh-keygen not found (install openssh-client)"
    mkdir -p "$CLUSTER_SSH_DIR"
    chmod 700 "$CLUSTER_SSH_DIR"
    ssh-keygen -q -t ed25519 -N "" -C "spark-comfyui-cluster@$(hostname)" \
      -f "$CLUSTER_SSH_DIR/id_ed25519"
    [[ -f "$HOME/.ssh/known_hosts" ]] \
      && cp "$HOME/.ssh/known_hosts" "$CLUSTER_SSH_DIR/known_hosts"
    log "Created the cluster ssh key in $CLUSTER_SSH_DIR"
  else
    info "cluster ssh key already present in $CLUSTER_SSH_DIR"
  fi
  cat <<EOF
  Authorize it on EVERY Spark (this one too: the driver probes its own
  worker by its fabric address), appending to ~/.ssh/authorized_keys:
    $(cat "$CLUSTER_SSH_DIR/id_ed25519.pub")
  Then make sure each fabric address is a known host for the driver:
    ssh-keyscan -H <fabric-ip> ... >> $CLUSTER_SSH_DIR/known_hosts
EOF
}

# Seed a container-mode cluster.toml. Never overwrites: this file is the
# cluster switch and holds the fabric addresses, so a re-run must not wipe it
# (a re-run is still useful: it prints the key to authorize again).
cluster_init() {
  _cluster_init_ssh
  if [[ -f "$CLUSTER_CONF" ]]; then
    info "$CLUSTER_CONF already exists — kept as is (move it aside to re-seed)"
    return 0
  fi
  cat > "$CLUSTER_CONF" <<EOF
# spark-cluster.toml — dgx-monarch cluster config, container mode.
# This file's EXISTENCE switches spark-comfyui into cluster mode: the image
# gains dgx-monarch and the containers run on the host network. Delete it (or
# SPARK_CLUSTER=0) to go back to stand-alone. It is mounted read-only as
# dgx-monarch's cluster.toml; full key reference:
#   https://github.com/Deen-Media/dgx-monarch/blob/main/docs/CLUSTER.md
#
# Use the SAME file on every Spark. Replace every 192.0.2.x address (they are
# documentation-only) with your fabric (ConnectX) addresses.
#
# SECURITY: the Monarch attach API has no peer authentication and actors open
# secondary dynamic ports. The fabric must be a dedicated network with ALL
# traffic on that interface source-restricted to these hosts; a rule for port
# 26600 alone is not enough. Read upstream SECURITY.md#fabric-trust-boundary.

[cluster]
# This (driver) Spark's fabric IP, port 0.
client_bind = "tcp://192.0.2.11:0"
# A switch-connected RoCE fabric. For two Sparks on one direct cable,
# "dgx-spark-pair" is the profile upstream measured.
fabric_profile = "generic-roce"
# Required acknowledgement of the trust boundary above.
transport_security = "trusted_fabric"
nccl_master_addr = "192.0.2.11"
nccl_master_port = 29777
# Container mode: do not change these two.
#  python    — the driver container has this path baked in; on each host,
#              '$0 cluster worker' installs a shim there that runs the
#              probe inside the worker container.
#  auto_heal — dgx-monarch's heal restarts a bare-metal worker service; the
#              worker containers heal through their docker restart policy.
python = "~/$MONARCH_PY_REL"
auto_heal = false
# ComfyUI root inside the driver and worker containers (the image path).
comfy_dir = "/opt/ComfyUI"
# The cluster-only key 'cluster init' created. Inside the driver container
# ~/.ssh is $CLUSTER_SSH_DIR, mounted read-only.
ssh_key = "~/.ssh/id_ed25519"
# rdma_latent_return = false   # off by default upstream; see docs/DESIGN.md

# One entry per Spark, in rank order; the FIRST is the NCCL master and should
# be the Spark that runs ComfyUI. 'name' is what ssh dials (use the fabric IP
# so the driver can tell which host is itself); every host declares the same
# gpus count. Workers on all of them, including the driver's own Spark.
# ssh_user is required in container mode: the driver container's ssh client
# runs as 'comfy', so without it every probe would log in as comfy. Seeded with
# the account that ran 'cluster init'; change a row whose Spark differs.
[[hosts]]
name = "192.0.2.11"
address = "tcp://192.0.2.11:26600"
gpus = 1
ssh_user = "$(id -un)"

[[hosts]]
name = "192.0.2.12"
address = "tcp://192.0.2.12:26600"
gpus = 1
ssh_user = "$(id -un)"

# [[hosts]]
# name = "192.0.2.13"
# address = "tcp://192.0.2.13:26600"
# gpus = 1
# ssh_user = "$(id -un)"

# generic-roce on its own sets only NCCL_DEBUG and a fixed GID index (3),
# which fails ("ibv_modify_qp ... Connection timed out") on a NIC whose RoCE v2
# GID sits elsewhere; -1 lets NCCL pick each NIC's own. Name your NICs below
# (check with: ibdev2netdev, ip -br link).
[fabric.generic-roce]
NCCL_IB_GID_INDEX = "-1"
NCCL_NET_GDR_LEVEL = "SYS"       # GB10 has no GPUDirect RDMA
# NCCL_SOCKET_IFNAME = "enp1s0f0np0"
# GLOO_SOCKET_IFNAME = "enp1s0f0np0"
# NCCL_IB_HCA = "rocep1s0f0,roceP2p1s0f0"
# UCX_NET_DEVICES = "enp1s0f0np0"

# ComfyUI settings applied in every actor process (Init-node widgets win):
# [worker_args]
# disable_pinned_memory = true
# reserve_vram_gb = 8.0
EOF
  # Hosts, fabric and key paths: dgxm doctor warns on a group/world-readable
  # config. The containers run as this same uid, so 0600 still reads.
  chmod 600 "$CLUSTER_CONF"
  log "Seeded $CLUSTER_CONF"
  cat <<EOF
  Next, on the driver Spark:
    1. edit the addresses (and [fabric.generic-roce] NICs) in that file
    2. copy it to the same path next to spark-comfyui.sh on every Spark
    3. $0 update              build the cluster image (dgx-monarch baked in)
    4. $0 cluster push        send that exact image to every other Spark
    5. $0 cluster worker      on EVERY Spark (push restarts remote ones)
    6. $0 run                 ComfyUI with the dgx-monarch nodes
    7. $0 cluster dgxm doctor
  Prerequisites: the cluster key above authorized on every Spark (it is
  what the driver CONTAINER uses); your own passwordless ssh from this host
  to every 'name' (what 'cluster push' uses); the same models and
  custom_nodes on every Spark.
EOF
}

# The host-side 'python' for dgx-monarch's per-host probes: docker exec into
# this Spark's worker container, which sees the host's /proc (--pid host) and
# the shared ledger. Written only if absent or ours, never over someone
# else's file at that path.
_cluster_install_shim() {
  local shim="$HOME/$MONARCH_PY_REL" marker="# spark-comfyui cluster shim"
  if [[ -e "$shim" ]] && ! grep -qF "$marker" "$shim" 2>/dev/null; then
    die "$shim exists and is not the spark-comfyui shim — move it aside first"
  fi
  mkdir -p "$(dirname "$shim")"
  cat > "$shim" <<EOF
#!/usr/bin/env bash
$marker — written by '$0 cluster worker'.
# dgx-monarch runs its per-host probes with cluster.toml's 'python'; this
# runs them inside the worker container, which shares this host's /proc.
#
# stdin is forwarded only when it was redirected for THIS call (a heredoc or
# a pipe: '"\$PYBIN" - <<EOF', '-c CODE <<EOF'). Probes arrive as
# 'ssh host bash -s' with the script on stdin, so a plain '"\$PYBIN" -c ...'
# inherits the rest of that script as its stdin, and 'docker exec -i' would
# swallow it: every later probe line silently never runs.
in0="\$(readlink /proc/self/fd/0 2>/dev/null || true)"
if [[ -n "\$in0" && "\$in0" == "\$(readlink "/proc/\$PPID/fd/0" 2>/dev/null || true)" ]]; then
  exec docker exec "$WORKER_NAME" python "\$@" </dev/null
fi
exec docker exec -i "$WORKER_NAME" python "\$@"
EOF
  chmod 755 "$shim"
}

cluster_worker() {
  need_docker
  _need_cluster
  local restart=0
  case "${1:-}" in
    --disable)
      if [[ -n "$(docker ps -aq -f "name=^${WORKER_NAME}$")" ]]; then
        docker rm -f "$WORKER_NAME" >/dev/null
        log "Worker disabled and container $WORKER_NAME removed"
      else
        info "no worker container to disable"
      fi
      return 0 ;;
    --restart) restart=1; shift ;;
  esac
  if [[ -n "$(docker ps -q -f "name=^${WORKER_NAME}$")" ]] && (( ! restart )); then
    info "worker $WORKER_NAME is already running (--restart recreates it)"
    return 0
  fi
  # This Spark's address comes from its own [[hosts]] row, so one file serves
  # every Spark. SPARK_WORKER_ADDRESS overrides, for a host whose fabric IP
  # 'hostname -I' does not list.
  local row
  if [[ -z "${SPARK_WORKER_ADDRESS:-}" ]]; then
    row="$(_cluster_local_row)"
    [[ -n "$row" ]] || die "no [[hosts]] entry in $CLUSTER_CONF has an address on this
Spark (local: $(hostname -I 2>/dev/null)) — fix the file, or set SPARK_WORKER_ADDRESS"
    SPARK_WORKER_ADDRESS="${row#*$'\t'}"
  fi
  _cluster_install_shim
  docker rm -f "$WORKER_NAME" >/dev/null 2>&1 || true
  _container_run_args worker
  log "Starting dgx-monarch worker $WORKER_NAME on $SPARK_WORKER_ADDRESS"
  docker run -d --restart unless-stopped "${CRUN_ARGS[@]}" \
    "$CONTAINER_IMAGE:latest" "$@" >/dev/null
  echo "  Health:  docker ps shows 'healthy' once the loop listens"
  echo "  Logs:    docker logs -f $WORKER_NAME"
  echo "  Disable: $0 cluster worker --disable"
}

# Stream this Spark's :latest to the other Sparks, so every rank runs the
# same bytes. A per-host rebuild would resolve its own ComfyUI master and pip
# set, and dgx-monarch refuses to attach ranks whose sources differ.
cluster_push() {
  need_docker
  _need_cluster
  local do_restart=1 hosts=() rows name user dest lid rid remote_script
  [[ "${1:-}" == "--no-restart" ]] && { do_restart=0; shift; }
  lid="$(docker image inspect -f '{{.Id}}' "$CONTAINER_IMAGE:latest" 2>/dev/null)" \
    || die "no $CONTAINER_IMAGE:latest here — build it first: $0 update"
  docker image inspect -f '{{index .Config.Labels "org.spark-comfyui.monarch-sha"}}' \
      "$CONTAINER_IMAGE:latest" | grep -q . \
    || die "$CONTAINER_IMAGE:latest is not a cluster image — run: $0 update"
  rows="$(_cluster_remote_rows)"
  if (( $# )); then
    hosts=("$@")
  else
    mapfile -t hosts < <(cut -f1 <<<"$rows")
  fi
  (( ${#hosts[@]} )) && [[ -n "${hosts[0]}" ]] || die "no other hosts in $CLUSTER_CONF"
  remote_script="${SPARK_REMOTE_SCRIPT:-$SELF}"
  for name in "${hosts[@]}"; do
    user="$(awk -F'\t' -v n="$name" '$1==n {print $3}' <<<"$rows")"
    dest="$(_cluster_dest "$name" "$user")"
    log "Pushing $CONTAINER_IMAGE:latest (${lid:7:12}) to $dest"
    rid="$(_cluster_ssh "$dest" docker image inspect -f '{{.Id}}' "$CONTAINER_IMAGE:latest" 2>/dev/null || true)"
    if [[ "$rid" == "$lid" ]]; then
      info "already identical on $dest"
    else
      # Same rollback point as 'update' leaves locally.
      [[ -n "$rid" ]] && _cluster_ssh "$dest" docker tag "$CONTAINER_IMAGE:latest" "$CONTAINER_IMAGE:previous"
      docker save "$CONTAINER_IMAGE:latest" | _cluster_ssh "$dest" docker load >/dev/null \
        || die "image transfer to $dest failed"
      rid="$(_cluster_ssh "$dest" docker image inspect -f '{{.Id}}' "$CONTAINER_IMAGE:latest" 2>/dev/null || true)"
      if [[ "$rid" != "$lid" ]]; then
        [[ "$(_cluster_ssh "$dest" docker info -f "'{{.Driver}}'" 2>/dev/null)" == overlayfs ]] \
          && die "$dest reports image ${rid:7:12} after the load, expected ${lid:7:12}: its Docker uses the
containerd image store, which gives the same image another ID. Switch it to the
classic store the other Sparks use, then push again:
  ssh $dest 'echo {\"features\": {\"containerd-snapshotter\": false}} | sudo tee /etc/docker/daemon.json && sudo systemctl restart docker'"
        die "$dest reports image ${rid:7:12} after the load, expected ${lid:7:12}"
      fi
      info "loaded; $dest now runs the same image (old one kept as :previous)"
    fi
    if (( do_restart )); then
      # The remote script reads the same env names, so an alternate install
      # (CONTAINER_IMAGE/CONTAINER_NAME overrides) restarts the matching worker.
      _cluster_ssh "$dest" "$(printf '%q ' env \
          "CONTAINER_IMAGE=$CONTAINER_IMAGE" "CONTAINER_NAME=$CONTAINER_NAME" \
          "$remote_script" cluster worker --restart)" \
        || warn "could not restart the worker on $dest — run there: $remote_script cluster worker --restart"
    fi
  done
  log "Every listed host has image ${lid:7:12}"
}

# What every Spark must agree on beyond the image, one line per host: kernel,
# ConnectX-7 firmware, Docker image store, active swap devices, and whether
# NVIDIA's ConnectX firmware manager is armed to reflash the NIC at boot.
_CLUSTER_HOST_PROBE='printf "kernel=%s cx7=%s docker=%s swap=%s nic-fw-manager=%s" "$(uname -r)" "$(cat /sys/class/infiniband/rocep1s0f0/fw_ver 2>/dev/null || echo none)" "$(docker info -f "{{.Driver}}" 2>/dev/null)" "$(swapon --noheadings --show=NAME 2>/dev/null | wc -l)" "$(s=$(systemctl is-enabled nvidia-spark-mlnx-firmware-manager 2>/dev/null); echo "${s:-absent}")"'

cluster_status() {
  need_docker
  _need_cluster
  local lid msha row rows name user dest rid rmsha state line base rbase
  hdr "Cluster ($CLUSTER_CONF)"
  lid="$(docker image inspect -f '{{.Id}}' "$CONTAINER_IMAGE:latest" 2>/dev/null || true)"
  msha="$(docker image inspect -f '{{index .Config.Labels "org.spark-comfyui.monarch-sha"}}' \
           "$CONTAINER_IMAGE:latest" 2>/dev/null || true)"
  echo "  image: ${lid:7:12} dgx-monarch ${msha:0:12}"
  [[ -n "$msha" ]] || echo "  (not a cluster image — build it: $0 update)"
  # The literal ~ is the point: it is compared against the config text.
  # shellcheck disable=SC2088
  while IFS= read -r line; do
    [[ "$line" == WARN$'\t'* ]] && warn "${line#WARN$'\t'}"
  done < <(_cluster_read check "~/$MONARCH_PY_REL" || true)
  row="$(_cluster_local_row)"
  state="$(docker inspect -f '{{.State.Status}}{{if .State.Health}} ({{.State.Health.Status}}){{end}}' \
             "$WORKER_NAME" 2>/dev/null || echo "not created")"
  echo "  this Spark: ${row:-no [[hosts]] entry matches} — worker $state"
  base="$(bash -c "$_CLUSTER_HOST_PROBE" 2>/dev/null)"
  echo "  host baseline: $base"
  rows="$(_cluster_remote_rows)"
  while IFS=$'\t' read -r name _ user; do
    [[ -n "$name" ]] || continue
    dest="$(_cluster_dest "$name" "$user")"
    rbase="$(_cluster_ssh "$dest" "$_CLUSTER_HOST_PROBE" 2>/dev/null </dev/null || true)"
    if [[ -n "$rbase" && "$rbase" != "$base" ]]; then
      warn "$name host differs from this Spark: $rbase
  Every Spark should run the same kernel, ConnectX firmware and Docker image
  store, with swap off and NVIDIA's ConnectX firmware manager disabled (it can
  reflash the NIC at boot and its tool has crashed a kernel mid-render)."
    fi
    rid="$(_cluster_ssh "$dest" docker image inspect -f '{{.Id}}' "$CONTAINER_IMAGE:latest" 2>/dev/null </dev/null || true)"
    state="$(_cluster_ssh "$dest" docker inspect -f "'{{.State.Status}}{{if .State.Health}} ({{.State.Health.Status}}){{end}}'" \
               "$WORKER_NAME" 2>/dev/null </dev/null || echo "unknown")"
    if [[ -z "$rid" ]]; then
      echo "  $name: unreachable or no image"
    elif [[ "$rid" == "$lid" ]]; then
      echo "  $name: same image — worker $state"
    else
      rmsha="$(_cluster_ssh "$dest" docker image inspect -f "'{{index .Config.Labels \"org.spark-comfyui.monarch-sha\"}}'" \
                 "$CONTAINER_IMAGE:latest" 2>/dev/null </dev/null || true)"
      echo "  $name: DIFFERENT image ${rid:7:12} (dgx-monarch ${rmsha:0:12}) — worker $state; sync: $0 cluster push $name"
    fi
  done <<<"$rows"
}

# --- cluster models: compare and copy model files between the Sparks ------
# Every rank loads the same relative paths, but each Spark has its own disk.
# Each host is indexed by its own copy of this script ('cluster models
# index'), so its own spark-mounts.conf and DATA_DIR decide where models/
# is. Copies only ever add missing files: nothing is overwritten or deleted.

# This Spark's models folder, resolved exactly as a launch resolves it. It
# must exist already; the copy fills it, it never creates it.
_models_root() {
  local root
  resolve_mounts
  root="$(_mount_path models)"
  [[ -d "$root" ]] || die "the models folder does not exist: $root"
  readlink -f "$root"
}

# "<path relative to models/>\t<bytes>" per file, following symlinks. Hidden
# entries are skipped, which also hides rsync's in-flight temp files, and so
# are unfinished downloads: a copied .partial is only a broken file twice.
_models_index() {
  find -L "$1" -mindepth 1 \( -name '.*' -prune \) -o \( -type f \
      ! \( -name '*.partial' -o -name '*.part' -o -name '*.incomplete' \
           -o -name '*.aria2' -o -name '*.crdownload' \) -printf '%P\t%s\n' \) \
      2>/dev/null | awk -F'\t' 'NF == 2' || true
}

# Index this Spark and every reachable [[hosts]] entry. Sets MODEL_HOSTS
# (labels, this Spark first), MODEL_ROOT/MODEL_DEST (label -> models path /
# ssh destination) and MODEL_INDEX ("label\tpath\tbytes" lines).
_cluster_models_scan() {
  local me root rows name user dest out remote_script
  declare -gA MODEL_ROOT=() MODEL_DEST=()
  MODEL_HOSTS=() MODEL_INDEX=""
  me="$(_cluster_local_row | cut -f1)"
  me="${me:-this-spark}"
  root="$(_models_root)"
  MODEL_HOSTS+=("$me"); MODEL_ROOT[$me]="$root"; MODEL_DEST[$me]=""
  MODEL_INDEX+="$(_models_index "$root" | awk -v h="$me" '{print h "\t" $0}')"$'\n'
  rows="$(_cluster_remote_rows)"
  remote_script="${SPARK_REMOTE_SCRIPT:-$SELF}"
  while IFS=$'\t' read -r name _ user; do
    [[ -n "$name" ]] || continue
    dest="$(_cluster_dest "$name" "$user")"
    out="$(_cluster_ssh "$dest" "$(printf '%q ' "$remote_script" cluster models index)" </dev/null)" \
      || { warn "$name: could not list its models (see above); skipped"; continue; }
    root="$(awk -F'\t' '$1 == "ROOT" {print $2; exit}' <<<"$out")"
    [[ -n "$root" ]] \
      || { warn "$name: no models listing — is $remote_script there and up to date (git pull)? skipped"; continue; }
    MODEL_HOSTS+=("$name"); MODEL_ROOT[$name]="$root"; MODEL_DEST[$name]="$dest"
    MODEL_INDEX+="$(awk -F'\t' -v h="$name" '$1 == "F" && NF == 3 {print h "\t" $2 "\t" $3}' <<<"$out")"$'\n'
  done <<<"$rows"
}

_cluster_models_usage() {
  die "usage: $0 cluster models list [--missing] [PATTERN...]
       $0 cluster models sync [--from HOST] [--to HOST]... [--dry-run] PATTERN...
PATTERN is part of the path under models/ (case-insensitive), or a glob such
as 'diffusion_models/*h3*' or '*.safetensors' matched against the path or
the file name."
}

cluster_models() {
  local sub="${1:-list}" root
  shift || true
  case "$sub" in
    # Machine-readable, for the scan above when it runs on another Spark.
    index)
      root="$(_models_root)"
      printf 'ROOT\t%s\n' "$root"
      _models_index "$root" | awk '{print "F\t" $0}'
      ;;
    list) cluster_models_list "$@" ;;
    sync) cluster_models_sync "$@" ;;
    *)    _cluster_models_usage ;;
  esac
}

cluster_models_list() {
  _need_cluster
  local a
  for a in "$@"; do
    [[ "$a" == -* && "$a" != "--missing" ]] && _cluster_models_usage
  done
  _cluster_models_scan
  hdr "Models on ${#MODEL_HOSTS[@]} host(s)"
  python3 "$LIB_DIR/cluster_models.py" list "$(IFS=,; echo "${MODEL_HOSTS[*]}")" "$@" <<<"$MODEL_INDEX"
}

cluster_models_sync() {
  _need_cluster
  local from="" to=() patterns=() dry=0 me t h plan files bytes line size rsh
  local -a list
  while (( $# )); do
    case "$1" in
      --from)      from="${2:-}"; shift ;;
      --from=*)    from="${1#*=}" ;;
      --to)        to+=("${2:-}"); shift ;;
      --to=*)      to+=("${1#*=}") ;;
      -n|--dry-run) dry=1 ;;
      -*)          _cluster_models_usage ;;
      *)           patterns+=("$1") ;;
    esac
    shift
  done
  (( ${#patterns[@]} )) || _cluster_models_usage
  command -v rsync >/dev/null 2>&1 || die "rsync not found on this Spark (apt install rsync)"
  _cluster_models_scan
  me="${MODEL_HOSTS[0]}"
  from="${from:-$me}"
  [[ " ${MODEL_HOSTS[*]} " == *" $from "* ]] \
    || die "--from $from: not a reachable [[hosts]] name (have: ${MODEL_HOSTS[*]})"
  if (( ! ${#to[@]} )); then
    # Send to everyone, or pull here.
    if [[ "$from" == "$me" ]]; then to=("${MODEL_HOSTS[@]:1}"); else to=("$me"); fi
  fi
  (( ${#to[@]} )) || die "no other reachable host to copy to"
  for t in "${to[@]}"; do
    [[ " ${MODEL_HOSTS[*]} " == *" $t "* ]] \
      || die "--to $t: not a reachable [[hosts]] name (have: ${MODEL_HOSTS[*]})"
    [[ "$t" != "$from" ]] || die "--to $t is the source"
    [[ "$from" == "$me" || "$t" == "$me" ]] \
      || die "copies run between this Spark and one other; to send $from -> $t, run this on $from"
  done
  plan="$(python3 "$LIB_DIR/cluster_models.py" plan "$(IFS=,; echo "${MODEL_HOSTS[*]}")" \
            "$from" "${patterns[@]}" <<<"$MODEL_INDEX")" \
    || die "nothing on $from matches: ${patterns[*]}"
  rsh="ssh -o BatchMode=yes -o ConnectTimeout=10"
  for t in "${to[@]}"; do
    while IFS=$'\t' read -r line size; do
      warn "$t has $line at another size ($(numfmt --to=iec "$size" 2>/dev/null || echo "${size}B")); left alone — remove or rename it there to copy it again"
    done < <(awk -F'\t' -v t="$t" '$1 == "DIFF" && $2 == t {print $3 "\t" $5}' <<<"$plan")
    list=()
    bytes=0
    while IFS=$'\t' read -r _ h line size; do
      list+=("$line")
      bytes=$((bytes + size))
    done < <(awk -F'\t' -v t="$t" '$1 == "COPY" && $2 == t' <<<"$plan")
    if (( ! ${#list[@]} )); then
      info "$t already has every matching file from $from"
      continue
    fi
    log "$from -> $t: ${#list[@]} file(s), $(numfmt --to=iec "$bytes" 2>/dev/null || echo "${bytes}B")"
    printf '    %s\n' "${list[@]}"
    (( dry )) && continue
    # No --partial: an interrupted file is never left under its real name,
    # so a re-run copies it again instead of skipping a truncated model.
    if [[ "$from" == "$me" ]]; then
      files="${MODEL_ROOT[$me]}/" ; h="${MODEL_DEST[$t]}:${MODEL_ROOT[$t]}/"
    else
      files="${MODEL_DEST[$from]}:${MODEL_ROOT[$from]}/" ; h="${MODEL_ROOT[$me]}/"
    fi
    # --omit-dir-times: folders a container created can be root-owned, and
    # stamping their mtime fails (exit 23) after every file has landed.
    rsync -rtLs --omit-dir-times --ignore-existing --info=progress2 -e "$rsh" \
        --files-from=<(printf '%s\n' "${list[@]}") "$files" "$h" \
      || die "copy $from -> $t failed. Finished files are complete; re-run to copy the rest"
  done
  (( dry )) && info "dry run: nothing copied"
  return 0
}

# dgxm inside a running container: the driver if it runs here, else this
# Spark's worker. Never a throwaway container, because the entrypoint is what
# gives the calling uid a passwd entry, and ssh refuses to run without one.
cluster_dgxm() {
  need_docker
  _need_cluster
  case "${1:-}" in
    up|restart|setup|init|install-service)
      die "'dgxm ${1}' manages bare-metal workers; here a worker is a container: $0 cluster worker" ;;
    down|uninstall)
      die "'dgxm ${1}' manages bare-metal workers; stop this Spark's worker with: $0 cluster worker --disable" ;;
    update)
      die "'dgxm update' rewrites a bare-metal checkout; dgx-monarch updates with the image: $0 update && $0 cluster push" ;;
    launcher)
      die "'dgxm launcher' installs a host command for a bare-metal venv; use: $0 cluster dgxm ..." ;;
    "") die "usage: $0 cluster dgxm doctor|status|top|... (runs dgxm in the container)" ;;
  esac
  local ctr=""
  if [[ -n "$(docker ps -q -f "name=^${CONTAINER_NAME}$")" ]]; then
    ctr="$CONTAINER_NAME"
  elif [[ -n "$(docker ps -q -f "name=^${WORKER_NAME}$")" ]]; then
    ctr="$WORKER_NAME"
    info "ComfyUI is not running here — using the worker container (it has no ssh keys, so remote checks may fail)"
  else
    die "neither $CONTAINER_NAME nor $WORKER_NAME is running — start one: $0 run | $0 cluster worker"
  fi
  local tty=(-i)
  [[ -t 0 && -t 1 ]] && tty+=(-t)
  docker exec "${tty[@]}" "$ctr" dgxm --config /home/comfy/.config/dgx-monarch/cluster.toml "$@"
}

# -------------------------------- Libraries ---------------------------------
# Code that only POPULATES an install, as opposed to operating it. Everything
# operational (the docker lifecycle, doctor, status/watch, tune,
# backup/restore) stays in this file however big it gets, because it touches
# the image, the container or the host. lib/recipes.sh touches none of the
# three.
#
# Everything under lib/ is internal: sourced or called by this script, never
# by a person. The user-facing surface is exactly one executable file, this
# one, and 'recipe' is a subcommand of it like every other command.
#
# Sourced, never executed: lib/recipes.sh defines functions and has no
# dispatch of its own, so it needs no execute bit — one less mode to lose in
# transit than container/entrypoint.sh had. Relocatable like everything else,
# from BASE_DIR (golden rule 2). A missing file dies loudly rather than
# silently leaving a command undefined (golden rule 5).
LIB_DIR="${LIB_DIR:-$BASE_DIR/lib}"
[[ -r "$LIB_DIR/recipes.sh" ]] \
  || die "missing $LIB_DIR/recipes.sh
lib/, mods/ and container/ must sit next to the script — re-clone or re-pull."
# shellcheck disable=SC1091
source "$LIB_DIR/recipes.sh"

# ------------------------------- Dispatch -----------------------------------
# Sourced rather than executed (test harnesses source this file for its
# function definitions): stop here, never dispatch.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then return 0; fi

# --mounts PATH: use a different mounts config for this invocation, the flag
# form of MOUNTS_CONF. Scanned out of the argument list before dispatch, so
# it works with every command, in any position, and never reaches main.py
# through 'run'. Strict about the path on purpose: naming a config that is
# not there is a typo, and silently falling back to defaults would mount the
# wrong content — the same reasoning as the mount validation in
# resolve_mounts.
_argv=() _mounts_flag="" _bf16vae_flag=""
while (( $# )); do
  case "$1" in
    --mounts)
      shift
      (( $# )) || die "--mounts needs a path to a mounts config file"
      _mounts_flag="$1"
      ;;
    --mounts=*) _mounts_flag="${1#*=}" ;;
    # Flag form of SPARK_BF16_VAE=0, scanned out here for the same reason as
    # --mounts: 'run' forwards everything it does not recognise to main.py.
    --no-bf16-vae) _bf16vae_flag=0 ;;
    *)          _argv+=("$1") ;;
  esac
  shift
done
set -- "${_argv[@]}"
if [[ -n "$_mounts_flag" ]]; then
  [[ -f "$_mounts_flag" ]] || die "--mounts: no such file: $_mounts_flag
(a named config must exist; refusing to fall back to defaults silently)"
  MOUNTS_CONF="$(readlink -f "$_mounts_flag")"
fi
# Exported, not just set: _container_run_args passes it with a bare
# '-e SPARK_BF16_VAE', which takes the value from this process's environment.
[[ -n "$_bf16vae_flag" ]] && export SPARK_BF16_VAE="$_bf16vae_flag"
unset _argv _mounts_flag _bf16vae_flag

CMD="${1:-}"
shift || true
# Banner on every invocation; --version excepted (kept one-line parseable).
case "$CMD" in
  -v|--version|version) ;;
  *) banner ;;
esac
case "$CMD" in
  install)  cmd_install ;;
  run)      cmd_run "$@" ;;
  service)  cmd_service "$@" ;;
  stop)     cmd_stop ;;
  update)   cmd_update "$@" ;;
  doctor)   cmd_doctor "$@" ;;
  status)   cmd_status "$@" ;;
  tune)     cmd_tune "$@" ;;
  backup)   cmd_backup "$@" ;;
  restore)  cmd_restore "$@" ;;
  prune)    cmd_prune "$@" ;;
  reset)    cmd_reset "$@" ;;
  recipe)   cmd_recipe "$@" ;;
  cluster)  cmd_cluster "$@" ;;
  shell)    cmd_shell ;;
  # --- hidden backward-compat aliases (old command spellings still work) ---
  verify)   cmd_doctor "$@" ;;
  monitor)  cmd_status --watch ;;
  rollback) cmd_update --rollback ;;
  ""|-h|--help|help) usage ;;
  -v|--version|version) echo "spark-comfyui $VERSION" ;;
  *) die "Unknown command: $CMD (try: install | run | service | stop | update | doctor | status | tune | recipe | cluster | backup | restore | prune | reset | shell)" ;;
esac
