"""When the cluster cannot take a render: repair it, and say so only when that fails.

dgx-monarch refuses to attach in states it cannot leave by itself in our
setup. Its own fix for them (docs/TROUBLESHOOTING.md #2) is to restart every
worker loop together: each restarted loop serves a new proc id, and a ComfyUI
that stayed up attaches again by the new ids. dgx-monarch's own auto-heal is
off here, because it would start bare-metal worker services rather than our
worker containers, so this module does that step itself.

On an attach refusal during a cluster sample:

1. Check every host in cluster.toml: a plain TCP connect to its SSH port (the
   worker's own port is never opened).
2. Every Spark answers: restart the worker container on every Spark at once
   (this script's `cluster worker --restart`, over the cluster's ssh key),
   wait until each is healthy, and run the sample once more. The render goes
   on without the user doing anything.
3. A Spark does not answer, the repair fails, or the retry is refused again:
   raise one error that names each Spark's state and the one thing left to do.
   dgx-monarch's original error stays chained underneath it, in the log.

SPARK_CLUSTER_HEAL=0 skips step 2 (the clear error stays).
"""

from __future__ import annotations

import logging
import os
import shlex
import socket
import subprocess
import threading
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

log = logging.getLogger("spark.cluster_errors")

CLUSTER_CONF = os.path.expanduser("~/.config/dgx-monarch/cluster.toml")
PROBE_PORT = 22
PROBE_TIMEOUT_S = 3.0
RESTART_TIMEOUT_S = 180
HEALTHY_TIMEOUT_S = 240
STATS = {"attach_failures": 0, "heals": 0, "heals_ok": 0, "reported": 0}
_heal_lock = threading.Lock()

# Phrases dgx-monarch uses when it cannot attach to, use or replace the fleet.
_ATTACH_MARKERS = (
    "attach to workers",
    "attach failed",
    "the cached mesh cannot be used or replaced",
    "replacement is blocked",
)


class ClusterUnavailable(RuntimeError):
    """The cluster could not take this render; the message says why and what to do."""


def heal_enabled():
    return os.environ.get("SPARK_CLUSTER_HEAL", "1").strip().lower() not in (
        "0", "false", "no", "off")


def _attach_failure(exc):
    """The first exception in the chain that is a dgx-monarch attach refusal."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if type(exc).__name__ == "MeshAttachError":
            return exc
        text = str(exc).lower()
        if any(marker in text for marker in _ATTACH_MARKERS):
            return exc
        exc = exc.__cause__ or exc.__context__
    return None


def _conf():
    with open(CLUSTER_CONF, "rb") as fh:
        return tomllib.load(fh)


def _hosts(conf):
    hosts = []
    for entry in conf.get("hosts", []):
        address = entry.get("address", "")
        ip = urlparse(address).hostname
        if ip:
            hosts.append({"name": entry.get("name") or ip, "ip": ip,
                          "user": entry.get("ssh_user") or conf.get("cluster", {}).get("ssh_user")})
    return hosts


def _label(host):
    return host["name"] if host["name"] == host["ip"] else f'{host["name"]} ({host["ip"]})'


def _reachable(ip):
    try:
        with socket.create_connection((ip, PROBE_PORT), timeout=PROBE_TIMEOUT_S):
            return True
    except OSError:
        return False


def _probe(hosts):
    with ThreadPoolExecutor(max_workers=max(1, len(hosts))) as pool:
        return dict(zip((h["ip"] for h in hosts), pool.map(lambda h: _reachable(h["ip"]), hosts)))


def _ssh(conf, host, command, timeout):
    key = os.path.expanduser(conf.get("cluster", {}).get("ssh_key", "~/.ssh/id_ed25519"))
    target = f'{host["user"]}@{host["ip"]}' if host["user"] else host["ip"]
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "LogLevel=ERROR",
         "-i", key, "--", target, command],
        capture_output=True, text=True, timeout=timeout)


def _restart_workers(conf, hosts):
    """Restart the worker container on every Spark and wait until each is healthy.
    Returns a list of problems, empty when every worker is back."""
    local_cmd = os.environ.get("SPARK_WORKER_RESTART_LOCAL", "").strip()
    remote_cmd = os.environ.get("SPARK_WORKER_RESTART_REMOTE", "").strip()
    worker = os.environ.get("SPARK_WORKER_NAME", "").strip()
    if not (local_cmd and remote_cmd and worker):
        return ["this ComfyUI was started without the worker restart commands "
                "(SPARK_WORKER_RESTART_LOCAL/REMOTE, SPARK_WORKER_NAME), so it cannot restart the workers"]
    # This Spark is the one cluster.toml's client_bind names.
    here = urlparse(conf.get("cluster", {}).get("client_bind", "")).hostname
    health = f"docker inspect -f '{{{{.State.Health.Status}}}}' {shlex.quote(worker)}"

    def one(host):
        restart = local_cmd if host["ip"] == here else remote_cmd
        try:
            done = _ssh(conf, host, restart, RESTART_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return f"{_label(host)}: the worker restart did not finish in {RESTART_TIMEOUT_S} s"
        if done.returncode != 0:
            tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
            return f"{_label(host)}: the worker restart failed ({tail[0][:200]})"
        deadline = time.monotonic() + HEALTHY_TIMEOUT_S
        state = "?"
        while time.monotonic() < deadline:
            try:
                state = _ssh(conf, host, health, 30).stdout.strip()
            except subprocess.TimeoutExpired:
                state = "no answer"
            if state == "healthy":
                return None
            time.sleep(5)
        return f"{_label(host)}: the worker did not become healthy in {HEALTHY_TIMEOUT_S} s (last: {state})"

    with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        return [p for p in pool.map(one, hosts) if p]


def _report(hosts, reachable, detail, step, tried=None):
    lines = []
    for host in hosts:
        if not reachable.get(host["ip"], False):
            lines.append(f"  - {_label(host)}: NOT REACHABLE (no answer on its SSH port within "
                         f"{PROBE_TIMEOUT_S:.0f} s)")
        else:
            lines.append(f"  - {_label(host)}: reachable")
    if not hosts:
        lines.append("  - (the host list in cluster.toml could not be read)")
    parts = ["The cluster could not start this render.", *lines]
    if tried:
        parts += ["", "Automatic repair (restart every worker, then try again): " + tried]
    parts += ["", f"What to do: {step}", "", f"dgx-monarch said: {detail.splitlines()[0][:300]}"]
    STATS["reported"] += 1
    return ClusterUnavailable("\n".join(parts))


def clarify(run):
    """Run a cluster sample. On an attach refusal, repair the cluster and run it
    once more; raise a ClusterUnavailable only when that is not possible."""
    try:
        return run()
    except ClusterUnavailable:
        raise
    except Exception as exc:
        failure = _attach_failure(exc)
        if failure is None:
            raise
        STATS["attach_failures"] += 1
        error = _handle(failure, run)
        if error is None:
            raise
        if isinstance(error, tuple):  # the retry rendered
            return error[0]
        log.error("%s", error)
        raise error from exc


def _handle(failure, run):
    """None: re-raise the original. (result,): the retry rendered. Else the error to raise."""
    detail = str(failure)
    try:
        conf = _conf()
        hosts = _hosts(conf)
    except Exception as err:
        log.warning("cluster: could not read %s: %r", CLUSTER_CONF, err)
        conf, hosts = {}, []
    reachable = _probe(hosts) if hosts else {}
    down = [h for h in hosts if not reachable.get(h["ip"])]
    if down:
        names = ", ".join(_label(h) for h in down)
        return _report(hosts, reachable, detail,
                       f"bring {names} back (power, fabric cables). Once it answers, the next "
                       "render repairs the cluster by itself.")
    if not hosts:
        return _report(hosts, reachable, detail, "check that cluster.toml is mounted in this ComfyUI.")
    if not heal_enabled():
        return _report(hosts, reachable, detail,
                       "every Spark answers; restart the worker on every Spark "
                       "(automatic repair is off: SPARK_CLUSTER_HEAL=0).")
    if not _heal_lock.acquire(blocking=False):
        return _report(hosts, reachable, detail, "a repair is already running; queue the render again.")
    try:
        STATS["heals"] += 1
        log.warning("cluster: dgx-monarch could not attach (%s); every Spark answers, so "
                    "restarting the worker on every Spark and trying again",
                    detail.splitlines()[0][:200])
        started = time.monotonic()
        problems = _restart_workers(conf, hosts)
        if problems:
            return _report(hosts, reachable, detail,
                           "fix what the repair names above, then queue the render again.",
                           tried="; ".join(problems))
        log.warning("cluster: every worker restarted and healthy in %.0f s; trying the render again",
                    time.monotonic() - started)
    finally:
        _heal_lock.release()
    try:
        result = run()
    except Exception as again:
        if _attach_failure(again) is None:
            raise
        return _report(hosts, reachable, str(_attach_failure(again)),
                       "restart the cluster: ComfyUI and the worker on every Spark.",
                       tried="the workers restarted, but the attach was refused again")
    STATS["heals_ok"] += 1
    log.warning("cluster: repaired; the render attached after the worker restart")
    return (result,)


def status():
    return {"heal_enabled": heal_enabled(), **STATS}
