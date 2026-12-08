"""luda CLI: info | bench | train | launch."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shlex
import subprocess
import sys


def _info(a):
    from .runtime import device_info
    print(json.dumps(device_info(), indent=2, default=str))


def _bench(a):
    from . import bench, dist
    dist.init(a.backend)
    for r in bench.run_all(quick=a.quick):
        if dist.is_main():
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))


def _train(a):
    from .train import TrainConfig, train
    cfg = TrainConfig()
    if a.config:
        for k, v in json.load(open(a.config)).items():
            setattr(cfg, k, v)
    for f in dataclasses.fields(TrainConfig):
        v = getattr(a, f.name, None)
        if v is not None:
            setattr(cfg, f.name, v)
    train(cfg)


LUDA_HOME = os.environ.get("LUDA_HOME", "/Users/Shared/luda")  # same absolute path on every Mac


def _launch(a):
    """luda launch --hostfile hosts/fleet-tailscale.json -- train --model ...

    Runs `luda <cmd>` on every host of the hostfile with mlx.launch. Each Mac must have
    LUDA at LUDA_HOME (scripts/setup-mac.sh) - paths are passed quoted, so no ~.
    """
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    home = a.home or LUDA_HOME
    if a.detached:
        return _launch_detached(a, cmd, home)
    launcher = os.path.join(os.path.dirname(sys.executable), "mlx.launch")
    argv = [launcher, "--hostfile", a.hostfile, "--backend", a.backend,
            "--python", a.python or f"{home}/.venv/bin/python", "--cwd", a.cwd or home]
    for e in a.env or []:
        argv += ["--env", e]
    if a.verbose:
        argv.append("--verbose")
    if a.connections:
        argv += ["--connections-per-ip", str(a.connections)]
    argv += ["--", f"{home}/luda/_entry.py", *cmd]
    print("[luda] " + " ".join(shlex.quote(x) for x in argv), flush=True)
    sys.exit(subprocess.call(argv))


def _launch_detached(a, cmd, home):
    """Start rank i of the hostfile as its own background process ON host i (nohup, stdin closed, own log file).
    Nothing stays attached: a dropped ssh/Tailscale session cannot kill a rank (mlx.launch's ranks die with their
    ssh session - seen on a real 2-Mac run). Needs LUDA_COLLECTIVES=lccl: ranks find each
    other through LCCL's bootstrap, not through mlx.launch."""
    import json
    hosts = json.load(open(a.hostfile))
    env = dict(e.split("=", 1) for e in (a.env or []))
    if env.get("LUDA_COLLECTIVES") != "lccl":
        raise SystemExit("--detached needs --env LUDA_COLLECTIVES=lccl (plus LUDA_LCCL_MESH/LUDA_LCCL_BOOTSTRAP)")
    logdir = a.log_dir or f"{home}/runs/launch"
    py = a.python or f"{home}/.venv/bin/python"
    for i, h in enumerate(hosts):
        renv = {**env, "MLX_RANK": str(i), "MLX_WORLD_SIZE": str(len(hosts)), "PYTHONUNBUFFERED": "1"}
        envs = " ".join(f"{k}={shlex.quote(v)}" for k, v in renv.items())
        log = f"{logdir}/rank{i}.log"
        # macOS Local Network privacy: a process whose ssh session has ended gets "No route to host" to every LAN /
        # Thunderbolt peer (and its open flows break) - a plain nohup, launchctl submit or a system daemon all fail
        # (tested 2026-12-07). A process inside a LIVE sshd session is allowed, so each rank runs inside an ssh
        # session from the Mac to itself over 127.0.0.1: loopback cannot drop, and nothing depends on the launcher.
        # Needs passwordless `ssh 127.0.0.1` on every Mac (own key in authorized_keys, 127.0.0.1 in known_hosts).
        inner = (f"cd {shlex.quote(a.cwd or home)} || exit 1; exec env {envs} {shlex.quote(py)} "
                 f"{shlex.quote(home + '/luda/_entry.py')} {' '.join(shlex.quote(c) for c in cmd)} "
                 f"> {shlex.quote(log)} 2>&1 < /dev/null")
        # `;` not `&&` before nohup: `a && b && cmd &` backgrounds the whole list in a subshell that keeps our
        # stdout pipe open, so the launcher would wait forever (found on Mac 1, 2026-12-07).
        line = (f"mkdir -p {shlex.quote(logdir)}; nohup ssh -o BatchMode=yes -o ServerAliveInterval=30 "
                f"-o ServerAliveCountMax=1000000 127.0.0.1 {shlex.quote(inner)} "
                f"> {shlex.quote(log + '.ssh')} 2>&1 < /dev/null & echo $!")
        if h["ssh"] in ("127.0.0.1", "localhost", "::1"):
            pid = subprocess.check_output(["sh", "-c", line], start_new_session=True, text=True).strip()
        else:
            pid = subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", h["ssh"],
                                           line], text=True, timeout=60).strip()
        print(f"[luda] rank {i} on {h['ssh']}: pid {pid}, log {log}", flush=True)
    print(f"[luda] detached: follow with  tail -f {logdir}/rank0.log", flush=True)


def _tools_main(argv):
    """Parse host-only tools before the existing training CLI imports MLX."""
    p = argparse.ArgumentParser("luda")
    sub = p.add_subparsers(dest="sub", required=True)
    smi = sub.add_parser("smi", help="unprivileged Apple GPU status")
    smi.add_argument("--json", action="store_true")
    smi.add_argument("--loop", type=float, metavar="SECONDS")
    smi.add_argument("--fleet", metavar="HOSTFILE")
    smi.add_argument("--home", default=LUDA_HOME)
    smi.add_argument("--python")
    smi.add_argument("--cwd")
    prof = sub.add_parser("prof", help="merge and summarize Chrome traces")
    actions = prof.add_subparsers(dest="action", required=True)
    summary = actions.add_parser("summary")
    summary.add_argument("traces", nargs="+")
    summary.add_argument("-o", "--output", default="merged.trace.json")
    summary.add_argument("--gather", metavar="HOSTFILE",
                         help="first copy trace.rank<i>.json from host i of this hostfile (same path on every Mac)")
    doc = sub.add_parser("doctor", help="read-only preflight of every Mac in a hostfile")
    doc.add_argument("--hostfile", required=True)
    doc.add_argument("--mesh", help="LCCL mesh json: also test each rank can reach its peers' mesh addresses")
    doc.add_argument("--home", default=LUDA_HOME)
    a = p.parse_args(argv)
    if a.sub == "doctor":
        from .doctor import run as doctor_run
        sys.exit(doctor_run(a.hostfile, a.mesh, a.home))
    try:
        if a.sub == "smi":
            from .smi import run
            run(a)
        else:
            from .prof import summarize_traces, format_summary, gather_traces
            traces = gather_traces(a.gather, a.traces) if a.gather else a.traces
            print(format_summary(summarize_traces(traces, a.output)))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        p.error(str(exc))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("smi", "prof", "doctor"):
        return _tools_main(argv)

    p = argparse.ArgumentParser("luda")
    sub = p.add_subparsers(dest="sub", required=True)
    sub.add_parser("smi", help="unprivileged Apple GPU status")
    sub.add_parser("prof", help="merge and summarize Chrome traces")
    sub.add_parser("doctor", help="read-only preflight of every Mac in a hostfile")
    sub.add_parser("info").set_defaults(fn=_info)
    b = sub.add_parser("bench"); b.add_argument("--quick", action="store_true")
    b.add_argument("--backend", default="any"); b.set_defaults(fn=_bench)
    t = sub.add_parser("train"); t.add_argument("--config")
    from .train import TrainConfig
    for f in dataclasses.fields(TrainConfig):
        typ = f.type if isinstance(f.type, type) else eval(f.type)  # noqa: S307 (dataclass annotations)
        if typ is bool:
            t.add_argument("--" + f.name.replace("_", "-"), dest=f.name, action="store_const", const=True)
        elif typ is list:
            t.add_argument("--" + f.name.replace("_", "-"), dest=f.name, nargs="+")
        else:
            t.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=typ)
    t.set_defaults(fn=_train)
    l = sub.add_parser("launch"); l.add_argument("--hostfile", required=True)
    l.add_argument("--backend", default="ring"); l.add_argument("--python"); l.add_argument("--cwd")
    l.add_argument("--home"); l.add_argument("--verbose", action="store_true")
    l.add_argument("--connections", type=int, default=4, help="TCP connections per link (one flow cannot fill TB5)")
    l.add_argument("--env", action="append")
    l.add_argument("--detached", action="store_true",
                   help="start every rank as its own background process on its Mac (needs LUDA_COLLECTIVES=lccl)")
    l.add_argument("--log-dir", help="per-rank logs for --detached (default LUDA_HOME/runs/launch)")
    l.add_argument("cmd", nargs=argparse.REMAINDER)
    l.set_defaults(fn=_launch)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
