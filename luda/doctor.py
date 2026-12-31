"""luda doctor --hostfile H [--mesh M]: read-only preflight before a multi-Mac launch.

Every check maps to a launch that failed on 2026-12-07 (docs/r3/PLAN.md, section 0). Nothing is changed on any Mac.

  self-ssh     `ssh 127.0.0.1` works without a password (detached ranks run inside it: Local Network privacy)
  firewall     the macOS application firewall does not block incoming connections to the venv's Python
  reach        from inside a self-ssh session, each peer's mesh address accepts TCP on port 22
  memory       free %, memory-compressor size, swap: a full compressor gets the trainer jetsammed
  thermal      macOS thermal state (fair is fine; serious/critical will make ranks sit out)
"""

from __future__ import annotations

import json
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor

LOCAL = ("127.0.0.1", "localhost", "::1")

# Runs on each Mac (bash -s). Prints KEY=VALUE lines. Peers' mesh addresses arrive in $PEERS.
_PROBE = r'''
PY=$(readlink -f "$LUDA_HOME/.venv/bin/python" 2>/dev/null || python3 -c "import os,sys;print(os.path.realpath(sys.argv[1]))" "$LUDA_HOME/.venv/bin/python")
echo "python=$PY"
if ssh -n -o BatchMode=yes -o ConnectTimeout=5 127.0.0.1 true 2>/dev/null; then echo selfssh=ok; else echo selfssh=FAIL; fi
F=/usr/libexec/ApplicationFirewall/socketfilterfw
if $F --getglobalstate 2>/dev/null | grep -q "State = 1"; then
  rule=$($F --listapps 2>/dev/null | grep -A1 -F "$PY" | tail -1 | tr -d '()\t' | sed 's/^ *//')
  echo "firewall=on"; echo "fwrule=${rule:-none}"
else echo "firewall=off"; fi
for a in $PEERS; do
  if ssh -n -o BatchMode=yes -o ConnectTimeout=5 127.0.0.1 "nc -z -G 3 $a 22" >/dev/null 2>&1; then echo "reach_$a=ok"; else echo "reach_$a=FAIL"; fi
done
echo "free=$(memory_pressure 2>/dev/null | tail -1 | grep -oE '[0-9]+')"
echo "compressor_gb=$(vm_stat | awk '/occupied by compressor/ {gsub(/\./,"",$5); printf "%.0f", $5*16384/1e9}')"
echo "swap=$(sysctl -n vm.swapusage | sed 's/  */ /g')"
echo "thermal=$("$LUDA_HOME/.venv/bin/python" -c 'from Foundation import NSProcessInfo as P; print(P.processInfo().thermalState())' 2>/dev/null)"
'''

THERMAL = {"0": "nominal", "1": "fair", "2": "serious", "3": "critical"}


def _peers(mesh: dict | None, rank: int) -> list[str]:
    if not mesh:
        return []
    return [mesh["links"][str(p)][str(rank)] for p in mesh["links"].get(str(rank), {})]


def probe(host: str, peers: list[str], home: str) -> dict:
    env = f"LUDA_HOME={shlex.quote(home)} PEERS={shlex.quote(' '.join(peers))}"
    argv = ["bash", "-c", f"{env} bash -s"] if host in LOCAL else \
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, f"{env} bash -s"]
    try:
        out = subprocess.run(argv, input=_PROBE, capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": str(e)}
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def verdicts(r: dict, min_free: int = 30, max_compressor_gb: int = 60) -> list[tuple[str, bool, str]]:
    """[(check, ok, detail)] for one Mac's probe result."""
    if "error" in r:
        return [("ssh", False, r["error"])]
    out = [("self-ssh", r.get("selfssh") == "ok", r.get("selfssh", "?"))]
    if r.get("firewall") == "on":
        rule = r.get("fwrule", "none")
        out.append(("firewall", "Block" not in rule, f"on; LUDA python rule: {rule}"))
    else:
        out.append(("firewall", True, "off"))
    for k, v in sorted(r.items()):
        if k.startswith("reach_"):
            out.append((f"reach {k[6:]}", v == "ok", v))
    free = int(r.get("free") or 0)
    out.append(("memory free", free >= min_free, f"{free}%"))
    comp = int(r.get("compressor_gb") or 0)
    # Warning, not failure: LUDA wires its own buffers (wired_limit_gb), so a full compressor no longer gets the
    # trainer jetsammed by itself - but the Mac has little room to absorb a spike.
    out.append(("compressor", True if comp <= max_compressor_gb else None,
                f"{comp} GB (swap: {r.get('swap', '?')})"))
    t = r.get("thermal", "")
    out.append(("thermal", t in ("0", "1"), THERMAL.get(t, "unknown")))
    return out


def run(hostfile: str, mesh_path: str | None, home: str) -> int:
    hosts = json.load(open(hostfile))
    mesh = json.load(open(mesh_path)) if mesh_path else None
    with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        results = list(pool.map(lambda ih: probe(ih[1]["ssh"], _peers(mesh, ih[0]), home), enumerate(hosts)))
    bad = 0
    for i, (h, r) in enumerate(zip(hosts, results)):
        print(f"rank {i}  {h['ssh']}")
        for name, ok, detail in verdicts(r):
            bad += ok is False
            print(f"   {'ok  ' if ok else 'warn' if ok is None else 'FAIL'}  {name:<14} {detail}")
    print("doctor: all checks passed" if not bad else f"doctor: {bad} check(s) failed - fix before launching")
    return 1 if bad else 0
