#!/usr/bin/env bash
# G62 (LOG.md). Delta streaming: under the partial update (G56: 1000 of 4000 tokens run per update) the tokens S2Tok
# does not run keep their Gaussians bit for bit, yet the live server sends every user its whole scene every second
# (13.7 Mbit/s a user at N = 10, G56). With --delta (bench/live_server.py, static-delta in docs/update-format.md) each
# user gets its scene once, then only the changed tokens' visible rows. How much egress does it save, at what capacity
# cost? It is the partial update's companion, not a model-agnostic technique: StreamSplat's Gaussians are new at every
# update, and so are S2Tok's when every token runs. Exploratory lane; registered in plan mode before any run.
#
# Offline (CPU, `offline`): bench/delta_share.py on the steps G55 (Ada) and G57 (H200) already ran.
#   H6: on bicycle, bonsai and stump (the scenes whose memory fills), P-1000-random-s0, over the updates after the
#      memory is full, the median over the three scenes of each scene's median changed share (active + admitted) /
#      tokens is at most 0.5, in each source; refuted above 0.5. Predicted 0.25-0.30. Reported, not judged: counter,
#      garden, kitchen and room (their memory never fills), and S-bf16 (every token runs: 1 by definition).
# Live (Ada, `live`): G56's protocol and server (bench/live_lib.sh: a fresh server per run, N users 0.25 s apart walking
#   stump's photos to the end and back, 180 s, admission off with margin 100, --active-tokens 1000 --select random).
#   Arms, two repeats each, interleaved in one session: --delta at N = 10, --delta at N = 13, control (no --delta) at
#   N = 13.
#   H7 (egress): both --delta runs at N = 10 send at most 0.6 x G56's egress at N = 10 (the mean of its two repeats,
#      137.3 and 137.7 Mbit/s); refuted otherwise. Predicted 45-60 Mbit/s.
#   H8 (capacity unchanged): both --delta runs at N = 13 and both control runs at N = 13 pass G34's SLO; refuted if a
#      --delta run fails while both controls pass, and then the delta's encoding cost (loop busy against the control)
#      is reported; undecided if a control fails.
#   Reported, not judged: the bytes per delta, the full messages per run (one per user expected), loop busy, and beside
#   H6 each --delta run's live changed share, the median over its updates with at least 4000 tokens of the tokens a
#   message carries / tokens.
# Combined (optional, cut first: `combined`, or `live` with G62_COMBINED=1): --novelty TAU --delta at N = 20 with
#   --hold 0.5, two repeats, egress only; TAU is G61's live tau (outputs/capacity/G61/step0/step0.json) rounded to
#   0.01, as G61's runner fixed it.
# Bug checks (exit 3): probes/delta_check.py on the CPU first; `smoke` (1 user, 30 s, --delta --delta-check: the server
#   rebuilds each user's scene from the messages every update and stops unless it equals the update bit for bit) must
#   pass before any live run, with every update checked, one full message and no error event; in every run the
#   client's base check (each delta applies to the user's previous result), no traceback, no full-message flag in a
#   control run and one full message per user in a --delta run; probes/gate_check.py before the combined arm.
#
# Usage: bash experiments/streaming/run_G62_delta-updates.sh offline | smoke | live | combined | metrics
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
OUT=${G62_OUT:-outputs/streaming/G62}
G55=${G55_OUT:-outputs/partial-update/G55}
G56=${G56_OUT:-outputs/partial-update/G56}
G57=${G57_OUT:-outputs/partial-update/G57}
G61=${G61_OUT:-outputs/capacity/G61}
PORT=${G62_PORT:-8790}
DURATION=${G62_DURATION:-180}
SCENE=stump
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
CLIENT=(--video "$DATA/$SCENE/images_4" --frames 0 --bounce --offset 7)
BASE="--active-tokens 1000 --select random"
source bench/live_lib.sh

report() {
  "$PY" - "$OUT" "$G56" <<'PYEOF'
import json, statistics, sys
from pathlib import Path
sys.path.insert(0, "bench")
from live_metrics import numbers, pct
out, g56 = Path(sys.argv[1]), Path(sys.argv[2])
m = {"runs": {}}


def events(run):
    return list(map(json.loads, (run / "control.jsonl").read_text().splitlines()))


def updates(run):
    return [e for e in events(run) if e["event"] == "update"]


shares = out / "offline/delta_share.json"
if shares.exists():
    offline = json.loads(shares.read_text())
    m["H6_median"], m["H6"] = offline["H6"], offline["H6_holds"]
smoke = out / "smoke"
if (smoke / "contamination.txt").exists():
    every = updates(smoke)
    m["smoke"] = {"updates": len(every), "checked": sum(bool(e.get("checked")) for e in every),
                  "full": sum(bool(e.get("full")) for e in every),
                  "failed": "DELTA_CHECK_FAILED" in (smoke / "server.log").read_text(),
                  "errors": sum(e["event"] == "error" for e in events(smoke))}
    m["smoke"]["ok"] = (not m["smoke"]["failed"] and not m["smoke"]["errors"] and m["smoke"]["updates"] >= 20
                        and m["smoke"]["checked"] == m["smoke"]["updates"] and m["smoke"]["full"] == 1)
for path in sorted(out.glob("live/*/n*/r*/contamination.txt")):
    run = path.parent
    arm, n = run.parents[1].name, int(run.parent.name[1:])
    every = updates(run)
    full = [e for e in every if e.get("full")]
    if arm == "control" and full:
        sys.exit(f"{run}: a full-message flag in a control run: a bug")
    firsts = {}
    for e in every:
        firsts.setdefault(e["rank"], []).append(bool(e.get("full")))
    if arm != "control" and any(flags != [True] + [False] * (len(flags) - 1) for flags in firsts.values()):
        sys.exit(f"{run}: a user whose first message is not its only full one: a bug")
    r = numbers(run)
    deltas = [e["bytes"] for e in every if not e.get("full")]
    r.update(full_messages=len(full), delta_bytes_p50=pct(deltas, .5), delta_bytes_p95=pct(deltas, .95),
             delta_bytes_mean=statistics.mean(deltas) if deltas else None,
             zero_row=sum(bool(e.get("gated") or e.get("parked")) for e in every))
    if arm != "control":
        r["changed_share_p50"] = pct([e["changed"] / e["tokens"] for e in every if e.get("tokens", 0) >= 4000], .5)
        m.setdefault("changed_share_p50", {})[f"{arm}/n{n}/{run.name}"] = r["changed_share_p50"]
    m["runs"].setdefault(arm, {}).setdefault(n, {})[run.name] = r
runs = m["runs"]
both = lambda arm, n, ok: (lambda reps: len(reps) == 2 and all(ok(r) for r in reps.values()))(runs.get(arm, {}).get(n, {}))
null = json.loads((g56 / "metrics.json").read_text())["grid"]["10"]
m["H7_null_mbit_s"] = statistics.mean(r["egress_mbit_s"] for r in null.values())
if len(runs.get("delta", {}).get(10, {})) == 2:
    m["H7"] = both("delta", 10, lambda r: r["egress_mbit_s"] <= 0.6 * m["H7_null_mbit_s"])
    m["H7_ratio"] = [r["egress_mbit_s"] / m["H7_null_mbit_s"] for r in runs["delta"][10].values()]
if len(runs.get("delta", {}).get(13, {})) == 2 and len(runs.get("control", {}).get(13, {})) == 2:
    passes = lambda r: r["pass"]
    m["H8"] = (both("delta", 13, passes) if both("control", 13, passes) else "undecided: a control run failed")
    m["encoding_cost_loop_busy"] = (statistics.mean(r["loop_busy"] for r in runs["delta"][13].values())
                                    - statistics.mean(r["loop_busy"] for r in runs["control"][13].values()))
for arm, by_n in sorted(runs.items()):
    for n, reps in sorted(by_n.items()):
        for name, r in sorted(reps.items()):
            print(f"{arm} N={n} {name}: pass {r['pass']} ({r['missing_slo']} miss), worst p95 {r['e2e_p95_worst']:.2f}, "
                  f"{r['egress_mbit_s']:.1f} Mbit/s, delta p50 {r['delta_bytes_p50']} B, full {r['full_messages']}, "
                  f"busy {r['loop_busy']:.2f}, service p50 {r['service_p50'] * 1000:.1f} ms, drops {r['drops']}")
print({k: v for k, v in m.items() if k != "runs"})
(out / "metrics.json").write_text(json.dumps(m, indent=1))
PYEOF
}

in_image() {  # in_image <command...>: the s2tok-live image on 2 CPUs, no GPU, no network
  docker run --rm --network none --cpus 2 -e OMP_NUM_THREADS=2 --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$ROOT:$ROOT:ro" -v "$DATA:$DATA:ro" -w "$ROOT" "$IMAGE" "$@"
}
smoke_ok() {
  report > /dev/null || exit 3
  "$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("smoke", {}).get("ok") else 1)' "$OUT/metrics.json"
}
combined() {
  local tau rep
  tau=$("$PY" -c 'import json, sys; print(round(json.load(open(sys.argv[1]))["pipelines"]["live"]["tau"], 2))' \
    "$G61/step0/step0.json") || { echo "no G61 step 0: the combined arm needs its live tau"; exit 1; }
  in_image python -B probes/gate_check.py "$tau" "$DATA/$SCENE/images_4" > "$OUT/gate_check.log" 2>&1
  grep -q GATE_OK "$OUT/gate_check.log" || { echo "gate_check failed: read $OUT/gate_check.log"; exit 3; }
  for rep in 1 2; do
    export SERVER_ARGS="$BASE --novelty $tau --delta"
    measure "$OUT/live/combined/n20/r$rep" 20 100 "${CLIENT[@]}" --hold 0.5 || exit 1
  done
}

mkdir -p "$OUT"
case ${1:-} in
  metrics) report ;;
  offline)
    mkdir -p "$OUT/offline"
    dirty=false; [ -n "$(git status --porcelain --untracked-files=no)" ] && dirty=true
    echo "{\"commit\": \"$(git rev-parse HEAD)\", \"dirty\": $dirty}" > "$OUT/offline/meta.json"
    "$PY" bench/delta_share.py "$OUT/offline/delta_share.json" "$G55" "$G57/runs" || exit 1
    report > /dev/null ;;
  smoke)
    in_image python -B probes/delta_check.py > "$OUT/delta_check.log" 2>&1
    grep -q DELTA_OK "$OUT/delta_check.log" || { echo "probes/delta_check.py failed: read $OUT/delta_check.log"; exit 3; }
    export SERVER_ARGS="$BASE --delta --delta-check"
    DURATION=30 measure "$OUT/smoke" 1 100 "${CLIENT[@]}" || exit 1
    smoke_ok || { echo "the smoke failed: read $OUT/smoke/server.log and $OUT/metrics.json"; exit 3; }
    echo "G62 smoke passed" ;;
  live)
    smoke_ok || { echo "run smoke first (it must pass)"; exit 1; }
    for rep in 1 2; do
      order="delta10 delta13 control13"; [ "$rep" = 2 ] && order="control13 delta13 delta10"
      for arm in $order; do
        n=${arm//[a-z]/}
        arm=${arm//[0-9]/}
        export SERVER_ARGS="$BASE"; [ "$arm" = delta ] && SERVER_ARGS="$BASE --delta"
        measure "$OUT/live/$arm/n$n/r$rep" "$n" 100 "${CLIENT[@]}" || exit 1
        report > /dev/null || exit 3
      done
    done
    [ "${G62_COMBINED:-0}" = 1 ] && combined
    report; echo "G62 live done" ;;
  combined)
    smoke_ok || { echo "run smoke first (it must pass)"; exit 1; }
    combined; report ;;
  *) echo "usage: $0 offline | smoke | live | combined | metrics"; exit 1 ;;
esac
