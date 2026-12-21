#!/usr/bin/env bash
# G65 (LOG.md). Where does one CUT3R update's GPU time go on the live server's path, and how much of it is the state
# branch, the part a partial update of the state (G55's idea on S2Tok) could cut? Exploratory lane; registered in plan
# mode on 2026-12-20 (Taipei), the decision rule fixed here before any run.
#
# Setup: bench/cut3r_time_split.py profile in the recon image (Cut3rEngine as the server builds it: 512x288, fp32, the
# authors' return_attn=True path, then the q8 encode), stump's photos through the client's 512x288 JPEG and the server's
# decode; the first keyframe primes the state and 9 more settle it; 20 updates one second apart timed without the
# profiler, then 20 under torch.profiler with every GPU kernel attributed to the innermost part that launched it:
# enc_blocks (24 ViT-L blocks over 576 patches), dec_blocks (12 blocks over the image tokens), dec_blocks_state (12
# blocks over the 768 state tokens), pose_retriever (inquire and update_mem), head (DPT), step rest, gaussians, engine
# rest, encode; each stack's attn and cross_attn modules are labelled "<stack> attention" and count in the stack.
# The state branch is dec_blocks_state plus pose_retriever; s = its GPU time / the unprofiled update's median.
# Decision rule, fixed before the run, in users: a partial update of a quarter of the state saves at most 0.75 s of an
# update (the image tokens' cross-attention still reads the whole state), so the users it could add are at most
# floor(0.89 / (1.12 t (1 - 0.75 s))) - P, with t and P from G64's step 0 (outputs/capacity/G64/step0/metrics.json).
#   At most 1 user: a negative result, the partial update does not transfer to CUT3R; no partial-state arm is registered.
#   2 or more: worth its own registration; not run tonight either way.
# Predictions, reported: s in 0.20-0.30 (dec_blocks_state is about a quarter of the transformer FLOPs by d^2 x tokens);
# the encoder 40-50% of the GPU time.
# Bug check (exit 3): the unprofiled update's median within 10% of G64's t (the same path, card and night). Without
# G64's step 0 the runner stops with exit 2 and runs nothing.
# Reported, not judged: every part's share of the update, attention, copies, idle, the state's bytes.
# StreamVGGT needs no such run: G37's a + b (W + 2) already gives its state-dependent share (b (W + 2) / t).
#
# Usage: bash experiments/partial-update/run_G65_cut3r-time-split.sh            (after G64 step 0; the GPU must be free)
#        bash experiments/partial-update/run_G65_cut3r-time-split.sh metrics    (re-derive outputs/partial-update/G65/metrics.json)
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
OUT=$(realpath -m "${G65_OUT:-outputs/partial-update/G65}")
G64=$(realpath -m "${G64_OUT:-outputs/capacity/G64}")
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
WEIGHTS_DIR=$(realpath third_party/weights)
CONVERTED=cut3r/cut3r_512_dpt_4_64.state_dict.pt
WEIGHTS=$WEIGHTS_DIR/$CONVERTED
TTT3R_SRC=$(realpath third_party/TTT3R/src)
TTT3R_COMMIT=edd6d8c000aaf2ef0f588403e1b3bd3300a54cc4
export RECON_IMAGE=${RECON_IMAGE:-recon:05682bc-edd6d8c}
REAL_OUTPUTS=$(realpath outputs)
RUN_ARGS=(--gpus all --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$TTT3R_SRC"
          -v "$ROOT:$ROOT:ro" -v "$REAL_OUTPUTS:$REAL_OUTPUTS" -v "$TTT3R_SRC:$TTT3R_SRC:ro" -v "$WEIGHTS:$WEIGHTS:ro"
          -v "$DATA:$DATA:ro" -w "$ROOT")

report() {
  "$PY" - "$OUT" "$G64" <<'PYEOF'
import json, math, sys
from pathlib import Path
out, g64 = Path(sys.argv[1]), Path(sys.argv[2])
p = json.loads((out / "r1/profile.json").read_text())
med = p["median_ms"]
unlabelled = [k for k in ("enc_blocks", "dec_blocks", "dec_blocks_state", "pose_retriever", "head") if k not in med]
if unlabelled:
    print(f"no GPU time was attributed to {unlabelled}: a hook did not fire, so s would be wrong")
    sys.exit(3)
stacks = {s: med.get(s, 0.0) + med.get(f"{s} attention", 0.0) for s in ("enc_blocks", "dec_blocks", "dec_blocks_state")}
parts = {**stacks, **{k: med.get(k, 0.0) for k in ("pose_retriever", "head", "step rest", "gaussians", "engine rest",
                                                      "encode", "other")}}
service, busy = med["service_plain"], med["gpu_busy"]
state_branch = stacks["dec_blocks_state"] + parts["pose_retriever"]
m = {"updates": len(p["updates"]), "service_plain_ms": service, "service_profiled_ms": med["service_profiled"],
     "gpu_busy_ms": busy, "idle_ms": med["idle_unprofiled"], "copies_ms": med["HtoD"] + med["DtoH"],
     "parts_ms": parts, "shares_of_update": {k: v / service for k, v in parts.items()},
     "attention_ms": sum(v for k, v in med.items() if k.endswith(" attention")),
     "state_branch_ms": state_branch, "s": state_branch / service, "s_of_gpu_busy": state_branch / busy,
     "state_bytes": p["state_bytes"]}
g = json.loads((g64 / "step0/metrics.json").read_text())
t, P = g["t_ms"] / 1000, g["P"]
m.update(g64_t_ms=g["t_ms"], g64_P=P, calibration_ok=abs(service - g["t_ms"]) <= 0.1 * g["t_ms"],
         ceiling_users=math.floor(0.89 / (1.12 * t * (1 - 0.75 * m["s"]))) - P)
m["decision"] = ("negative: the partial update does not transfer to CUT3R" if m["ceiling_users"] <= 1
                 else "worth its own registration, not run")
print(f"update {service:.1f} ms (G64 t {g['t_ms']:.1f}, calibration {'ok' if m['calibration_ok'] else 'FAILED'}), "
      f"GPU busy {busy:.1f}, idle {m['idle_ms']:.1f}, copies {m['copies_ms']:.1f}, attention {m['attention_ms']:.1f} ms")
print("parts (ms, share):", {k: (round(v, 1), round(m["shares_of_update"][k], 3)) for k, v in parts.items()})
print(f"state branch {state_branch:.1f} ms, s = {m['s']:.3f}; ceiling gain {m['ceiling_users']} users at P = {P}: {m['decision']}")
(out / "metrics.json").write_text(json.dumps(m, indent=1))
sys.exit(0 if m["calibration_ok"] else 3)
PYEOF
}

case ${1:-} in
  metrics) report; exit ;;
  "")
    [ -f "$G64/step0/metrics.json" ] || { echo "$G64/step0/metrics.json is missing: G64's step 0 runs first (exit 2)"; exit 2; }
    "$PY" -c 'import json, sys; m = json.load(open(sys.argv[1])); sys.exit(0 if "t_ms" in m and "P" in m else 1)' "$G64/step0/metrics.json" ||
      { echo "$G64/step0/metrics.json has no t_ms and P: G64's step 0 has not finished (exit 2)"; exit 2; }
    . bench/sweep_lib.sh
    . bench/recon_lib.sh
    recon_pinned third_party/TTT3R "$TTT3R_COMMIT"
    sums_ok "$CONVERTED" || { echo "$WEIGHTS is missing or fails its sha256"; exit 3; }
    mkdir -p "$OUT/_redo" "$OUT/_aborted"
    wait_free
    recon_measure "$OUT/r1" "${RUN_ARGS[@]}" "$RECON_IMAGE" python -B bench/cut3r_time_split.py profile \
      "$DATA/stump/images_4" "$OUT/r1" --weights "$WEIGHTS" --settle 9 --steps 20 --period 1
    report || { echo "G65: the unprofiled update is not within 10% of G64's t (exit 3)"; exit 3; }
    echo "G65 done" ;;
  *) echo "usage: $0 [metrics]"; exit 1 ;;
esac
