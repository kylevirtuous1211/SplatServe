#!/usr/bin/env bash
# G24 (LOG.md), issue #6: the quality side of the per-user knob table. The report's quality (G8, G12, G16) is measured
# on keyframes 5 frames apart (about 4.8 keyframes per second at DAVIS's 24 fps), while its capacity is measured at
# one keyframe per user per second (24 frames apart). How does the authors' DAVIS 2017 val PSNR change with the
# keyframe gap, for each depth model, so that the allocator can trade keyframe rate against quality per user?
# Exploratory lane. No server runs: the cost side is G23's step 0 (one update's service per depth model) times the rate.
#
# Setup (this branch): davis_eval.py eval --gap g: frames i and i+g are the model's two inputs and the 4 novel
# frames are i + round(k g / 5), k = 1..4, rendered at their true times (SplatModel.forward normalises the timestamps
# by the last one and feeds the first and last frames to the predictor; model/model_utils.py); g = 5 is G8's window
# exactly. psnr_given (the two keyframes) and psnr_novel (the 4 novel frames), 256x256, as the authors compute them.
# Depth maps: G23's bf16 maps for each model (outputs/capacity/G23/davis/<model>_depth, or $G23_DAVIS); gap 5: G23's
# windows. Everything else as G23's step 1 (eval --bf16, 30 val sequences).
# Gaps: 8, 12, 24 on all 30 sequences, 48 on the 24 sequences longer than 48 frames; models vitl and vits at every
# gap, vitb at 24 (1 Hz) only. The unit is the sequence (n = 30, or 24 at gap 48); windows are averaged per sequence
# first, and changes are paired per window where the windows coincide (same model, same start, different gap: no;
# same gap, different model: yes).
# Bug check (exit 3): eval --gap 5 on the shortest val sequence with G23's vitl maps reproduces G23's vitl rows
# bit for bit.
# Known when this header was written: G23's registration and its results if finished (read in the plan); before G19,
# outside this repository (the user's own harness and PSNR, all frames between keyframes, DAVIS val): about -1.9 dB
# of novel-frame PSNR per doubling of the gap, curves nearly parallel across sequences. Not results of this entry.
# Frozen while this runs: experiments/streamsplat-repro/davis_eval.py and this file.
#
# G23 (known when this was written): at gap 5, vitl 37.568 / 23.749 dB (psnr_given / psnr_novel), vitb -0.001 and
# vits -0.022 dB novel, with 1.9% and 6.8% of windows dropping > 0.5 dB.
#
# Registered in plan mode (approved 2026-11-30) (estimates):
#   P1 the bug check passes (--gap 5 equals G23's rows bit for bit).
#   P2 vitl psnr_novel falls with the gap: 1.2-2.6 dB per doubling (per-sequence slope over gaps 5, 8, 12, 24, mean
#      over 30 sequences), strictly decreasing over the four gaps in >= 26 of 30 sequences; at gap 24 (1 Hz) 19.0-21.5 dB.
#      Refuted if the mean slope is < 0.8 dB per doubling or > 3.5, or fewer than 22 sequences are monotone.
#   P3 vitl psnr_given changes by -2.0 to +0.2 dB from gap 5 to 24 (reported).
#   P4 at every gap, vits and vitb change psnr_novel against vitl (paired windows) by -0.15 to +0.10 dB in the mean.
#      Refuted if any mean drops > 0.3 dB.
#   P5 vits's per-doubling slope is within 0.3 dB of vitl's (the knobs compose: the depth model shifts the curve,
#      the gap moves along it). Refuted if it differs by more than 0.6 dB.
#   P6 at gap 48 (24 sequences), vitl psnr_novel is 1.0-3.0 dB below its gap-24 value on the same sequences (reported).
#
# Usage: bash experiments/capacity/run_G24_quality-vs-keyframe-gap.sh           (resumable)
#        bash experiments/capacity/run_G24_quality-vs-keyframe-gap.sh metrics   (re-derive outputs/capacity/G24/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G24_OUT:-outputs/capacity/G24}
G23_DAVIS=$(realpath "${G23_DAVIS:-outputs/capacity/G23/davis}")
STREAMSPLAT=$(realpath third_party/StreamSplat)
DAVIS=$(realpath third_party/data/davis/DAVIS)
FRAMES=$DAVIS/JPEGImages/480p
VAL=$(cat "$DAVIS/ImageSets/2017/val.txt")
SHORTEST=$(for sequence in $VAL; do echo "$(ls "$FRAMES/$sequence" | wc -l) $sequence"; done | sort -n | head -1 | cut -d' ' -f2)
RUNS="vitl:8 vits:8 vitl:12 vits:12 vitl:24 vits:24 vitb:24 vitl:48 vits:48"
mkdir -p "$OUT"
QUALITY=$(realpath "$OUT")
HELPERS=$PWD/experiments/streamsplat-repro
. bench/sweep_lib.sh  # wait_free

in_image() {
  docker run --rm --gpus all --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e TORCH_HOME=/torch_home \
    -e USER="$USER" -e PYTHONPATH="$STREAMSPLAT" -w "$STREAMSPLAT" -v "$PWD:$PWD:ro" -v "$STREAMSPLAT:$STREAMSPLAT:ro" \
    -v "$HOME/.cache/torch:/torch_home:ro" -v "$DAVIS:$DAVIS:ro" -v "$G23_DAVIS:$G23_DAVIS:ro" -v "$QUALITY:$QUALITY" \
    streamsplat:5d686e9 "$@"
}

report() {
  "$PY" - "$OUT" "$G23_DAVIS" "$RUNS" <<'EOF'
import json, statistics, sys
from pathlib import Path
out, g23, runs = Path(sys.argv[1]), Path(sys.argv[2]), [run.split(":") for run in sys.argv[3].split()]
mean = statistics.mean
rows = {}
for model in ("vitl", "vitb", "vits"):
    if (g23 / f"{model}_windows.jsonl").exists():
        rows[model, 5] = [json.loads(line) for line in open(g23 / f"{model}_windows.jsonl")]
for model, gap in runs:
    path = out / f"{model}_gap{gap}_windows.jsonl"
    if (out / f"{model}_gap{gap}.done").exists():
        rows[model, int(gap)] = [json.loads(line) for line in open(path)]

def per_sequence(values, key, sequences=None):
    seqs = {}
    for row in values:
        if sequences is None or row["seq"] in sequences:
            seqs.setdefault(row["seq"], []).append(row[key])
    return {seq: mean(v) for seq, v in seqs.items()}

long_seqs = set(per_sequence(rows.get(("vitl", 48), []), "psnr_novel")) or None
metrics = {"table": {}, "paired_model_change": {}, "per_doubling": {}}
for (model, gap), values in sorted(rows.items(), key=lambda kv: (kv[0][0], kv[0][1])):
    entry = {"windows": len(values)}
    for key in ("psnr_given", "psnr_novel"):
        seq = per_sequence(values, key)
        entry[key] = mean(seq.values())
        entry[f"{key}_sequences"] = len(seq)
        if long_seqs:
            entry[f"{key}_on_long_24"] = mean(per_sequence(values, key, long_seqs).values())
    metrics["table"][f"{model}@{gap}"] = entry
for (model, gap), values in rows.items():
    if model == "vitl" or ("vitl", gap) not in rows:
        continue
    base = {(row["seq"], row["start"]): row for row in rows["vitl", gap]}
    ours = {(row["seq"], row["start"]): row for row in values}
    assert ours.keys() == base.keys(), (model, gap, "windows differ from vitl's: a bug")
    change = {}
    for key in ("psnr_given", "psnr_novel"):
        diff = sorted(ours[w][key] - base[w][key] for w in ours)
        change[key] = {"mean": mean(diff), "min": diff[0], "max": diff[-1], "share_dropping_over_0.5_dB": sum(d < -0.5 for d in diff) / len(diff)}
    metrics["paired_model_change"][f"{model}@{gap}"] = change
import math
for model in ("vitl", "vits"):
    gaps = sorted(gap for (m, gap) in rows if m == model and gap <= 24)
    if len(gaps) >= 2:
        seqs = set.intersection(*(set(per_sequence(rows[model, g], "psnr_novel")) for g in gaps))
        slopes = []
        for seq in sorted(seqs):
            x = [math.log2(g) for g in gaps]; y = [per_sequence(rows[model, g], "psnr_novel")[seq] for g in gaps]
            mx, my = mean(x), mean(y)
            slopes.append(-sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x))
        metrics["per_doubling"][model] = {"gaps": gaps, "sequences": len(slopes), "mean_dB": mean(slopes),
                                          "min_dB": min(slopes), "max_dB": max(slopes),
                                          "sequences_monotone": sum(all(per_sequence(rows[model, a], "psnr_novel")[s] > per_sequence(rows[model, b], "psnr_novel")[s]
                                                                        for a, b in zip(gaps, gaps[1:])) for s in seqs)}
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
print("model@gap | windows | psnr_given | psnr_novel | (on the 24 long sequences)")
for name, entry in metrics["table"].items():
    print(f"{name} | {entry['windows']} | {entry['psnr_given']:.3f} | {entry['psnr_novel']:.3f} | "
          f"{entry.get('psnr_given_on_long_24', float('nan')):.3f} {entry.get('psnr_novel_on_long_24', float('nan')):.3f}")
print("paired against vitl:", json.dumps(metrics["paired_model_change"], indent=1))
print("novel PSNR drop per doubling of the gap (5..24, per sequence):", json.dumps(metrics["per_doubling"], indent=1))
EOF
}

if [ "${1:-}" = metrics ]; then
  report
  exit
fi
for model in vitl vitb vits; do
  [ -f "$G23_DAVIS/$model.depth.done" ] && [ -f "$G23_DAVIS/$model.eval.done" ] || { echo "G23's $model maps or windows are missing"; exit 1; }
done

# bug check: --gap 5 reproduces G23's rows
if [ ! -f "$OUT/gap5.ok" ]; then
  wait_free
  rm -f "$OUT/gap5_check.jsonl"
  in_image python "$HELPERS/davis_eval.py" eval --bf16 --gap 5 "$FRAMES" "$G23_DAVIS/vitl_depth" "$QUALITY/gap5_check.jsonl" \
    val "$SHORTEST" > "$OUT/gap5_check.log" 2>&1 || { echo "the gap-5 check failed to run"; exit 1; }
  "$PY" - "$OUT/gap5_check.jsonl" "$G23_DAVIS/vitl_windows.jsonl" "$SHORTEST" <<'EOF' || exit 3
import json, sys
ours = [json.loads(line) for line in open(sys.argv[1])]
theirs = [json.loads(line) for line in open(sys.argv[2]) if json.loads(line)["seq"] == sys.argv[3]]
if ours != theirs:
    sys.exit(f"eval --gap 5 differs from G23's rows on {sys.argv[3]}: a bug")
print(f"--gap 5 reproduces G23's {len(ours)} rows of {sys.argv[3]} bit for bit")
EOF
  touch "$OUT/gap5.ok"
fi

for run in $RUNS; do
  model=${run%:*}; gap=${run#*:}
  if [ ! -f "$OUT/${model}_gap$gap.done" ]; then
    wait_free
    rm -f "$OUT/${model}_gap${gap}_windows.jsonl"  # a partial evaluation is redone whole
    in_image python "$HELPERS/davis_eval.py" eval --bf16 --gap "$gap" "$FRAMES" "$G23_DAVIS/${model}_depth" \
      "$QUALITY/${model}_gap${gap}_windows.jsonl" val $VAL > "$OUT/${model}_gap$gap.log" 2>&1 \
      || { echo "the $model gap-$gap evaluation failed; read $OUT/${model}_gap$gap.log"; exit 1; }
    touch "$OUT/${model}_gap$gap.done"
  fi
done
report
echo "G24 done"
