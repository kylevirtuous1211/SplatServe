# G61's nano4 half on the CPU, no nano4: n4_gpus on squeue -O lines, n4_smoke_ok against the staged commit (needs git),
# and report_offline on fake runs: exit 0 when consistent, 3 on a gate row against tau or a bitwise check that never
# applied, and the smoke against G57 in metrics.json only. Prints G61_NANO4_OK.
#   bash probes/g61_nano4_check.sh
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
export G61_OFFLINE_OUT=$tmp/out
. experiments/capacity/g61_nano4.sh
N4_G57_RUNS=$tmp/g57
fail() { echo "FAIL: $*"; exit 1; }

for c in 'g61-main      |1       |N/A          |gres/gpu:1    =1' 'x|2|N/A|gres/gpu:1=2' 'x|2|gres/gpu:3|gres/gpu:1=3' \
         'x|3|N/A|N/A=3' 'x|1|gres/gpu:h200:2|N/A=2' 'x|1|N/A|gpu=4=4' 'x|1|gres:gpu:0|gres/gpu:1=0' '=0'; do
  [ "$(n4_gpus <<< "${c%=*}")" = "${c##*=}" ] || fail "n4_gpus '${c%=*}' is $(n4_gpus <<< "${c%=*}"), not ${c##*=}"
done
[ "$(printf 'a|1|N/A|gres/gpu:1\nb|2|N/A|N/A\n' | n4_gpus)" = 3 ] || fail "n4_gpus does not sum its lines"

if command -v git > /dev/null && git rev-parse HEAD > /dev/null 2>&1; then
  same=$(git log -1 --format=%H -- bench/wholescene_step0.py bench/novelty.py experiments/capacity/g61_nano4.sh)
  smoke() {
    mkdir -p "$N4_OUT/checks/gate" "$N4_OUT/checks/S-bf16/stump_r1" "$N4_OUT/nano4"
    echo GATE_CHECKS_OK > "$N4_OUT/checks/gate/container.log"
    for dir in gate S-bf16/stump_r1; do echo "{\"host\": {\"exit_code\": 0, \"commit\": \"$1\"}}" > "$N4_OUT/checks/$dir/meta.json"; done
    echo "{\"staged_commit\": \"$(git rev-parse HEAD)\"}" > "$N4_MANIFEST"
    n4_smoke_ok > /dev/null
  }
  smoke "$(git rev-parse HEAD)" || fail "n4_smoke_ok refused the staged commit"
  smoke "$same" || fail "n4_smoke_ok refused $same, whose G61 code is HEAD's"
  ! smoke "$same~1" || fail "n4_smoke_ok passed $same~1, whose G61 code differs"
  ! smoke 0000000000000000000000000000000000000000 || fail "n4_smoke_ok passed an unknown commit"
  echo '{"host": {"exit_code": 0, "commit": "other"}}' > "$N4_OUT/checks/gate/meta.json"
  ! n4_smoke_ok > /dev/null || fail "n4_smoke_ok passed two smoke runs on different commits"
  rm -rf "$N4_OUT"
  smoke_checked=yes
else
  smoke_checked="skipped, no git"
fi

fake() {  # fake <h3-gate repeat 1 runs: 0|1> <gate4 photo 2 novelty>: 7 scenes of the 4 arms, the smoke and G57
  python3 - "$N4_OUT" "$N4_G57_RUNS" "$N4_SCENES" "$1" "$2" <<'EOF'
import json, sys, zipfile
from pathlib import Path
out, g57, scenes, repeat_runs, gate4_novelty = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(), sys.argv[4] == "1", float(sys.argv[5])
taus = {"S-bf16": None, "S-bf16-h3": None, "S-bf16-h3-gate": 1.0, "S-bf16-gate4": 4.0}


def snapshot(run, data=b"abc"):
    (run / "snapshots").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(run / "snapshots/n0001.npz", "w") as z:
        z.writestr("means.npy", data)


for arm, tau in taus.items():
    for scene in scenes:
        rows = []
        for photo in range(1, 6):
            for copy in range(4 if "h3" in arm else 1):
                novelty, active, t_ms = (None if len(rows) == 0 else 5.0), None, 10.0 * photo
                if arm == "S-bf16-h3-gate" and copy:
                    novelty, active, t_ms = (2.0, None, 99.0) if repeat_runs and copy == 1 else (0.5, 0, 0.1)
                if arm == "S-bf16-gate4" and photo == 2:
                    novelty, active, t_ms = gate4_novelty, 0, 0.1
                rows.append({"n": len(rows) + 1, "photo": photo, "copy": copy, "t_ms": t_ms, "active": active,
                             "novelty": novelty if tau is not None else None})
        run = out / f"runs/{arm}/{scene}_r1"
        run.mkdir(parents=True, exist_ok=True)
        (run / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (run / "meta.json").write_text(json.dumps({"novelty_tau": tau}))
        snapshot(run)
snapshot(out / "checks/S-bf16/stump_r1")
snapshot(g57 / "S-bf16/stump_r1", b"abd")
EOF
}
report() { local rc=0; report_offline > /dev/null || rc=$?; echo $rc; }
field() { python3 -c 'import json, sys; m = json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$N4_OUT/metrics.json" "$1"; }

fake 0 2.0
[ "$(report)" = 0 ] || fail "report_offline failed consistent runs: $(field 'm["bug_checks_failed"]')"
[ "$(field 'm["bug_checks_failed"]')" = "[]" ] || fail "bug_checks_failed is not empty"
[ "$(field 'm["t_ms_median_model_ran"]["S-bf16-h3-gate"]["stump"], m["t_ms_median_model_ran"]["S-bf16-gate4"]["room"]')" = "(30.0, 35.0)" ] ||
  fail "the median t_ms of the steps that ran the model is $(field 'm["t_ms_median_model_ran"]')"
[ "$(field 'm["bug_check_all_repeats_skipped"]["stump"]')" = "identical, 1 snapshots" ] || fail "the bitwise check did not apply"
[ "$(field 'm["smoke_S-bf16_stump_vs_G57"]')" = "differs at ['n0001.npz']" ] || fail "the smoke against G57 is not reported"

rm -rf "$N4_OUT" "$N4_G57_RUNS"; fake 0 4.0
[ "$(report)" = 3 ] || fail "report_offline passed a gate4 step skipped at novelty 4.0, not below tau 4.0"
grep -q 'S-bf16-gate4/bicycle: 1 of 5 rows' "$N4_OUT/metrics.json" || fail "the gate4 row is not named"

rm -rf "$N4_OUT" "$N4_G57_RUNS"; fake 1 2.0
[ "$(report)" = 3 ] || fail "report_offline passed with the bitwise check applied to no scene"
[ "$(field 'm["gate_rows_vs_tau"]["S-bf16-h3-gate"]["stump"]')" = "0 of 20 rows skip other than at novelty < tau 1.0" ] ||
  fail "a repeat that ran above tau counted against the gate"
[ "$(field 'm["t_ms_median_model_ran"]["S-bf16-h3-gate"]["stump"]')" = 74.5 ] || fail "the median t_ms counts the repeats that ran"

rm -rf "$tmp"
echo "G61_NANO4_OK n4_gpus, report_offline; n4_smoke_ok $smoke_checked"
