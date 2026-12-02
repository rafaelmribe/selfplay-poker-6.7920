#!/bin/bash
# One-screen status of all project jobs on ORCD. Run from ~/project:  bash cluster/status.sh
# Paste the output to Claude to decide what to do next.
cd "$(dirname "$0")/.."
echo "=== Queue ($(date '+%a %b %d %H:%M')) ==="
squeue -u "$USER" -o "%.12i %.14j %.3t %.10M %R" 2>/dev/null || echo "squeue failed (is Slurm up? try: scontrol ping)"

echo; echo "=== Jobs that ended in the last 2 days ==="
sacct -u "$USER" -S now-2days -X -n -o JobID%16,JobName%22,State%14,Elapsed,ExitCode 2>/dev/null \
  | grep -v -E "RUNNING|PENDING" | sort -u

echo; echo "=== Problems ==="
bad=$(sacct -u "$USER" -S now-2days -X -n -o JobID%16,JobName%22,State%14 2>/dev/null \
      | grep -E "FAILED|TIMEOUT|OUT_OF_ME|NODE_FAIL|CANCELLED|PREEMPTED")
[ -n "$bad" ] && echo "$bad" || echo "no failed / timed-out / cancelled jobs"
grep -l -E "Traceback|Error|nan|NaN|diverged|DependencyNeverSatisfied" logs/*.out 2>/dev/null \
  | sed 's/^/errors or NaNs mentioned in: /'

echo; echo "=== Latest progress line per log ==="
for f in logs/leduc_b*.out logs/holdem_array*.out logs/tournament*.out; do
  [ -f "$f" ] || continue
  line=$(grep -E "^ +[0-9]+ updates|^  it |vs .*mbb|agents, .* matches|Duplicate round robin" "$f" | tail -1)
  printf "%-42s %s\n" "$(basename "$f")" "${line:-(no progress line yet)}"
done

echo; echo "=== Results files ==="
for f in results/jax/leduc_final_*.json; do
  [ -f "$f" ] && python3 -c "import json,sys;d=json.load(open('$f'));print(f\"{'$f':44s} {d['x'][-1]/1e6:7.1f}M / {d['args']['updates']*d['args']['num_envs']/1e6:.0f}M games\")"
done
for f in results/holdem/*__s*.json; do
  [ -f "$f" ] && python3 -c "import json;d=json.load(open('$f'));print(f\"{'$f':44s} {d['x'][-1]/1e6:6.1f}M hands  finished={d.get('finished')}\")"
done
[ -f results/holdem/tournament.json ] && echo "tournament.json present (written $(date -r results/holdem/tournament.json '+%b %d %H:%M'))"
