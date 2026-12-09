# GOAL: Terminal-Bench 2.0 seed 1 for the `union` control model, compared with base and merged seed 1

You are the Claude Code session in tmux `qwen36union` on seismic18, running `/loop 30m`. Nobody is watching.
Do not ask questions: decide, act, record. Re-read this file every wake-up; trust the live machine over this file.
Repo: `~/projects/qwen36-takehome` (main; `git pull --ff-only` before editing). All hard rules of
~/qwen36-union-goal.md still apply (exam guide only, honesty, never TACC/ls6/allocation names, no em dashes,
atomic commits with the Co-Authored-By line, never touch pg* sessions or other projects, no `rm -rf` outside
/var/tmp/kw35262). The user approved this run (2026-10-24): GPU only, no paid API.

## Why
On dev loss the union adapter (one LoRA on all 8,000 examples) beats the TIES merge in every domain (mean 0.314 vs
0.328). The open question is whether this carries over to a benchmark. Terminal-Bench 2.0 seed 1 is the cheapest
complete comparison: base and merged both have a complete seed 1 (89 tasks).

## Rules for this run
- Same evaluation setup as the other models, no changes: `scripts/serve.sh` (FP8 weights + FP8 KV, 262144 ctx,
  same flags), `scripts/run_tb2.py` (Terminus-2, seed 1, same task set, same timeouts, apptainer env at tag
  env-v4-frozen patches). Read how base/merged seed 1 were run (README section 5, logs/handoff_progress.log) and
  match it. Served model name: `union`.
- Model weights: `python -m takehome.merge --method single --experts outputs/union --out <host-local dir>` (same as
  the dev-loss step). Use the local venv /var/tmp/kw35262/venvs/train (NFS venv is too slow).
- Hosts: seismic18 (RTX PRO 4000 24 GB) plus seismic15 and seismic17 (RTX A4500 20 GB) if their GPUs are idle
  (other users' GPU processes have priority: never kill them). Split seed 1 into disjoint shards with run_tb2.py
  --shard i/n, one shard per serving host, as earlier lanes did. Check each host has the venv, apptainer and the
  TB2 runtime (scripts/setup_harbor_rt.sh, scripts/setup_serving.sh) before relying on it; if a host is not
  ready and setup is slow, give its shard to another host. Never re-run a task that already has a finished
  trial; continuation parts only take unfinished tasks (--part).
- Every task counts in the denominator, failures and timeouts included. If a trial is cut (InternalServerError
  from a dead server), rerun it as a continuation part and disclose.
- Progress: one dated line per wake in logs/handoff_progress.log (prefix "seismic18 union TB2 loop"):
  finished/89, solved so far, hosts serving.

## End
When union seed 1 has 89/89 scored: run the repo's collect/summarize scripts the same way as for the other models
(/usr/bin/python3.12 for non-torch scripts or the local venv), add union to the TB2 results (README section 6
table as a control row, seed 1 only, with the paired difference vs base and vs merged if the scripts compute it),
one sentence in README section 4 Controls on whether the dev-loss advantage carried over to TB2, and the same
sentence in report/text.yaml; rebuild report.pdf with /var/tmp/kw35262/venvs/train/bin/python
scripts/make_report.py (must stay one page; check). Add the union TB2 GPU-hours to the cost accounting if
scripts/cost_report.py covers seismic lanes. Commit atomically, push, write "UNION TB2 DONE" + summary in
logs/handoff_progress.log, push, stop the vLLM servers you started, then stop the loop.
