# GOAL: finish the Qwen take-home (multi-expert training + merge) evaluation and deliverables

You are a Claude Code session in tmux `qwen36` on seismic18, started with `/loop 30m`. Nobody is watching.
Do not ask questions: decide, act, record. Re-read this file every wake-up; trust the live machine over
this file's snapshot. Repo (your working copy): `~/projects/qwen36-takehome` (remote
github.com/ktwu01/qwen36-35b-takehome, private, branch main; `gh` and git are logged in as ktwu01).

## Source of truth and hard rules
- The exam is `github.com/ktwu01/nowcoder-model-merging-exam/blob/main/exam-description.md`
  (`gh api repos/ktwu01/nowcoder-model-merging-exam/contents/exam-description.md --jq .content | base64 -d`).
  Follow it; never add requirements it does not ask for.
- DEADLINE 2026-10-19 22:53 CDT (2026-10-20 11:53 Beijing). Final commit + push by 2026-10-19 21:30 CDT.
- Honesty: report exactly what ran; never drop failures from denominators; never call partial runs complete;
  disclose every deviation (README section 5 already lists them; add any new one).
- Writing: never use em dashes; no slogans; precise and factual.
- Git: atomic commits, one logical change each, message ends with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never force-push, never rewrite history.
- Never kill or touch processes/tmux sessions you did not start for this project (the `pg` tmux session and
  the paul-graham-llm loops belong to another project). Never `rm -rf` outside /var/tmp/kw35262.
- TACC (ls6): you CANNOT ssh there from seismic (Duo). Dev serving windows on TACC resubmit themselves
  until 2026-10-19 19:00 (control file `$SCRATCH/qwen36/serve/RESUBMIT_DEV` on TACC). Allocation rule from
  the user: only ATM26001 (cap 245 SU), then PHY22016 capped at 500; never ASC26025.
- Secrets: OpenAI key at ~/.config/openai/api_key (never print it); HF token in /var/tmp/kw35262/hf-cache.

## Current design (frozen; do not change)
- Base Qwen/Qwen3.5-9B @ c202236235762e1c871ad0ccb60c8ee5ba337b9a (7B-class fallback, disclosed).
- Experts swe / term / sci (QLoRA r32) trained on TACC; final merge = TIES density 0.5 lam 1.0
  (`configs/merge_final.json`), chosen on dev sets only. Ablation + controls in `results/dev/`, README §4.
- HF (public, verified): ktwu01/qwen35-9b-takehome-{expert-swe,expert-term,expert-sci,merged};
  index `models/hf_index.json`, rendered by `scripts/write_models_readme.py`.
- Eval environment frozen at git tag `env-v4-frozen` (apptainer patches). Serving: `scripts/serve.sh`
  (FP8 weights + FP8 KV, 262144 ctx). SWE-Pro/ASI agent: mini-swe-agent text config with `bash` fence.

## Running lanes (tmux sessions on seismic18; logs under ~/projects/qwen36-takehome/logs)
| session | what | endpoint |
|---|---|---|
| tb2baseA / tb2baseB | base TB2 seed 1 shards (parts 3, 4) | localhost:18000 (seismic18) / 127.0.0.1:18107 (TACC A100 slot 6) |
| tb2base2 | waits for base seed 1 complete, then seeds 2-3 (as parts) and 4-5 | localhost:18000 |
| tb2term | term TB2 seed 1 (then claims seed 2; lane15 preempts it) | seismic15:18000 |
| lane15 | after term seed 1: swe expert SWE-Pro, then term seeds 2+ (`scripts/lane_s15.sh`) | seismic15 |
| tb2mergedA | merged TB2 seed 1 shard 0/2 (part 2), then seeds 2+ via lane_tb2_next | seismic17:18000 |
| devlane / dev0-2 | merged TB2 seed 1 shard 1/2 on TACC dev windows (`scripts/lane_dev_windows.sh`) | 127.0.0.1:18101-18103 |
| sbpbase / sbpmerged | SWE-Pro HARD-51 + regrade for base / merged | localhost:18000 / seismic17:18000 |
| asibase / asisci / asimerged | ASI-Bench (1,800 s budget); sci/merged start when their A100 slot is up | 18107 / 18108 / 18109 |
| hlepoll / hlelane | HLE starts automatically when cais/hle access is granted (flag /var/tmp/kw35262/HLE_GRANTED) | 18107-18109 |
| tboracle2 | TB2 oracle re-run with 3 h budget (environment-failure classification) | none |
| vbase | vLLM base on seismic18 | |

## Every wake-up
1. `cd ~/projects/qwen36-takehome && python3 scripts/status.py` and `python3 scripts/cleanup_trials.py`.
2. Check each session above is alive (`~/.local/bin/tmux ls`); if one died with work left, read its log and
   restart it with the same command (see the lane scripts; continuation parts: `run_tb2.py --part N`,
   `PART=N bash scripts/run_swepro.sh`, `run_asi.sh` resumes). Never re-run a completed task.
3. If a vLLM server is down (seismic15/17/18 `curl localhost:18000/v1/models` via ssh), restart it with
   `bash scripts/serve.sh <model dir or Qwen/Qwen3.5-9B> <name> 18000` in its tmux session.
4. Disk: keep > 100 GiB free on /var/tmp.
5. Append a one-line note to `logs/handoff_progress.log` (time + status summary).

## End game (start 2026-10-19 19:00 CDT, finish by 21:30)
1. Stop launching new trials; let running ones finish until ~20:00, then stop runners (Ctrl-C; cancelled
   trials are excluded automatically). Incomplete seeds/runs are reported as incomplete with counts.
2. `python3 scripts/summarize.py --base /var/tmp/kw35262` (writes results/*, results/summary.csv,
   analysis/uncertainty.json). `python3 scripts/audit_network_use.py --base /var/tmp/kw35262`.
   `python3 scripts/failure_cases.py --base /var/tmp/kw35262 --n 40`.
3. Write `analysis/failures.md`: >= 20 merged-model failure cases from analysis/failure_evidence.jsonl, each
   with benchmark, task, category (definitions in the file), one-line evidence; counts per category;
   >= 3 concrete next experiments grounded in what you saw.
4. Logs into the repo: copy raw per-task JSON/trajectory indexes as needed (keep repo < 200 MB; large
   trajectories go into a compressed tarball attached to a GitHub Release with sha256 in logs/README.md).
   Write `logs/eval_lanes.json` from vLLM log start/end times; `logs/tacc_sacct.txt` cannot be fetched from
   seismic: write the SU figures already recorded below and say so.
   Then `python3 scripts/cost_report.py`.
5. README §6: fill the results table from results/summary.csv (TB2 = mean +- std over complete seeds;
   state number of complete seeds per model and partial-seed counts), macro average and paired-bootstrap
   CI, failure rates, coverage gaps (e.g. HLE if never granted, TB2 seeds < 5) stated plainly.
6. `report/text.yaml`: abstract_zh 150-200 Chinese characters (count them), notes_zh; then
   `python3 scripts/make_report.py` -> report.pdf (must be exactly 1 page; shrink text if not).
7. Update HF model cards with the results (`scripts/hf_upload.py` re-run for each model, or edit README.md in
   the HF repos via `huggingface_hub`), then `python3 scripts/write_models_readme.py` with the new revisions.
8. Commit (atomic) and push. Final line in logs/handoff_progress.log: DONE + final commit SHA.

## Known numbers to carry into the report
- TACC: ATM26001 balance 245 -> 226 SU at 2026-10-18 12:40 CDT (experts training ~10 SU, ablation ~3 SU,
  a100-small serving 1.5 SU/h per job, dev windows 6 SU per 2 h window). PHY22016/ASC26025 untouched.
- Training: experts on 3x A100 40GB (gpu-a100-dev), ~4 h wall; peak 18-19 GB; see logs/train-*/.

## Update 2026-10-18 13:05 CDT (from the Mac session)
- HLE access GRANTED 12:52. HLE locked (2,500 q; configs/eval/hle.lock.json, committed). Post-hoc HLE
  contamination check: only boilerplate 13-gram hits (documented in data/README.md, committed).
- tmux `hlelane` runs `scripts/lane_hle.sh` (resumable): base on 18107; merged on 18109+18101-18103
  (per-question routing by id hash); sci starts when 18108 (A100 slot 7) is up. Results in
  results/{base,merged,experts}/hle/<name>/run1/{predictions,judged}.jsonl. If it dies, just restart the lane.
- HLE judge = o3-mini-2025-01-31 with the OpenAI key; judging runs after generation inside run_hle.sh.

## Update 2026-10-18 14:20 CDT (from the Mac session): endpoint-unavailable rule
- Rule (commit 0720c6a), same for every model: a trial whose exception is InternalServerError (the model
  endpoint was unavailable: vLLM restart or TACC serving-window end) is treated like an operator
  cancellation: not scored, task re-run in a continuation part. ConnectError/RuntimeError (task container
  exec-server failures) remain environment failures counted in the denominator.
- At the time of the change only the 7 merged TB2 seed-1 trials you flagged were affected (no other model,
  no SWE-Pro trial). devlane was restarted from part 10 to re-run them. DISCLOSE this rule in README §5.

2026-10-18 15:13:51 CDT HLE concurrency capped at 12 in-flight per endpoint (commit 5c753bb, all models alike) so ASI/TB2 agents on A100 slots 6/7 are not starved; hlelane restarted (resumable by id). Base ASI stalled 13:18-15:10 under contention: only 1 base ASI timeout after 13:00, graded as is.
2026-10-18 15:15:17 CDT ASI orphan reaper running in tmux asireap (scripts/reap_asi_orphans.sh): kills mini processes with ppid 1 (asibench timeout kills unshare, mini survived and kept loading endpoints). Disclose in README as an infra fix; no scores change.

2026-10-18 15:36 CDT ASI scoring + HLE pacing (from the Mac session):
- asibench run is produce-only; scoring was missing. tmux asiscore runs scripts/lane_asi_score.sh: when a model's
  asibench run exits it runs scripts/score_asi.sh, writing /var/tmp/kw35262/asi-runs/<m>/local_score_seed31415.json
  (what collect.asi reads). Verified on merged partial results (dry run in /var/tmp/kw35262/dryrun).
- README deviations to state: (1) ASI judge = task contracts' openai/gpt-5.5, but the contracts ask temperature 0.0,
  which the OpenAI API rejects for gpt-5.5 ("only the default (1) value is supported"); LITELLM_DROP_PARAMS drops it,
  judge runs at API default, same for all models. (2) computer_science.euclidean_tsp_tour_optimization validity gate
  needs Docker (not available without sudo): those instances are scorer-invalid for every model; official mean
  excludes them, the all-instances mean counts them 0. (3) ASI orphan reaper (above).
- HLE: 12 in-flight/endpoint while that model's ASI runs, 24 after its ASI score file exists (lane_hle.sh restarts
  it automatically). Base HLE answers are long (mean ~25K tokens, ~half hit 32768), so base HLE is the critical path;
  check its predictions count each wake. If base HLE cannot finish by ~19:00 on 10-19, report HLE base on the
  answered subset honestly with n stated (do NOT drop unanswered silently) and paired bootstrap on the common subset.
- TACC: base slot 6 job 3518236 ends 2026-10-19 08:46; follow-on 3518874 (a100-small, K0=6, 12.5 h, afterany) queued
  so base keeps serving to ~21:15 on 10-19. ATM26001 balance 220 SU at 15:30; committed spend fits.

2026-10-18 16:10 CDT (Mac session) collector fixes + HLE capacity:
- Fixed in collect.py (pull before the end game): HLE read the wrong path (results/<group>/<model>/hle; real is
  results/<group>/hle/<model>/run1) so summarize would have skipped HLE; HLE denominator is now all 2,500 locked ids
  (unanswered = no_result, 0). ASI: only the 236 locked instances (sapt_water_dimer is the dataset's extra test task),
  official mean recomputed asibench-style on them; report's own mean kept as report_mean_percent_incl_extra_task.
- ASI timeouts: NOT re-run. Timeouts before 15:17 overlapped orphan/HLE overload, but post-fix base instances still
  time out (7 of 8 started 15:15-15:17), and re-running only failures would be a biased extra draw. Disclose in
  README: contention period 09:41-15:17 (orphaned agents + HLE 48 on A100 slot 6), and report per model the timeout
  rate for instances started before vs after 15:17.
- Mac session runs scripts/rebalance_dev_slot.sh: when lane_dev.log says "shard 1 of merged seed 1 complete", TACC dev
  slot 2 (18103) switches to base and /var/tmp/kw35262/hle_endpoints re-routes HLE (base 18107+18103, merged
  18109+18101+18102) and restarts hlelane. If the Mac session is gone and that has not happened, nothing breaks:
  HLE keeps the default routing (base only on 18107, slower).

2026-10-18 20:00:52 CDT Mac: dev-window chain had stopped at 17:21 (taccinfo absent on compute nodes, resubmit never fired); fixed with RESUBMIT_DEV_LEFT counter (b827824, set 12), new dev window 3519232 submitted. Rebalance watcher now moves ALL three dev slots to base after the merged shard (merged HLE fully judged). Mac handoff prompt: github.com/ktwu01/nowcoder-model-merging-exam/issues/1

2026-10-18 20:12 CDT Mac: b827824 still could not resubmit: TACC refuses sbatch on compute nodes ("Job submission is not allowed from this host"). Fixed (883d8ca): dev windows are chained from the login node; the dev QOS allows 3 submitted jobs, so the Mac runs scripts/tacc_dev_keeper.sh (every 10 min tops the chain up to 3, budget RESUBMIT_DEV_LEFT=9 windows, cutoff 10-19 19:00). Queued now: 3519232 (running to ~22:00), 3519242, 3519243. If dev slots 18101-3 stay down > 2.5 h, the Mac keeper is gone; nothing else breaks.

2026-10-19 01:10 CDT Mac: merged TB2 seed-1 shard 1 was livelocked: its last 2 tasks (caffe-cifar-10, feal-differential-cryptanalysis) have a 3 h agent timeout (override_timeout_sec 10800) but a dev window serves ~1 h 45 min, so each window cut them (InternalServerError, unscored) and the shard could never complete (the rebalance never fired). Actions: devlane stopped; those 2 trials run in tmux tb2mergedS1 on the persistent merged A100 slot 18109 (part 28, same model/flags/seed; log logs/tb2/merged-s1-p28.log). Dev slots 0-2 AND slot 7 (18108; sci HLE+ASI are done) now serve base; /var/tmp/kw35262/hle_endpoints = "base 18107 base 18107 18108 18101 18102 18103"; hlelane restarted (base HLE 1259/2500 at 01:04, concurrency 24 x 5 endpoints). Do not restart devlane. Disclose in README: those 2 trials ran on the A100-small slot instead of a dev window (same serving config).

2026-10-19 11:45 CDT Mac: SEISMIC18 REBOOTED at 08:03 (it stopped responding after the 02:46 wake; nothing ran 03:00-11:20). All tmux sessions on seismic18 were gone (incl. this loop); seismic15/17 vLLM survived. Restored by the Mac session; LANE TABLE ABOVE IS STALE, current lanes:
| session | what | endpoint |
|---|---|---|
| vswe | vLLM swe expert on seismic18 (was vbase) | localhost:18000 |
| sbpswe0..3 | REQUIRED: swe expert SWE-Pro HARD-51 (never ran before; lane_s15 waited on term s1). 4 disjoint parts PART=2..5 SBP_SHARD=i/4 (commit 3ab96db), N=8, logs/sbp_swe_p{2..5}.log | 18107 / localhost:18000 / 18108 / 18109 (TACC slots 6,7,8 now serve swe) |
| tb2term | term TB2 seed 1 part 2 (last 2 tasks), then seeds 2-5 | seismic15 |
| tb2mergedA | merged TB2 seed 2 part 2, seed 3 part 2, then seeds 4 5 | seismic17 |
| devlane | base TB2 seed 2 (parts 3+) then seed 3 (parts 2+) on dev windows (lane_dev_windows.sh base 2 3 0/1, commit 2b5f1bc) | 18101-18103 |
| hlejudge | base HLE judging (generation 2500/2500 done) | OpenAI |
NOTE: TACC a100-small jobs 3518366/3518367 (slots 7, 8 = 18108, 18109) END ~13:45 today. SWE parts PART=4 (shard 2/4) and PART=5 (shard 3/4) will be cut then (InternalServerError = unscored). When sbpswe0 or sbpswe1 finishes and sbpswe2/3 are dead, run the leftovers as a new continuation part WITHOUT a shard on that endpoint, in tmux, logging to logs/sbp_swe_p6.log: PART=6 bash scripts/run_swepro.sh swe <api> 8 (it selects every task with no finished non-cancelled agent trial). Slot 6 (18107) serves swe until ~21:15. Do not restart vbase, lane_s15, hlelane (its gate port 18107 no longer serves base), asireap, asiscore, devlane for merged. DISCLOSE in README: the reboot gap; swe SWE-Pro ran on 4 endpoints (3x A100 + RTX PRO 4000) in disjoint task parts, same agent config/budget; base SWE-Pro ran on seismic18 RTX, merged on seismic17. The pg tmux session (other project) also died in the reboot; do not touch it.

2026-10-19 13:20 CDT seismic18 loop: swe SWE-Pro HARD-51 COMPLETE (51/51 scored). seismic18 vLLM now serves MERGED (tmux vmerged, was vswe). Merged TB2 split into disjoint shards: tmux tb2mergedA = seismic17 s2 part 3 shard 0/2 then s3 part 3 shard 0/2; tmux tb2mergedB = seismic18 s2 part 4 shard 1/2 then s3 part 4 shard 1/2. TACC slots 18107-9 still serve swe (idle, nothing left). End game: run collect/summarize with /usr/bin/python3.12 (python3 is 3.6). Disclose the SWE-Pro RepeatedFormatError mechanism (action in reasoning_content; see logs/handoff_progress.log 11:4x).

2026-10-19 15:19 CDT seismic18 loop: REALLOCATION: seismic15 vLLM term -> base (tmux vbase on s15, NVIDIA RTX A4500, same serve.sh, base revision c202236). Reason: base TB2 s2 stuck at 74/89 (no dev window since ~14:05) while term s2 (4/89 + in-flight) could not complete before 19:00. term runner stopped (tb2term gone; term s2 is PARTIAL, report counts; its in-flight trials cancelled, unscored). tmux tb2baseS15 (on seismic18) = base s2 part 10 (15 tasks) then base s3 part 20 shard 0/2. devlane restarted as base seed 3 shard 1/2 only (no overlap). DISCLOSE: base TB2 s2 leftovers + s3 shard 0/2 ran on seismic15.

2026-10-19 16:14 CDT seismic18 loop: merged TB2 s2 REBALANCE: s17 shard 0/2 (p3) stalled (7 ok/26 at 16:11); stopped p3 (6 in-flight cancelled, unscored) and re-split its 19 unfinished: tmux tb2mergedA = s17 s2 part 7 sub-shard 0/2:1/2 (13 tasks) then s3 part 5 shard 0/2; tmux tb2mergedC (script /var/tmp/kw35262/merged_s18_next.sh) waits for s18 p4 (shard 1/2, 8 left) to end, stops tb2mergedB's own seed-3 step, then runs s2 part 6 sub-shard 0/2:0/2 (6 tasks) then s3 part 6 shard 1/2. Side effects: s17's loop briefly launched s3 p3 and a first s2 p5 (both stopped within ~1 min; no trial reached a result). merged s2 62/89, base s2 74/89 (p10 0/15 done, long tasks), disk 464 GiB

2026-10-19 17:12 CDT seismic18 loop: merged s2 part 6 (sub-shard 0/2:0/2, 6 tasks) started NOW on seismic18 (tmux tb2mergedC) instead of after p4 (p4 had 5 running, 0 pending, idle slot); s18 briefly runs up to 11 merged trials. tmux tb2watch (/var/tmp/kw35262/merged_s18_watch.sh) stops tb2mergedB's own seed-3 step when p4 ends. No merged seed-3 lane on s18 any more (cannot complete). Status: merged s2 71/89, base s2 74/89 (p10: 6 running since 15:18, 9 pending), disk 442 GiB

2026-10-19 17:35 CDT Mac: TACC slot 6 (127.0.0.1:18107, A100, job 3518874 until ~21:15) had been idle serving swe since 12:43; retargeted to BASE now (vLLM reload ~10 min). Use it for base TB2 seed 2 leftovers if useful (e.g. a sub-shard of the pending p10 tasks; same rules as before: never re-run finished tasks). Slots 7/8 (18108/18109) ended 13:45. Dev windows: next one (3519745) is estimated to start ~19:09, after the end-game cutoff; nothing is planned for it.

2026-10-19 17:50 CDT Mac (user decision): the WRITE-UP STARTS NOW in a separate session, tmux qwen36report (instructions ~/qwen36-report.md). It owns end-game steps 2-7 (summarize, failures.md, logs/cost, README, report.pdf, HF cards). This qwen36 session: keep the lanes running, do end-game step 1 only (stop new trials at 19:00, stop runners ~20:00) and write "RUNNERS STOPPED" with the time into logs/handoff_progress.log so qwen36report starts its final refresh. Do not edit README/report/analysis/HF cards yourself; report useful findings for the write-up in logs/handoff_progress.log instead.

2026-10-19 17:47 CDT seismic18 loop: (1) base TB2 s2: 18107 (TACC slot 6, now base) runs the 9 tasks p10 had pending as part 11 (tmux tb2base107; config configs/eval/tb2_jobs/tb2-base-s2-p11.json = p10 config with api 18107, job name p11, own task dir, n_concurrent 9; started 17:46). tmux tb2baseWatch (/var/tmp/kw35262/base_p10_watch.sh) stops p10 + tb2baseS15 chain once p10's 6 original trials (started 15:18) finish, so p10's late starts of those 9 tasks are cancelled; collector keeps the first finished trial in part order (p10 < p11), outcome-independent. (2) A dev window came up 17:46 (earlier than the 19:09 estimate): dev0-2 run base s3 shard 1/2 (parts 2-4, 45 tasks, n 8 each); seed 3 is PARTIAL, report counts. devlane controller stopped 17:46 (no more windows); dev runners end at the 20:00 stop or window end (InternalServerError, unscored). (3) tmux tb2watchA stops tb2mergedA's seed-3 step until 20:30. Status: merged s2 76/89 (p4 3 running, p6 4, p7 6; 0 pending), base s2 74/89. FINDING for write-up: every remaining long-tail task runs to the 3 h agent budget; the TB2 tail, not throughput, set seed completion times.
