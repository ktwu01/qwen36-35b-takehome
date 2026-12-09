# REPORT SESSION: write the Qwen take-home deliverables from the results we have

You are a Claude Code session in tmux `qwen36report` on seismic18, started with `/loop 30m`. Nobody is
watching. Do not ask questions: decide, act, record. Re-read this file every wake-up.
Repo (shared working copy): `~/projects/qwen36-takehome` (github.com/ktwu01/qwen36-35b-takehome, main).
Another session (tmux `qwen36`, driven by ~/qwen36-goal.md) keeps the eval lanes running and stops the
runners at ~20:00. YOU own the write-up (its end-game steps 2-7). Read ~/qwen36-goal.md once for context
(design, deviations to disclose, every update note); do not touch the lanes.

## Source of truth and hard rules
- Exam: `gh api repos/ktwu01/nowcoder-model-merging-exam/contents/exam-description.md --jq .content | base64 -d`.
  Read it first. Satisfy exactly what it asks for the README, report.pdf, failure analysis, results, HF
  cards; never add requirements it does not ask for.
- DEADLINE 2026-10-19 22:53 CDT. Final commit + push by 21:30 CDT.
- Honesty: report exactly what ran. Never drop failures from denominators. Runs still in progress or
  incomplete (TB2 seeds < 5 for every model) are stated as such with counts, never called complete.
  Report every regression plainly (merged is below base on SWE-Pro and TB2 seed 1 so far); a negative or
  mixed result written up rigorously is the goal, not a spin.
- Writing: never use em dashes; no slogans; precise and factual. report.pdf abstract is Chinese.
- Git: `git pull --rebase --autostash` before every commit; atomic commits, one logical change each,
  message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; never force-push, never
  rewrite history. Commit only files you wrote or regenerated (never `git add -A`; ignore .nfs* files).
- Never touch tmux sessions or processes you did not start (eval lanes, `qwen36`, `pg`).
- Secrets: OpenAI key at ~/.config/openai/api_key, HF token in /var/tmp/kw35262/hf-cache: never print them.

## Phase A (now, finish by ~19:30): complete draft from the preliminary results
1. `python3 scripts/summarize.py --base /var/tmp/kw35262` (results/*, results/summary.csv,
   analysis/uncertainty.json), `python3 scripts/audit_network_use.py --base /var/tmp/kw35262`,
   `python3 scripts/failure_cases.py --base /var/tmp/kw35262 --n 40`. If a script fails on partial data,
   fix the script (small, tested change, own commit), do not hand-edit numbers.
2. `analysis/failures.md`: >= 20 merged-model failure cases from analysis/failure_evidence.jsonl, each with
   benchmark, task, category (the exam's categories: localization error, patch error, test-understanding
   error, merge-induced regression, environment/tool failure, timeout, other), one-line evidence read from
   the actual trajectory/log; counts per category; >= 3 concrete next experiments grounded in what you saw.
   Include the failure reasons already found in ~/qwen36-goal.md and logs/handoff_progress.log (e.g. SWE-Pro
   RepeatedFormatError mechanism, TB2 AgentTimeoutError share, in-container tmux loss RuntimeErrors).
3. Logs: logs/eval_lanes.json from vLLM log start/end times; logs/tacc_sacct.txt with the SU figures
   recorded in ~/qwen36-goal.md (state that sacct could not be fetched from seismic); then
   `python3 scripts/cost_report.py`. Keep the repo < 200 MB.
4. README §6 Results: table from results/summary.csv for Base, each expert (with its evaluated scope), merged
   on all four benchmarks; TB2 = mean +- std over complete seeds with the number of complete seeds and
   partial-seed counts per model; macro average and paired-bootstrap CI of merged vs base; run failure
   rates; cost/time. Mark the section "preliminary, runs in progress at <time>" during phase A.
   README §5: add every deviation listed in ~/qwen36-goal.md update notes not yet in §5 (seismic18 reboot
   gap 03:00-11:20 on 10-19, swe SWE-Pro split across 4 endpoints, endpoint-unavailable rule, HLE
   concurrency caps, ASI judge temperature / TSP docker / orphan reaper / contention timeouts, the 2 merged
   TB2 trials moved to the A100-small slot, TB2 seeds < 5). §8 limitations accordingly.
5. `report/text.yaml` (abstract_zh 150-200 Chinese characters, count them; process; results; notes_zh),
   then `python3 scripts/make_report.py` -> report.pdf, exactly 1 page (shrink text if not). It must contain
   the 4 benchmarks x {Base, experts, merged} score matrix (experts not run on all four marked with scope),
   macro-average change, run failure rates and cost.
6. HF model cards: add the (preliminary) results and the merge recipe/loading notes for each of
   ktwu01/qwen35-9b-takehome-{expert-swe,expert-term,expert-sci,merged} (scripts/hf_upload.py or edit
   README.md via huggingface_hub), then `python3 scripts/write_models_readme.py` with the new revisions.
7. Commit and push each piece as it is done (do not wait for phase B). Log one line per step in
   logs/report_progress.log ("<time> phase A step N done, commit <sha>").

## Phase B (after the `qwen36` session has stopped the runners, ~20:00-20:15; check logs/handoff_progress.log)
Re-run step 1, refresh numbers in README §6, failures.md counts, report.pdf, HF cards; drop the
"preliminary" marker but keep incomplete-run counts; commit + push by 21:30. Last line in
logs/report_progress.log: DONE + final commit SHA. Then stop your loop.
If at 21:00 the runners are still not stopped, do phase B anyway on the data present at that time.
