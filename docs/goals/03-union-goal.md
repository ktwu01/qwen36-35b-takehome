# GOAL: train the `union` control adapter and report "merge vs one adapter on the union" (README section 4, Controls)

You are a Claude Code session in tmux `qwen36union` on seismic18, started with `/loop 30m`. Nobody is watching.
Do not ask questions: decide, act, record. Re-read this file every wake-up; trust the live machine over this file.
Repo (working copy): `~/projects/qwen36-takehome` (remote github.com/ktwu01/qwen36-35b-takehome, private, main;
git and gh logged in as ktwu01). `git pull --ff-only` before you edit anything.

## Why
README section 4 "Controls" says the union control (one LoRA on the 8,000-example union of the three expert sets)
failed as a 3-GPU DDP run (`DistributedDataParallel` hides `get_base_model`) and was dropped. The research question
in README section 1 ("does a merge beat simply training one adapter on the union of the data?") is unanswered.
Fix: train it single-GPU on seismic18 (RTX PRO 4000 Blackwell 24 GB, no DDP, so the existing sft.py path works),
with the experts' exact config (`configs/experiment.yaml`, grad-accum 16 = global batch 16 like the experts; NOT 15).

## Hard rules
- Exam guide is the only source of requirements:
  `gh api repos/ktwu01/nowcoder-model-merging-exam/contents/exam-description.md --jq .content | base64 -d`.
  Never add requirements or disclosures it does not ask for, beyond honestly stating how this run differs.
- Honesty: report exactly what ran. If it fails or is unfinished, say so; never present partial training as final.
- Public naming: never write TACC, Lonestar6, ls6 or any allocation code in anything committed; the cluster is "HPC".
- Writing: never use em dashes; no slogans; precise and factual.
- Git: atomic commits, one logical change each; message ends with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never force-push or rewrite history.
  Do not commit the pre-existing untracked files (configs/eval/tb2_jobs/*, data/smoke/, logs/tb2/base-107.log).
- Never touch processes or tmux sessions you did not start (pg* loops and paul-graham-llm belong to another
  project). Never `rm -rf` outside /var/tmp/kw35262 and outputs/union-smoke.
- Do not start benchmark evaluations (TB2/SWE-Pro/HLE/ASI) for union; dev loss only, same as the merge ablation.
- Env: python `~/projects/paul-graham-llm/.venv/bin/python`;
  `export HF_HOME=~/hf-cache HF_HUB_OFFLINE=1 PYTHONPATH=src PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
  System python3 is 3.6; use /usr/bin/python3.12 for non-torch repo scripts.
- Progress log: append one dated line per wake to `logs/handoff_progress.log` (prefix "seismic18 union loop").

## Steps (state lives on disk; skip what is done)
1. Smoke: tmux `union-smoke` (started 2026-10-22 22:46 CDT by the Mac session) runs 3 steps into
   `outputs/union-smoke`, log `/var/tmp/kw35262/union_smoke.log` (not unbuffered, so the log may stay empty until
   exit). When it ends: check it reached step 3 (outputs/union-smoke/metrics.jsonl), peak memory, sec/step. If it
   OOMs, diagnose (other GPU users? `nvidia-smi`) before changing config; any config change must be disclosed.
   Record sec/step and projected full-run hours (500 steps = 8000/16) in the progress log. Then
   `rm -r outputs/union-smoke`.
2. Full run in tmux `union-train`:
   `python -m takehome.sft --expert union --data data/processed/union --out outputs/union`
   (append log to `logs/train-union/train_seismic18.log`). It resumes from `outputs/union/ckpt` automatically
   (get_last_checkpoint); if the process dies or seismic18 reboots, relaunch the same command.
3. Each wake while training: report step / train loss / dev loss from outputs/union/metrics.jsonl in the progress log.
4. When `outputs/union/adapter/adapter_model.safetensors` exists: dev loss exactly as
   `scripts/hpc_merge_ablation.slurm` does for the experts:
   `python -m takehome.merge --method single --experts outputs/union --out /var/tmp/kw35262/union-full`
   then `python -m takehome.dev_loss --model /var/tmp/kw35262/union-full --name union --out results/dev/union.json`
   (logs logs/merge_union.log, logs/devloss_union.log). Copy merge_recipe.json to results/dev/union.recipe.json.
   bf16 9B is ~19 GB; if dev_loss OOMs on 24 GB, diagnose before changing anything. Then delete
   /var/tmp/kw35262/union-full.
5. Resources: union row in the same format as the experts (see logs/train-swe/ for what is kept, and
   scripts/train_resources.py). Copy metrics.jsonl/resources.csv into logs/train-union/.
6. Write-up (commit each logical change separately):
   - README section 3: union trained single-GPU on RTX PRO 4000 Blackwell, batch 1 x 16, one epoch, same seed,
     not on the HPC A100s; add it to the resources table; fix the "(union: 3 GPUs x 1 x 5 = 15)" batch note.
   - README section 4 Controls: replace the "failed ... dropped" bullet with the union dev-loss result vs the
     selected TIES merge and vs each expert (add a row to the dev-loss table), and one sentence answering the
     section 1 question on dev loss only (it says nothing about benchmarks). Keep the old DDP failure as one clause.
   - Update curves/ if scripts/plot_curves.py covers the dev ablation (rerun it). Update scripts/hpc_train_union.slurm
     comment or README reproduction line so reproduction matches what ran.
   - grep "union" in report/ and analysis/; keep them consistent. Rebuild report.pdf with scripts/make_report.py
     only if it builds on this host; else note in the progress log that report.pdf needs a rebuild on the Mac.
7. Upload the union adapter to HF as `ktwu01/qwen35-9b-takehome-union` only if scripts/hf_upload.py supports it
   cleanly; then add it to models/hf_index.json and rerun scripts/write_models_readme.py. Otherwise skip and say so.
8. Push. Append "UNION DONE" + a one-paragraph summary to logs/handoff_progress.log, commit, push, then stop the
   loop. Leave tmux sessions you started finished or killed.
