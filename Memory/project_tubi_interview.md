---
name: project-tubi-interview
description: Saisandeep is prepping for Tubi Staff/Principal MLE interviews. Loop 2 reopened Dec 2026; fresh prep lives in tubi_loop2/. The ML Coding round CHANGED (AI-assisted, sklearn/pandas, dataset-driven, baseline critique). Loop-1 plans (PREP_PLAN.md, BD_PLAN.md) are history.
type: project
---

## Loop 2 (reopened 2026-12-11) — ACTIVE

Saisandeep is back on the Tubi MLE loop. Fresh prep is in `tubi_loop2/`.
**Target: stage-1 rounds in the week of Mon Feb 1, 2027** (user chose early Feb for
buffer). Active plan finishes Fri Jan 23, with Jan 25-31 as polish/rest. Prep
starts Mon Dec 14, 2026; holidays (Dec 23-Jan 1) are deliberately light. The dated
calendar is `tubi_loop2/SCHEDULE.md`; CODING_PLAN/BD_PLAN keep Day-N detail.

The 6-stage loop: (1) first technical stage = ML Coding + ML Breadth and Depth
(blocking), (3) Virtual Onsite Part 1 = two technical interviews with engineers,
(4) Virtual Onsite Part 2 = project retrospective with leadership, (5) reference
check, (6) offer.

**The ML Coding round changed fundamentally from loop 1:**
- Loop 1: from-scratch algos (K-Means, KNN, event store), stdlib only, NO LLMs.
- Loop 2: AI assistance ENCOURAGED (ChatGPT/Claude). NumPy, Pandas, scikit-learn
  available; DL frameworks and pip installs may not be. You are handed a dataset
  and build a working ML solution, and you critique and improve a baseline.
- Graded on: data analysis, working solution, effective AI use, debug/validation,
  explaining tradeoffs, critiquing a baseline. Execution and judgment over
  sophistication.

**Key loop-2 decisions (from the user):** start with a NO-AI package-fluency ramp
(Python is rusty, get to staff-level NumPy/Pandas/sklearn by worked example),
then turn AI on. B&D depth covers all four tracks: recsys/ranking, LLM/agents/eval
(lead, his authentic current expertise), production ML lifecycle, experimentation/
causal. Breadth covers classical algorithms, DL fundamentals, model evaluation.

`tubi_loop2/` scaffold: CODING_PLAN, BD_PLAN, CODING_PLAYBOOK, AI_ASSIST_PLAYBOOK,
`fundamentals/` (no-AI numpy/pandas/sklearn by example), `datasets/make_dataset.py`
(synthetic streaming data with planted leaks/missingness/imbalance),
`baselines/flawed_baseline.py` + ANSWERS (critique drill, 0.991 -> honest ~0.70),
`mocks/` (2 sealed prompts), `virtual_onsite/` (Part 1 technical, Part 2 retro).
Run code via `uv run --with numpy --with pandas --with scikit-learn python <f>`.

Related: [[project-tubi-interview]] history below is loop 1.

---

## Loop 1 (June 2026) — HISTORY

Saisandeep was preparing for two blocking Tubi MLE interview rounds:

1. **ML Coding** (~2026-06-18) — 60 min, Python 3 on CoderPad. Themes (per the official prep PDF in `instructions/`): event stores with time-range queries, weighted sampling / recommendation logic, core ML algos from scratch (K-Means, KNN, distance metrics). Most candidates fail because they can't complete the end-to-end pipeline in 60 min.
2. **ML Breadth & Depth** (date TBD) — 60-min verbal discussion covering supervised/unsupervised, ensembles, embeddings, transformers, RAG, RLHF, learning-to-rank, etc.

The 25-day coding-round prep plan lives at `PREP_PLAN.md` (root of this repo). It's structured in four phases: DSA foundations → ML primitives from scratch → end-to-end pipeline mocks → polish.

**Why:** Recruiter feedback flagged completion under time pressure as the main failure mode — so the plan optimizes for fluency and "working-first, polish-later" muscle memory rather than breadth.

**How to apply:**
- When Saisandeep asks for help on a prep topic, default to a timed-practice framing (under X minutes, from a blank file).
- Reinforce the staff-level habits listed at the top of `PREP_PLAN.md` (clarify first, modularize, narrate trade-offs).
- If asked to invent practice problems, lean toward the three theme buckets above, not generic LeetCode.
- The breadth/depth round will need its own plan later — don't conflate the two.
