# Projects track — build the common Tubi problems

Runnable reference prototypes for the problems a Tubi MLE tackles. Each project is
small, runs in the NumPy, Pandas and scikit-learn sandbox, and doubles as a
talking point for the Virtual Onsite Part 1 (two technical interviews with
engineers: ML system design plus applied problem solving).

These are onsite prep, so they come after the fundamentals ramp and the first
technical stage. AI assistance is allowed when you work them. The reference
implementations are here to study, run and extend, not to copy blind. Read the
code, run it, change one thing and predict the effect, then check.

## What each project backs

| Project | Problem | Interview talking point |
|---|---|---|
| `01_cf_recommender` | Recommend titles, implicit feedback, long tail | Retrieval, CF vs MF, cold start for new users and new titles, content embeddings as a video-understanding stand-in |
| `02_ranking` | Rank a candidate set per user | The retrieval-then-ranking funnel, learning to rank, nDCG vs accuracy, the offline-online gap |
| `03_bandit_exploration` | Surface new titles under uncertainty | Exploration vs exploitation, Thompson sampling, off-policy evaluation, why pure RL is rare |
| `04_ctr_completion_calibrated` | Probability for a product decision | Imbalance, PR-AUC, probability calibration, threshold selection for a budget |

## Shared data

`data/make_interactions.py` builds a synthetic catalog plus user-title
interactions with latent user and title structure, a long-tail popularity
distribution and brand-new cold-start titles. Projects 01 to 03 use it. Project 04
reuses the sessions data from `../datasets/make_dataset.py`.

The interaction data has real collaborative structure by construction, so CF and
matrix factorization beat popularity, and genre metadata is a usable proxy for a
title's latent vector (which is what makes the cold-start content fallback work).

## Run everything

Generate the shared data once, then run each project:

    cd tubi_loop2
    uv run --with numpy --with pandas python projects/data/make_interactions.py
    uv run --with numpy --with pandas --with scikit-learn python projects/01_cf_recommender/cf_recommender.py
    uv run --with numpy --with pandas --with scikit-learn python projects/02_ranking/ranking.py
    uv run --with numpy --with pandas --with scikit-learn python projects/03_bandit_exploration/bandit_exploration.py
    uv run --with numpy --with pandas --with scikit-learn python projects/04_ctr_completion_calibrated/ctr_calibrated.py

Each script prints a short result and ends with "all checks passed".

## What stays design-only

Raw video and audio understanding needs a GPU and models we cannot run here, so it
is a design-discussion topic, not code. Project 01 shows the practical stand-in:
title embeddings from co-watch and from metadata. In the interview, explain how a
multimodal content encoder would replace the metadata proxy and give a brand-new
title a usable vector on ingest, before anyone watches it. Large-scale ANN serving,
ad-pod assembly and FAST channel scheduling are design topics too, covered in
`../virtual_onsite/PART_1_TECHNICAL.md`.
