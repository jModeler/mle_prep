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
| `05_two_tower_dl` | Deep-learning retrieval at catalog scale | Two-tower towers, in-batch negatives, the logit scale, ANN serving, TensorFlow/PyTorch, multi-region |
| `06_pipeline_lifecycle` | The full-stack ML pipeline the JD asks for | Extract, feature, train, test, package, serve, monitor (PSI drift, retrain trigger) |

`eval_utils.py` adds the statistics the JD names: a bootstrap confidence interval
on a metric and a paired bootstrap test between two models. It is wired into
projects 05 and 06. `JD_ALIGNMENT.md` maps the Tubi Toronto job description to the
exact artifact that demonstrates each line, and how to frame depth for that role.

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
    uv run --with numpy --with pandas --with scikit-learn python projects/05_two_tower_dl/two_tower_numpy.py
    uv run --with numpy --with pandas --with scikit-learn python projects/06_pipeline_lifecycle/pipeline_lifecycle.py
    uv run --with numpy python projects/eval_utils.py

Each script prints a short result and ends with "all checks passed".

The PyTorch twin of the two-tower (`05_two_tower_dl/two_tower_torch.py`) needs the
torch wheel, a large first-time download:

    uv run --with torch --with numpy --with pandas --with scikit-learn python projects/05_two_tower_dl/two_tower_torch.py

## What stays design-only

Deep-learning retrieval itself is buildable here: project 05 runs a two-tower model
in both numpy and PyTorch on CPU. What stays design-only is raw video and audio
content understanding, which needs a GPU and large multimodal models we cannot run
here. Project 01 shows the practical stand-in:
title embeddings from co-watch and from metadata. In the interview, explain how a
multimodal content encoder would replace the metadata proxy and give a brand-new
title a usable vector on ingest, before anyone watches it. Large-scale ANN serving,
ad-pod assembly and FAST channel scheduling are design topics too, covered in
`../virtual_onsite/PART_1_TECHNICAL.md`.
