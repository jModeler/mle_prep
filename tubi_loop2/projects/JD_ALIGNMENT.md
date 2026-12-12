# JD alignment — Tubi MLE (Staff & Principal), Recommendations, Toronto

This maps the job description to the concrete artifacts in this track, so you can
point an interviewer at running code for each claim. The role is deep-learning
recommendations first, for a global audience at 100M+ monthly active users over
the largest catalog in the industry.

## Role summary

- Machine Learning Engineer, Staff and Principal, on the Recommendations team,
  Toronto, hybrid.
- Leads design and build of recommendation systems for a global, multi-region
  audience.
- Named stack: deep learning for recommendations (TensorFlow, PyTorch), full-stack
  ML pipelines, statistics (hypothesis testing, regression analysis, evaluation
  metrics).
- Domains named: recommendations (primary), search, content understanding, ads
  optimization, personalization. No LLM or experimentation-platform work mentioned.

## Responsibilities mapped to artifacts

| JD responsibility | Artifact that demonstrates it |
|---|---|
| Design advanced recommendation systems | `05_two_tower_dl` (deep retrieval), `01_cf_recommender` (CF and MF), `02_ranking` (ranker) |
| Deep dive into algorithmic components | `05_two_tower_dl/two_tower_numpy.py` (forward, backward and SGD by hand) |
| Build and deploy full ML pipelines | `06_pipeline_lifecycle` (extract, feature, train, test, package, serve) |
| Monitor and optimize deployed models | `06_pipeline_lifecycle` (PSI drift, serving PR-AUC check, retrain trigger) |
| Optimize for scale across regions | the "how this scales" section in every project README, with per-region notes |
| Collaborate to improve engagement | metric choices tied to watch time and completion across the projects |

## Requirements mapped to artifacts

| JD requirement | Where it shows |
|---|---|
| Deep learning for recommendations (TensorFlow, PyTorch) | `05_two_tower_dl` numpy and PyTorch versions |
| Full-stack pipeline build and deploy | `06_pipeline_lifecycle` end to end with a joblib serving artifact |
| Statistics: hypothesis testing, evaluation metrics | `eval_utils.py` (bootstrap CI, paired bootstrap test), wired into `05` and `06` |
| Deep dive and understand overall ML architecture | the retrieve-then-rank funnel across `05` -> `02`, plus each README's tradeoffs |

## Domains mapped to artifacts

| JD domain | Artifact |
|---|---|
| Recommendations (primary) | `01`, `02`, `05` |
| Ads optimization | `04_ctr_completion_calibrated` (CTR-style probability for an ad or nudge decision) |
| Content understanding | `01` cold-start section (co-watch and metadata title embeddings as the stand-in) |
| Personalization and cold start | `01` (new user and new title), `03` (exploration for new titles) |
| Search | design-only in `../virtual_onsite/PART_1_TECHNICAL.md` |

## How to frame depth for THIS role

This JD is deep-learning-recommendations first. It names TensorFlow and PyTorch and
says nothing about LLMs or an experimentation platform. So for this interview, lead
the depth with recommendations and ranking (projects 01, 02, 05) and production ML
lifecycle (project 06). Keep the statistics crisp (project `eval_utils` plus the
calibration work in 04).

Hold your LLM, agents and eval expertise as a secondary thread. Bring it only when
asked where modern methods fit, framed as content understanding (multimodal title
embeddings that replace the metadata proxy in project 01) or catalog metadata
enrichment. Do not open with it. For this team, the recommendations and
production-ML depth is the match.
