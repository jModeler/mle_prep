# Tubi MLE prep, loop 2 (Dec 2026)

Fresh prep for a second run at the Tubi MLE loop. The first technical stage has
two blocking rounds: **ML Coding** and **ML Breadth and Depth**, each 60 minutes.
Target is the week of **Mon Feb 1, 2027**, with the active plan finishing Fri Jan
23 and Jan 25 to 31 as buffer. `SCHEDULE.md` is the dated calendar; the plan files
keep the full detail as Day 1..N.

## The loop (6 stages)

1. First technical stage: **ML Coding** + **ML Breadth and Depth** (this folder's
   core). Blocking.
2. (earlier screen)
3. **Virtual Onsite Part 1:** two technical interviews with engineers. See
   `virtual_onsite/PART_1_TECHNICAL.md`.
4. **Virtual Onsite Part 2:** a project retrospective with leadership. See
   `virtual_onsite/PART_2_RETROSPECTIVE.md`.
5. Reference check (light note in `virtual_onsite/PART_2_RETROSPECTIVE.md`).
6. Offer.

Stages 3 and 4 are locked until the first technical stage clears, so the onsite
docs are background prep. Build the story bank early; it is the long pole and
feeds both onsite parts.

> Loop-1 prep lives one level up (`../PREP_PLAN.md`, `../BD_PLAN.md`,
> `../prep_days/`). Treat it as history. The coding round changed enough that
> loop-1 coding prep does not transfer. See "What changed" below.

---

## The two rounds (loop-2 brief, verbatim intent)

### ML Coding (60 min)
- CoderPad, Python, **AI-assisted coding is allowed and encouraged** (ChatGPT,
  Claude).
- Environment: Python with **NumPy, Pandas, scikit-learn**. Deep-learning
  frameworks and package installation may not be available. No custom env setup.
- You are given a **dataset** and asked to build a **working ML solution**.
- Graded on six things:
  1. Understand and analyze data.
  2. Build a working solution.
  3. Use AI effectively as an accelerator.
  4. Debug and validate results.
  5. Explain design decisions and tradeoffs.
  6. Critique and improve a baseline solution.
- Emphasis is execution, engineering judgment and problem solving. The most
  sophisticated model is not the point.

### ML Breadth and Depth (60 min)
- **Breadth:** core ML knowledge (classical algorithms, DL fundamentals, model
  evaluation).
- **Depth:** your area of expertise and ability to reason through complex ML
  problems.
- Verbal discussion, no coding.

---

## What changed from loop 1

The coding round is a different exam now. Loop 1 was from-scratch algorithms in
pure stdlib with **no LLMs**. Loop 2 is a dataset-driven ML build with
**NumPy, Pandas and scikit-learn available** and **AI assistance encouraged**.

| Dimension | Loop 1 | Loop 2 |
|---|---|---|
| Task | Implement K-Means, KNN, event store from scratch | Given a dataset, build a working ML solution |
| Libraries | stdlib only (`collections`, `bisect`, `heapq`) | NumPy, Pandas, scikit-learn |
| AI tools | Forbidden | Encouraged, and graded |
| New grading axis | n/a | Data analysis, validation, baseline critique |

The classical-algorithms-from-scratch muscle is now a breadth-round talking
point, not a coding-round task.

---

## How to use these docs

1. Read `CODING_PLAN.md` and `BD_PLAN.md`. Pick a start date and anchor the days.
2. **Start with no AI.** Your Python is rusty, so the first phase rebuilds raw
   fluency in NumPy, Pandas and scikit-learn by example, with AI turned off.
   You cannot judge or critique AI output you could not have written yourself.
3. Only after the fundamentals ramp do you turn AI on. `AI_ASSIST_PLAYBOOK.md`
   is how to use it so it reads as a strength, not a crutch.
4. `CODING_PLAYBOOK.md` is the 60-minute game plan plus the baseline-critique
   checklist. Re-read it before every mock and on interview morning.

### Running the code locally

System Python here has none of the packages. Use `uv` to pull them on the fly
(no install needed):

```
uv run --with numpy --with pandas --with scikit-learn python <file>.py
```

CoderPad will have the packages preinstalled, so in the real round you just
`import` them.

---

## File index

| File | What it is |
|---|---|
| `SCHEDULE.md` | Dated master calendar (target week of Feb 1, 2027). Maps each Day N to a real date. |
| `CODING_PLAN.md` | Phased coding-round plan. No-AI fundamentals first. |
| `BD_PLAN.md` | Breadth-and-depth plan. Breadth coverage plus four depth tracks. |
| `CODING_PLAYBOOK.md` | 60-min game plan, EDA checklist, validation checklist, baseline-critique checklist. |
| `AI_ASSIST_PLAYBOOK.md` | How to use AI as an accelerator and have it score as a strength. |
| `fundamentals/` | No-AI learn-by-example files: NumPy, Pandas, scikit-learn. |
| `datasets/make_dataset.py` | Synthetic streaming dataset with planted messiness. Feeds mocks and drills. |
| `baselines/flawed_baseline.py` | A deliberately flawed baseline to critique and fix. |
| `baselines/flawed_baseline_ANSWERS.md` | The planted flaws, fixes and what to say. Do not read until you have critiqued it yourself. |
| `mocks/` | Sealed, new-format timed mock prompts. |
| `projects/` | Onsite-prep build track: runnable Tubi prototypes (CF recommender with cold start, ranking funnel, bandit exploration, calibrated CTR, two-tower deep retrieval, full pipeline lifecycle). See `projects/JD_ALIGNMENT.md` for the Toronto JD mapping. |
| `virtual_onsite/PART_1_TECHNICAL.md` | Onsite Part 1: ML system design framework, Tubi surfaces, code deep-dive prep. |
| `virtual_onsite/PART_2_RETROSPECTIVE.md` | Onsite Part 2: leadership retrospective, story bank, reference-check note. |
