# Mocks

Timed, 60-minute, new-format mocks. Same protocol as the loop-1 drills: strict
clock, think out loud, AI allowed, Claude plays interviewer per
`../../Memory/feedback_interview_roleplay.md`.

## Protocol

1. Do not open a prompt file until the clock starts. Clarifying questions before
   the clock are on a paused timer.
2. Start a 60-minute countdown and a count-up stopwatch (see
   `../../prep_days/SOLVING_TIPS.md`).
3. Work the `CODING_PLAYBOOK.md` minute plan: clarify, EDA, baseline, improve,
   critique and wrap.
4. AI is allowed. Narrate what you delegate and what you verify
   (`../AI_ASSIST_PLAYBOOK.md`).
5. On "done": the interviewer reviews against the six graded criteria and the
   baseline-critique checklist, honest feedback, time overruns called out.

## The mocks

- `MOCK_1_PROMPT.md` — build a working solution from a dataset.
- `MOCK_2_PROMPT.md` — critique and improve a handed-over baseline.

Both run on `../datasets/make_dataset.py`. Regenerate with a different seed if you
want fresh data:
`python -c "import sys; sys.path.insert(0,'../datasets'); from make_dataset import make_sessions; make_sessions(seed=7).to_csv('../datasets/sessions.csv', index=False)"`
