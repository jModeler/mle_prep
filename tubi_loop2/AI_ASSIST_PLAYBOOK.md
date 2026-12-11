# Using AI as an accelerator (and scoring well for it)

The brief says AI tools are encouraged and that "use AI effectively as an
accelerator" is a graded criterion. That means how you use AI is being watched.
The signal they want: you drive, AI types; you verify everything; you catch it
when it is wrong. The anti-signal: you paste prompts, run whatever comes back,
and cannot explain it.

This is why Phase 1 of the coding plan turns AI off. You can only judge AI output
you could have written yourself.

---

## The mental model: you are the senior, AI is a fast junior

You own the approach, the data understanding, the metric, the validation and the
final call. AI is a fast pair who types boilerplate and recalls API details. You
would never merge a junior's PR without reading it. Same here.

---

## The workflow

1. **Decide the approach yourself.** EDA findings, task type, metric, split
   strategy, baseline model. Do this from your own reading of the data, out loud.
   Do not ask AI "what model should I use" as the opening move.
2. **Delegate the typing you already understand.** "Scaffold a ColumnTransformer
   with median imputation plus standard scaling for these numerics and
   most-frequent imputation plus one-hot for these categoricals." You know the
   shape; AI fills it faster than you type it.
3. **Read every line before running it.** Out loud if it helps: "this fits on
   X_train, good; this encoder handles unknown categories, good."
4. **Run a verification check.** Shapes, dtypes, no NaN after transform, metric in
   a sane range given the base rate.
5. **Integrate only what you understand.** If you cannot explain a line, do not
   keep it. Ask AI to explain, or rewrite it simpler.

---

## Good prompts vs weak prompts

| Weak (loses points) | Strong (gains points) |
|---|---|
| "Build me a model for this CSV." | "I will predict completion, a binary target at ~25% positive. Scaffold a leakage-safe sklearn Pipeline: median-impute + scale numerics, most-frequent-impute + one-hot categoricals, logistic regression, class_weight balanced." |
| "Why is my accuracy low?" | "ROC-AUC is 0.62 under 5-fold stratified CV. Here is my feature list and the Pipeline. Suggest two feature ideas grounded in these columns; I will validate each." |
| "Fix this error." (paste only) | "This ColumnTransformer raises ValueError on the genre column. I think genre has unseen categories at transform time. Confirm and show the OneHotEncoder argument that handles it." |

The strong versions carry your decisions. AI accelerates execution of a plan you
already have.

---

## Anti-patterns that read as a no-hire

- **Blind paste-and-run.** Code you did not read, producing a number you cannot
  defend.
- **Letting AI choose the approach.** If the model, metric and split came from AI
  and you cannot justify them, you failed criteria 1, 4 and 5.
- **Not catching AI leakage.** AI frequently fits scalers before the split, uses
  accuracy on imbalanced data, or keeps a leaky feature. Not catching it is worse
  than writing it yourself.
- **Hallucinated APIs.** AI invents sklearn arguments that do not exist. If you
  cannot tell, you cannot use AI safely. (Phase 1 is the fix.)
- **Silent use.** Pasting into AI without narrating. The interviewer cannot grade
  judgment they cannot see.

---

## Verifying AI-generated ML code (a specific checklist)

AI code looks confident and is often subtly wrong. Before you trust a number from
AI-written code:

- [ ] Is any transform fit before the train/test split? (Classic AI leak.)
- [ ] Is the metric appropriate, or did it default to accuracy?
- [ ] Is there a feature that would not exist at prediction time?
- [ ] Are the shapes what I expect after preprocessing?
- [ ] Did it set a seed, so the number is reproducible?
- [ ] Does the result pass a base-rate sanity check?
- [ ] Are all the sklearn arguments real? (Run it; read the traceback if not.)

Catching one of these out loud is among the strongest signals you can send in this
round.

---

## Narrating AI use to the interviewer

Say what you are delegating and why, then what you checked.

- "I know the pipeline shape, so I will have the assistant scaffold it to save time,
  then I will confirm it fits on train only."
- "The assistant used accuracy; that is wrong for a 25% positive class, so I am
  switching to PR-AUC."
- "It suggested fitting StandardScaler on the full frame. That leaks. Moving it
  inside the Pipeline."
- "I do not fully follow that line, so I am going to simplify it to something I can
  defend."

---

## When AI is unavailable or wrong

The brief warns package installation and some tools may not be available. Assume
AI could fail mid-round. Phase 1 and the no-AI timed builds (coding plan Day 10,
Day 17) exist so you can complete the whole task without it. If AI is down, you
lose speed, not capability. Say so and keep going.
