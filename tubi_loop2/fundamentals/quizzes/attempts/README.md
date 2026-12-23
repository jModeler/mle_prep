# Completed attempts

Your worked copies of the daily quizzes live here, one per day
(`day_NN_<topic>.ipynb`). This keeps the quiz templates in the parent folder
BLANK, so you can re-drill them for spaced repetition.

A repeat pass on the same day is saved alongside the first with an `_attemptN`
suffix, for example `day_04_pandas_ii_attempt2.ipynb`. The first attempt keeps
the plain name. This way each pass is kept and you can compare them.

Three folders, three roles:
- `../day_NN_<topic>.ipynb` : the blank template. Stays empty. You re-drill it.
- `attempts/day_NN_<topic>.ipynb` : your completed copy. Committed, so your work is kept.
- `../solutions/day_NN_<topic>_solutions.ipynb` : the reference answers.

## Workflow

1. Work the blank template in the parent folder.
2. When you finish a day, save your completed copy here. In JupyterLab use
   File > Save Notebook As and point it to
   `attempts/day_NN_<topic>.ipynb`, or copy the file from a terminal.
3. Commit the attempt. The template is untouched and ready for your next pass.

## Safe across regeneration

`make_quizzes.py` only writes the templates and `solutions/`. It never touches
this folder, so regenerating or expanding the quizzes will not overwrite your
attempts.
