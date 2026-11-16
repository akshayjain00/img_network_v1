```text
What this is:      The single recommended path for img_network after the November 2026 state review, with two alternatives.
Who it's for:      The project owner, deciding what to do next and what to stop doing.
What to do with it: Do the three steps in order; stop at the first failed check and pick an alternative.
Status:            reviewed
```

# Way forward

Entry point for this folder is [status.html](status.html). This file is the fourth of four.

## The decision

**Freeze all design work and all same-object-checker work. Spend the next effort on one question: do real bridges exist in a real photo collection?**

On the 196 photos available today the answer is no: 91 proposed, 1 passed the program's own filter, and that 1 is a category match, not the same object.[^1] Every later piece of the plan (the checker, the rating cards, the raters, the statistics) is worthless if the answer stays no, and the plan's own Task 8 already says so.[^2]

## Recommended path: corpus-first feasibility

Three steps. Each has one check that proves it is done.

### Step 1. Put the work in one place and make setup repeatable

The newest five commits sit on a side branch with no pull request, and a fresh setup fails in three places.

- Open a pull request from `claude/continue-and-proceed-9otdad` into `codex/image-kg-mvp`.
- Fix the one type error at `src/connections/extract_entities.py:412`.
- Declare the missing packages (`openai`, `ocrmac`, `scipy`) and the spaCy language model in the requirements files.
- Commit the three hand-made pages now living only in the git-ignored `viz/` folder, or accept losing them with the laptop.

**Done when:** on a fresh clone of the default branch, `pip install -r requirements.txt -r requirements-dev.txt && make verify` exits 0 with no manual step.

### Step 2. Load a real collection and re-run the feasibility count

The plan asks for 500 to 1,000 photos. Nothing larger than 196 exists locally.

- Export at least 500 photos into `input_images/`, in their original folders (not re-bucketed by month). Leave screenshots out: the June run sent screenshots of invoices and tickets to a cloud service, and their text is now in the saved output.
- Get the picture-tagging model onto the machine. This laptop's network blocks the download site, so it needs a permitted network or an approved copy of the files.[^3]
- Add the junk-text filter the checker spec already describes (its §6), so `1`, `-` and `:` cannot become bridges.
- Save every vision-model answer to disk the first time, and re-use it after that.
- Run `python scripts/a1_feasibility_probe.py`.

**Done when:** the probe prints its "constructible matched comparisons" line for a corpus of 500 or more photos, and a second run prints the same number without calling the vision model.

**Decision rule, taken from the plan itself:** 30 or more comparisons, continue. Fewer than 30, the idea is not feasible as designed; go to an alternative.

### Step 3. Look at the top 20 bridges before building anything else

One hour, owner only, no raters. This is the "eyeball" step the first design called for and no record shows was done.

- Print the 20 highest-scoring bridges as photo pairs.
- For each, write one of: *same object* / *same kind of thing* / *junk*, and whether it was a surprise.
- Commit the sheet as `docs/eval/bridge-eyeball-<date>.md`.

**Done when:** that file exists with 20 judged rows.

**Decision rule:** 5 or more "same object and a surprise", build the smallest possible same-object check next (recommendations 7 and 8). Fewer than 5, go to an alternative. The threshold of 5 is this review's suggestion, not a number from the specs; set your own before looking.

## Alternative A. Ship the picture, drop the experiment

Keep the working February pipeline and the June "similar photos from different folders" pairs. Replace the flat viewer with an off-the-shelf one that offers both 2D and 3D (recommendations 5 and 6). No bridges, no raters, no statistics.

- **Choose this if** the goal is something pleasant to explore rather than a proven new idea.
- **Cost:** small; the graph file the viewer needs is already produced.
- **Gives up:** the one original idea in the project.

## Alternative B. Park it

Write a short README stating what works, what was tried and what was found. Merge the side branch. Stop.

- **Choose this if** step 2 cannot be done (no larger collection, or no route to the model files).
- **Cost:** an hour.
- **Gives up:** nothing that exists today; the code stays runnable.

## What not to do, whichever path is chosen

- Do not start another design-review loop. Four designs and three plans exist; none is waiting on more text.
- Do not build the same-object checker before step 3 passes.
- Do not recruit raters before step 2 passes.

[^1]: Check V-5 and V-6 in `coordination/BOARD.md`. Reproduce with the probe's own steps on `data/entities.jsonl`.
[^2]: `docs/superpowers/plans/2026-06-20-img-network-a1-recurring-entity-bridges.md`, Task 8: below 30 comparisons, "declare A1 INFEASIBLE-as-scoped".
[^3]: Decision D-011 in `coordination/DECISIONS.md`. The block is a company network rule and was not worked around. The June run succeeded, so a permitted route existed then.
