```text
What this is:      Four reported setup defects: how each was reproduced, the fix, and the mutations that show the tests can fail.
Who it's for:      Whoever reviews or merges branch setup/repeatable-2026-12-25.
What to do with it: Check the fixes against the evidence, then settle the open decisions at the end.
Status:            draft (author-verified on macOS; not run on Windows; blind-reviewed, fix round 1 applied and not re-reviewed)
```

# Four setup defects: evidence and fixes

**All four reproduced and are fixed.** The first round took the full suite from
182 to 212 tests; [fix round 1](#fix-round-1-after-the-blind-review) took it to 246. With the new tests
on the old source (`b9714dd`), 23 failed and 189 passed. The other 7 new tests passed there too:
they are guards for behaviour that must not change. No real API call was made; the backends were
driven with a fake `openai` module and a fake `urlopen`.

## 1. Key files were read from the current directory

- **Red:** with the key in the repo folder and another current directory, both backends raised
  `FileNotFoundError: ... '.openai_key'` / `'.gemini_key'`.
- **Fix:** `_read_key` in `src/connections/extract_entities.py` looks in the repo folder, then in the
  current directory, so a key kept only in the current directory still works. If both exist, the repo
  key is used. The error names the repo path. `scripts/doctor.py` looks in the same two places.
- **Tests:** `test_a1_extract.py` (key tests), `test_doctor.py`.

## 2. A missing input folder was created empty

- **Red:** `run`, `extract`, `ingest` and `preflight` all exited 0 on a missing folder. Worse than
  reported: `run` with earlier results marked every known photo as deleted, for example when the
  photo drive was unplugged.
- **Fix:** `ensure_dirs` creates only the output folders. `scan_images` and `scan_corpus` stop with
  `Input folder not found: <path>`, exit code 1, before any state is written.
- **Unchanged:** `status`, `search`, `connections`, `rating` and `verdict` do not need the photos and
  still work without the folder. An existing but empty folder still runs.
- **Changed for new users:** `run` straight after cloning used to succeed with 0 images. It now
  reports the missing `input_images/`. The README says to create it.
- **Tests:** `test_connections_cli.py`.

## 3. An interruption lost paid extraction work

- **Red:** `extract_corpus` wrote only at the end. After an interruption at image 3 of 4, the next
  run called the backend for all 4 images again.
- **Fix:** each finished image is appended to `entities.partial.jsonl` and flushed to disk. The next
  run drops any half-written line, reuses the saved images, and calls the backend only for the rest.
  `entities.jsonl` is replaced atomically, and only when every image is done.
- **Also covered:** a process killed without clean-up, repeated interruptions, a changed `conf_floor`
  on resume, and saved images that the current manifest lacks.
- **Limit:** the image in progress when the run stops is not saved.
- **Corrected in fix round 1 (H1):** the first version reused saved images whatever backend, model or
  prompt made them.
- **Tests:** `test_a1_extract.py` (resume tests).

## 4. The fallback image link broke for folders outside the repo

- **Red:** for an outside folder, the page linked to `<viz parent>/input_images/...`, where the photo
  is not. The same happened for an inside folder when `viz_folder` was nested (`data/trial/viz`, as in
  the Windows guide).
- **Fix:** `link_from` in `src/io_utils.py` builds the link from the real photo path and the page's
  folder. When Windows has no relative path (photos on another drive), it gives a `file:///` link.
  `src/build_graph.py` and `src/visualize.py` both use it. The default layout keeps its old link.
- **Existing results:** an old `graph_data.json` keeps its old links until `build-graph` or `run`.
- **Tests:** `test_windows_portability.py`. They resolve each link as a browser would; no browser was
  opened. The other-drive case is simulated on macOS.

## Mutations (first round)

Each was applied alone, the full suite was run, and the change was reverted. All 14 were caught.

| Mutation | Tests failed |
|---|---|
| 1a. Current-directory key wins over the repo key | 2 |
| 1b. No fallback to the current directory | 2 |
| 1c. Doctor checks only the current directory | 1 |
| 2a. Create the input folder again | 5 |
| 2b. No folder check in `scan_images` | 4 |
| 2c. No folder check in `scan_corpus` | 1 |
| 3a. No flush after each image | 1 |
| 3b. No clean-up of a half-written line before appending | 2 |
| 3c. Apply `conf_floor` before saving | 1 |
| 3d. Always delete the partial file at the end | 1 |
| 3e. Never delete the partial file | 2 |
| 4a. Old link in `build_graph.py` | 3 |
| 4b. Old link in `visualize.py` | 3 |
| 4c. No handling of another drive | 2 |

The flush mutation removed `flush` and `fsync` together. No test shows that `fsync` alone is needed;
it is there for power loss.

## Fresh-clone proof (first round)

Commit `91a7824`, cloned from GitHub into a new temp folder on macOS, with an empty uv package cache:

| Step | Result |
|---|---|
| `uv sync --locked` | exit 0, 117 packages installed |
| `scripts/doctor.py` | only the expected `FAIL  input folder  not found` |
| `uv run make verify` | exit 0, 207 passed; ruff and mypy clean |
| `uv run pytest tests -q` | 212 passed |
| `main.py run` with no input folder | exit 1, `Input folder not found: ...`, folder not created |
| Doctor on a config with 4 synthetic photos outside the repo | `RESULT: PASS` |
| `main.py run` on that config | **not completed**: this network blocks `huggingface.co`, so CLIP could not download |

So a full `run` with the real CLIP model remains unverified. uv used a Python 3.11 already on the
machine, so the Python download was not tested here.

## Open decisions

**Both answered by the owner, 2026-12-25.** 1: no, `run` stays as it is. 2: yes, reuse when the
backend, model, prompt and options match; built as `entities.reuse.jsonl` (see the README).
The questions as asked:

1. **Should `main.py run` also save progress part-way?** It still saves only when its extraction stage
   ends. That stage is local, so an interruption costs time rather than money, and the report was
   about paid work. Changing it means saving partial CLIP and YOLO results.
2. **Should a finished paid extraction be reused on the next run?** Today, as before, a run after a
   finished one pays for every image again. Reuse would save money, but a changed backend or prompt
   would then be ignored unless the settings are recorded with the finished results too.

## Noticed, not changed

- If `metadata.jsonl` is missing, `extract_corpus` treats it as an empty library and replaces
  `entities.jsonl` with an empty file.
- `scripts/a1_feasibility_probe.py` still reads `data` and `input_images` from the current directory,
  so it must be run from the repo folder. From elsewhere it stops earlier, with
  `ModuleNotFoundError: No module named 'src'` (review L5).

## Fix round 1, after the blind review

Review: [blind-review-fixes-2026-12-25.md](blind-review-fixes-2026-12-25.md). Tests were written first:
with them on the old code, 30 failed. (Two inert stand-ins for the new settings API were added so the
tests could load.)

| Finding | Disposition |
|---|---|
| H1 mixed results on resume | Fixed, cases A, B and C |
| M1 malformed key file prints the key | Fixed for both backends |
| M2 two untested promises | Tests added; both mutations now caught |
| `%` encoding survivor | Test names now hold `%` and an accent; caught |
| L3 duplicated id paid for twice | Fixed, on a line H1 already changed |
| L4 empty key file hides a good one | Now a clear error naming the file (M1). `doctor.py` still says `present` |
| L2 two extractions at once | Not fixed; the README now says to run one at a time |
| L1, L5, L6 | Not fixed: outside the lines this round changed |

**How H1 works now**
- Each backend declares what determines its output: backend name, model, prompt hash, and every
  request option or generation setting. The two on-device ones also record a version: `transformers`
  for Florence-2; `ocrmac` and macOS for `ocrmac`. Both backends' settings are saved in the partial file.
- **Different, undeclared or unrecorded settings:** the run stops before any backend call, changes no
  file, prints both settings, and says how to finish the old run or start over. Files from before this
  change count as unrecorded.
- **Rows that a finished run did not use** (their images left the manifest) move to
  `entities.set-aside-<n>.jsonl`, with a warning. They are kept, but never read back.
- **A kill between the final write and the clean-up** is recognised by a digest of the finished result,
  so the next run with the same settings reuses everything and pays nothing; one with other settings
  starts afresh.
- **Not detected:** a provider changing a model behind the same name, new Florence-2 weights under the
  same name, a different compute device, and edits to a backend's own code (for example its image
  resizing) that do not touch a declared constant.

**Class of H1: saved results reused without recording what produced them.** The first round tested that
resuming skips finished work, but never that it refuses work that is no longer valid.

Author-side checks added for the class:
1. `test_every_constant_a_backend_uses_is_part_of_its_settings` finds each constant a backend uses,
   changes it, and fails if the settings stay the same. A new prompt or option cannot be forgotten.
2. Rule for any saved result that is reused: before review, test that changing each input stops the
   reuse, that rows of a finished run do not return, and that a stop at each step of the clean-up is safe.

### Proof, on commit `a5c5f88` in a fresh clone (macOS, empty uv package cache)

| Check | Result |
|---|---|
| `uv sync --locked` | exit 0, 117 packages |
| `scripts/doctor.py` | only the expected missing-input-folder `FAIL` |
| `uv run make verify` | 241 passed; ruff and mypy clean |
| `uv run pytest tests -q` | 246 passed |
| `main.py run` with no input folder | `Input folder not found: ...` |
| 6 runs of 120 images with 69 `SIGKILL`s at random moments | every final file complete and correct; 35 repeated calls, never more than one per kill |
| Partial file cut at each of its 162 possible lengths | every resume correct |
| Mutations | 32 of 32 caught: the 14 above, and the 18 below |

| Mutation | Tests failed |
|---|---|
| R1. _read_key prints key | 2 |
| R1b. _read_key logs key | 2 |
| R2. Partial emptied before final write | 2 |
| R2b. Partial retired before final write | 4 |
| R3. Final write not atomic | 1 |
| R4. % left unencoded | 4 |
| H1a. Settings never compared | 4 |
| H1b. Vlm settings only | 1 |
| H1c. Unknown settings accepted | 1 |
| H1d. Old-format file accepted | 1 |
| H1e. Finished marker ignored | 2 |
| H1f. Digest not compared | 1 |
| H1g. Set-aside overwritten | 1 |
| H1h. Prompt not in openai settings | 1 |
| H1i. Detail not in openai settings | 1 |
| M1a. Key not validated | 12 |
| M1b. Error shows file content | 12 |
| L3. Duplicate id extracted twice | 1 |

R1 to R4 are the review's survivors. Its fifth survivor, removing `fsync` alone, was not re-run and is
still expected to survive: it matters only for power loss. A full `run` with the real CLIP model was not
retried; this network blocked the download in the first round.
