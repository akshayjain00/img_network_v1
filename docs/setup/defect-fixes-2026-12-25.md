```text
What this is:      Four reported setup defects: how each was reproduced, the fix, and the mutations that show the tests can fail.
Who it's for:      Whoever reviews or merges branch setup/repeatable-2026-12-25.
What to do with it: Check the fixes against the evidence, then settle the open decisions at the end.
Status:            draft (author-verified on macOS; not run on Windows; no independent review)
```

# Four setup defects: evidence and fixes

**All four reproduced and are fixed.** The full suite went from 182 to 212 tests. With the new tests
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
- **Limits:** the image in progress when the run stops is not saved. Saved images are reused even if
  the resumed run uses another backend; delete the partial file to start over.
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

## Mutations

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

## Fresh-clone proof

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

1. **Should `main.py run` also save progress part-way?** It still saves only when its extraction stage
   ends. That stage is local, so an interruption costs time rather than money, and the report was
   about paid work. Changing it means saving partial CLIP and YOLO results.
2. **Should a finished paid extraction be reused on the next run?** Today, as before, a run after a
   finished one pays for every image again. Reuse would save money, but a changed backend or prompt
   would then be ignored unless the backend is recorded with each result.

## Noticed, not changed

- If `metadata.jsonl` is missing, `extract_corpus` treats it as an empty library and replaces
  `entities.jsonl` with an empty file.
- `scripts/a1_feasibility_probe.py` still reads `data` and `input_images` from the current directory,
  so it must be run from the repo folder.
