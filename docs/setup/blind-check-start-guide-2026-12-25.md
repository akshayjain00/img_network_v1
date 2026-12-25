```text
What this is:      Independent blind check of docs/setup/START-ON-WINDOWS.md (branch setup/repeatable-2026-12-25, head 7756aa9), judged only from what is on disk and from a fresh clone.
Who it's for:      The guide's author, before the owner follows the guide on a Windows laptop to index an existing photo library.
What to do with it: Fix the 2 HIGH and 3 MED findings, then re-run the checks listed under "How this was checked".
Status:            reviewed
```

# Blind check: START-ON-WINDOWS.md

**Verdict: fix first.** Findings: **2 HIGH, 3 MED, 9 LOW**. The repo steps behave as the guide says on macOS. The two HIGH findings matter only on a real library. First, the full run has no size gate, and the guide understates its peak memory by about 2x. Second, the guide never mentions OneDrive cloud-only photos, and the code reads every byte of every photo.

## How this was checked

- **Fresh clone:** cloned `setup/repeatable-2026-12-25` into a `mktemp -d` folder; head is `7756aa9`. Then `rm -rf .venv && uv sync --locked`, which printed `Installed 117 packages`. uv caches were warm, so the guide's 35-second timing was not re-tested.
- **Synthetic library:** 13 files in a separate temp folder, at the path `.../My Photos/` with a nested `2023/Trip Ä/`. They were 8 valid images (`.JPG`, `.png` and `.jpg`, with spaces in the names), one corrupt `.jpg`, one `.HEIC`, one `.mp4` and one `.CR2`. I took MD5 hashes of every file before the run.
- **Commands run:**
  - `scripts/doctor.py`, with and without `--config`
  - `main.py run` with the real CLIP model, which failed on the network
  - `main.py run` again with a local random-weight CLIP stand-in, plus `validate`, `search` and a second `run`
  - the guide's `git check-ignore` line, plus the paths a run actually creates
  - all four make-free checks
  - Playwright render of `index.html`
- **Translations from PowerShell to zsh:**
  - `Copy-Item` + Notepad was replaced by a Python edit of the `paths:` block.
  - `Start-Process index.html` was replaced by a local `http.server` plus a Playwright screenshot.
  - Step 12's `Get-ChildItem` count was not run; `doctor.py` did the count instead.
  - Steps 2–7 and the registry command are Windows-only and were not run.
- **Windows-only claims** were checked against these sources, fetched today:
  - git-scm.com/install/windows
  - uv's `installation.md` and `install.ps1`
  - cli/cli `docs/install_windows.md`
  - the installed `torch/__init__.py`
  - `uv export` of the lock, with environment markers evaluated for win32/AMD64
- **Memory:** measured with `tracemalloc` on `build_similarity_edges` at 5,000 images.
- **Timing:** a CPU-forced run on 100 synthetic 12 MP JPEGs. CPU was forced by monkeypatching `resolve_device`, because the code has no CPU switch.

## Findings

### H1 — HIGH — Steps 18–20 and "Decisions for you": a full-library run with no size gate, and the memory figures are understated about 2x

**What happens.**
- **Order:** a literal reader goes from the 20-photo trial straight to `input_folder: 'D:/Photos'`, which is the whole library. The memory warning sits after the last step, in "Decisions for you", so the reader meets it only after the run.
- **No concrete size:** the warning says "Start with a few thousand photos", which is not a number.
- **Understated figures:** `src/build_graph.py:53-59` builds an N×N float64 matrix. Then `np.clip` (line 59) allocates a second one, so the peak holds two copies.
  - Measured: peak 0.44 GB at 5,000 images. That is 2.2× the size of the matrix itself.
  - Scaled: about **1.8 GB at 10,000** (the guide says 0.8), about **7 GB at 20,000** (the guide says 3.2), and about **16 GB at 30,000**.
- **Baseline memory:** a 100-image CPU run peaked at 2.07 GB of resident memory before any graph cost.
- **Failure mode:** extraction finishes, which takes hours at the guide's estimate, and the state is saved. Then the graph step raises `MemoryError` or thrashes the page file. Every re-run skips extraction and hits the same wall.

**Corrected text.** Insert a new step between 17 and 18:

> **Before the full run, check the size.** Run `uv run python scripts/doctor.py --config config.local.yaml` and read N from the `input folder` line. The graph step briefly needs about **2 × N² × 8 bytes** of memory: about 0.4 GB at 5,000 photos, 1.8 GB at 10,000, 7 GB at 20,000, and 16 GB at 30,000. The rest of the pipeline needs about 2 GB more. **Safe first full run: one subfolder of at most 5,000 photos.** If N is above 10,000 and the laptop has 16 GB of RAM or less, run one year-folder at a time, each with its own `data_folder`/`viz_folder`, until the graph step is changed.

Also replace the "Very large libraries" figures with "about 1.8 GB at 10,000 photos and about 7 GB at 20,000 (measured peak, 2.2× the matrix)". Move that bullet up to the new step.

### H2 — HIGH — Steps 12–20: OneDrive-synced Pictures folders are not mentioned, and every photo is read in full on every run

**What happens.**
- **Why this is likely:** on many Windows 11 laptops, Pictures is moved into OneDrive (`C:\Users\Name\OneDrive\Pictures`), with Files On-Demand turned on.
- **Every run reads everything:** `src/state.py:37-56` (`scan_images`) reads **every byte of every supported file on every run**, to hash it. Then `src/extract.py:141-147` decodes each new photo again for the thumbnail, and CLIP and YOLO each open it once more.
- **Effect on cloud-only files:** reading a cloud-only placeholder makes OneDrive download it. The full run could pull down the whole library and fill the disk. It also flips files to "locally available", which changes their sync state, though not their contents.
- **No warning beforehand:** the guide's checks do not catch this. Step 12's `Get-ChildItem` and `doctor.py` (`rglob` + `is_file`) only list files and never read them. The 1 GB free-space check (`extract.py:87`) runs on `data_folder`, and only once, at the start.
- **Re-runs:** the claim "Re-running later processes only new or changed photos" is true for the models. But every re-run still re-reads the entire library to hash it.

**Corrected text.** Add this to step 12:

> **If your library is inside OneDrive** (the path contains `OneDrive`), the run reads every photo in full, and OneDrive downloads any file that is cloud-only. Check first: in File Explorer, a cloud icon in the Status column means the file is online-only. Either right-click the trial folder and choose **Always keep on this device**, waiting until every icon is a green tick, or pick a library that is not in OneDrive. Before the full run, make sure free disk space is larger than the library's size (right-click the folder, then Properties, then "Size").

In step 20, add: "Each re-run still reads every photo once to check for changes, so expect it to take minutes even when nothing is new."

### M1 — MED — Steps 10–11: the Microsoft Visual C++ Redistributable is a hidden prerequisite

**What happens.** The pinned torch 2.16 `__init__.py` (lines 305–314) loads `vcruntime140.dll`, `msvcp140.dll` and `vcruntime140_1.dll` on Windows. If they are missing, torch warns: "Microsoft Visual C++ Redistributable is not installed, this may lead to the DLL load failure". The reader would see `FAIL import torch OSError: [WinError 126] ... c10.dll` in step 11, and the guide gives no fix.

**Corrected text.** Add this as step 5b, and as a "Likely failure" under step 11:

> ```powershell
> winget install --id Microsoft.VCRedist.2015+.x64 -e
> ```
> If step 11 shows `FAIL  import torch  OSError: [WinError 126]` or mentions `c10.dll`, run this command, open a new window and repeat step 11.

### M2 — MED — Step 15 header: the honesty wording contradicts the top of the guide

**What happens.** Step 15 is marked "(on Windows, verified only up to the model download)". That wording says some part of it ran on Windows. But line 14 says "Nothing here was run on Windows", and the header says "not run on Windows".

**Corrected text.** Change the marker to: "**(not run on Windows; on macOS, verified with a stand-in CLIP model because huggingface.co was blocked)**".

### M3 — MED — Step 13 and "How the code treats your files": the HEIC advice does not say where to put the converted files

**What happens.** The guide says HEIC files are skipped: "To include them, convert them to JPEG first". Most converters write the JPEG next to the original, which adds files to the library. The guide's promise is that nothing writes into the library.

**Corrected text.** "To include them, convert them to JPEG **into a separate folder outside the library** (for example `D:\Photos-jpeg`) and point a second config at that folder. Do not write converted files into the library."

### L1 — LOW — Step 11: the "You should see" line is slightly off

**What happens.** The real output has three `INFO` lines: two `key` lines and, when relevant, `skipped files`. So "PASS on every line except FAIL input folder" is not literally true.

**Corrected text.** "`PASS` or `INFO` on every line except `FAIL  input folder  not found: C:\dev\img_network\input_images`, then `RESULT: FAIL (1 failed)`."

### L2 — LOW — Steps 15 and 20: `"processed_failed": 0` reads as the pass criterion

**What happens.** With one corrupt JPEG, the run exited 0 with `processed_success: 8, processed_failed: 1`, and `validate` still said `valid: true`. Real libraries often contain a few truncated files. Also, `doctor.py` counts unreadable files as images, so its count can exceed `processed_success`.

**Corrected text.** "`processed_success` near your count. A few `processed_failed` are fine. Their names and reasons are in `data\trial\failures.jsonl`. Stop only if most files fail."

### L3 — LOW — "Where outputs land": the line about the trial run is inaccurate

**What happens.** After the trial run, `yolov8n.pt` and `lib\` are in the repo root (`C:\dev\img_network`), not under `data\trial\`. Both are git-ignored. The page also references `lib/bindings/utils.js` by a relative path, which returned 404 from `data/trial/viz/`. That is harmless, because the graph still rendered. Step 17 says the page loads from cdnjs.cloudflare.com, but it also loads Bootstrap from cdn.jsdelivr.net.

**Corrected text.**
- "The trial run puts everything except `yolov8n.pt` and `lib\` under `data\trial\`."
- Step 17: "The page loads its libraries from cdnjs.cloudflare.com and cdn.jsdelivr.net."

### L4 — LOW — "How the code treats your files": RAW files are not named

**What happens.** `.CR2`, `.NEF`, `.ARW` and `.DNG` files are skipped silently. `doctor.py` reports them only as `N other`.

**Corrected text.** Add: "**RAW files** (`.cr2 .nef .arw .dng` and similar) are skipped. `doctor.py` counts them as 'other'."

### L5 — LOW — Step 13: an apostrophe in the path breaks single-quoted YAML

**What happens.** A path such as `D:/Akshay's Photos` ends the single-quoted string early, so the config fails to load.

**Corrected text.** Add: "If the path contains an apostrophe, type it twice: `'D:/Akshay''s Photos'`."

### L6 — LOW — Steps 14 and 19: a mistyped `input_folder` creates an empty folder

**What happens.** `src/io_utils.py:24` (`ensure_dirs`) runs `mkdir(parents=True)` on `input_folder`. If the reader skips the doctor check and the path has a typo, `run` creates an empty folder at that path, possibly inside the library tree, and then "succeeds" with 0 scanned.

**Corrected text.** Add: "Never skip this check. If the path is wrong, `run` creates an empty folder at it instead of failing."

### L7 — LOW — Step 15: the failure signature for the CLIP download is not described

**What happens.** Here, with huggingface.co blocked, the run printed about 83 seconds of `... thrown while requesting HEAD https://huggingface.co/... Retrying in 8s [Retry n/5]` lines. These were three application-level attempts. It then printed `{"error": "...CERTIFICATE_VERIFY_FAILED..."}` and exited 1. Thumbnails were already written to `data\trial\viz\thumbs`, and `processed.json` was not. The guide's fix, a home network without a VPN, is right. But the reader is not told that a stream of retries is the failure. On Windows without Developer Mode, huggingface_hub also prints a harmless warning about symlinks in its cache, which a literal reader may take for a failure.

**Corrected text.** "If you see repeated `Retrying in 8s` lines that name huggingface.co, then a final `{"error": ...}`, the download is blocked. Re-run on a home network without a VPN; nothing needs cleaning up first. A warning saying the Hugging Face cache 'does not support symlinks' is harmless."

### L8 — LOW — Step 12: the count may not match `doctor.py`

**What happens.** `Get-ChildItem` without `-Force` skips hidden files, whereas `doctor.py` and `scan_images` include them.

**Corrected text.** Add `-Force` to the command, or say "`doctor.py`'s count may be slightly higher; that is fine."

### L9 — LOW — Logging encoding

**What happens.** `src/io_utils.py:47` uses `logging.FileHandler(log_path)` without `encoding="utf-8"`, so on Windows it writes in cp1252. The only logged text that can carry a filename is the CLIP batch-failure exception. A character outside cp1252 there prints `--- Logging error ---` to the console, and the run continues. No other `open()` on the guide's code path lacks an explicit encoding. (`src/connections/io.py` lacks one, but it is used only by `connections`, `rating` and `verdict`, and the files it reads are written with `ensure_ascii=True`.)

**Corrected text.** This is a code fix, not a guide fix: `logging.FileHandler(log_path, encoding="utf-8")`.

## Checked and found correct

- **Installers (steps 3–6):** the `winget` commands for Git, uv and GitHub CLI, and the uv PowerShell one-liner, match today's official docs exactly.
  - uv's `install.ps1` sets `$InformationPreference = "Continue"` and prints `everything's installed!`.
  - The gh docs confirm that a new window is needed, because a new tab is not enough.
  - No step runs a `.ps1` file, so the execution policy is not an issue beyond the uv one-liner's own `-ExecutionPolicy ByPass`.
- **Packages:** the lock has a `torch-2.16.0-cp311-cp311-win_amd64.whl` and no Windows-on-ARM wheel, so the ARM stop in step 2 is correct. Evaluating the lock's markers for win32/AMD64 gives **110** packages against **117** on the Mac, which matches "a few lower". Windows adds `colorama` and `nvidia-ml-py`; macOS adds `ocrmac`, `pyobjc-*`, `pexpect`, `ptyprocess` and `hf-xet`.
- **Commands on the fresh clone:** `doctor.py`, `run`, `validate` (`"valid": true, "errors": []`), `search` (writes `index_search.html`) and the incremental re-run (8 unchanged and skipped) all behaved as the guide says.
- **The rendered page:** dark background, round photo nodes and green object nodes. Similar-photo edges are red and object edges are grey. The search highlight colour is `#f97316`, which is orange.
- **Paths:** a library path with spaces and non-ASCII characters worked. Subfolders are included at any depth, and HEIC and video files are skipped without a message, as the guide says. A GIF is converted from its first frame. The YAML quoting advice is correct.
- **Library untouched:** MD5 hashes of all 13 library files matched before and after three runs, and no files or folders were added. All outputs went under the repo folder.
- **`.gitignore`:** the guide's `git check-ignore -v` line printed 7 rule lines, as promised. The paths a run actually creates are also ignored: `data/trial/**`, `lib/`, `yolov8n.pt`, `viz/thumbs/`, `viz/index_search.html` and `.anthropic_key`. After all runs, `git status --short` was empty apart from ignored files. Two non-guide commands default to tracked or repo-root files, but neither is in the guide: `rating --log` defaults to the tracked `gate_a_rating_log.csv`, and `status --write` with a relative `--out` writes into the repo root.
- **Unix-only calls:** none on the guide's entry points. There is no `statvfs` (only a comment, and `shutil.disk_usage` is used), no `fork`, no `/tmp`, no `SIGKILL` and no `shell=True`. The core read and write paths all pass `encoding="utf-8"`. Saves go through `os.replace`, which works on Windows.
- **Checks without make:** ruff check, ruff format, mypy (44 files) and pytest (**177 passed**) all passed on the fresh clone. The 172-test `make verify` subset was not checked.
- **Honesty:** the guide labels the macOS-only verification, the CLIP stand-in, the CPU time estimate and the never-run Windows steps; the exception is M2. The "measured" CPU figure was reproduced in rough terms: 100 synthetic 12 MP JPEGs of about 7.6 MB each took 31.5 s, against 25 s claimed for about 5 MB files. The guide says plainly that no API key is needed. The A1 probe's use of `ocrmac`, which makes it macOS-only, is correctly disclosed.
- **Seeing results:** the reader can see results through steps 17 and 21, and there is a clear trial run first; the trial-to-full size gap is covered in H1.

## Dispositions (author, fix round 1, commit after 58c1fa6)

Step numbers below are in the revised guide, which was renumbered.

| ID | Disposition | What changed |
|---|---|---|
| H1 | Fixed | A new "Library size limit" section now comes before the full run. It uses your measured 0.44 GB at 5,000 photos and the scaled 1.8 GB at 10,000 and 7 GB at 20,000, labelled measured or scaled. The safe first full run is ≤ 5,000 photos. Step 20 counts the library with `Get-ChildItem -Force`. Step 21 reads `doctor.py`'s new `library size` verdict (fine / run in batches / too large as-is), computed against the machine's RAM; tests were red, then green. Running in parts is supported by the code (separate config, `data_folder` and `viz_folder` per part), but the parts are separate graphs. A merged graph is listed as an owner decision. |
| H2 | Fixed | New step 13 covers OneDrive: the Status column and the `attrib` P/U check, the full-read-every-run effect, and the two safe choices. `doctor.py` WARNs on a path segment that starts with "OneDrive" (test-first). Step 22 notes that re-runs re-read every photo. |
| M1 | Fixed | New step 5 installs `winget install --id Microsoft.VCRedist.2015+.x64 -e`, with Microsoft's https://aka.ms/vc14/vc_redist.x64.exe as the fallback. Step 12 adds the WinGet 126 / c10.dll failure. |
| M2 | Fixed | Step 17's marker now reads "not run on Windows; on macOS, verified with a stand-in CLIP model". |
| M3 | Fixed | The HEIC note says to convert into a separate folder outside the library. |
| L1 | Fixed | Step 12 now reads "`PASS` or `INFO` on every line except …". |
| L2 | Fixed | The pass criterion is now `processed_success` near the count; a few failures are fine, see `failures.jsonl`. |
| L3 | Fixed | `yolov8n.pt` and `lib\` are always in the repo folder; the page loads from cdnjs and cdn.jsdelivr.net. |
| L4 | Fixed | RAW extensions are named, and counted as "other". |
| L5 | Fixed | Apostrophe doubling in single-quoted YAML is now explained. |
| L6 | Fixed | Step 16 says "Never skip this check" and explains why. |
| L7 | Fixed | Step 17 describes the failed-download signature (~80 s of retries, then `{"error":`) and says the symlink warning is harmless. |
| L8 | Fixed | `-Force` was added to both counts, and the guide notes that the doctor count can be higher. |
| L9 | Fixed (code) | `logging.FileHandler(log_path, encoding="utf-8")`, with a failing test first. |

Totals: 14 fixed (2 HIGH, 3 MED, 9 LOW), 0 deferred, 0 disputed.

Re-run after the fixes, on a fresh clone of 58c1fa6 with empty uv caches:
- `uv sync --locked`: 38 s, 117 packages.
- ruff check and ruff format: clean. mypy: 44 files, no issues.
- pytest: 182 passed. `make verify`: 177 passed.
- `doctor.py`: expected FAIL on the default folder; PASS on the trial config.
- Runs with the stand-in CLIP: a 5-photo trial run, then two separate parts, 2020 and 2021. Each part's `run` and `validate` passed, and `search` and the incremental re-scan also passed.
- `git status`: clean.
