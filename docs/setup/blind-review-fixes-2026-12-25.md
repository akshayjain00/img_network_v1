```text
What this is:      Independent blind review of the four setup fixes (b9714dd..c2e9a71, branch setup/repeatable-2026-12-25).
Who it's for:      The fixes' author, and whoever decides whether to merge the branch.
What to do with it: Fix H1 before the next paid extraction and M1 with it, then re-run the checks under "How this was checked".
Status:            reviewed (macOS only; nothing was run on Windows; no real API call)
```

# Blind review: four setup fixes

**Verdict: fix first.** Findings: **1 HIGH, 2 MED, 6 LOW**. The missing-folder and image-link fixes hold. Resuming after a kill also holds: no finished image was lost or paid for twice. But a resumed run can silently mix results from different backends or prompts (H1), and a malformed key file can print the key (M1, already there before this diff). H1 affects only the paid A1 extraction. It does not block the Windows setup or `main.py run`.

## Claims

| # | Claim | Result |
|---|---|---|
| 1 | Keys found from any directory; precedence documented; never printed | **Partly.** Lookup and precedence hold. A two-line key file prints the key (M1) |
| 2 | Missing input folder: exit 1, clear message, no state change | **Holds** for all four commands. `run` and `extract` add lines to `pipeline.log`; no other existing file changes. An empty folder gives the same exit codes and changes the same files as before |
| 3 | Paid extraction survives interruption | **Partly.** Finished images are safe. Stale data can be mixed in silently (H1) |
| 4 | Fallback image links | **Holds**, 162 of 162 links correct; Windows drives simulated only |
| 5 | README and guide match the behaviour | **Holds**, except the sentence in H1 case B |
| 6 | Checks pass | **Holds.** `make verify` exit 0, 207 passed; full suite 212 passed; run at the same time |
| 7 | Nothing personal added | **Holds** for the added lines and the two commit messages. L6 is older |

## Findings

### H1 — HIGH — introduced by this diff — a resumed run silently mixes old and new backend, model or prompt results

**Where:** `src/connections/extract_entities.py`, `_load_progress` and `extract_corpus`. A saved row holds `image_id`, `entities` and `ocr`, and nothing about what produced it. Any row with a matching id is reused.

**Evidence** (fake backends that tag their output):

- **A. Backend changed after an interruption.** `OLD` stopped at image 3 of 4, then `NEW` ran. Final file: `OLD:a, OLD:b, NEW:c, NEW:d`. No message was printed, and the final rows do not show the mix. A changed model or prompt behaves the same way, because neither is recorded.
- **B. Old rows outlive a finished run.** `OLD` was interrupted after a, b and c. The manifest shrank to `a`, and that run finished. A complete `NEW` run on `a, x` followed. A later full run on `a, b, c, d` still returned `OLD:b` and `OLD:c`. This contradicts the docstring: "a run after that extracts afresh".
- **C. Killed between writing the final file and deleting the partial file.** The next run, with a new backend, made 0 calls and returned only `OLD` results.

**Why it matters:** before this diff every run was fresh, so mixing was impossible. The probe turns these entities into its tier reading, and a mixed file cannot be recognised afterwards. Switching backend after a failure partway is a likely reason to resume.

**Limits on reach:** no command switches backend, so the trigger is an interruption followed by a code edit or a direct call. The README and docstring say saved images are reused "whichever backend" made them. They do not mention the model or prompt, and nothing is said at run time.

**Suggested fix:** store a fingerprint in each saved row (backend, model, and a hash of the prompt, for both VLM and OCR), and reuse only rows that match. Print how many rows were reused and how many were ignored. Add tests for A, B and C.

### M1 — MED — already there — a key file with two lines prints the key

**Where:** `_read_key` returns the whole file, stripped only at the ends.

**Evidence:** with `.gemini_key` holding two lines, `gemini_vlm` failed before any network use with `ValueError: Invalid header value b'SECRETKEY1\nSECRETKEY2'`. The probe does not catch exceptions, so such an error reaches the terminal. For `.openai_key`, the HTTP library `h11` raises the same kind of message (`Illegal header value b'Bearer SECRETKEY1\nSECRETKEY2'`). I confirmed that in `h11` directly, not through the OpenAI client, because the network was blocked.

**Why it matters:** the claim is "never printed". The guide also asks the reader to send back all output, including any `Traceback`. Normal, UTF-16 and UTF-8-with-BOM key files did not leak.

**Suggested fix:** in `_read_key`, reject a value that is empty, contains whitespace or is not ASCII. Name the file in the error, never the value.

### M2 — MED — introduced by this diff — two promises in the code have no test

Both behaviours are correct today, but the suite stayed green when I broke them:

- **Partial file emptied before the final write.** A kill at that moment would lose every paid result.
- **`entities.jsonl` written directly instead of atomically.** A kill during the write would destroy the previous results.

**Suggested fix:** one test that makes the final write raise, then asserts that the old `entities.jsonl` is unchanged and that the next run makes no backend calls.

### L1 — LOW — already there — an OCR failure throws away the paid VLM result

The row is saved only after both backends finish. With an OCR backend that always fails, three attempts paid for the same image three times. The loss is one image per attempt. **Fix:** run the free local OCR first, or save the VLM result before OCR.

### L2 — LOW — introduced by this diff — two extractions at the same time break each other

With two overlapping runs on one data folder, the second paid for 4 images and then ended in `FileNotFoundError` when it tried to delete the partial file that the first had already removed. **Fix:** a lock file, or a line in the README saying to run one at a time. `unlink(missing_ok=True)` removes only the error.

### L3 — LOW — already there — a duplicated id in `metadata.jsonl` is paid for twice

A manifest of `a, b, a` called the backend for `a` twice, and once more on resume after a had been saved. `main.py validate` reports such duplicates. Duplicates inside the partial file are handled: the last row wins. **Fix:** keep finished rows available for the whole run instead of `saved.pop`.

### L4 — LOW — introduced by this diff — an empty key file in the repo hides a good one

If the repo's `.openai_key` is empty and the current folder has a valid key, `_read_key` returns an empty string. `doctor.py` says `present`. The M1 fix covers this if an empty file gives a clear error.

### L5 — LOW — already there — the probe itself runs only from the repo folder

The key is found from any directory, but `scripts/a1_feasibility_probe.py` uses relative `data` and `input_images` paths. Run from another folder, it stopped earlier, with `ModuleNotFoundError: No module named 'src'`. So the key fix helps direct callers of the backends, not the probe. The author's notes mention the relative paths, but not the import error.

### L6 — LOW — already there — a first name in the guide

The apostrophe example in step 15 of `START-ON-WINDOWS.md` uses a person's first name. **Fix:** use a neutral example such as `'D:/Mum''s Photos'`.

## Mutations

I applied 18 changes one at a time in a separate copy and ran the full suite each time. **13 were caught and 5 survived.** The restored copy passed 212.

| Mutation | Result |
|---|---|
| Current-directory key wins | caught |
| `doctor.py` prints the key value | caught |
| **`_read_key` prints the key value** | **survived**: no test checks its output (fix with M1) |
| No flush and no `fsync` | caught |
| `fsync` alone removed | survived; expected, it matters only for power loss |
| Half-written line not cleaned up | caught |
| **Partial file emptied before the final write** | **survived** (M2) |
| **Final file not written atomically** | **survived** (M2) |
| `conf_floor` applied before saving | caught |
| Leftover rows dropped | caught |
| Partial file kept after success | caught |
| No folder check in `preflight` | caught |
| No folder check in `scan_images` | caught |
| Input folder created again | caught |
| `file://` instead of `file:///` for another drive | caught |
| Old hard-coded preview link | caught |
| Links not percent-encoded | caught |
| **`%` left unencoded** | **survived**: the test names have a space, `#` and an apostrophe, but no `%` or non-ASCII. Add both |

## How this was checked

- **Order:** I read the code and formed the findings first, then read `defect-fixes-2026-12-25.md`. Its "Open decisions" and "Limits" mention backend reuse, but not cases B and C.
- **Interruptions:** 56 `SIGKILL`s at random moments across 6 runs of 120 images. Final results were right every time, and the previous `entities.jsonl` stayed intact until the end. There were 56 repeated calls, which fits the one image in progress at each kill; that cost cannot be avoided. I also cut a partial file at each of its 105 possible lengths, and every resume was correct.
- **Images added or removed:** new images are extracted, and removed ones stay out of the final file but remain in the partial file (H1 case B).
- **Missing folder:** hashed every file before and after 7 commands, on old and new code, for a missing folder, a file in its place, and an empty folder. I repeated the empty-folder `run` from a writable directory: exit 0 on both.
- **Links:** 9 awkward names (spaces, `#`, `%`, `%20`, `?`, `&`, quotes, `<`, accents, Japanese, emoji) in 2 library locations and 3 page folders. Links were resolved the way a browser does, but no browser was opened. For Windows I used `ntpath` rules on another drive, a network share, and the same drive.
- **Guide:** ran the step 16 commands with a wrong path. `doctor.py` and `run` both failed with the message the guide describes.
- **Not checked:** anything on real Windows, a full `run` with the real CLIP model, and any real API response.

## Confirmation of fix round

**Verdict: ready to merge. H1, M1 and M2 are closed, and no new defect was found.** Scope: `89c07fa..ec4dbde` only, checked in a separate copy with fake backends on macOS. The verdict at the top of this file describes the code before this round.

| Finding | Result | Evidence |
|---|---|---|
| H1 case A, changed backend | Closed | Resuming with a different VLM or OCR backend stopped with 0 calls and no file changed. Going back to the old settings finished the run with 2 calls |
| H1 case B, old rows after a finished run | Closed | The later run extracted all 4 images afresh. The 3 old paid rows were kept in `entities.set-aside-1.jsonl` |
| H1 case C, stopped just before clean-up | Closed | The next run, with a new backend, extracted everything afresh |
| Partial file from before the change | Closed | Refused with 0 calls; file unchanged |
| M1, key printed | Closed | 9 key-file variants on both backends (8 malformed, 1 normal), network blocked: the key was in no output, log line or traceback |
| M2, untested promises | Closed | Emptying the partial file early failed 2 tests; a non-atomic final write failed 1 |

- **Also checked:** a stop just before the final write kept the previous results and all paid rows. A partial file cut at each of its 172 possible lengths never gave a wrong or mixed result.
- **Other mutations, all caught:** key printed, settings check removed, set-aside file deleted, `%` left unencoded.
- **Checks:** `make verify` exit 0 with 241 passed; full suite 246 passed. The README and guide match the behaviour. Nothing personal was added.

**Still open, none blocking:**
- **L1:** an OCR failure still loses that image's paid VLM result.
- **L2:** two extractions at once are still unsafe; the README now says to run one at a time.
- **L4, in part:** an empty key file now gives a clear error, but `doctor.py` still says `present`.
- **L5:** the probe still runs only from the repo folder.
- **L6:** the first name is still in the guide's step 15.
- **Limit of the H1 fix:** a provider changing a model behind the same name is not detected. The author's notes say so.
- **Never tested:** real Windows, a full `run` with the real CLIP model, and any real API response.
