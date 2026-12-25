```text
What this is:      Step-by-step guide to install img_network on a Windows laptop and run it on an existing photo library without copying it.
Who it's for:      The project owner: comfortable in a terminal, new to this laptop's setup.
What to do with it: Follow the steps in order; after each, compare with "You should see". On a mismatch, go to "If a step fails".
Status:            draft (verified on macOS, not run on Windows; blind-checked, fix round 1 applied)
```

# Start img_network on Windows

## What was verified, and where

- **Verified on macOS, 2026-12-25, from a fresh clone** of branch `setup/repeatable-2026-12-25` in an empty temp folder: `uv sync --locked`, `scripts/doctor.py`, every check, and `main.py run / validate / search / ingest` on 8 synthetic photos in an outside folder. All passed.
- **One part of that run used a stand-in.** The work network blocks `huggingface.co`, so the real CLIP model could not download. The run used a random-weight model of the same size instead. Everything else was real, including the YOLO download. On your home network the real download should work, but it was not tested.
- **Nothing here was run on Windows.** Steps marked **(not run on Windows)** are Windows-only: installers, PowerShell syntax, Windows paths, OneDrive. Each one lists the most likely failure and its fix.

## What you need, and what you don't

- **No API key.** The pipeline in `main.py` (run, search, validate, status, connections, rating, verdict) never reads `.gemini_key` or `.openai_key`. Only two things read them. The A1 probe `scripts/a1_feasibility_probe.py` reads `.openai_key`. The Gemini backend in `src/connections/extract_entities.py` reads `.gemini_key`, and no command uses that backend. Both look in the repo folder first, whichever folder you run from, then in the current folder. The probe also needs `ocrmac`, which works on macOS only, so **the A1 probe does not run on Windows as written**.
- **No GPU.** The code picks a device in this order: NVIDIA GPU (`cuda`), Apple GPU (`mps`), then `cpu`. The standard Windows build of PyTorch installed here is CPU-only, so expect `cpu` even on a laptop with an NVIDIA card.
- **Time on CPU.** On this Mac (Apple M4 Pro, CPU forced, 12 cores), 100 synthetic 12-megapixel JPEGs of about 5 MB each took **25 seconds** end to end. That figure is measured. A typical laptop CPU is maybe 3 to 6 times slower, so **estimate 1 to 3 minutes per 100 photos**. That figure is an estimate, not a measurement.
- **Memory.** It depends on how many photos one run covers, and step 21 checks it before the full run. See "Library size limit" below.
- **Disk and network.** The first setup downloads Python 3.11 and about 110 packages, PyTorch included. The first run downloads CLIP (about 600 MB, from huggingface.co) and YOLO (6 MB, from github.com). Keep about 5 GB free, plus more if OneDrive has to download your photos (step 13).
- **An x64 laptop.** The pinned PyTorch has no Windows-on-ARM build (Snapdragon laptops). Step 2 checks this.

## Steps

All commands go in **PowerShell**. Use Windows Terminal, or the Start menu, then type "PowerShell".

### Install the tools

1. **Open PowerShell** (a normal window; it does not need to be Administrator).
   You should see: a prompt like `PS C:\Users\<you>>`.

2. **Check the processor type** (not run on Windows):
   ```powershell
   $env:PROCESSOR_ARCHITECTURE
   ```
   You should see: `AMD64`. If you see `ARM64`, stop. Setup will fail at PyTorch (see "Decisions for you").

3. **Install Git for Windows** (not run on Windows; command from git-scm.com/install/windows):
   ```powershell
   winget install --id Git.Git -e --source winget
   ```
   You should see: `Successfully installed`. Likely failure: `winget is not recognized`. Fix: install "App Installer" from the Microsoft Store, or download the 64-bit installer from git-scm.com/install/windows.

4. **Install uv** (not run on Windows; command from docs.astral.sh/uv/getting-started/installation):
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   You should see: a line ending `everything's installed!`. Likely failure: the download is blocked by a proxy or antivirus. Fix: `winget install --id=astral-sh.uv -e`.

5. **Install the Microsoft Visual C++ Redistributable**, which PyTorch needs on Windows (not run on Windows). The package is Microsoft's own in the winget catalogue. The download link is from Microsoft's "Latest supported Visual C++ Redistributable downloads" page.
   ```powershell
   winget install --id Microsoft.VCRedist.2015+.x64 -e
   ```
   You should see: `Successfully installed`, or `Found an existing package already installed`. Either is fine. Likely failure: winget is missing. Fix: download and run https://aka.ms/vc14/vc_redist.x64.exe.

6. **Optional: install GitHub CLI** (not run on Windows; command from cli/cli docs/install_windows.md). You don't need it, because the repo is public.
   ```powershell
   winget install --id GitHub.cli --source winget
   ```
   You should see: `Successfully installed`.

7. **Close the window and open a new PowerShell window.** The installers change PATH, and a new tab is not enough. Then run:
   ```powershell
   git --version; uv --version
   ```
   You should see: two lines, `git version 2.x...` and `uv 0.x...`. Likely failure: `not recognized`. Fix: sign out of Windows and back in.

### Get the code and set it up

8. **Make a short working folder** (not run on Windows). Short paths avoid Windows' 260-character path limit while PyTorch installs.
   ```powershell
   New-Item -ItemType Directory -Force C:\dev; Set-Location C:\dev
   ```
   You should see: the prompt becomes `PS C:\dev>`.

9. **Clone this branch:**
   ```powershell
   git clone --branch setup/repeatable-2026-12-25 https://github.com/akshayjain00/img_network_v1 img_network
   ```
   You should see: `Cloning into 'img_network'...` and no error.

10. **Enter the folder.** Run every later command from here.
    ```powershell
    Set-Location C:\dev\img_network
    ```
    You should see: `PS C:\dev\img_network>`.

11. **One-command setup.** This installs Python 3.11, every pinned package, the dev tools and the spaCy language model.
    ```powershell
    uv sync --locked
    ```
    You should see: a final line like `Installed 110 packages`. The Mac installs 117, because it adds macOS-only packages. This took **35 seconds** on the Mac with empty caches; a home connection may take several minutes. Likely Windows failure: an error mentioning a path that is too long, or `OSError` while installing torch. Fix: run PowerShell as Administrator once, run the command below, reboot, then repeat this step.
    ```powershell
    New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
    ```

12. **Self-check:**
    ```powershell
    uv run python scripts/doctor.py
    ```
    You should see: `PASS` or `INFO` on every line except `FAIL  input folder  not found: C:\dev\img_network\input_images`, then `RESULT: FAIL (1 failed)`. That failure is expected, because no photo folder is set yet. The `device` line should say `cpu - CPU only (works, slower)`. Both key lines say `absent - fine`. Likely Windows failure: `FAIL  import torch  OSError: [WinError 126]`, or a message naming `c10.dll`. Fix: repeat step 5, open a new window, and repeat this step.

### Point it at your photo library, without copying

The input folder is set by `paths.input_folder` in a config file. An absolute path is used as-is, so the photos stay where they are. The code only reads them. It writes thumbnails and results into this repo folder, never into the library.

How the code treats your files (from `src/state.py` and `config.yaml`):
- **Processed:** `.jpg .jpeg .png .webp .gif`, in upper or lower case. For a GIF, only the first frame is used.
- **Subfolders:** included, at any depth.
- **HEIC/HEIF (iPhone photos):** skipped without a message during `run`. `doctor.py` and `main.py preflight` count them. To include them, convert them to JPEG **into a separate folder outside the library** (for example `D:\Photos-jpeg`), and point a second config at that folder. Do not write converted files into the library.
- **RAW files** (`.cr2 .nef .arw .dng` and similar) **and videos:** skipped. `doctor.py` counts RAW files as "other".
- **Unreadable images:** marked failed in `failures.jsonl` in the data folder, and the run continues.
- **Every run reads every photo in full**, to check for changes, even when nothing is new.

13. **Check whether the library is in OneDrive** (not run on Windows). On many Windows 11 laptops, Pictures lives at `C:\Users\<you>\OneDrive\Pictures`.
    - If the folder's path contains `OneDrive`, open it in File Explorer, switch to Details view, and look at the **Status** column.
      - A **cloud** icon means the file is online-only.
      - A green tick means it is on this laptop.
    - Or check one photo from PowerShell:
      ```powershell
      attrib "C:\Users\<you>\OneDrive\Pictures\2023\IMG_0001.jpg"
      ```
      Read the letters before the path. `P` (Pinned) means always kept on this device. `U` (Unpinned) means OneDrive may keep only an online copy (Microsoft's `attrib` docs).

    **Why it matters:** the run reads every photo in full on every run, so OneDrive downloads each online-only photo. The download repeats if OneDrive frees the space again, and it can fill the disk. `doctor.py` prints `WARN  OneDrive` when the configured path is under OneDrive. Pick one of two safe choices:
    - **Keep the library on the laptop.** Do this only if free disk space is larger than the folder's size (right-click the folder, then Properties). Right-click the folder, choose **Always keep on this device**, and wait until every Status icon is a solid green tick.
    - **Use a local subset.** Copy the photos you want into a folder outside OneDrive, for example `C:\PhotosLocal\2023`, and use that path in the steps below.

    You should see: either no `OneDrive` in the path, or every file in the chosen folder showing a green tick.

14. **Copy your library's path.** In File Explorer, hold Shift, right-click the library folder, and choose "Copy as path". Then pick a subfolder holding about 20 photos for a trial, and count them (not run on Windows):
    ```powershell
    (Get-ChildItem "D:\Photos\2023\Goa" -Recurse -File -Force -Include *.jpg,*.jpeg,*.png,*.webp,*.gif).Count
    ```
    You should see: a number near 20. Use your own path in place of `D:\Photos\2023\Goa`.

15. **Create a trial config** (not run on Windows). Files named `config.local*.yaml` are git-ignored, so your folder names never reach the public repo.
    ```powershell
    Copy-Item config.yaml config.local-trial.yaml; notepad config.local-trial.yaml
    ```
    In Notepad, change the `paths:` block to the block below, then save:
    ```yaml
    paths:
      input_folder: 'D:/Photos/2023/Goa'
      data_folder: 'data/trial'
      viz_folder: 'data/trial/viz'
    ```
    - Use **single quotes and forward slashes**. Inside double quotes, YAML reads `\U` in `"C:\Users"` as an escape code, and loading the config fails.
    - If the path contains an apostrophe, type it twice: `'D:/Akshay''s Photos'`.

16. **Check the trial config.** If the path is wrong, this check fails, and so does `run`: it stops with `Input folder not found: ...` and creates nothing at that path. The same happens if the drive holding the photos is not connected; earlier results are kept.
    ```powershell
    uv run python scripts/doctor.py --config config.local-trial.yaml
    ```
    You should see:
    - `PASS  input folder  D:\Photos\2023\Goa - 20 images` (your path and count; Windows prints backslashes). This count includes hidden and unreadable files, so it can be slightly higher than step 14's.
    - `PASS  library size  ... - fine`.
    - `PASS  OneDrive  not under OneDrive`, or a `WARN` if you chose to keep a OneDrive folder on the laptop in step 13.
    - The last line: `RESULT: PASS`.

### First small run (about 20 photos)

17. **Run the pipeline on the trial folder** (not run on Windows; on macOS, verified with a stand-in CLIP model because huggingface.co was blocked):
    ```powershell
    uv run python main.py --config config.local-trial.yaml run
    ```
    You should see: download progress for CLIP and `yolov8n.pt`, two progress bars, and then JSON containing:
    - `"processed_success"`: near your count. A few `"processed_failed"` are fine; their names and reasons are in `data\trial\failures.jsonl`. Stop only if most files fail.
    - `"visualization": "C:\\dev\\img_network\\data\\trial\\viz\\index.html"`.

    On the Mac, 8 photos took 11 seconds after the downloads. A warning that the Hugging Face cache "does not support symlinks" is harmless.

    **A failed model download looks like this:** about 80 seconds of messages naming `huggingface.co` (`... thrown while requesting HEAD https://huggingface.co/...`, `Retrying in 8s`). Then one line starting `{"error":`, and the command ends. This is the network, not the code. Fix: re-run on a home network without a VPN. Nothing needs cleaning up first.

18. **Validate the outputs:**
    ```powershell
    uv run python main.py --config config.local-trial.yaml validate
    ```
    You should see: `"valid": true` and `"errors": []`.

19. **Look at the result** (not run on Windows):
    ```powershell
    Start-Process .\data\trial\viz\index.html
    ```
    You should see: your browser showing a dark graph. Photo thumbnails are round nodes, detected objects are green nodes, and lines link similar photos and shared objects. Hover over a photo to see its objects. The page loads its libraries from cdnjs.cloudflare.com and cdn.jsdelivr.net, so it needs internet. A blank page means it couldn't reach those sites.

### Library size limit (read before the full run)

The graph step compares every photo with every other photo in one run, so its memory grows with the square of the photo count.
- **Measured on this Mac:** the graph step peaked at **about 0.44 GB for 5,000 photos**, and the rest of a run peaked at about 2 GB.
- **Scaled from that measurement (not measured):** about **1.8 GB at 10,000** photos, and about **7 GB at 20,000**.
- **Safe first full run: at most 5,000 photos**, for example one year-folder. That needs about 2.5 GB, which suits an 8 GB laptop.
- **Parts:** the code can run a larger library in parts. Each part is a separate config with its own `input_folder`, `data_folder` and `viz_folder`, as in steps 20 to 22. Each part gets its own graph page, and **photos in different parts are never linked to each other**. The code has no way to merge parts into one graph (see "Decisions for you").
- **Never point two configs with different input folders at the same `data_folder`.** The second run treats the first folder's photos as deleted.

### Full run

20. **Count the whole library** (not run on Windows):
    ```powershell
    (Get-ChildItem "D:\Photos" -Recurse -File -Force -Include *.jpg,*.jpeg,*.png,*.webp,*.gif).Count
    ```
    You should see: one number, N.
    - **N of 5,000 or less:** use one config for the whole library. Copy `config.yaml` to `config.local.yaml` as in step 15, with `input_folder: 'D:/Photos'`, and leave `data_folder: "data"` and `viz_folder: "viz"` as they are.
    - **N above 5,000:** run in parts of up to 5,000 photos each, one subfolder per part. For example, make `config.local-2023.yaml` with:
      ```yaml
      paths:
        input_folder: 'D:/Photos/2023'
        data_folder: 'data/part-2023'
        viz_folder: 'data/part-2023/viz'
      ```

21. **Check the size verdict for each config:**
    ```powershell
    uv run python scripts/doctor.py --config config.local.yaml
    ```
    (Use `config.local-2023.yaml` and so on for parts.)

    You should see: a `library size` line with one of three verdicts, judged against this laptop's RAM.
    - `PASS ... - fine`: go on.
    - `WARN ... - run in batches (fine up to ~X images per run)`: split this part into smaller subfolders of at most X photos.
    - `FAIL ... - too large as-is; run in batches of up to ~X images`: do not run this config; split it as above.

22. **Run it.** Keep the laptop plugged in and awake. Run this once per config:
    ```powershell
    uv run python main.py --config config.local.yaml run
    ```
    You should see: the same JSON as step 17, with that config's count.
    - Re-runs process only new or changed photos. But each re-run still reads every photo once to check for changes, so expect minutes even when nothing is new.
    - **For `run`, progress is saved only when the extraction stage finishes.** If you interrupt it partway, the next run starts that stage over. This stage runs on your laptop, so an interruption costs time, not money. (The A1 probe's paid extraction is different: it saves each photo as it finishes, in `entities.partial.jsonl` in the data folder, and resumes from there if the backend, model, prompt and options are unchanged.)

23. **View and search:**
    ```powershell
    Start-Process .\viz\index.html
    uv run python main.py --config config.local.yaml search --query "beach at sunset" --k 5
    Start-Process .\viz\index_search.html
    ```
    For a part, open `.\data\part-2023\viz\index.html` instead.

    You should see: the graph. The search writes `index_search.html` with the 5 best matches highlighted in orange.

### Where outputs land

All outputs go inside `C:\dev\img_network`, and all of them are git-ignored:
- `data\`: `processed.json` (state), `metadata.jsonl`, `embeddings.npy`, `graph_data.json`, `graph.pkl`, `pipeline.log`, `failures.jsonl`, `last_query.json`.
- `viz\index.html` and `viz\index_search.html`: the pages you open.
- `viz\previews\` and `viz\thumbs\`: small copies of your photos.
- `yolov8n.pt` and `lib\`: always in the repo folder.
- The trial run and each part put everything else under their own `data\trial\` or `data\part-...\` folder.

## Checks without make

Windows has no `make`. These are the plain equivalents. All passed on the Mac fresh clone: 246 tests in the full suite, and 241 in the `make verify` subset.
```powershell
uv run ruff check src/connections src/device.py src/image_meta.py src/preflight.py scripts/doctor.py tests
uv run ruff format --check src/connections src/device.py src/image_meta.py src/preflight.py scripts/doctor.py tests
uv run mypy
uv run pytest tests -q
```

## Privacy

The repo is **public**. These are git-ignored, so `git add` will not pick them up: `data/`, `input_images/`, `viz/*.html`, `viz/previews/`, `viz/thumbs/`, `config.local*.yaml`, `.gemini_key`, `.openai_key`, `.env`, `yolov8n.pt`. Confirmed on 2026-12-25 with `git check-ignore -v`. Check it yourself:
```powershell
git check-ignore -v data/x viz/index.html viz/previews/x.jpg config.local.yaml config.local-trial.yaml .gemini_key .openai_key
```
You should see: one line per path, each naming the `.gitignore` rule that covers it. Your photos never enter the repo, because they stay in your library folder. Before any `git commit`, run `git status` and check that only code files are listed.

## If a step fails

Copy all of the following back:
1. The step number.
2. The exact command you ran.
3. All of its output, from the command to the next prompt, including any `Traceback`.
4. The output of `uv run python scripts/doctor.py --config config.local.yaml` (it never prints key contents).
5. The output of `git log --oneline -1`.

If the failure came during `main.py run`, also send the last 30 lines of the log:
```powershell
Get-Content data\pipeline.log -Tail 30
```
For the trial run, the log is at `data\trial\pipeline.log`.

## Decisions for you

- **One graph for a large library:** above the size limit, the code can only produce separate graphs per part, with no links between parts. A single combined graph needs a change to the graph step (`src/build_graph.py`), and that was not made here.
- **ARM laptop:** the pinned PyTorch has no Windows-on-ARM build. The options are an x64 machine or changing the pins.
- **NVIDIA GPU:** using it needs the CUDA build of PyTorch from PyTorch's own package index. That is a change to `pyproject.toml` and was not made here.
