```text
What this is:      Step-by-step guide to install img_network on a Windows laptop and run it on an existing photo library without copying it.
Who it's for:      The project owner: comfortable in a terminal, new to this laptop's setup.
What to do with it: Follow the steps in order; after each, compare with "You should see". On a mismatch, go to "If a step fails".
Status:            draft (verified on macOS, not run on Windows)
```

# Start img_network on Windows

## What was verified, and where

- **Verified on macOS, 2026-12-25, from a fresh clone** of branch `setup/repeatable-2026-12-25` in an empty temp folder, with empty uv caches: `uv sync --locked`, `scripts/doctor.py`, every check, and `main.py run / validate / search / ingest` on 8 synthetic photos in an outside folder. All passed.
- **One part of that run used a stand-in.** The work network blocks `huggingface.co`, so the real CLIP model could not download. The run used a random-weight model of the same size instead. Everything else was real, including the YOLO download. On your home network the real download should work, but it was not tested.
- **Nothing here was run on Windows.** Steps marked **(not run on Windows)** are Windows-only: installers, PowerShell syntax, Windows paths. Each one lists the most likely failure and its fix.

## What you need, and what you don't

- **No API key.** The pipeline in `main.py` (run, search, validate, status, connections, rating, verdict) never reads `.gemini_key` or `.openai_key`. Only two things read them. The A1 probe `scripts/a1_feasibility_probe.py` reads `.openai_key`. The Gemini backend in `src/connections/extract_entities.py` reads `.gemini_key`, and no command uses that backend. The probe also needs `ocrmac`, which works on macOS only, so **the A1 probe does not run on Windows as written**.
- **No GPU.** The code picks a device in this order: NVIDIA GPU (`cuda`), Apple GPU (`mps`), then `cpu`. The standard Windows build of PyTorch installed here is CPU-only, so expect `cpu` even on a laptop with an NVIDIA card.
- **Time on CPU.** On this Mac (Apple M4 Pro, CPU forced, 12 cores), 100 synthetic 12-megapixel JPEGs of about 5 MB each took **25 seconds** end to end. That figure is measured. A typical laptop CPU is maybe 3 to 6 times slower, so **estimate 1 to 3 minutes per 100 photos**, or roughly 2 to 5 hours for 10,000 photos. That figure is an estimate, not a measurement.
- **Disk and network.** The first setup downloads Python 3.11 and about 117 packages, PyTorch included. The first run downloads CLIP (about 600 MB, from huggingface.co) and YOLO (6 MB, from github.com). Keep about 5 GB free.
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

5. **Optional: install GitHub CLI** (not run on Windows; command from cli/cli docs/install_windows.md). You don't need it, because the repo is public.
   ```powershell
   winget install --id GitHub.cli --source winget
   ```
   You should see: `Successfully installed`.

6. **Close the window and open a new PowerShell window.** The installers change PATH, and a new tab is not enough. Then run:
   ```powershell
   git --version; uv --version
   ```
   You should see: two lines, `git version 2.x...` and `uv 0.x...`. Likely failure: `not recognized`. Fix: sign out of Windows and back in.

### Get the code and set it up

7. **Make a short working folder** (not run on Windows). Short paths avoid Windows' 260-character path limit while PyTorch installs.
   ```powershell
   New-Item -ItemType Directory -Force C:\dev; Set-Location C:\dev
   ```
   You should see: the prompt becomes `PS C:\dev>`.

8. **Clone this branch:**
   ```powershell
   git clone --branch setup/repeatable-2026-12-25 https://github.com/akshayjain00/img_network_v1 img_network
   ```
   You should see: `Cloning into 'img_network'...` and no error. This took 1 second on the Mac.

9. **Enter the folder.** Run every later command from here.
   ```powershell
   Set-Location C:\dev\img_network
   ```
   You should see: `PS C:\dev\img_network>`.

10. **One-command setup.** This installs Python 3.11, every pinned package, the dev tools and the spaCy language model.
    ```powershell
    uv sync --locked
    ```
    You should see: `Installed 117 packages` (on Windows the count may be a few lower, because the macOS-only `ocrmac` packages are skipped). This took **35 seconds** on the Mac with empty caches; a home connection may take several minutes. Likely Windows failure: an error mentioning a path that is too long, or `OSError` while installing torch. Fix: run PowerShell as Administrator once, run the command below, reboot, then repeat this step.
    ```powershell
    New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
    ```

11. **Self-check:**
    ```powershell
    uv run python scripts/doctor.py
    ```
    You should see: `PASS` on every line except `FAIL  input folder  not found: ...\input_images`, then `RESULT: FAIL (1 failed)`. That failure is expected, because no photo folder is set yet. The `device` line should say `cpu - CPU only (works, slower)`. Both key lines say `absent - fine`.

### Point it at your photo library, without copying

The input folder is set by `paths.input_folder` in a config file. An absolute path is used as-is, so the photos stay where they are. The code only reads them. It writes thumbnails and results into this repo folder, never into the library.

How the code treats your files (from `src/state.py` and `config.yaml`):
- **Processed:** `.jpg .jpeg .png .webp .gif`, in upper or lower case. For a GIF, only the first frame is used.
- **Subfolders:** included, at any depth.
- **HEIC/HEIF (iPhone photos):** skipped without a message during `run`. `doctor.py` and `main.py preflight` count them. To include them, convert them to JPEG first.
- **Videos and other files:** skipped.
- **Unreadable images:** marked failed in `data\failures.jsonl`, and the run continues.

12. **Copy your library's path.** In File Explorer, hold Shift, right-click the library folder, and choose "Copy as path". Then pick a subfolder holding about 20 photos for a trial, and count them (not run on Windows):
    ```powershell
    (Get-ChildItem "D:\Photos\2023\Goa" -Recurse -File -Include *.jpg,*.jpeg,*.png,*.webp,*.gif).Count
    ```
    You should see: a number near 20. Use your own path in place of `D:\Photos\2023\Goa`.

13. **Create a trial config** (not run on Windows). Files named `config.local*.yaml` are git-ignored, so your folder names never reach the public repo.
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
    Use **single quotes and forward slashes**. Inside double quotes, YAML reads `\U` in `"C:\Users"` as an escape code, and loading the config fails.

14. **Check the trial config:**
    ```powershell
    uv run python scripts/doctor.py --config config.local-trial.yaml
    ```
    You should see: `PASS  input folder  D:\Photos\2023\Goa - 20 images` (your path and count; Windows prints backslashes). If the folder holds HEIC files or videos, an `INFO  skipped files` line follows. The last line is `RESULT: PASS`.

### First small run (about 20 photos)

15. **Run the pipeline on the trial folder** (on Windows, verified only up to the model download):
    ```powershell
    uv run python main.py --config config.local-trial.yaml run
    ```
    You should see: download progress for CLIP and `yolov8n.pt`, two progress bars, and then JSON containing `"processed_success": 20`, `"processed_failed": 0` and `"visualization": "C:\\dev\\img_network\\data\\trial\\viz\\index.html"`. On the Mac, 8 photos took 11 seconds after the downloads. Likely failure: `huggingface.co` errors (SSL, 403, timeout). This is the network, not the code. Fix: use a home network without a VPN.

16. **Validate the outputs:**
    ```powershell
    uv run python main.py --config config.local-trial.yaml validate
    ```
    You should see: `"valid": true` and `"errors": []`.

17. **Look at the result** (not run on Windows):
    ```powershell
    Start-Process .\data\trial\viz\index.html
    ```
    You should see: your browser showing a dark graph. Photo thumbnails are round nodes, detected objects are green nodes, and lines link similar photos and shared objects. Hover over a photo to see its objects. The page loads its graph library from cdnjs.cloudflare.com, so it needs internet. A blank page means it couldn't reach that site.

### Full run

18. **Create the full config** (not run on Windows):
    ```powershell
    Copy-Item config.yaml config.local.yaml; notepad config.local.yaml
    ```
    Set `input_folder: 'D:/Photos'` (your library root, single quotes, forward slashes). Leave `data_folder: "data"` and `viz_folder: "viz"` as they are. Save.

19. **Check it:**
    ```powershell
    uv run python scripts/doctor.py --config config.local.yaml
    ```
    You should see: `PASS  input folder  D:\Photos - N images` and `RESULT: PASS`. Use N with the 1-to-3-minutes-per-100 estimate to judge the run time.

20. **Run it.** Keep the laptop plugged in and awake.
    ```powershell
    uv run python main.py --config config.local.yaml run
    ```
    You should see: the same JSON as step 15, with your full count. Re-running later processes only new or changed photos. **However, progress is saved only when the extraction stage finishes.** If you interrupt it partway, the next run starts that stage over.

21. **View and search:**
    ```powershell
    Start-Process .\viz\index.html
    uv run python main.py --config config.local.yaml search --query "beach at sunset" --k 5
    Start-Process .\viz\index_search.html
    ```
    You should see: the full graph. The search writes `viz\index_search.html` with the 5 best matches highlighted in orange.

### Where outputs land

All outputs go inside `C:\dev\img_network`, and all of them are git-ignored:
- `data\`: `processed.json` (state), `metadata.jsonl`, `embeddings.npy`, `graph_data.json`, `graph.pkl`, `pipeline.log`, `failures.jsonl`, `last_query.json`.
- `viz\index.html` and `viz\index_search.html`: the pages you open.
- `viz\previews\` and `viz\thumbs\`: small copies of your photos.
- `yolov8n.pt` and `lib\`: downloaded and copied into the repo folder on the first run.
- The trial run puts all of the above under `data\trial\`.

## Checks without make

Windows has no `make`. These are the plain equivalents. All passed on the Mac fresh clone: 177 tests in the full suite, and 172 in the `make verify` subset.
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

- **ARM laptop:** the pinned PyTorch has no Windows-on-ARM build. The options are an x64 machine or changing the pins.
- **NVIDIA GPU:** using it needs the CUDA build of PyTorch from PyTorch's own package index. That is a change to `pyproject.toml` and was not made here.
- **Very large libraries:** the graph step builds a full photo-by-photo similarity table. It needs about 0.8 GB of memory at 10,000 photos and about 3.2 GB at 20,000. The browser view also gets slow with thousands of nodes. Start with a few thousand photos.
