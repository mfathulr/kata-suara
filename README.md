# KataSuara

[![GitHub Sponsors](https://img.shields.io/github/sponsors/mfathulr?style=flat-square&logo=githubsponsors&label=Sponsor)](https://github.com/sponsors/mfathulr)

Local, CPU-focused Indonesian text-to-speech with a pinned Pocket TTS model. The Web UI runs locally with Pocket TTS; Supertonic 3 and Kokoro are optional engines. The repository includes code, preset definitions, and Web UI assets. Model weights, reference recordings, generated audio, and personal projects are downloaded or created locally.

## Web UI preview

The local studio includes a home dashboard and a playground for choosing a voice, writing a script, and previewing audio.

![KataSuara home dashboard](docs/screenshots/home.png)

![KataSuara playground](docs/screenshots/playground.png)

To open the Web UI locally, follow the [Web UI setup](#web-ui-and-optional-voice-lab) below, then visit `http://127.0.0.1:8765`.

## Requirements

- Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), Python 3.12, and an internet connection for the first model download. The commands below use PowerShell on Windows. `uv` can install a compatible Python if needed.
- CPU inference is supported; a GPU is not required.
- [FFmpeg](https://ffmpeg.org/download.html) on `PATH` is needed for audio mastering and MP3/M4A export. Basic WAV preview works without it.

## Install and try Pocket TTS

From a clone of this repo, run:

```powershell
git clone https://github.com/mfathulr/kata-suara.git
cd kata-suara
uv sync --locked
$env:HF_HOME = "$PWD\.cache\huggingface"
uv run --locked python scripts/generate.py --text "Halo, selamat datang." --output renders\hello.wav
```

This first run downloads the pinned Indonesian Pocket TTS model and the default Alba Casual voice into the local Hugging Face cache. It runs on CPU; no GPU or personal recording is needed for this example. Listen to `renders/hello.wav` after it finishes. To use your own voice reference, replace the command with `--voice "C:\path\to\your-authorized-voice.wav"`; only use a recording you own or are permitted to use. Later runs can set `$env:HF_HUB_OFFLINE = "1"` to work offline after the required assets are cached. Run `uv run --locked python scripts/generate.py --help` for more options.

## Web UI and optional voice lab

Install the studio dependencies and start the local Web UI:

```powershell
uv sync --locked --extra studio
$env:HF_HOME = "$PWD\.cache\huggingface"
uv run --locked --extra studio python src/web_ui.py --port 8765
```

Open `http://127.0.0.1:8765`. Select **Pocket TTS**, choose the built-in **Alba Casual** voice, enter a short Indonesian sentence, and click **Preview Audio**. The first synthesis downloads the pinned Pocket TTS assets into the local cache. The Web UI starts without the optional engines; their controls become available when their files are installed.

This application is intended for use on your own computer. The server binds to `127.0.0.1` by default; keep it local rather than exposing its file and synthesis endpoints to the internet.

To enable **Supertonic 3**, stop the server, run the pinned asset installer, and start the server again:

```powershell
uv run --locked --extra studio python scripts/setup_models.py
uv run --locked --extra studio python src/web_ui.py --port 8765
```

The built-in preset catalog is tracked in [`config/base_presets.json`](config/base_presets.json): Alba Casual for Indonesian Pocket TTS, M1–M5/F1–F5 for Supertonic 3, and the 54 base voices in Kokoro's `voices-v1.0.bin`. The Web UI reads the catalog even when no audition WAV files exist. The installer downloads Supertonic 3 style data and ONNX files into the ignored `models/` directory. After setup, choose a base preset in Playground, enter a short script, and generate a preview. A fresh clone has the same preset choices but no prerecorded audition audio.

To enable **optional Kokoro**, download its v1.0 model and voice archive from the [kokoro-onnx model release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1) into the paths expected by this app. These files are large and remain outside Git:

```powershell
New-Item -ItemType Directory -Force models\kokoro | Out-Null
Invoke-WebRequest -Uri "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx" -OutFile "models\kokoro\kokoro-v1.0.onnx"
Invoke-WebRequest -Uri "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin" -OutFile "models\kokoro\voices-v1.0.bin"
uv run --locked --extra studio python src/web_ui.py --port 8765
```

Choose **Kokoro ONNX** and a base voice in Playground to try it. If the server was already running, stop it before restarting. Kokoro is optional for Indonesian Pocket TTS.

The in-app guide at `http://127.0.0.1:8765/documentation` explains engines, voice profiles, synthesis controls, configuration, and export in plain language. The About page is at `/about`.

## What belongs in Git

Keep the built-in preset catalog (`config/base_presets.json`), example scenes (`config/demo_scenes.json`), pronunciation defaults (`config/pronunciation.json`), benchmark text, source code, lockfile, Web UI assets, and screenshots in the repository so a fresh clone has the same starting configuration. Personal Raka blends in `config/raka_voices.json` stay local; an empty example configuration lets base Supertonic presets work on a new clone. `.gitignore` keeps `models/`, `.cache/`, `preset_samples/`, `voices/`, `recordings/`, `renders/`, `outputs/`, `projects/`, generated audio, model weights, and local profile/settings files out of commits. Do not add those files with `git add -f`. Saved voice profiles and audition samples are local to each user; a clone will not reproduce them unless that user creates them again. Automated audio metrics only screen candidates; listen before approving a profile for production use.

`scripts/` contains runnable commands; `src/` contains the Web UI and engine modules. `config/demo_scenes.json` is a scene template: replace its voice path with an authorized local WAV before using `scripts/produce.py`.

## Support

If KataSuara (v1.0) is useful to your workflow, you can support ongoing development through [GitHub Sponsors](https://github.com/sponsors/mfathulr).

Have feedback or a feature request for the next version? Send an email to [muhammadfathul386@gmail.com](mailto:muhammadfathul386@gmail.com?subject=KataSuara%20v1.0%20-%20Feedback%20%2F%20Request%20Next%20Version).
