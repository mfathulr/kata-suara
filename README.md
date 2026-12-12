# KataSuara

[![GitHub Sponsors](https://img.shields.io/github/sponsors/mfathulr?style=flat-square&logo=githubsponsors&label=Sponsor)](https://github.com/sponsors/mfathulr)

Local, CPU-focused Indonesian text-to-speech with a pinned Pocket TTS model. Optional Supertonic 3 and Kokoro tools provide a voice lab and Web UI. The repository includes code, preset definitions, and Web UI assets. Model weights, reference recordings, generated audio, and personal projects are downloaded or created locally.

## Web UI preview

The local studio includes a home dashboard and a playground for choosing a voice, writing a script, and previewing audio.

![KataSuara home dashboard](docs/screenshots/home.png)

![KataSuara playground](docs/screenshots/playground.png)

To open the Web UI locally, follow the [Web UI setup](#web-ui-and-optional-voice-lab) below, then visit `http://127.0.0.1:8765`.

## Install and try Pocket TTS

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12. From a clone of this repo, run in PowerShell:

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
uv run --locked --extra studio python src/web_ui.py --port 8765
```

Open `http://127.0.0.1:8765`. Select **Pocket TTS**, choose the built-in **Alba Casual** voice, enter a short Indonesian sentence, and click **Preview Audio**. The first synthesis downloads the pinned Pocket TTS assets into the local cache. The Web UI starts without the optional engines; their controls become available when their files are installed.

To enable **Supertonic 3**, stop the server, run the pinned asset installer, and start the server again:

```powershell
uv run --locked --extra studio python scripts/setup_models.py
uv run --locked --extra studio python src/web_ui.py --port 8765
```

The installer downloads Supertonic 3 ONNX files and its M1–M5/F1–F5 base voice styles into the ignored `models/` directory. The six Raka blend recipes are already tracked in `config/raka_voices.json`; their derived style files are created locally when first used. These presets are definitions, not recordings or trained weights. Optional Kokoro requires `models/kokoro/kokoro-v1.0.onnx` and `models/kokoro/voices-v1.0.bin` supplied separately; this repository does not install them automatically. FFmpeg on `PATH` is needed for mastering and MP3/M4A exports.

The in-app guide at `http://127.0.0.1:8765/documentation` explains engines, voice profiles, synthesis controls, configuration, and export in plain language. The About page is at `/about`.

## What belongs in Git

Keep the preset recipes, example scenes, pronunciation defaults, source code, lockfile, and screenshots in the repository so a fresh clone has the same starting configuration. `.gitignore` keeps `models/`, `.cache/`, `preset_samples/`, `voices/`, `recordings/`, `renders/`, `outputs/`, `projects/`, generated audio, model weights, and local profile/settings files out of commits. Do not add those files with `git add -f`. Saved voice profiles and audition samples are local to each user; a clone will not reproduce them unless that user creates them again. Automated audio metrics only screen candidates; listen before approving a profile for production use.

## Kokoro phonetic dictionary (`.wav` vs `.srt`)

`config/kokoro_dictionary.json` is a local-only, Git-ignored dictionary for Kokoro TTS (`src/generate_kokoro.py`, `scripts/render_scene.py`, and `src/web_ui.py`). Its contents are not shown or managed in the Web UI.

- During Kokoro audio synthesis (`.wav`), original terms are automatically converted to phonetic spellings.
- During `.srt` generation (`src/generate_srt.py`), captions keep or restore the original spellings.
- Manage or expand the dictionary locally with the JSON file or CLI:

```powershell
uv run --locked --extra studio python src/kokoro_dictionary.py list
uv run --locked --extra studio python src/kokoro_dictionary.py add "ContohIstilah" "PelafalanFonetik"
uv run --locked --extra studio python src/kokoro_dictionary.py to-phonetic --input scene1.txt --output scene1_kokoro.txt
uv run --locked --extra studio python src/kokoro_dictionary.py to-original --input scene1_kokoro.txt --output scene1_srt_ready.txt
```

`scripts/` contains runnable commands; `src/` contains the Web UI and engine modules. `config/demo_scenes.json` is a scene template: replace its voice path with an authorized local WAV before using `scripts/produce.py`. Local audio, model files, caches, UI settings, and personal `projects/` stay out of Git. Automated audio checks are screening only; listen to a voice before approving it for production.

## Support

If KataSuara (v1.0) is useful to your workflow, you can support ongoing development through [GitHub Sponsors](https://github.com/sponsors/mfathulr).

Have feedback or a feature request for the next version? Send an email to [muhammadfathul386@gmail.com](mailto:muhammadfathul386@gmail.com?subject=KataSuara%20v1.0%20-%20Feedback%20%2F%20Request%20Next%20Version).
