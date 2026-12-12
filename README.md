# KataSuara

[![GitHub Sponsors](https://img.shields.io/github/sponsors/mfathulr?style=flat-square&logo=githubsponsors&label=Sponsor)](https://github.com/sponsors/mfathulr)

Local, CPU-focused Indonesian text-to-speech with a pinned Pocket TTS model. Optional Supertonic 3 and Kokoro tools provide a voice lab and Web UI. Model weights, reference voices, generated audio, and personal projects are not included.

## Quick start (Pocket TTS)

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12. From a clone of this repo, run in PowerShell:

```powershell
git clone https://github.com/mfathulr/kata-suara.git
cd kata-suara
uv sync --locked
$env:HF_HOME = "$PWD\.cache\huggingface"
uv run --locked python scripts/generate.py --voice "C:\path\to\your-authorized-voice.wav" --text "Halo, selamat datang." --output renders\hello.wav
```

Use a reference recording you own or are permitted to use. The first run fetches the pinned Pocket TTS model into the local cache; later runs can set `$env:HF_HUB_OFFLINE = "1"` to work offline. Output goes to `renders/` by default. Run `uv run --locked python scripts/generate.py --help` for more options.

## Optional voice lab

The Web UI uses additional dependencies and Supertonic 3 model files. FFmpeg must be available on `PATH` for mastering and format exports.

```powershell
uv sync --locked --extra studio
uv run --locked --extra studio python scripts/setup_models.py
uv run --locked --extra studio python src/web_ui.py --port 8765
```

Open `http://127.0.0.1:8765`. The setup command downloads the pinned Supertonic 3 assets into `models/`. Kokoro is optional and needs `models/kokoro/kokoro-v1.0.onnx` and `models/kokoro/voices-v1.0.bin` supplied separately before using English personas.

The in-app guide at `http://127.0.0.1:8765/documentation` explains engines, voice profiles, synthesis controls, configuration, and export in plain language. The About page is at `/about`.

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
