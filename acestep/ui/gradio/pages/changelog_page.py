"""Version History / Changelog tab for the premium shell.

Every release lives in its own accordion so users can scan the version list
top to bottom (newest first) and expand only the releases they care about.
Entries are written for everyday users: what changed, why it matters, and how
to update.
"""

from __future__ import annotations

from typing import Any

import gradio as gr

# Each entry: (accordion title, markdown body). Newest first.
# The newest entry is rendered open by default.
CHANGELOG_ENTRIES: list[tuple[str, str]] = [
    (
        "V8.0 — 12 October 2026 — Fix: Generate Song Error on New Installs, Correct Song Lengths",
        """
**Fixes Generate Song stopping with an error on new installs and makes songs with long lyrics as long as their saved settings say.**

- **Fixed:** on new installs where the SAM-Audio Judge model was not downloaded yet, Generate Song stopped immediately with "Value: judge is not in the list of choices". The SAM Audio Segment ranker now falls back to Disabled until the Judge model is downloaded.
- **Fixed:** with long lyrics, the app raised the song length (for example from 181 to 205 seconds) only after the 5Hz LM had already planned the song. The song stayed shorter while the music model and the saved settings were told the longer length. The longer length is now applied before the LM plans the song, so dense lyrics get the time they need and the saved duration always matches the real audio.
- **Fixed:** after changing the GPU Optimization Preset, the Song Duration hint showed only the higher limit for runs without the 5Hz LM (for example 600 seconds), although Turbo and SFT runs are limited to 480 seconds on that preset. It now shows both limits.
- Tested switching between ACEStep XL 1.5 Turbo, SFT and Base and between all VRAM presets in one session without restarting the app.
- To update: get the latest zip file, overwrite older files and run the installer.
""",
    ),
    (
        "V7.91 — 11 October 2026 — Fix: Pure Noise After Switching Models",
        """
**Fixes songs that came out as pure noise after switching DiT models without restarting the app.**

- **Fixed:** after switching DiT models in the same session (for example generating with Turbo BF16 first, then switching to SFT or Base BF16), the newly loaded model's weights were silently reset to random values, so every song came out as pure noise until the app was restarted.
- **New safety check:** after every model load the weights are compared with the model file and reloaded automatically if anything is wrong, so a broken model can no longer produce noise silently.
- LoRA training model loading got the same protection.
- To update: get the latest zip file, overwrite older files and run the installer.
""",
    ),
    (
        "V7.9 — 11 October 2026 — INT8 ConvRot Models (up to 2x Faster), Smoother Interface, Automatic Downloads",
        """
**Faster songs with less VRAM thanks to new prequantized INT8 ConvRot models, a much smoother interface, automatic model downloads, and this Version History tab.**

- **New INT8 ConvRot DiT Quantization** for all three ACEStep XL 1.5 models (Turbo, SFT and Base), in two flavors: "best quality" and "fastest". The models come prequantized and ready to use (about 6 GB each), so there is no slow first-time conversion and the BF16 model is not needed.
- **Measured on an RTX 5090:** the music model runs about 2x faster for SFT and Base (whole song 1.6-1.9x faster) and Turbo songs finish 1.1-1.3x faster. Peak VRAM drops from 11.9 GB to 8.3 GB.
- **More accurate, not less:** checked against a full-precision (FP32) reference, INT8 ConvRot is more accurate than the previous BF16 mode for SFT and Base and matches it for Turbo.
- **BF16 (quantization disabled) also got faster and more accurate** with a new FP32 precision path (about 25% faster per step).
- **FP8 options were removed.** Presets and settings that used FP8 switch to INT8 ConvRot automatically.
- **SAM Audio Segment 12GB and 10GB presets now use a prequantized INT8 ConvRot SAM-Audio model:** more accurate than both FP8 and BF16, and peak VRAM drops from 9.3 GB to 7.2 GB.
- **LoRA training:** the "FP8 scaled" frozen base option is now "INT8 ConvRot".
- **Missing models download automatically** the first time you use them (SFT, Base, the INT8 models and the INT8 SAM-Audio model), with the same downloader as Windows_Download_All_Models.bat. Progress is shown in the console. Windows_Download_All_Models.bat now also downloads the INT8 models.
- **Interface is much smoother now, especially during and after generations.** The scripts that color buttons and clean up progress timers used to re-scan the whole page on every little update, which made tab switching and typing feel slow after heavy workloads. They were rewritten to do almost no work unless something actually changed.
- **Button colors are now stable.** Every button on a tab still gets its own distinct color, but colors no longer shuffle around when controls appear or disappear.
- **Modernized tab bar** with rounded tabs, clear hover states and an accent line under the active tab, polished for both dark and light themes.
- **New Changelog tab (you are reading it)** with every release in its own click-to-open section.
- To update: get the latest zip file, overwrite older files and run the installer.
""",
    ),
    (
        "V7.0.1 — 12 July 2026 — Torch 2.13 + CUDA 13, 50 Training Languages, 24x Faster Compile",
        """
**Major platform upgrade: latest PyTorch 2.13 with CUDA 13 and a massive Torch Compile speed-up.**

- Upgraded to Torch 2.13 and CUDA 13 with freshly pre-compiled wheels for every needed library: mslk, xformers, flash_attn, sageattention and torchao. All are abi3 builds, so they work on Python 3.10 through 3.13 (3.12.10 recommended).
- **Delete your `venv` folder and re-run the installer for this update.** Make sure Node.js 22+ is installed.
- LoRA training now supports **all 50 languages** the model can sing, from Arabic to Chinese — previously only a few were listed.
- **Torch Compile went from about 240 seconds down to roughly 10 seconds** thanks to the new backend and removal of unnecessary compiled parts. Once warm, a full song takes about 20-30 seconds on an RTX 5090.
- A wider audit fixed many small bugs: preset multi-select values, negative prompt syncing both ways, GPU tier syncing from Advanced back to Generate Song, Initialize Service return values, Batch Folder ignoring duration/seed settings, Grid Testing LoRA arguments, dataset saves erasing per-sample instrumental labels, and stopped LoKr training reporting success incorrectly.
""",
    ),
    (
        "V6.3.4 — 5 July 2026 — Negative Prompt Polish",
        """
**Small quality-of-life fixes around the negative prompt.**

- Negative prompt is now disabled for Turbo models, because Turbo uses CFG 1 and simply cannot use it — no more confusion.
- Negative prompt syncing between the Generate Song tab and the Advanced tab was fixed and now works smoothly.
- Just run the install/update file to update.
""",
    ),
    (
        "V6.3.3 — 29 June 2026 — Better VRAM Presets + 100x Faster Quantization",
        """
**Quantization used to take ages the first time — now it is about 100x faster and cached forever.**

- VRAM presets Tier 3, 4, 5 and 6a were significantly improved.
- First-time INT8 / FP8 model quantization was extremely slow; that is fixed (about 100x faster).
- After the first time, quantized weights are cached inside `ACE-Step_Premium\\.cache` and reused, so later launches start generating instantly even after restarting the app.
""",
    ),
    (
        "V6.3.2 — 25 June 2026 — Smarter Partial Remix",
        """
**Remix Source Start / End now works the way you would expect.**

- The app now regenerates the entire remix and then merges only your selected part back into the original song.
- This lets you iteratively remix specific sections quickly until the song is exactly right.
""",
    ),
    (
        "V6.3.1 — 23 June 2026 — Important Quality Fix + Remix Presets",
        """
**Fixed a bug that silently ruined generation quality, plus better Turbo steps and remix presets.**

- A new Remix default value was leaking into normal text-to-music generation, which made 8-step Turbo effectively run only about 1 real diffusion step — very fast but poor results. Fixed.
- Turbo now honestly supports up to 20 inference steps (16 means 16 — previously it was silently clamped back to 8).
- New **Sampler Mode** on Generate Song; `heun` is the default now since it sounds better than `euler` at almost no speed cost.
- Four Remix presets: Default, Same Lyrics Big Change, Same Lyrics Medium Change and Different Lyrics.
- Negative prompt support added everywhere (works with SFT and Base; Turbo is CFG 1).
- New **Use Generated Result as Source** button to instantly feed your last song into remix/edit workflows.
""",
    ),
    (
        "V6.0 — 21 June 2026 — Gradio 6, Huge Speed & Stability Update",
        """
**The app moved to Gradio 6 and the newest transformers library — nearly every corner got faster.**

- Upgraded interface to Gradio 6 and transformers 5.3; the whole pipeline was fixed up for them.
- Many UI sync events now skip queue overhead; stale progress timers auto-hide; long jobs show progress only where it matters.
- Model loading is faster, Torch Compile is faster, and the VAE decoder avoids pathological tiny chunks — a full song in ~30 seconds on an RTX 5090 with compile.
- Wildcards special characters changed from `[]` to `{}` so they no longer collide with lyric tags like `[Verse]`.
- Explicit Vocal Language can now be set in Advanced, and it stays in sync with Generate Song both ways. CoT language detection only applies when language is set to auto.
- Remix presets introduced — 1-click, e.g. "Gangnam Style in English".
- Batch processing, extract, audio processing, library, LoRA/LoKr and dataset wiring all made smoother.
""",
    ),
    (
        "V5.5 — 19 June 2026 — Full Tutorial + Optimizer Controls",
        """
**The full inference tutorial video is out, and training got visible optimizer controls.**

- Full inference tutorial: https://youtu.be/9C_6qNKjgpA
- Optimizer-specific parameters are now shown and editable in training.
- Fixed a visual bug that hid Remix Melody Retention and Direct Source Latents on the Remix page; default retention set to 0.97 as recommended by an expert remixer.
""",
    ),
    (
        "V5.4 — 18 June 2026 — Save Only Output",
        """
**Batch folder processing can now keep just the results.**

- New "Save only output" option for ACESTEP XL 1.5 and SAM Audio batch processing — no leftover song parts or metadata files when you only want the processed audio.
""",
    ),
    (
        "V5.3 — 18 June 2026 — Wildcards",
        """
**Write one prompt, get endless variety.**

- Wildcard feature for Style/Caption and Lyrics with syntax verification, e.g. `{piano|guitar|synth}` picks one option per generation.
- Works in batch folder processing txt files too.
- Tip: don't combine wildcards with Auto Improve Lyrics/Style — those can rewrite your syntax.
""",
    ),
    (
        "V5.2 — 16 June 2026 — Easier Seeds",
        """
**Seed workflow made friendlier.**

- Default Remix value is now 0.95.
- Seed box and Random Seed checkbox moved somewhere much easier to use.
- The last generation's seed is automatically filled into the seed box, so you can uncheck Random Seed and keep iterating on the same seed.
""",
    ),
    (
        "V5.1 — 14 June 2026 — Repaint with Lyrics",
        """
**Change what is sung in a section.**

- "Use Repaint with lyrics" added to the Repaint mode of ACESTEP XL 1.5 — regenerate a time range with new lyrics.
""",
    ),
    (
        "V5.0 — 14 June 2026 — Extract All Stems, SAM Batch, Load Metadata Tab",
        """
**Big toolbox update across extraction and segmentation.**

- **Extract All Stems**: one click saves every stem (vocals, drums, bass, guitar, brass, ...) with clear suffixes. Works best on full songs.
- Auto-Editor trim fixed and improved — great for isolating vocals and cutting silent parts for training data.
- Auto-Editor workflow export (DaVinci Resolve, Premiere Pro, Final Cut, Shotcut, Kdenlive) is dramatically better: get an accurate `.fcpxml`/timeline file almost instantly from a local file path.
- **SAM Audio Batch Segment**: segment multiple prompts in one go — type prompts separated by `;` or select several Quick Prompts.
- **New Load Metadata tab**: select any `generation_manifest.json` and every parameter of that generation is loaded back into the app.
""",
    ),
    (
        "V4.9.5 — 12 June 2026 — Audio Processing Conveniences",
        """
**Faster workflow for big files.**

- New "None" processing preset that unchecks all audio enhancements.
- New "Disable upload preview" checkbox — perfect for multi-GB MKV files, since the browser preview conversion could take forever. Processing still uses the original file.
""",
    ),
    (
        "V4.9.4 — 11 June 2026 — Auto-Editor Fixes",
        """
**Silence trimming behaves properly now.**

- "Apply automatically to generated songs" is no longer enabled by mistake.
- The Analyze button no longer overwrites your lyrics.
- Auto-Editor trim in SAM Audio Segment and ACESTEP Extract now respects the settings from the Audio Processing tab, and Extract-mode trimming accuracy was fixed.
""",
    ),
    (
        "V4.9.3 — 11 June 2026 — Output Formats + Repaint Trim",
        """
**Choose your output format and get cleaner repaints.**

- Output format selection (mp3 default, wav, flac, ...) for all ACESTEP XL 1.5 modes — generated files were taking too much disk space.
- If a repainted song is shorter than the selected repaint area, it is trimmed so you don't get silent tails.
- Lego mode now also saves the generated instrument track by itself (e.g. just the guitar).
""",
    ),
    (
        "V4.9 — 10 June 2026 — Switch Models Without Restarting",
        """
**Big stability and precision update.**

- Switching between Turbo/SFT/Base no longer leaks VRAM or causes out-of-memory — switch freely without restarting the app.
- For 100% certainty you can enable "Use isolated subprocess generation" (slower between songs, but bulletproof memory cleanup).
- Instrument Start/End selection with live preview for Remix, Repaint, Lego and Complete — repaint exactly the seconds you want.
- Repaint methodology fixed: change a specific part of a song, make it sing different lyrics, and it works as intended.
- Results now show: the full new song, the original next to it, just the repainted area, and the original of that area — quick before/after listening.
- Optional Parameters, Batch Process and Settings sections are collapsed by default for a cleaner page.
""",
    ),
    (
        "V4.8 — 10 June 2026 — Torch Compile",
        """
**Free speed for everyone who sets up the requirements.**

- Torch Compile support for ACESTEP 1.5 XL inference, SAM Audio processing and training.
- First compile takes time, then repeated runs get a large speed boost; the compile cache survives app restarts.
- LoRA training with compile: 0.98 it/s vs 0.78 it/s without — about 25% faster.
- Requires properly installed CUDA, MSVC and C++ tools (see the requirements tutorial: https://youtu.be/DrhUHnYfwC0). The app robustly auto-finds the right CUDA/C++ installation even if you have several.
""",
    ),
    (
        "V4.7.1 — 6 June 2026 — DiffPitcher",
        """
**Fix out-of-tune vocals.**

- New DiffPitcher pitch-fixing feature in the Audio Processing tab (diffusion-based pitch correction). Models download automatically as safetensors.
- Auto-Editor executable download got an alternative source if GitHub fails.
""",
    ),
    (
        "V4.6 — 6 June 2026 — Audio Processing Tab Overhaul",
        """
**The Audio Processing tab became a full toolbox.**

- Runs as a subprocess with an instant Cancel button.
- Full video input support, video re-encoding profiles, and "Export Only Audio" to pull audio out of any video.
- Auto-Editor workflow export for DaVinci Resolve, Premiere Pro, Final Cut Pro, Shotcut and Kdenlive — trim silent parts, then continue editing in your favorite editor.
- Progress is now shown both in the console and in the interface.
""",
    ),
    (
        "V4.5 — 4 June 2026 — Faster SAM + Clear Mode Guides",
        """
**SAM Audio loads 2.5x faster and every generation mode explains itself.**

- SAM Audio model loading is about 2.5x faster; unchecking Subprocess mode now correctly keeps the model in VRAM for instant follow-up jobs.
- New "Predict spans" option: SAM-Audio estimates the target time ranges from your text prompt.
- The Advanced tab (renamed **ACESTEP Advanced**) got clear, detailed descriptions for Custom, Remix, Repaint, Extract, Lego and Complete — what each does, how to use it, and which audio inputs matter.
""",
    ),
    (
        "V4.4 — 4 June 2026 — Previews Everywhere",
        """
**See and trim your audio before processing.**

- All advanced audio/video inputs show previews, with in-browser trim support.
- Extract Stem shows progress in Latest Result Status and is focused on the Base model (works far better there).
- Preview visuals significantly improved; Gradio upgraded to 6.16.
""",
    ),
    (
        "V4.2 — 3 June 2026 — SAM Audio Segment Tab + Auto-Editor",
        """
**A state-of-the-art audio separation model joins the app.**

- New **SAM Audio Segment** tab: Facebook/Meta's prompt-based audio separation model. Type any text prompt ("vocals", "guitar", "crowd noise"...) or pick quick presets.
- Models were converted from FP32 .pt to BF16 safetensors, load straight to GPU, and download automatically. VRAM presets included for every GPU.
- Works in 20-second segments with 5-second overlap (the authors' recommended settings).
- **Auto-Editor** integrated: trim silent/no-vocal parts — extremely useful for preparing vocal training data.
- SFT and Base models unlock all advanced modes: Custom, Remix, Repaint, Extract, Lego, Complete — plus batch extract.
- Flash Attention recompiled so RTX 3000/4000/5000 series all work on Windows, and all cloud GPUs on Linux.
- Advanced tab accepts video files too — audio is extracted automatically.
""",
    ),
    (
        "V3.9.1 — 31 May 2026 — Audio Post-Processing Tab",
        """
**Polish your songs after generation.**

- New full audio post-processing tab (from the TrackAICleaner project): process existing files in batch or one at a time, or auto-post-process every generated song (both original and processed copies are saved).
- 60-second preview button to quickly compare the effect.
""",
    ),
    (
        "V3.9 — 28 May 2026 — LM Audio Codes",
        """
**Quality boost at zero cost.**

- New LM Audio Codes feature enabled in all default presets — improves generation quality without any VRAM increase.
- Fixes attempted for a rare NaN/Inf latents error some users reported.
""",
    ),
    (
        "V3.8 — 26 May 2026 — DoRA, Optimizers, Validation Split",
        """
**Serious training upgrades.**

- **DoRA** support for training and song generation — like LoRA but closer to full fine-tuning quality.
- **Target MLP** option to also train decoder MLP layers (more capacity, more VRAM).
- Optimizers: adamw, adamw8bit, adafactor. Schedulers: cosine, cosine_restarts, linear, constant, constant_with_warmup. Timestep modes: continuous, discrete + adaptive timestep.
- **Save best** checkpoint feature with smoothing window and minimum-delta controls.
- **Validation split %**: hold back some songs to measure real quality — watch validation loss to catch overtraining before the model gets "cooked".
- Auto LRC uses less VRAM; .lrc/.vtt files are saved into the output folder.
""",
    ),
    (
        "V3.6 — 25 May 2026 — Dataset Explorer + Grid Testing",
        """
**Understand your dataset and compare your LoRAs.**

- Dataset tab remade: load your dataset.json and see caption statistics as word n-grams, click any n-gram to list matching songs, click a song for full details.
- "Use Only Custom Trigger" checkbox to make all captions just your trigger word.
- New **Grid Testing** tab: select multiple LoRAs (with filtering) and generate the same song with each to compare checkpoints quickly — results get special comparable names.
- Generate Song tab now shows live status in the Latest Song section.
""",
    ),
    (
        "V3.5 — 25 May 2026 — Auto-Label Batching + Preset Fixes",
        """
**Dataset preparation got faster and presets got reliable.**

- True batch size for auto-labeling (it used to take massive time).
- Custom preset system now saves and loads every training-tab field properly; deleting a preset selects the next one.
- Cancel buttons for auto-labeling and tensor generation subprocesses.
- Lyric txt files can now include the caption too (`# Caption` / `# Lyrics` sections).
- Training speed display fixed (accurate after the first 20 steps).
""",
    ),
    (
        "V3.0 — 24 May 2026 — Torch 2.11 + CUDA 13",
        """
**Platform upgrade for faster training.**

- Installer upgraded to Torch 2.11, CUDA 13 and torchao 0.17 — training got faster.
- Flash Attention 2.8.4 compiled for Windows and Linux with massive GPU support (this compile alone took 14+ hours on Windows and ~$50 of RunPod time).
- LoRA training bugs fixed; training runs smoother.
- Delete your venv and re-run the installer for this one.
""",
    ),
    (
        "V2.1 — 20 May 2026 — Training Parameters Auto-Tune",
        """
**Pick a model, get the right training defaults.**

- Changing the training base model now auto-updates all training parameters to the best values for Base, SFT or Turbo (Shift, timestep steps, and more).
- Training output completely reorganized: everything saves into one tidy folder named after your training — LoRA safetensors ready to use, .pt state files to resume from.
- Browse Dataset JSON bug fixed; LoRA refresh added to the quick generation panel.
""",
    ),
    (
        "V2.0 — 20 May 2026 — BF16 Models + Full LoRA Training",
        """
**Half the disk space, and the training studio arrives.**

- All models converted to BF16: the 3-model folder went from 69.8 GB to 41.9 GB with no quality loss (generation already ran in BF16/FP8/INT8).
- All generation presets re-tuned for every VRAM tier from 4 GB to 24 GB+ for Turbo, SFT and Base.
- **LoRA training tab completely remade**: browse dataset JSON and audio folders, auto-label everything (fully VRAM-optimized, resumable, per-item editable), preprocess to training tensors, then train with per-GPU VRAM presets.
- Sample generation during training, resume from state files, and a quick LoRA selector on the Generate Song tab.
- Cancel Generation button added (works with isolated subprocess mode).
- On RTX 5090: about 100 minutes for 5000 steps with samples, best config fits in 22.6 GB (also fits RTX 4090/3090).
""",
    ),
    (
        "V1.1 — 15 May 2026 — Sequential Songs Fix",
        """
**Small but important.**

- "Songs" (number of songs to generate sequentially) now correctly generates multiple songs in a loop.
""",
    ),
    (
        "V1.0 — 10 May 2026 — Initial Release",
        """
**The premium ACE-Step 1.5 XL app is born.**

- All three ACEStep XL 1.5 models supported (Turbo, SFT, Base) with fully automatic downloads and VRAM presets for GPUs from 4 GB up.
- Easy Generate Song screen: language, male/female vocal, instrumental, duration, number of songs, optional image → MP4 music video.
- Advanced tab with every model feature: Custom, Remix, Repaint.
- FP8 scaled cache (custom implementation) for VRAM-limited GPUs.
- Library page with daily filtering and full metadata, Results page, custom preset system that remembers your last configuration.
- LoRA folder support, batch folder processing with per-song lyrics + style txt files.
- 1-click installers for Windows, RunPod, Massed Compute and local Linux; everything lives in its own Python venv.
- 3-minute song in about 40 seconds on an RTX 5090.
""",
    ),
]


def create_changelog_page() -> dict[str, Any]:
    """Create the Version History / Changelog tab content."""

    with gr.Column():
        with gr.Row(equal_height=True):
            with gr.Column(scale=5):
                gr.Markdown("## 📜 Version History / Changelog")
            with gr.Column(scale=1):
                toggle_sections_btn = gr.Button(
                    value="Open All Sections",
                    variant="secondary",
                    size="lg",
                    elem_id="toggle-all-changelog-btn",
                )
                sections_state = gr.State(value="closed")
        gr.Markdown(
            """
Complete release history of **ACE-Step 1.5 XL Premium** — newest release first.
Click any version below to expand its full changelog.

**Latest zip file, tutorials and support:** [https://www.patreon.com/posts/157675060](https://www.patreon.com/posts/157675060)
"""
        )

        accordions: list[gr.Accordion] = []
        for index, (title, body) in enumerate(CHANGELOG_ENTRIES):
            with gr.Accordion(title, open=(index == 0)) as section_accordion:
                gr.Markdown(body)
            accordions.append(section_accordion)

        def toggle_all_sections(current_state: str):
            """Open or close every changelog accordion at once."""

            if current_state == "closed":
                new_state = "open"
                new_text = "Close All Sections"
                accordion_states = [gr.Accordion(open=True) for _ in accordions]
            else:
                new_state = "closed"
                new_text = "Open All Sections"
                accordion_states = [gr.Accordion(open=False) for _ in accordions]
            return [new_state, gr.Button(value=new_text)] + accordion_states

        toggle_sections_btn.click(
            toggle_all_sections,
            inputs=[sections_state],
            outputs=[sections_state, toggle_sections_btn] + accordions,
            show_progress="hidden",
            queue=False,
        )

    return {
        "changelog_toggle_btn": toggle_sections_btn,
        "changelog_accordions": accordions,
    }
