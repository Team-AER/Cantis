# Cantis user guide

Cantis is Team AER's native macOS music studio. The [product page](https://aer.app/cantis/) presents the studio; this guide covers the controls available in the application source.

## iPhone and iPad

Use **Cantis Mobile** on iOS or iPadOS 27. The iPhone uses tabs. A wide iPad window adds a sidebar. Each device keeps its own library and mixes. Use the system share sheet or Files to move an export between devices.

1. **Try Mix immediately.** Open **Mix → Try the piano recording** or import recordings from Files. Select a lane to trim, move, adjust gain and pan, mute or solo. Split at the playhead, separate stereo channels, or separate tonal and transient material. Open **Mix Check** to audition headroom, mono compatibility or tonal issues and preview a suggested change. Use **Mix options** to reopen saved sessions. Export the stereo mix or write time-aligned track WAVs to a folder.
2. **Install a model to generate.** In **Models**, select the prepared SFT folder, or copy it into Cantis using Files or Finder and tap **Check installed files**. Prepare about 9.5 GB of storage for SFT. An optional Turbo add-on takes about 6.4 GB. The simulator supports the editing workflows. Generation needs a physical device. [Pack preparation](../tools/coreai/README.md#iphone-and-ipad)
3. **Compose a take.** Write a brief or choose a starter preset, add style tags and lyrics, and choose 15 or 30 seconds. Advanced offers seed, schedule shift and guidance for SFT. Save your settings as a named preset. SFT uses 60 steps and the GPU-preferred denoiser by default.
4. **Work from audio.** Choose **Reimagine a clip**, **Change part of a clip**, or **Match a clip’s sound**. Select a recording from Files. Reimagining or changing part of a clip makes a take as long as the clip, using up to its first 30 seconds. When the clip has singing, tap **From the clip** beside Lyrics to write down its words, so the new take sings them. Matching uses a bounded reference excerpt. Repaint requires a valid range within the recording. **Reimagine in Compose** starts with the trimmed audio from a Mix lane.
5. **Record an idea.** Open **Record**, hum, sing or play for up to 30 seconds, then trim it, describe what it should become and tap **Reimagine**. The steps are the same as [on the Mac](#record-an-idea).
6. **Review and share.** Keep the app foregrounded during generation. Compose shows the current stage and a percentage during measured stages. Tap the activity above the tabs to return to the render, or open **Library** to listen to a finished take or recover an interrupted brief. Search, favorite, play, scrub, share WAV, AAC or Apple Lossless, reuse the brief, or add the audio to a mix. **Recordings** holds personal audio for reference and editing.

The mobile pack uses the 2B checkpoint and fixed-duration decoder programs. The app checks its process footprint against a 2.5 GB limit and requests cancellation if the limit is reached. Each take’s folder in Files retains its timing and memory measurements in `metrics.json`. Physical peak can change between checks. Personal adapter training, learned instrument separation and Base-only generation are available on the Mac. [Mobile product requirements](MOBILE_PRD.md)

## First launch

Use an Apple Silicon Mac with macOS 26 or later for playback and editing. Music generation requires macOS 27 or later with Core AI. Get [Cantis on the Mac App Store](https://apps.apple.com/in/app/cantis/id6764599986?mt=12) or follow the [source-build instructions](DEVELOPMENT.md).

On first launch, the welcome tour opens on a two-minute piano sonata. It stays silent until you press play, press Space or drag on the full-width waveform to hear a passage. When playback is paused, each move sounds a short preview. Space toggles continuous playback. Choose **Try a piano edit** to start a loop at the playhead. Drag the highlighted eight- or sixteen-second region, nudge it with the arrow keys, or use **Listen within loop** to scrub inside it. Choose **Full** to use the entire piece. **Open in editor** saves your choice in a piano mix. You can return to that mix or replay the tour from **Help → Welcome to Cantis…**.

When you want to generate music, choose **Download** on either tour page. The download continues while you edit or after you close the tour. SFT is the starting model. A first installation needs about 6.32 GB of weights, including the shared audio and text files. If another built-in model is already installed, SFT adds about 4.79 GB. The download includes the model's Core AI pack, which lets Cantis make music. If a model is already installed without its pack, choose **Download Core AI pack**. Allow space for the pack, temporary downloads and your tracks. Once setup finishes you can generate offline.

The toolbar opens **Compose** (⌘1), **Record** (⌘2), **Sounds** (⌘3), **Library** (⌘4) and **Mix** (⌘5). Hover a tab for its name and shortcut; in a narrow window the tabs show icons only, and the player docks as a strip below the page instead of beside it. Player (⌥⌘P) and Settings (⌘,) sit at the trailing end of the toolbar. Settings opens in its own window. **Compose** holds the brief, the starting-point menu and any source clip. Until a music model is installed its main action reads **Download model** with the download size; afterward it reads **Generate**, which changes to **Cancel** during generation.

## Create a track

1. Open **Compose**. Easy opens with **Start with words** and an empty brief. Describe what you want to hear, or choose a jacket under **Start with a preset** to fill the draft with a small instrumental sketch: a piano sonata, a short jingle, a guitar strum or a soft drum groove. Grow it from there with styles, instruments, lyrics and length. An empty **Library** or **Sounds** page offers three of the same jackets; choosing one opens Compose with its brief. You can edit the prompt, style, lyrics and length afterward.
2. Pick a length. Add style tags or open **Add lyrics** for vocals.
3. Choose **Generate** below the brief or press **⌘G**. The player opens when your track is ready.
4. Choose **Advanced** to open the sampling controls below the brief: **Steps**, **Schedule shift** and **Seed**, each with a one-line explanation. SFT and Base also expose **Guidance**, how closely to follow the brief. Switching between Easy and Advanced keeps your draft and remembers your preferred interface for next time.

Model results vary; compare settings with a fixed seed when exploring a control.

## Record an idea

Open **Record** (⌘2) to turn something you hum, sing or play into a finished track without leaving the page.

1. **Record.** Choose a microphone, watch the level, and press the record button. A recording runs for up to 2 minutes on the Mac and 30 seconds on iPhone and iPad, and needs at least 5 seconds. Press the button again to stop. Each recording is kept in Library's recordings straight away.
2. **Review.** Play it back and drag the ends of the waveform to keep only the part you want. The take will be as long as the part you keep.
3. **Describe the new sound.** Write what the recording should become and pick styles. **Follow the recording** decides how much of your melody and rhythm survives: **Closely** keeps them throughout, **Somewhat** and **Loosely** let the model move away from them sooner. If you sang words, **From the recording** writes them into the lyrics.
4. **Reimagine.** The take renders on the same page. Switch between **Recording** and **Take** to compare them at the same place, then try another, add it to a mix or export it. Takes are kept in Library with the recording they came from.

Cantis asks for the microphone the first time you open Record. The microphone is on only while the Record page shows its level or is recording. Recording works before a music model is installed; Reimagine needs one.

## Work with existing audio

| Mode | Input | Purpose |
| --- | --- | --- |
| Start with words (Text → Music) | Prompt, optional lyrics/tags | Generate from text |
| Reimagine a clip (Cover) | Source audio, optional reference clip | Condition a new track on existing audio |
| Change part of a clip (Repaint) | Source audio and a selected time range | Regenerate a region using the repaint mask |
| Match a clip’s sound (Extract) | Reference audio | Generate using the extract conditioning path |

Choose the mode from the starting-point menu on **Compose**, then import or drag an audio file into the audio controls and supply the inputs required by the selected mode. Imported files are read on-device. **Text → Music (LM hints)** is reserved and currently unimplemented.

A reimagined clip keeps its melody and phrasing, but its words come only from the lyrics. When the clip has singing, choose **From the clip** under the lyrics to write down what is sung, using on-device speech recognition. If the instrument separation model is already installed from Mix, the vocals are separated first for a cleaner transcription. Cantis never downloads that model for this step.

## Edit and mix music

Open **Mix** (⌘5). Choose **Add audio…**, drop recordings onto the editor, or choose **Open With → Cantis** in Finder. Mono and stereo files each start as one track. Files with more than two channels open as one track per channel in file order. To work on a previous Cantis generation, choose **Add to mix** in its player or Library context menu.

- Choose **Generate a track…** to add a new recording to the mix. Choose **Reimagine…** on a selected track to use its trimmed audio as the source. The new take starts at the same timeline position as the original. Solo a take to compare them.
- Drag a waveform to move it, or select it and choose **Trim & position…** to set the source boundaries and its start in the mix. To cut inside a recording, move the playhead to the cut and choose **Split at playhead** in the track actions menu. Edits can be undone. **Your mixes** reopens saved sessions.
- Choose **Separate…** to split a stereo track into its original left and right channels, divide a recording into tonal and transient sounds, or estimate vocals, drums, bass and other instruments. Instrument separation uses a local HTDemucs Core AI model on macOS 27+. If the model is missing, the editor offers a one-time 168 MB download. Dense mixes can leave audible spill between estimated instruments.
- Press **Play** and open **Mixer** to hear changes to track level, pan, mute, and solo. **Export stereo mix…** writes a 48 kHz, 24-bit WAV with the current mix settings. **Export individual tracks…** writes one 48 kHz floating-point WAV per lane with its original channel count. Every file starts at timeline zero, includes its trim and timeline position, and uses its level before the mixer controls.

## Models and memory

Choose a music model in **Settings → General**. Cantis remembers your choice. The technical name, step count and source of each model are under **Model details** in its sheet.

| Model (technical name) | When to choose it | Default sampling |
| --- | --- | --- |
| **Detailed** (SFT) | Start here for a finished track. It spends more time on musical detail and following your description. | 60 steps with adjustable prompt guidance |
| **Fast** (Turbo) | Hear an idea quickly, try several arrangements, or generate with a trained personal sound. | 8 steps with guidance built in |
| **Exploratory** (Base) | Explore different interpretations of an open-ended prompt. Try it with the same brief and seed to compare its character with Detailed. | 60 steps with adjustable prompt guidance |

The Settings window has three panes. **General** holds the music model, the Easy or Advanced studio controls, the export format, memory use and the welcome tour. **Models** starts with a setup card for the selected model: what it does, its download size against the free space on your Mac, the steps that remain, one **Download model** button with its progress, and what already works without a model. Below the card you can download, select, redownload or delete each model and add custom models. **Advanced** holds the generation defaults. Each built-in model has its own weights. All three reuse one copy of the text encoder and audio codec on your Mac.

The model settings also accept compatible custom Hugging Face repositories. Arbitrary PyTorch checkpoints are not directly loadable: the app expects the native MLX artifact layout described in [architecture](ARCHITECTURE.md). XL conversion exists as developer tooling but XL is not currently selectable in the standard model list.

On Macs with 16 GB or less, **Use less memory** is turned on by default.

## Train a personal sound

1. Open **Sounds** (⌘3), choose **Create a sound**, and give it a name. Choose **Add clips…** or drop audio files from Finder. Cantis keeps private copies on this Mac.
2. Select a recording to describe what you hear. Choose **Train** and listen to the passage Cantis will learn. On longer recordings, move the slider to choose a different 12-second passage. **Compare** saves a recording and its description for a listening check. **Skip** keeps it for another session. One training recording is enough to start.
3. Install the Turbo weights, then choose **Train sound**. The default is 40 updates. Advanced mode lets you set 1–1,000 updates. Cantis trains one sound at a time and shows the current update.
4. To leave a run, choose **Pause training** and wait for the paused update count. **Resume training** continues from the saved update, including after reopening the app. If the training recordings, captions, or model changed, use **Start fresh run**. A previously trained sound remains available until its replacement finishes.
5. Choose **Compare takes…** to render a ten-second passage twice with the same prompt and seed. In Easy, switch between **A · Original** and **B**, your sound, to hear both at the same position. Choose **Use in draft** after listening. An existing draft keeps its prompt, and an empty draft starts with the comparison description. Comparison and generation require a compatible Turbo Core AI pack and macOS 27 or later.

The library keeps the imported recordings, prepared training examples, and trained adapter in Cantis Application Support on your Mac. **Show adapter in Finder** reveals the saved adapter file. To erase a sound and its private training files, open its actions menu and choose **Delete sound…**. Your original recordings and generated tracks stay available.

## Library, playback, and export

Browse or search the **Library**, favorite tracks, and reuse saved presets. The player displays a waveform and live FFT spectrum. Export to WAV, AAC, or ALAC; AAC and ALAC use `.m4a`. WAV export copies the generated WAV and preserves its source sample rate. MP3 and FLAC are not offered as supported export formats.

You can switch screens while listening to a track or mix. Use the compact player at the top to pause or resume, or click its title to return to the full player at the same position. Audio exports and stem separation also continue while you browse. Click their progress indicator to return to the job.

Prompts, presets, generated audio, and model files stay on your Mac. Terminal builds store model files and audio under `~/Library/Application Support/Cantis/`; sandboxed app builds use Application Support inside their macOS container. Settings → Models shows the actual model directory. Exported files go to the location you choose.

## Troubleshooting

- **Download fails:** check the built-in Cantis log window, internet access, and free space, then retry. Completed files are skipped on subsequent attempts; a partially downloaded file may restart.
- **Model files cannot be found:** check the directory shown in model settings. Use the model’s download action to restore missing shared files.
- **Generation runs out of memory:** enable low-memory mode, close other memory-heavy apps, and reduce track duration.
- **Need help:** use [support](../SUPPORT.md) and include macOS version, chip, memory, model, settings, and reproduction steps. Review logs and screenshots before sharing personal prompts or file paths.

See [development](DEVELOPMENT.md) for build/toolchain errors and [privacy](../PRIVACY.md) for data-handling details.
