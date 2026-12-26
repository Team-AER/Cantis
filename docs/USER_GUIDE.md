# Cantis user guide

Cantis is Team AER's native macOS music studio. The [product page](https://aer.app/cantis/) presents the studio; this guide covers the controls available in the application source.

## iPhone and iPad

Use **Cantis Mobile** on iOS or iPadOS 27. The iPhone uses tabs: Compose, Record, Sounds, Library and Mix. A wide iPad window adds a sidebar, and ⌘1–⌘5 switch between them on a keyboard. Each device keeps its own library and mixes; only your sounds travel, through your own iCloud when you turn that on. Use the system share sheet or Files to move an export between devices.

1. **Try Mix immediately.** Open **Mix → Try the piano recording** or import recordings from Files. Select a lane to trim, move, adjust gain and pan, mute or solo. Split at the playhead, separate stereo channels, or separate tonal and transient material. Open **Mix Check** to audition headroom, mono compatibility or tonal issues and preview a suggested change. Use **Mix options** to reopen saved sessions. Export the stereo mix or write time-aligned track WAVs to a folder.
2. **Install a model to generate.** In **Models** (or from **Set up model** in Compose), choose **Flash** for a description, tags and optional lyrics on supported devices. Read its license and acceptable use policy before agreeing and downloading the 7.72 GB model. Flash works independently and starts new drafts on devices with 8 GB or more RAM and Metal family Apple 7 or later. A saved draft keeps its selected model. Switch under **Compose → Advanced → Music model**. For clips and personal sounds, or on other hardware, download **Detailed**. It needs about 9.5 GB free; Cantis checks the space first and says how much to free up if there isn't enough. The download keeps going while you use other apps or lock the device, shows its progress in bytes, checks every file against the published copy, and installs the model only once everything matches. If it stops, the card says why: tap **Resume** to continue where it left off, or **Cancel** to remove what it fetched. Once Detailed is installed, the optional **Fast** model (about 6.4 GB) can be downloaded the same way; it reuses Detailed's text and audio files. You can still **Import a folder** prepared on a Mac, or copy one into Cantis using Files or Finder and tap **Check installed files**. The simulator supports the editing workflows. Generation needs a physical device. [Pack preparation](../tools/coreai/README.md#iphone-and-ipad)
3. **Compose a take.** Write a brief or choose a starter preset, add style tags and lyrics, and choose 15 or 30 seconds. Advanced offers seed, schedule shift and guidance for SFT. Save your settings as a named preset. SFT uses 60 steps and the GPU-preferred denoiser by default.
4. **Work from audio.** Choose **Reimagine a clip**, **Change part of a clip**, or **Match a clip’s sound**. Select a recording from Files. Reimagining or changing part of a clip makes a take as long as the clip, using up to its first 30 seconds. When the clip has singing, tap **From the clip** beside Lyrics to write down its words, so the new take sings them. Matching uses a bounded reference excerpt. Repaint requires a valid range within the recording. **Reimagine in Compose** starts with the trimmed audio from a Mix lane.
5. **Record an idea.** Open **Record**, hum, sing or play for up to 30 seconds, then trim it, describe what it should become and tap **Reimagine**. The steps are the same as [on the Mac](#record-an-idea).
6. **Render in your sound.** Open **Sounds** to see the personal sounds you made on your Mac (see [Sounds on iPhone and iPad](#sounds-on-iphone-and-ipad)). Choose **Use in Compose** or **Use in Record**, or **Render in one of your sounds** in either brief. The **In your sound** row names the version the chosen model will use, offers **Choose another sound**, and **×** renders without it.
7. **Review and share.** Keep the app foregrounded during generation. Compose shows the current stage and a percentage during measured stages. Tap the activity above the tabs to return to the render, or open **Library** to listen to a finished take or recover an interrupted brief. Search, favorite, play, scrub, share WAV, AAC or Apple Lossless, reuse the brief, or add the audio to a mix. **Recordings** holds personal audio for reference and editing.

**From your Mac.** If the Detailed model is on your Mac, share it instead of preparing a folder: on the Mac choose **Share to iPhone or iPad** from the model's menu in **Settings → Models**, and send it with AirDrop. If it lands in Files instead, tap it there. Cantis opens on the iPhone or iPad, shows **Adding the Detailed model** at the top of the screen, checks every file against the list the Mac sent with it, and installs it as if you had imported the folder. A changed or incomplete file is refused and nothing is installed. Share Fast the same way once Detailed is installed; it uses Detailed's text and audio files. The copy AirDrop hands to Cantis is removed after the import, so the model isn't stored twice.

Flash runs locally with Apple Core AI and uses the existing Flash download. The Detailed pack uses the 2B checkpoint and fixed-duration decoder programs. The app checks its process footprint against a 2.5 GB limit and requests cancellation if the limit is reached. Each take’s folder in Files retains its timing and memory measurements in `metrics.json`. Physical peak can change between checks. Tuning a personal sound, comparing a version with its model, learned instrument separation and Base-only generation are available on the Mac. iPhone and iPad render with versions tuned there. [Mobile product requirements](MOBILE_PRD.md)

## First launch

Use an Apple silicon Mac with macOS 27 or later. Get [Cantis on the Mac App Store](https://apps.apple.com/in/app/cantis/id6764599986?mt=12) or follow the [source-build instructions](DEVELOPMENT.md).

On first launch, the welcome tour opens on a two-minute piano sonata. It stays silent until you press play, press Space or drag on the full-width waveform to hear a passage. When playback is paused, each move sounds a short preview. Space toggles continuous playback. Choose **Try a piano edit** to start a loop at the playhead. Drag the highlighted eight- or sixteen-second region, nudge it with the arrow keys, or use **Listen within loop** to scrub inside it. Choose **Full** to use the entire piece. **Open in editor** saves your choice in a piano mix. You can return to that mix or replay the tour from **Help → Welcome to Cantis…**.

When you want to generate music, choose **Download** on either tour page. The download continues while you edit or after you close the tour. Flash is the default on a new Mac installation. Review the linked Flash license and acceptable use policy, then choose **I agree** to enable its 7.72 GB download. You can skip setup and choose a different model in Settings. Cantis remembers your model choice across updates. If you choose Fast, Detailed or Exploratory, Cantis also downloads that model’s Core AI pack. Allow space for temporary downloads and your tracks. Once setup finishes you can generate offline.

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
| **Flash** (ACE Music v1) | Start with words on Mac or a supported iPhone or iPad. Add tags or lyrics, or leave lyrics blank for an instrumental. | 15 steps by default, with adjustable variation |
| **Fast** (Turbo) | Hear an idea quickly or try several arrangements. | 8 steps with guidance built in |
| **Fast XL** (XL Turbo) | Try a larger version of Fast for words or clips on a Mac with 24 GB of memory or more. | 8 steps with guidance built in |
| **Exploratory** (Base) | Explore different interpretations of an open-ended prompt. Try it with the same brief and seed to compare its character with Detailed. | 60 steps with adjustable prompt guidance |

On Mac, **Settings → General → New takes → Restore treble** is on by default. Cantis checks each new take before encoding it and estimates missing high frequencies up to 20 kHz. A full-range take passes through. A dark arrangement can sound brighter than intended, so switch it off before rendering if you want the generator’s original treble. This does not change takes already in your library.

The Settings window has four panes. **General** holds the music model, the Easy or Advanced studio controls, the export format, memory use and the welcome tour. **Models** starts with a setup card for the selected model: what it does, its download size against the free space on your Mac, the steps that remain, one **Download model** button with its progress, and what already works without a model. Below the card you can download, select, redownload or delete each model and add custom models. For Detailed and Fast, once the model and its Core AI pack are downloaded, the model's menu also offers **Share to iPhone or iPad**: it hands the iPhone or iPad the files it needs (about 9.5 GB for Detailed, 6.4 GB for Fast) through AirDrop or another share destination, so the device doesn't download them again. The first share reads the model once to check it, with progress in the model's row; later shares are ready at once. The files are cloned rather than copied, so sharing takes no extra space on your Mac. **Advanced** holds the generation defaults. Each built-in model has its own weights. Fast, Fast XL, Detailed and Exploratory share the text encoder and audio codec on your Mac.

**Using Fast XL on Mac.** Choose Fast XL in Compose or Settings → Models. Allow about 14.7 GB for a first installation, or 13.2 GB if you have another ACE-Step model. If a download stops, choose Download again to resume it. To use a personal sound, switch to Fast, Detailed or Exploratory.

**Using Flash on Mac.** Select Flash in Compose, choose **Start with words** and download the model if prompted. Its 7.72 GB download works independently of the other models. Cantis checks the files and renders the entire take locally before playback. For clips, recording or a personal sound, choose Fast, Detailed or Exploratory.

The model settings also accept compatible custom Hugging Face repositories. Arbitrary PyTorch checkpoints are not directly loadable: the app expects the native MLX artifact layout described in [architecture](ARCHITECTURE.md).

On Macs with 16 GB or less, **Use less memory** is turned on by default.

## Train a personal sound

A personal sound is your recordings. Each time you tune it, Cantis presses a new version for one model: Fast, Detailed or Exploratory. A sound can be tuned for all three, and Compose uses the version that fits the model you pick.

1. Open **Sounds** (⌘3), choose **Create a sound**, and give it a name. Choose **Add clips…** or drop audio files from Finder. Cantis keeps private copies on this Mac.
2. Select a recording to describe what you hear. Choose **Train** and listen to the passage Cantis will learn. On longer recordings, move the slider to choose a different 12-second passage. **Compare** saves a recording and its description for a listening check. **Skip** keeps it for another session. One training recording is enough to start.
3. Under **Tune for**, choose the model: the studio's current model is chosen for you. If that model isn't on this Mac yet, **Set up the … model** opens its download. Choose **Tune for Fast** (or Detailed, or Exploratory). The default is 40 updates. Advanced mode lets you set 1–1,000 updates, name the version and continue from an earlier one; continuing keeps that version's model. Cantis trains one sound at a time and shows the current update.
4. To leave a run, choose **Pause training** and wait for the paused update count. **Resume training** continues from the saved update on the same model, including after reopening the app. A sound keeps one paused run: tuning it for another model, or choosing **Start fresh…**, asks before replacing it.
5. Every version shows the model it was tuned for. One version is active for each model: the newest one you pressed, or the one you chose with **Make active for …** in its menu. **Use in draft** puts the sound in Compose with that version and switches the studio to its model.
6. Choose **Compare takes…** to render a ten-second passage twice on one model with the same prompt and seed. A sound tuned for several models shows a **Model** choice first. In Easy, switch between **A · Original** and **B**, your sound, to hear both at the same position. Choose **Use in draft** after listening. Comparison and generation need the model's Core AI pack and macOS 27 or later.

In Compose and Record, the sound's card names the version the current model will use. If the sound isn't tuned for that model, the card says so and offers **Tune for …**, which opens the sound in Sounds with that model chosen, and **Use …** for each model it is tuned for. Cantis never renders without your sound or changes the model on its own.

The library keeps the imported recordings, prepared training examples and versions in Cantis Application Support on your Mac. In Advanced, **Show in Finder** reveals a version's file and **Export…** saves a copy you can import into Cantis on another device. To erase a sound and its private training files, open its actions menu and choose **Delete sound…**. Your original recordings and generated tracks stay available.

### Sounds in iCloud

Turn on **Sounds in iCloud** on the Sounds page to keep your sounds on your other Macs, iPhone and iPad. Recordings and versions go to your own private iCloud storage; Cantis has no account and no server. Takes, Library recordings and mixes stay on the device that made them. Sync is off until you turn it on, and you choose on each device. Turning it off keeps every sound on this Mac.

- The card beside your sounds says what is in iCloud, with its size, and whether Cantis is sending, receiving or up to date. Each sound and file shows where it is: in iCloud, sending, receiving, or only on this Mac. A file that is in iCloud and not on this Mac yet offers **Download**.
- A version you press starts for iCloud as soon as it lands on the shelf, and a version tuned on another Mac arrives on the shelf with a short greeting.
- **Keep only on this Mac**, in a sound's actions menu, removes that sound from iCloud and your other devices and keeps it here.
- Deleting a sound, version or recording that is in iCloud removes it from iCloud and your other devices too. The confirmation says so.
- If you aren't signed in to iCloud, the card offers **Open System Settings…**. If iCloud storage is full, files wait on this Mac and the card offers **Manage iCloud storage…**. If another iCloud account signs in, nothing syncs until you choose **Use this account** or turn sync off. Builds of Cantis made without iCloud say so on the card.
- After you use another account, its sounds come to this Mac, and the sounds already here stay on this Mac as the previous account's. They aren't sent to the new account and nothing is deleted from either; they sync with their own account again when it signs back in. Each one's page says so and offers **Add to this iCloud account**.
- If you delete a sound on another device while this Mac has recordings or versions that never reached iCloud, this Mac keeps the sound with that work, only on this Mac. Its page says so and offers **Send to iCloud again**.
- A file over iCloud's size limit stays on this Mac and says so beside it.
- Settings → Storage lists sound recordings and versions on this Mac and how much of your iCloud storage they take.

### Sounds on iPhone and iPad

The **Sounds** tab holds the same sounds as your Mac. Tuning happens in Cantis on a Mac; iPhone and iPad render with the versions it makes.

- **Getting your sounds here.** On first visit, Sounds explains iCloud sync and offers **Keep my sounds in iCloud**. Sync is off until you turn it on, and you choose on each device; the **iCloud** menu on the Sounds page turns it off again. Without sync, **Import a sound file…** brings in a version you exported from the Mac with **Export…** (a `.safetensors` file).
- **The shelf.** Each sound shows how many recordings it has, the models it is tuned for and where it is: on this iPhone, getting a version, in iCloud (tap the cloud to download), sending, or waiting. iPhone and iPad download each sound's active versions and fetch the rest when you ask. When a version arrives from your Mac, the shelf greets it once with **Use it in Compose**. The line under the shelf says how many sounds are on this device and how much space they use.
- **A sound's page.** Versions list their model, note, date, updates and recordings. Tap a version to **Make active for …** its model (on all your devices), download it or remove it from this device. Recordings play in place, downloading first if they're only in iCloud; their menu offers **Use as reference in Compose** and **Add to Mix**. The **···** menu renames the sound, imports a version, keeps it only on this device or in iCloud, removes its files from this device, or **Delete everywhere…**, which removes it from this device, iCloud and your other devices after a confirmation that says so.
- **When a sound can't render.** If the sound isn't tuned for the chosen model, the row offers the model it is tuned for when that model is installed, and otherwise says to tune it in Cantis on a Mac. If the version isn't on this device yet, the row offers **Download** and shows its progress. Cantis never renders without your sound or switches models on its own.
- **When iCloud gets in the way.** Not signed in offers **Open Settings**. Full iCloud storage keeps files on this device and also offers **Open Settings**, to free up or add iCloud storage. If another iCloud account signs in, nothing is sent until you choose **Sync with this account** or turn sync off. Nothing is deleted from either account: sounds from the previous account stay on this device, marked as such, and sync with it again when it signs back in; **Add to This iCloud Account** on a sound’s page lets one sync with the account signed in now. A sound deleted on another device while this one had recordings or versions that never reached iCloud stays here with that work and says so; **Sync It Again** brings it back to your other devices. A build of Cantis made without iCloud says so and offers **Import a sound file…**.
- **Storage.** The storage panel at the foot of **Models** lists sound recordings and versions on this device, and **Remove … of sounds** frees that space while keeping every sound in iCloud.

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
