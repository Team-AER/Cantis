# Cantis mobile storyboard

## iPhone

![iPhone simulator screens showing Compose, an active render, browsing, playback, the track inspector and a saved brief after a failed take](mobile-storyboard/session/iphone-storyboard.jpg)

1. **Write.** Start with a brief or tap a printed jacket. Neon Drive fills the field and selects 30 seconds. All presets opens the full browser. The tab bar holds Compose, Library and Mix. The model status beside *Compose studio.* opens Models, and a missing model sends the musician to setup with the draft saved. Once the masthead scrolls away a compact title replaces it under the status bar. With Style & lyrics or Advanced open, a dock above the tabs keeps the length, model and Generate in reach.
2. **Render.** The pressing sits above the brief. Its length, current stage, measured percentage and Cancel stay together. The activity above the tabs returns to the take.
3. **Browse.** Takes appear as a two-column sleeve collection. An empty Library offers Open Compose. Recordings can be imported from Files and used as references.
4. **Listen.** The chosen sleeve opens into the player above the recorded waveform. Drag the pink cursor to seek. Back returns to the collection.
5. **Edit.** Add a take or recording to Mix. Select a waveform to open gain and pan below the timeline. The short inspector keeps up to three shorter lanes and their shared playhead in view.

## iPad

![iPad simulator screens showing the writing desk, render progress beside the record, browsing, listening, a two-track timeline and the mixer](mobile-storyboard/session/ipad-storyboard.jpg)

1. **Write.** Keep the brief and length controls on the left. The right column offers the three starter jackets as full prints when the window is tall enough, and as rows otherwise. Models stays at the foot of the sidebar. The toggle at the top of the sidebar, or ⌘\, folds it to icons, and it folds by itself for Mix in windows narrower than 1100 pt. With a keyboard, ⌘1–⌘3 switch destinations, Space plays or pauses, ⌘↩ runs the Compose action and ⌘, opens Models.
2. **Render.** The pressing and brief sit side by side. While browsing, the activity sits below the collection. A finished take opens in the listening pane.
3. **Audition.** The collection and player share the landscape window. At a narrower width the selected take opens in its own player. A paused take stays at the same position through both rotations.
4. **Arrange.** The waveform lanes occupy the left of the wide editor and the selected track controls occupy the right. In an empty mix, the Files import and the bundled piano recording provide two ways to make the first lane.
5. **Mix.** Switch to Mixer to see the gain, pan, mute and solo controls together. Each channel retains its waveform and the transport keeps its position.

## Motion and capture conditions

The title sleeve settles on entry. Phone takes use the native zoom transition. On a wide iPad the selected print moves from the collection into the listening pane over 280 ms. The compact track inspector opens over 160 ms. Reduce Motion uses standard phone navigation and updates the wide selection and inspector in place. Choosing a preset cross-fades the brief over 240 ms with a selection haptic; Reduce Motion swaps it at once. Starting a render, a finished take and a validation error each have their own haptic.

The build 7 frames above come from the iPhone 17 and iPad Air 11-inch (M4) simulators on OS 27.2. A simulator fixture supplies model readiness and render events. The player and editor use sample audio. The on-device renderer uses 60 SFT steps for 15- and 30-second takes.

Generate, setup and import use cobalt capsules. Secondary actions use charcoal capsules, icon transport controls are circular, and the length, library and editor selectors use a shared capsule track. The printed sleeves retain their square shape. Runtime memory samples, step counts and decoder frames stay in the saved report.

<details>
<summary>Original concept boards, timing notes and desktop references</summary>

A musician writes a 15-second felt-piano brief, listens to the take and places it over a room recording. These ten proposed iPhone and iPad screens follow that session. The Mac and build 4 captures at the end are the visual references. Track names, waveforms and progress in the concepts are illustrative.

## Write, render and listen on iPhone

![Three proposed iPhone screens showing a felt-piano brief, the Library at sampling step 24 of 60, and the finished take paused at six seconds](mobile-storyboard/concept/iphone-session.png)

1. **Write.** Open Compose. The engraved sleeve sits beside *Compose studio.* The brief, 15s/30s choice and Generate share one region. Presets opens starter and saved briefs. Style & lyrics and Advanced expand in place. If the Detailed model is missing, the action opens Models and keeps the draft.
2. **Render.** Tap Generate, then browse Library. A single activity strip follows the render above the tabs. It names the stage and shows a percentage when the renderer reports progress. Tapping it returns to the brief, progress and Cancel. At completion the strip offers the finished take. An interruption leaves a readable record and a way to reuse the brief.
3. **Listen.** Open *Felt piano*. The sleeve, title and waveform identify the take. Drag the pink playhead or use the accessible scrubber. Add to Mix, Reuse brief and Export audio act on this recording. The star and original brief remain available in take details. Browsing during generation and playback after completion are distinct states.

## Work from audio, recordings and models

![Three proposed phone screens showing a selected four-second repaint range, a personal recording selected as a reference, and the prepared SFT folder import](mobile-storyboard/concept/iphone-audio-recordings-models.png)

- **Compose, from audio.** Choose Change part of a clip. The masthead reads *Audio studio.* Take the source from Library or Files. Each mode family keeps its own brief, so the music brief does not reappear under Describe the change, and only one next step shows at a time: the recording first, then the model. Shade 0:04 to 0:08 on the source waveform and give both endpoints an editable value. Redraw uses the selected range. Reimagine a clip and Match a clip’s sound use the same layout with their respective source and reference selectors.
- **Library.** Under *Track library.*, switch from Takes to Recordings. Import Room tone.wav from Files. Use as reference takes the recording into Compose, while Add to Mix makes a lane. In an empty collection, keep the import action under the same title. A search with zero matches offers Clear search.
- **Models.** Under *Studio models.*, show the Detailed model (SFT) first, with the supported 15s/30s lengths and its approximate 9.5 GB disk requirement. Import, validation, cancellation and retry stay in that row. The optional Fast model (Turbo) comes after it. Playback and editing remain accessible during initial setup.

## Compose and audition on iPad

![Proposed iPad Compose with the same brief, two mobile lengths and the three Mac preset jackets below the editor](mobile-storyboard/concept/ipad-compose.png)

Give the wide Compose view the Mac’s writing space. The prompt stays together with its length and Generate controls. The additional width brings the preset shelf into view. The same shelf lives behind Presets on iPhone.

![Proposed iPad Library with the collection, selected take and waveform player visible together](mobile-storyboard/concept/ipad-library.png)

In a wide window the sidebar, collection and player can coexist. Selecting a take updates the player in place. Press Play to audition. In a narrow window the selection opens a detail page. Returning restores search, selected take and scroll position. The example can be followed independently on each device. To move audio across devices, use Export and Files.

## Edit the same take at two widths

![Proposed iPad editor showing two aligned waveforms, a shared playhead and the selected piano lane’s gain and pan](mobile-storyboard/concept/ipad-editor.png)

**iPad.** Open Mix, whose masthead reads *Mix editor.*, and add the piano take and room recording. Keep both lanes on one time ruler. The selected lane’s gain and pan sit below them. Trim & position, Split at playhead and Reimagine stay adjacent to the lane they affect. Mix Check offers a preview, Apply and Undo. Export offers a stereo mix or aligned tracks.

![Proposed compact editor with the same two lanes visible above the selected track’s lower sheet](mobile-storyboard/concept/iphone-editor.png)

**iPhone or narrow iPad.** Put the lane name above its waveform. Selecting a lane opens the inspector at a short sheet height, leaving up to three tracks and the playhead visible. Expand it for detailed trimming and separation. Dismiss it to return to the same selection and time. At large text sizes, allow the inspector to fill the screen and put Done first.

## Color, type and spacing

| Element | Desktop value | Mobile use |
| --- | --- | --- |
| Backdrop and panel | `#08080A`, `#0C0C10` | A continuous studio surface. Reserve the second tone for an input, player or inspector. |
| Cobalt | `#1F5CFF` | Sleeve ink and the primary action. Use a quieter tint behind the selected destination. |
| Ink blue | `#6B95FF` | Focus outline, links and the selected lane. |
| Pink | `#FF5B9C` | Record label, playback cursor and selected printed details. |
| Rules and text | White at 14% for rules, adaptive primary and secondary text | Separate regions with a hairline. Use solid text, a symbol or an outline to convey selection and status. |

Set page titles in bold SF Pro with the page’s own name (Compose, Library, Mix, Models): the system large title, 34 pt on compact and 40 pt at regular width. Use SF Pro and the standard text styles everywhere else; no serif or italic display type on labels. Body text starts at 17 pt on iPhone. Use a 20 pt compact gutter and 28 pt on iPad. Give related controls an 8 pt gap, use 16 pt within a section and 24–32 pt between tasks. Keep touch targets at least 44 × 44 pt. Let text wrap and reduce or omit decorative art before shortening a label. Keep the studio dark in either system appearance. Use native Files, keyboard and share sheets.

## Motion

![Three keyframes of the engraved sleeve with the record tucked at zero milliseconds, emerging at 240 and settled at 800](mobile-storyboard/concept/sleeve-motion.png)

| Trigger | Motion | Reduce Motion |
| --- | --- | --- |
| Enter Compose for the first time in a session | Over 800 ms the record slips out to the right. At 240 ms its label begins to show. The jacket settles at about six degrees. Only the artwork moves. | Show the settled print immediately. |
| Open a take | Carry its sleeve into the player over 280 ms. Keep the title and transport in a fixed reading order. Back returns to its row. | Open in place with focus on the take title. |
| Receive a render event | Keep the phase label stationary. Ease the fill to each reported value over 180 ms. Indeterminate phases show their names. Completion waits for the musician to open the result. | Update the label and fill immediately. Announce phase changes and completion. |
| Scrub or trim | The cursor or handle follows the finger directly. The waveform stays anchored. Selecting a lane changes the outline immediately and reveals its inspector over 160 ms. | Keep direct manipulation and show the inspector immediately. |

The decorative sleeve comes to rest. Playback position follows audio time. When the app is inactive, decorative animation stops.

## Design review plan

1. Compare Mac, phone and iPad Compose at reading size. Check the title baseline, the sleeve crop and whether the brief and Generate are visible together.
2. Walk the 15s and 30s paths through completion, cancellation and a missing pack. Check the selected clip length, stage, percentage and recovery actions. Verify profiling data in the saved report.
3. Narrow the iPad window during a paused take and a selected mix lane. Preserve selection and time. Repeat with the keyboard, accessibility text sizes, VoiceOver and Reduce Motion. Returning from Files or sharing should restore the draft.

## Reference captures

The Mac screenshot shows the original Music studio, engraved jacket and preset prints. The two build 4 captures show the layout from the running app on OS 27.2 simulators.

![Cantis Music studio on Mac, used as the visual reference](mobile-storyboard/concept/mac-studio-reference.jpg)

[Build 4 iPhone Compose capture](mobile-storyboard/iphone-compose.png) · [Build 4 iPad Mix capture](mobile-storyboard/ipad-mix.png)

Desktop sources for the palette, display type, sleeve prints and animation timings are [StudioArtwork](../Cantis/Components/StudioArtwork.swift), [StudioPressing](../Cantis/Components/StudioPressing.swift), [RecordSleeve](../Cantis/Components/RecordSleeve.swift), [WorkspaceProgressPill](../Cantis/Components/WorkspaceProgressPill.swift), [WorkspaceActivityHost](../Cantis/Components/WorkspaceActivityHost.swift) and [MusicEditorView](../Cantis/Editor/Workspace/MusicEditorView.swift). The [mobile PRD](MOBILE_PRD.md) covers supported workflows and model limits.

</details>
