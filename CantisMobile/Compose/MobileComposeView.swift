import SwiftUI
import UniformTypeIdentifiers

struct MobileComposeView: View {
    @Bindable var studio: MobileStudio
    let waveforms: MobileComposeWaveforms
    let openModels: () -> Void

    @Environment(\.horizontalSizeClass) private var width
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @FocusState private var editing: Field?
    @State private var styleExpanded = false
    @State private var advanced = false
    @State private var showingPresets = false
    @State private var namingPreset = false
    @State private var saveAfterPresets = false
    @State private var presetName = ""
    @State private var choosingAudio = false
    @State private var audioSlot: MobileComposeAudioSlot = .source
    @State private var showCoverReference = false

    private enum Field: Hashable { case prompt, tags, lyrics, seed, start, end }
    private var compact: Bool { width != .regular }
    private var isAudio: Bool { studio.draft.mode != .text2music }
    private var rendering: Bool { studio.active != nil }

    var body: some View {
        GeometryReader { geometry in
            ScrollViewReader { scroll in
                ScrollView {
                    VStack(alignment: .leading, spacing: compact ? 22 : 26) {
                        if let run = studio.active {
                            renderStatus(run, viewport: geometry.size)
                                .id(run.id)
                        } else {
                            introduction
                            rule
                            if !compact && geometry.size.width >= 686 && !typeSize.isAccessibilitySize {
                                HStack(alignment: .top, spacing: 30) {
                                    VStack(alignment: .leading, spacing: 28) {
                                        writingDesk
                                        disclosureControls.disabled(rendering)
                                    }
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    if !studio.starterPresets.isEmpty {
                                        presetShelf(sidebar: true)
                                            .frame(width: min(geometry.size.width * 0.33, 340))
                                    }
                                }
                            } else {
                                writingDesk
                                if !studio.starterPresets.isEmpty { presetShelf(sidebar: false) }
                                disclosureControls.disabled(rendering)
                            }
                        }
                    }
                    .padding(.top, compact ? 18 : 24)
                    .padding(.bottom, 32)
                    .padding(.horizontal, compact ? 20 : 28)
                    .frame(maxWidth: 1080)
                    .frame(maxWidth: .infinity, alignment: .top)
                }
                .scrollDismissesKeyboard(.interactively)
                .onAppear {
                    if let id = studio.active?.id { scroll.scrollTo(id, anchor: .top) }
                }
                .onChange(of: studio.active?.id) { _, id in
                    if let id { scroll.scrollTo(id, anchor: .top) }
                }
            }
        }
        .background(StudioPalette.backdrop)
        .onDisappear { editing = nil }
        .navigationTitle("Compose")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar(.hidden, for: .navigationBar)
        .safeAreaInset(edge: .bottom, alignment: .trailing, spacing: 0) {
            if editing != nil {
                Button("Done") { editing = nil }
                    .buttonStyle(MobileStudioButtonStyle(.secondary))
                    .padding(.horizontal, compact ? 20 : 28)
                    .background(StudioPalette.backdrop, in: Capsule())
            }
        }
        .ignoresSafeArea(.keyboard, edges: editing == nil ? .bottom : [])
        .fileImporter(isPresented: $choosingAudio, allowedContentTypes: [.audio]) { result in
            switch result {
            case .success(let url):
                let slot = audioSlot
                Task { await studio.importAudio(url, into: slot) }
            case .failure(let error) where error is CancellationError:
                break
            case .failure(let error as CocoaError) where error.code == .userCancelled:
                break
            case .failure(let error):
                studio.message = error.localizedDescription
            }
        }
        .sheet(isPresented: $showingPresets, onDismiss: {
            if saveAfterPresets {
                saveAfterPresets = false
                namingPreset = true
            }
        }) { presetPicker }
        .alert("Save preset", isPresented: $namingPreset) {
            TextField("Preset name", text: $presetName)
            Button("Save") { studio.savePreset(named: presetName) }
                .disabled(presetName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            Button("Cancel", role: .cancel) {}
        }
    }

    private var introduction: some View {
        MobileStudioHeader(lead: isAudio ? "Audio" : "Music", accent: "studio.") {
            if isAudio || studio.starterPresets.isEmpty {
                presetBrowser
            }
        } artwork: {
            if isAudio {
                StudioInstrument(page: .audio, animatesEntrance: false)
            } else {
                StudioPressing(mode: studio.draft.mode, tags: studio.draft.tags, expanded: advanced)
            }
        }
    }

    private var presetBrowser: some View {
        Button {
            editing = nil
            showingPresets = true
        } label: {
            HStack(spacing: 4) {
                Text("All presets")
                Image(systemName: "chevron.right").font(.caption2.weight(.semibold))
            }
            .font(.subheadline.weight(.medium))
            .frame(minHeight: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .foregroundStyle(StudioPalette.ink)
        .accessibilityLabel("Choose a preset")
        .disabled(rendering)
    }

    @ViewBuilder private var writingDesk: some View {
        if isAudio { audioEditor } else { musicEditor }
        validation
    }

    private var musicEditor: some View {
        VStack(alignment: .leading, spacing: 14) {
            promptField
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 12) {
                    durationGroup
                    Spacer(minLength: 0)
                    primaryAction
                }
                VStack(alignment: .leading, spacing: 12) {
                    durationGroup
                    primaryAction
                }
            }
        }
        .disabled(rendering)
    }

    private var audioEditor: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 12) {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) {
                        modePicker.fixedSize(horizontal: true, vertical: false)
                        Spacer(minLength: 0)
                        durationGroup
                    }
                    VStack(alignment: .leading, spacing: 8) {
                        modePicker
                        durationGroup
                    }
                }
                let mode = studio.draft.mode
                let slot: MobileComposeAudioSlot = mode.requiresReferAudio ? .reference : .source
                let label = mode.requiresReferAudio ? "reference" : "source"
                recording(studio.draft.selectedAudio, slot: slot, name: label, supportsRange: mode == .repaint)
                if mode == .cover {
                    if studio.draft.coverReference != nil || showCoverReference {
                        rule
                        Text("Reference recording (optional)").font(.headline)
                        recording(studio.draft.coverReference, slot: .coverReference, name: "reference", supportsRange: false)
                    } else {
                        Button("Add reference recording", systemImage: "plus") { showCoverReference = true }
                            .font(.subheadline)
                            .frame(minHeight: 44, alignment: .leading)
                            .tint(StudioPalette.ink)
                    }
                }
                if studio.importingAudio { ProgressView("Importing recording") }
            }
            .padding(14)
            .background(StudioPalette.panel, in: .rect(cornerRadius: 14))
            .overlay {
                RoundedRectangle(cornerRadius: 14).strokeBorder(StudioPalette.rule)
                    .allowsHitTesting(false)
            }
            promptField
            primaryAction
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .disabled(rendering)
    }

    private var modePicker: some View {
        Menu {
            ForEach(GenerationMode.studioModes) { mode in
                Button {
                    editing = nil
                    studio.draft.mode = mode
                } label: {
                    if mode == studio.draft.mode {
                        Label(mode.taskName, systemImage: "checkmark")
                    } else {
                        Text(mode.taskName)
                    }
                }
            }
        } label: {
            HStack(spacing: 8) {
                Text(studio.draft.mode.taskName)
                    .fixedSize(horizontal: false, vertical: true)
                Image(systemName: "chevron.down")
                    .font(.caption.weight(.semibold))
            }
            .font(.subheadline.weight(.medium))
            .foregroundStyle(.primary)
            .padding(.horizontal, 12)
            .frame(minHeight: 44)
            .background(.white.opacity(0.08), in: Capsule())
        }
        .accessibilityLabel("Music task")
        .accessibilityValue(studio.draft.mode.taskName)
    }

    private var promptField: some View {
        let label = isAudio ? "Describe the change" : "Describe your music"
        let paper = Color(red: 0.115, green: 0.109, blue: 0.117)
        let ink = Color(red: 0.95, green: 0.93, blue: 0.89)
        return VStack(alignment: .leading, spacing: 0) {
            ViewThatFits(in: .horizontal) {
                HStack {
                    Text(label).fixedSize().accessibilityHidden(true)
                    Spacer(minLength: 4)
                    if !isAudio { modePicker.fixedSize() }
                }
                VStack(alignment: .leading) {
                    Text(label).accessibilityHidden(true)
                    if !isAudio { modePicker }
                }
            }
            .font(.subheadline.weight(.semibold))
            .padding(.vertical, 3)
            Divider().overlay(ink.opacity(0.25))
            TextField(label, text: $studio.draft.prompt,
                      prompt: Text(isAudio ? "Bring the drums forward" : "Felt piano and brushed drums").foregroundStyle(ink.opacity(0.6)),
                      axis: .vertical)
                .font(.system(compact ? .title3 : .title, design: .serif).italic())
                .lineLimit(2...8)
                .focused($editing, equals: .prompt)
                .accessibilityLabel(label)
                .accessibilityIdentifier("composeBrief")
                .frame(maxWidth: .infinity, minHeight: isAudio ? 80 : (compact ? 92 : 165), alignment: .topLeading)
                .padding(.top, 13)
                .padding(.bottom, 14)
                .contentShape(Rectangle())
                .onTapGesture { editing = .prompt }
        }
        .padding(.horizontal, compact ? 16 : 21)
        .foregroundStyle(ink)
        .tint(StudioPalette.cobalt)
        .environment(\.colorScheme, .dark)
        .background(paper, in: .rect(cornerRadius: 6))
        .overlay {
            RoundedRectangle(cornerRadius: 6)
                .strokeBorder(editing == .prompt ? StudioPalette.ink : ink.opacity(0.25), lineWidth: editing == .prompt ? 2 : 0.75)
                .allowsHitTesting(false)
        }
    }

    private var durationGroup: some View {
        HStack(spacing: 9) {
            if !compact && !typeSize.isAccessibilitySize {
                Label("Length", systemImage: "clock")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
            }
            MobileStudioSegments {
                ForEach(MobilePreset.allCases) { preset in
                    let selected = preset == studio.draft.duration
                    Button {
                        studio.draft.duration = preset
                    } label: {
                        Text("\(preset.rawValue)s")
                            .monospacedDigit()
                            .frame(minWidth: 53)
                    }
                    .buttonStyle(MobileStudioSegmentStyle(selected: selected))
                    .accessibilityLabel("\(preset.rawValue) seconds")
                    .accessibilityAddTraits(selected ? .isSelected : [])
                }
            }
            .accessibilityLabel("Clip length")
        }
        .fixedSize(horizontal: true, vertical: false)
    }

    private var actionTitle: String {
        switch studio.draft.mode {
        case .repaint: "Redraw"
        case .cover: "Reimagine"
        case .extract: "Match sound"
        default: "Generate"
        }
    }

    private var primaryAction: some View {
        Button {
            editing = nil
            if studio.installed { studio.start() } else { openModels() }
        } label: {
            Label(studio.installed ? actionTitle : "Set up model", systemImage: studio.installed ? (studio.draft.mode == .repaint ? "arrow.clockwise" : "waveform.badge.plus") : "shippingbox")
                .frame(maxWidth: isAudio ? .infinity : nil)
        }
        .buttonStyle(MobileStudioButtonStyle(.primary))
        .disabled(studio.importingAudio || (studio.installed && !studio.canGenerate))
        .accessibilityLabel(studio.installed ? (isAudio ? actionTitle : "Generate music") : "Set up model")
        .accessibilityHint(studio.installed ? "" : "Opens Models to install the required pack. Your draft is saved.")
    }

    @ViewBuilder private func recording(_ input: MobileAudioInput?, slot: MobileComposeAudioSlot,
                                         name: String, supportsRange: Bool) -> some View {
        if let input {
            VStack(alignment: .leading, spacing: 12) {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) {
                        Text(input.name)
                            .font(.headline)
                        Spacer(minLength: 0)
                        recordingActions(slot: slot, name: name)
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        Text(input.name).font(.headline)
                        recordingActions(slot: slot, name: name)
                    }
                }
                if input.isAvailable {
                    let selectedDuration = Double(studio.draft.duration.rawValue)
                    let available = min(input.duration, selectedDuration)
                    MobileComposeWaveform(waveforms: waveforms, input: input,
                                          duration: slot == .source ? selectedDuration : available,
                                          previewDuration: available,
                                          range: supportsRange ? studio.draft.editableRepaintRange : nil) { range in
                        editing = nil
                        var updated = studio.draft
                        updated.setRepaintRange(range)
                        studio.draft = updated
                    }
                }
                if supportsRange {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 10) { endpointFields }
                        VStack(spacing: 8) { endpointFields }
                    }
                }
                Text(studio.draft.inputPolicy(for: input, isReference: slot != .source))
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        } else {
            Button { chooseAudio(slot) } label: {
                Label("Choose \(name) from Files", systemImage: "folder")
                    .frame(minHeight: 44)
            }
            .tint(StudioPalette.ink)
            .disabled(studio.importingAudio)
        }
    }

    private func recordingActions(slot: MobileComposeAudioSlot, name: String) -> some View {
        HStack(spacing: 0) {
            Button { chooseAudio(slot) } label: {
                Label("Replace \(name)", systemImage: "folder")
                    .labelStyle(.iconOnly)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            Button { clearAudio(slot) } label: {
                Label("Clear \(name)", systemImage: "xmark")
                    .labelStyle(.iconOnly)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
        }
        .buttonStyle(.plain)
        .foregroundStyle(StudioPalette.ink)
        .disabled(studio.importingAudio)
    }

    private func chooseAudio(_ slot: MobileComposeAudioSlot) {
        editing = nil
        audioSlot = slot
        choosingAudio = true
    }

    private func clearAudio(_ slot: MobileComposeAudioSlot) {
        switch slot {
        case .source: studio.draft.source = nil
        case .reference: studio.draft.reference = nil
        case .coverReference: studio.draft.coverReference = nil
        }
    }

    @ViewBuilder private var endpointFields: some View {
        endpoint("Start", field: .start, value: $studio.draft.repaintStart)
        endpoint("End", field: .end, value: $studio.draft.repaintEnd)
    }

    private func endpoint(_ name: String, field: Field, value: Binding<String>) -> some View {
        HStack(spacing: 8) {
            Text(name).foregroundStyle(.secondary).accessibilityHidden(true)
            TextField(name, text: value)
                .keyboardType(.decimalPad)
                .monospacedDigit()
                .multilineTextAlignment(.trailing)
                .focused($editing, equals: field)
                .accessibilityLabel("\(name) of repaint range, seconds")
            Text("s").foregroundStyle(.secondary).accessibilityHidden(true)
        }
        .font(.subheadline)
        .padding(.horizontal, 10)
        .frame(minHeight: 44)
        .background(.white.opacity(0.07), in: .rect(cornerRadius: 8))
        .overlay {
            RoundedRectangle(cornerRadius: 8)
                .strokeBorder(editing == field ? StudioPalette.ink : StudioPalette.rule)
                .allowsHitTesting(false)
        }
    }

    private var disclosureControls: some View {
        VStack(spacing: 0) {
            rule
            disclosure("Style & lyrics", icon: "square.3.layers.3d", expanded: $styleExpanded) {
                VStack(alignment: .leading, spacing: 10) {
                    Text("Style tags").font(.subheadline.weight(.semibold)).accessibilityHidden(true)
                    TextField("Style tags", text: $studio.draft.tagsText, prompt: Text("Separate tags with commas"), axis: .vertical)
                        .lineLimit(1...3)
                        .focused($editing, equals: .tags)
                        .composeField()
                    Text("Lyrics").font(.subheadline.weight(.semibold)).accessibilityHidden(true)
                    TextField("Lyrics (optional)", text: $studio.draft.lyrics, axis: .vertical)
                        .lineLimit(2...8)
                        .focused($editing, equals: .lyrics)
                        .composeField()
                }
            }
            rule
            disclosure("Advanced", icon: "slider.horizontal.3", expanded: $advanced) {
                VStack(alignment: .leading, spacing: 13) { advancedControls }
            }
            rule
        }
    }

    private func disclosure<Content: View>(_ title: String, icon: String, expanded: Binding<Bool>,
                                             @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Button {
                if expanded.wrappedValue { editing = nil }
                expanded.wrappedValue.toggle()
            } label: {
                HStack(spacing: 12) {
                    Label(title, systemImage: icon)
                        .font(.body)
                    Spacer(minLength: 8)
                    Image(systemName: expanded.wrappedValue ? "chevron.down" : "chevron.right")
                        .font(.footnote.weight(.semibold))
                }
                .frame(minHeight: 48)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityValue(expanded.wrappedValue ? "Expanded" : "Collapsed")
            if expanded.wrappedValue {
                content()
                    .padding(.top, 4)
                    .padding(.bottom, 16)
            }
        }
    }

    @ViewBuilder private var advancedControls: some View {
        LabeledContent("Model") {
            Picker("Model", selection: $studio.draft.profile) {
                Text(MobileRenderProfile.sft.label).tag(MobileRenderProfile.sft)
                if studio.turboInstalled || studio.profile == .turbo {
                    Text(MobileRenderProfile.turbo.label).tag(MobileRenderProfile.turbo)
                }
            }
            .pickerStyle(.menu)
            .labelsHidden()
            .frame(minHeight: 44)
        }
        LabeledContent("Denoiser") {
            Picker("Denoiser", selection: $studio.draft.compute) {
                ForEach(MobileDecoderCompute.allCases) { Text($0.label).tag($0) }
            }
            .pickerStyle(.menu)
            .labelsHidden()
            .frame(minHeight: 44)
        }
        LabeledContent("Seed") {
            TextField("Random", text: $studio.draft.seedText)
                .keyboardType(.numbersAndPunctuation)
                .multilineTextAlignment(.trailing)
                .focused($editing, equals: .seed)
                .accessibilityLabel("Seed")
                .frame(minHeight: 44)
        }
        LabeledContent("Schedule shift") {
            Picker("Schedule shift", selection: $studio.draft.scheduleShift) {
                ForEach(1...3, id: \.self) { Text("\($0)").tag($0) }
            }
            .pickerStyle(.menu)
            .labelsHidden()
            .frame(minHeight: 44)
        }
        if studio.profile.variant.respectsCFG {
            VStack(alignment: .leading) {
                LabeledContent("Guidance", value: MobileComposition.display(studio.draft.guidance))
                Slider(value: $studio.draft.guidance, in: 1...20, step: 0.5)
                    .frame(minHeight: 44)
                    .accessibilityLabel("Guidance")
            }
        }
        if studio.draft.mode == .repaint {
            Stepper(value: $studio.draft.repaintFadeFrames, in: 1...25) {
                LabeledContent("Crossfade", value: "\(MobileComposition.display(Double(studio.draft.repaintFadeFrames) / 25)) sec")
            }
            .frame(minHeight: 44)
            VStack(alignment: .leading) {
                LabeledContent("Source preservation", value: studio.draft.repaintInjectionRatio.formatted(.percent))
                Slider(value: $studio.draft.repaintInjectionRatio, in: 0...1, step: 0.05)
                    .frame(minHeight: 44)
                    .accessibilityLabel("Source preservation")
            }
        }
    }

    @ViewBuilder private var validation: some View {
        if let message = studio.message {
            Text(message).font(.footnote).foregroundStyle(.red)
        } else if let issue = studio.validationIssue, studio.installed || isAudio {
            Text(issue).font(.footnote).foregroundStyle(.secondary)
        } else if studio.installed && !MobileStudio.supportsInference {
            Text("Generate on a physical iPhone or iPad.")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
    }

    private func renderStatus(_ run: RenderMeasurement, viewport: CGSize) -> some View {
        let slim = typeSize.isAccessibilitySize || viewport.height < 440
        let twoColumns = !compact && viewport.width >= 686 && !slim
        let cover = ListeningJacket(name: run.libraryTitle, tags: run.libraryTags, wide: twoColumns)
        return VStack(alignment: .leading, spacing: compact ? 20 : 26) {
            MobileStudioHeader(lead: run.mode == .text2music ? "Music" : "Audio", accent: "studio.") {
                EmptyView()
            } artwork: {
                EmptyView()
            }
            rule
            if twoColumns {
                HStack(alignment: .center, spacing: 30) {
                    cover.frame(width: (min(viewport.width, 1080) - 86) * 0.42)
                    renderDetails(run)
                }
                .frame(minHeight: min(510, viewport.height * 0.62))
            } else {
                if !slim { cover }
                renderDetails(run)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func renderDetails(_ run: RenderMeasurement) -> some View {
        let activity = MobileRenderActivity(studio.renderProgress, cancelling: studio.cancelling)
        return VStack(alignment: .leading, spacing: compact ? 20 : 27) {
            VStack(alignment: .leading, spacing: 8) {
                Text(run.libraryTitle)
                    .font(.system(compact ? .title : .largeTitle, design: .serif).italic())
                    .lineLimit(4)
                    .fixedSize(horizontal: false, vertical: true)
                Label("\(run.preset.rawValue) seconds", systemImage: "clock")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 10) {
                    if activity.fraction == nil {
                        ProgressView().controlSize(.small).accessibilityHidden(true)
                    }
                    Text(activity.title)
                        .font(.headline)
                        .accessibilityAddTraits(.isHeader)
                    Spacer(minLength: 0)
                    if let percentage = activity.percentage {
                        Text(percentage).font(.headline.monospacedDigit())
                            .accessibilityHidden(true)
                    }
                }
                if let fraction = activity.fraction {
                    ProgressView(value: fraction)
                        .tint(StudioPalette.cobalt)
                        .animation(reduceMotion ? nil : .easeOut(duration: 0.18), value: fraction)
                        .accessibilityLabel("Render progress")
                }
            }
            Button("Cancel render", role: .cancel) { studio.cancel() }
                .buttonStyle(MobileStudioButtonStyle(.secondary))
                .disabled(studio.cancelling)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func presetShelf(sidebar: Bool) -> some View {
        VStack(alignment: .leading, spacing: 13) {
            let heading = Text("Start with a preset")
                .font(.system(.title2, design: .serif).italic())
                .accessibilityAddTraits(.isHeader)
            if isAudio {
                heading
            } else {
                ViewThatFits(in: .horizontal) {
                    HStack {
                        heading.fixedSize()
                        Spacer(minLength: 8)
                        presetBrowser.fixedSize()
                    }
                    VStack(alignment: .leading, spacing: 0) {
                        heading
                        presetBrowser
                    }
                }
            }
            if sidebar {
                ForEach(Array(studio.starterPresets.reversed())) { preset in
                    Button {
                        editing = nil
                        studio.loadPreset(preset)
                    } label: {
                        HStack(spacing: 15) {
                            RecordSleeve(name: preset.name, tags: preset.composition.tags)
                                .frame(width: 84, height: 84)
                            presetCaption(preset)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    rule
                }
            } else {
                ScrollView(.horizontal) {
                    HStack(alignment: .top, spacing: 14) {
                        ForEach(Array(studio.starterPresets.reversed())) { preset in
                            Button {
                                editing = nil
                                studio.loadPreset(preset)
                            } label: {
                                VStack(alignment: .leading, spacing: 9) {
                                    RecordSleeve(name: preset.name, tags: preset.composition.tags)
                                    presetCaption(preset)
                                }
                                .frame(width: typeSize.isAccessibilitySize ? 190 : 132, alignment: .leading)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
                .scrollIndicators(.hidden)
            }
        }
        .disabled(rendering)
    }

    private func presetCaption(_ preset: MobileNamedPreset) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(preset.name).font(.headline)
            Text(preset.composition.tags.prefix(2).map { $0.capitalized }.joined(separator: " · "))
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .multilineTextAlignment(.leading)
    }

    private var presetPicker: some View {
        NavigationStack {
            List {
                if !studio.starterPresets.isEmpty {
                    Section("Starter presets") {
                        ForEach(Array(studio.starterPresets.reversed())) { preset in
                            presetRow(preset, sleeveSize: 44, showsDetails: true)
                        }
                    }
                }
                if !studio.presets.isEmpty {
                    Section("Saved presets") {
                        ForEach(studio.presets) { preset in
                            presetRow(preset, sleeveSize: 44, showsDetails: true)
                        }
                        .onDelete(perform: studio.removePresets)
                    }
                }
                Section {
                    Button("Save current preset", systemImage: "bookmark.badge.plus") {
                        presetName = ""
                        saveAfterPresets = true
                        showingPresets = false
                    }
                    .frame(minHeight: 44)
                }
            }
            .scrollContentBackground(.hidden)
            .background(StudioPalette.backdrop)
            .navigationTitle("Presets")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Done") { showingPresets = false }
                }
            }
        }
    }

    private func presetRow(_ preset: MobileNamedPreset, sleeveSize: CGFloat, showsDetails: Bool) -> some View {
        Button {
            editing = nil
            studio.loadPreset(preset)
            showingPresets = false
        } label: {
            HStack(spacing: 11) {
                RecordSleeve(name: preset.name, tags: preset.composition.tags, lifted: false)
                    .frame(width: sleeveSize, height: sleeveSize)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 4) {
                    Text(preset.name)
                        .font(.headline)
                        .foregroundStyle(.primary)
                    if showsDetails {
                        Text("\(preset.composition.mode.taskName) · \(preset.composition.duration.rawValue) seconds")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                }
                Spacer(minLength: 0)
            }
            .frame(minHeight: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private var rule: some View {
        Rectangle().fill(StudioPalette.rule)
            .frame(height: 1 / 2)
            .accessibilityHidden(true)
    }
}

private extension View {
    func composeField() -> some View {
        padding(.horizontal, 12).padding(.vertical, 10)
            .frame(minHeight: 44)
            .background(StudioPalette.panel, in: .rect(cornerRadius: 9))
            .overlay { RoundedRectangle(cornerRadius: 9).strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
    }
}
