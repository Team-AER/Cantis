import Accelerate
import AVFoundation
#if os(macOS)
import CoreAudio
#endif
import Foundation
import Observation
import os

/// Records an idea from the microphone for the Record room, on the Mac and on iPhone and iPad.
///
/// `AVAudioEngine` reads the input; a tap writes 24-bit PCM WAV into a `TemporaryWork` folder, which the library
/// keeps as Apple Lossless (`RecordingLibraryViewModel.keep(_:)` on the Mac, `MobileLibraryStore.importRecording`
/// on iPhone and iPad). Nothing holds the microphone open unless the Record page asked to `startMonitoring()` or
/// is recording.
///
/// On the Mac the input can be any Core Audio input device, switched in-app on the engine's input unit. On iPhone
/// and iPad it is the audio session's preferred input. A call, Siri or another app taking the session stops a
/// recording and keeps what was captured; so does the input device going away.
@MainActor
@Observable
final class ClipRecorder {
    /// Whether Cantis may use the microphone.
    enum Permission: Equatable, Sendable { case undetermined, granted, denied }

    /// A microphone or other input the musician can record from.
    struct Input: Identifiable, Hashable, Sendable {
        /// The Core Audio device UID on the Mac, the audio session port's UID on iPhone and iPad.
        let id: String
        let name: String
    }

    /// A finished recording in the scratch folder, ready for the library.
    struct Take: Equatable, Sendable {
        let url: URL
        let duration: TimeInterval
    }

    enum Phase: Equatable, Sendable {
        /// Not recording. The input level still moves while monitoring.
        case ready
        /// The microphone is off limits; the words say where to allow it.
        case denied(String)
        case recording
        case finished(Take)
        case failed(String)
    }

    /// Input levels per second in `levels`.
    nonisolated static let levelsPerSecond = 20
    /// The quietest level a meter shows, in dBFS. Levels run from 0 here to 1 at full scale.
    nonisolated static let floorDecibels: Float = -60

    nonisolated static let deniedMessage: String = {
        #if os(macOS)
        "Cantis can’t use the microphone. Allow it in System Settings › Privacy & Security › Microphone."
        #else
        "Cantis can’t use the microphone. Allow it in Settings › Privacy & Security › Microphone."
        #endif
    }()

    /// The longest recording, in seconds: recording stops by itself here and keeps the file.
    let limit: TimeInterval
    /// The shortest recording kept, in seconds.
    let minimum: TimeInterval

    private(set) var phase: Phase = .ready
    private(set) var permission: Permission
    /// Seconds recorded so far.
    private(set) var elapsed: TimeInterval = 0
    /// The input level now, 0...1, while monitoring or recording.
    private(set) var level: Float = 0
    /// Every level since recording started, `levelsPerSecond` a second, for the live waveform.
    private(set) var levels: [Float] = []
    /// True between `startMonitoring()` and `stopMonitoring()`.
    private(set) var isMonitoring = false
    /// The inputs to choose from. On iPhone and iPad they are known once the microphone is in use.
    private(set) var inputs: [Input] = []
    /// The input the musician chose, or nil to follow the system's.
    private(set) var selectedInput: Input?
    /// The name of the input in use, or that will be used next.
    private(set) var currentInputName: String?

    var isRecording: Bool { phase == .recording }

    private let scratch: URL
    private let log = Logger(subsystem: "app.aer.cantis", category: "recorder")
    private var engine: AVAudioEngine?
    private var tap: ClipRecorderTap?
    private var events: Task<Void, Never>?
    private var folder: URL?
    private var file: URL?
    private var sampleRate: Double = 0
    private var observers: [NSObjectProtocol] = []
    /// Counts recordings, so the tap's events from an earlier one never reach the next.
    private var recordingNumber = 0
    /// Counts monitoring requests, so a request still waiting for permission when the page went away does nothing.
    private var monitorRequest = 0
    /// An input chosen while recording: the engine is rebuilt on it once the recording ends.
    private var inputChanged = false
    /// How Cantis asks for the microphone; tests stand in for the system prompt.
    @ObservationIgnored var askPermission: @MainActor () async -> Bool = { await AVAudioApplication.requestRecordPermission() }
    #if os(macOS)
    private var hardwareListeners: [(AudioObjectPropertyAddress, AudioObjectPropertyListenerBlock)] = []
    #endif
    #if os(iOS)
    private var savedSession: (category: AVAudioSession.Category, mode: AVAudioSession.Mode,
                               options: AVAudioSession.CategoryOptions)?
    #endif

    /// `limit` and `minimum` are in seconds; `scratch` is where `TemporaryWork` folders go.
    /// `permission` stands in for the system's answer in tests.
    init(limit: TimeInterval, minimum: TimeInterval = 5, scratch: URL = FileManager.default.temporaryDirectory,
         permission: Permission? = nil) {
        self.limit = limit
        self.minimum = min(minimum, limit)
        self.scratch = scratch
        self.permission = permission ?? Self.systemPermission
        if self.permission == .denied { phase = .denied(Self.deniedMessage) }
        observe()
        refreshInputs()
    }

    isolated deinit {
        for observer in observers { NotificationCenter.default.removeObserver(observer) }
        #if os(macOS)
        for (address, listener) in hardwareListeners {
            var address = address
            AudioObjectRemovePropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &address, .main, listener)
        }
        #endif
        events?.cancel()
        engine?.stop()
    }

    // MARK: - Permission

    private static var systemPermission: Permission {
        switch AVAudioApplication.shared.recordPermission {
        case .granted: .granted
        case .denied: .denied
        default: .undetermined
        }
    }

    /// Asks for the microphone if Cantis hasn't yet. Returns whether it may be used.
    @discardableResult
    func requestPermission() async -> Bool {
        if permission == .undetermined {
            permission = await askPermission() ? .granted : .denied
        } else {
            // The musician may have changed it in Settings while Cantis was open.
            permission = Self.systemPermission
        }
        if permission == .denied {
            if !isRecording { phase = .denied(Self.deniedMessage) }
            return false
        }
        if case .denied = phase { phase = .ready }
        return true
    }

    // MARK: - Monitoring

    /// Opens the input so `level` moves before recording. Call it when the Record page appears; it asks for the
    /// microphone the first time.
    func startMonitoring() async {
        monitorRequest &+= 1
        let request = monitorRequest
        guard await requestPermission() else { return }
        // The page may have gone while the system asked for the microphone.
        guard request == monitorRequest else { return }
        isMonitoring = true
        guard engine == nil else { return }
        do { try openInput() } catch { fail(error) }
    }

    /// Closes the input when the Record page goes away. A recording in progress keeps going.
    func stopMonitoring() {
        monitorRequest &+= 1
        isMonitoring = false
        if !isRecording { closeInput() }
    }

    // MARK: - Recording

    /// Starts a new recording, named `name` (the library shows it). A finished take still in the scratch folder is
    /// left there for the caller, who keeps or discards it.
    func record(named name: String? = nil) async {
        guard !isRecording else { return }
        guard await requestPermission(), !isRecording else { return }
        do {
            if inputChanged, engine != nil {
                closeInput(keepSession: true)
            }
            inputChanged = false
            if engine == nil { try openInput() }
            guard let tap, sampleRate > 0 else { throw RecorderError.noInput }
            let folder = try TemporaryWork.folder("recording", in: scratch)
            let url = folder.appending(component: Self.filename(name), directoryHint: .notDirectory)
            let writer: AVAudioFile
            do {
                writer = try AVAudioFile(forWriting: url, settings: Self.fileSettings(sampleRate: sampleRate,
                                                                                     channels: tap.fileChannels),
                                         commonFormat: .pcmFormatFloat32, interleaved: false)
            } catch {
                try? FileManager.default.removeItem(at: folder)
                throw error
            }
            self.folder = folder
            file = url
            elapsed = 0
            levels = []
            levels.reserveCapacity(Int(limit) * Self.levelsPerSecond + 1)
            phase = .recording
            recordingNumber &+= 1
            tap.begin(writer, limit: AVAudioFramePosition((limit * sampleRate).rounded()), recording: recordingNumber)
        } catch {
            fail(error)
        }
    }

    /// Stops recording. A recording shorter than `minimum` fails and its file is removed.
    func stop() {
        guard isRecording else { return }
        finish(reason: .stopped)
    }

    /// Stops any recording and removes its file, or the finished take's, and returns to ready.
    func discard() {
        if isRecording { _ = tap?.end() }
        removeScratch()
        resetToReady()
        if !isMonitoring { closeInput() }
    }

    /// Forgets the finished take and removes its scratch file once the library has kept its own copy.
    func clearFinished() {
        guard case .finished = phase else { return }
        removeScratch()
        resetToReady()
    }

    // MARK: - Inputs

    /// Chooses the input named `name`, or the system's own input for nil. A name that isn't listed changes nothing
    /// and returns false. Applies at once while monitoring, and from the next recording while recording.
    @discardableResult
    func selectInput(named name: String?) -> Bool {
        refreshInputs()
        guard let name else {
            select(nil)
            return true
        }
        guard let input = inputs.first(where: { $0.name == name }) else { return false }
        select(input)
        return true
    }

    func select(_ input: Input?) {
        selectedInput = input
        currentInputName = input?.name ?? Self.systemInputName()
        // A recording keeps its input; the new one takes over when it ends.
        if isRecording { inputChanged = true; return }
        guard engine != nil else { return }
        // The engine is rebuilt on the new input.
        closeInput(keepSession: true)
        do { try openInput() } catch { fail(error) }
    }

    /// Lists the inputs again, as after a device is plugged in.
    func refreshInputs() {
        inputs = Self.availableInputs()
        if let selected = selectedInput, !inputs.contains(selected) { selectedInput = nil }
        currentInputName = selectedInput?.name ?? Self.systemInputName()
    }

    // MARK: - Pure helpers

    /// A level from 0 at `floorDecibels` to 1 at full scale, from a mean square.
    nonisolated static func level(meanSquare: Float) -> Float {
        guard meanSquare.isFinite, meanSquare > 0 else { return 0 }
        let decibels = 10 * log10(meanSquare)
        return min(1, max(0, (decibels - floorDecibels) / -floorDecibels))
    }

    /// `levels` in `bins` bars, each the loudest level it covers: a whole recording's waveform at any width.
    nonisolated static func envelope(_ levels: [Float], bins: Int) -> [Float] {
        guard bins > 0, !levels.isEmpty else { return [] }
        return (0..<bins).map { bin in
            let start = bin * levels.count / bins
            let end = max(start + 1, (bin + 1) * levels.count / bins)
            return levels[min(start, levels.count - 1)..<min(end, levels.count)].max() ?? 0
        }
    }

    /// Whether a recording of `duration` seconds is kept: one that reached the limit always is.
    nonisolated static func keeps(duration: TimeInterval, minimum: TimeInterval, reachedLimit: Bool) -> Bool {
        reachedLimit || duration + 1e-6 >= minimum
    }

    nonisolated static func shortMessage(minimum: TimeInterval) -> String {
        "Record at least \(Int(minimum.rounded())) seconds."
    }

    /// 24-bit integer PCM WAV: what the library turns into Apple Lossless sample for sample.
    nonisolated static func fileSettings(sampleRate: Double, channels: AVAudioChannelCount) -> [String: Any] {
        [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: sampleRate,
            AVNumberOfChannelsKey: channels,
            AVLinearPCMBitDepthKey: 24,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false,
        ]
    }

    nonisolated static func filename(_ name: String?, at date: Date = .now) -> String {
        let fallback = "Recording " + date.formatted(.dateTime.day().month(.abbreviated).hour().minute())
        let chosen = (name ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let cleaned = String((chosen.isEmpty ? fallback : chosen).map { "/:\0".contains($0) ? "." : $0 }.prefix(120))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return (cleaned.isEmpty || cleaned.hasPrefix(".") ? "Recording" : cleaned) + ".wav"
    }

    // MARK: - Engine

    private enum RecorderError: LocalizedError {
        case noInput, unsupportedFormat

        var errorDescription: String? {
            switch self {
            case .noInput: "No microphone is available. Connect one and try again."
            case .unsupportedFormat: "Cantis can’t record from this input. Choose another microphone."
            }
        }
    }

    private enum FinishReason { case stopped, limit, interrupted }

    private func openInput() throws {
        #if os(iOS)
        try activateSession()
        refreshInputs()
        #endif
        let engine = AVAudioEngine()
        let input = engine.inputNode
        #if os(macOS)
        if let selectedInput, let device = Self.deviceID(uid: selectedInput.id) {
            try input.auAudioUnit.setDeviceID(device)
        }
        #endif
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else { throw RecorderError.noInput }
        guard format.commonFormat == .pcmFormatFloat32, !format.isInterleaved else { throw RecorderError.unsupportedFormat }
        let (stream, continuation) = AsyncStream.makeStream(of: ClipRecorderTap.Event.self, bufferingPolicy: .bufferingNewest(256))
        let tap = ClipRecorderTap(format: format, levelsPerSecond: Self.levelsPerSecond, events: continuation)
        input.installTap(onBus: 0, bufferSize: AVAudioFrameCount(format.sampleRate / 10), format: format, block: tap.block)
        engine.prepare()
        do {
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)
            continuation.finish()
            throw error
        }
        self.engine = engine
        self.tap = tap
        sampleRate = format.sampleRate
        #if os(macOS)
        currentInputName = selectedInput?.name ?? Self.deviceName(input.auAudioUnit.deviceID) ?? Self.systemInputName()
        #endif
        events?.cancel()
        events = Task { [weak self] in
            for await event in stream {
                guard let self else { return }
                self.handle(event)
            }
        }
    }

    private func closeInput(keepSession: Bool = false) {
        events?.cancel()
        events = nil
        tap?.close()
        tap = nil
        if let engine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
        }
        engine = nil
        level = 0
        #if os(iOS)
        if !keepSession { restoreSession() }
        #endif
    }

    private func handle(_ event: ClipRecorderTap.Event) {
        switch event {
        case .levels(let batch, let recording, let written):
            level = batch.last ?? level
            guard isRecording, recording == recordingNumber else { return }
            levels.append(contentsOf: batch)
            if sampleRate > 0 { elapsed = Double(written) / sampleRate }
        case .reachedLimit(let recording):
            if isRecording, recording == recordingNumber { finish(reason: .limit) }
        case .failed(let message, let recording):
            log.error("Recording failed: \(message, privacy: .public)")
            if isRecording, recording == recordingNumber {
                _ = tap?.end()
                removeScratch()
                phase = .failed("Cantis couldn’t save the recording. \(message)")
                if !isMonitoring { closeInput() }
            }
        }
    }

    private func finish(reason: FinishReason) {
        let frames = tap?.end() ?? 0
        let duration = sampleRate > 0 ? Double(frames) / sampleRate : 0
        elapsed = duration
        if !isMonitoring || reason == .interrupted {
            closeInput()
            inputChanged = false
        } else if inputChanged {
            // An input chosen during the recording takes over now.
            inputChanged = false
            closeInput(keepSession: true)
            do { try openInput() } catch { fail(error) }
        }
        guard let file, Self.keeps(duration: duration, minimum: minimum, reachedLimit: reason == .limit) else {
            removeScratch()
            phase = .failed(reason == .interrupted
                ? "The recording stopped after \(Int(duration)) seconds. \(Self.shortMessage(minimum: minimum))"
                : Self.shortMessage(minimum: minimum))
            return
        }
        phase = .finished(Take(url: file, duration: duration))
    }

    /// The input couldn't be opened or used. A recording in progress is lost; a finished take waiting for the library
    /// is never touched, so changing or losing a microphone while it is kept can't remove it.
    private func fail(_ error: Error) {
        log.error("Microphone unavailable: \(error.localizedDescription, privacy: .public)")
        let recording = isRecording
        if recording { _ = tap?.end() }
        closeInput()
        let outcome = Self.afterFailure(phase, recording: recording, message: error.localizedDescription)
        if outcome.removesScratch { removeScratch() }
        phase = outcome.phase
    }

    /// What a failed input leaves: a recording in progress fails and its file goes; a finished take stays as it is.
    nonisolated static func afterFailure(_ phase: Phase, recording: Bool, message: String) -> (phase: Phase, removesScratch: Bool) {
        if recording { return (.failed(message), true) }
        if case .finished = phase { return (phase, false) }
        return (.failed(message), false)
    }

    private func removeScratch() {
        if let folder { try? FileManager.default.removeItem(at: folder) }
        folder = nil
        file = nil
    }

    private func resetToReady() {
        elapsed = 0
        levels = []
        phase = permission == .denied ? .denied(Self.deniedMessage) : .ready
    }

    /// The input stopped under the recorder: kept as far as it got, then reopened if the page still monitors.
    private func inputWasLost() {
        // A change the engine rode out, such as the one setting its own input device makes, changes nothing.
        guard let engine, !engine.isRunning else { return }
        if isRecording { finish(reason: .interrupted) }
        refreshInputs()
        guard isMonitoring else { return }
        closeInput(keepSession: true)
        do { try openInput() } catch { fail(error) }
    }

    private func observe() {
        let center = NotificationCenter.default
        // The engine stops itself when its input device changes or goes away.
        observers.append(center.addObserver(forName: .AVAudioEngineConfigurationChange, object: nil, queue: .main) { [weak self] note in
            let changed = (note.object as? AVAudioEngine).map(ObjectIdentifier.init)
            MainActor.assumeIsolated {
                guard let self, let engine = self.engine, changed == ObjectIdentifier(engine) else { return }
                self.inputWasLost()
            }
        })
        #if os(macOS)
        // Core Audio's own device list and default input, which cover every input, not only capture devices.
        for selector in [kAudioHardwarePropertyDevices, kAudioHardwarePropertyDefaultInputDevice] {
            var address = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                                     mElement: kAudioObjectPropertyElementMain)
            let listener: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
                MainActor.assumeIsolated { self?.refreshInputs() }
            }
            if AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &address, .main, listener) == noErr {
                hardwareListeners.append((address, listener))
            }
        }
        #else
        let session = AVAudioSession.sharedInstance()
        // A call, Siri or another app took the session: keep what was recorded.
        observers.append(center.addObserver(forName: AVAudioSession.interruptionNotification, object: session,
                                            queue: .main) { [weak self] note in
            let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            let type = raw.flatMap(AVAudioSession.InterruptionType.init)
            MainActor.assumeIsolated {
                guard let self else { return }
                switch type {
                case .began:
                    if self.isRecording { self.finish(reason: .interrupted) }
                    self.closeInput(keepSession: true)
                case .ended:
                    guard self.isMonitoring, self.engine == nil else { return }
                    do { try self.openInput() } catch { self.fail(error) }
                default: break
                }
            }
        })
        observers.append(center.addObserver(forName: AVAudioSession.routeChangeNotification, object: session,
                                            queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.refreshInputs() }
        })
        #endif
    }

    // MARK: - Platform inputs

    #if os(iOS)
    private func activateSession() throws {
        let session = AVAudioSession.sharedInstance()
        if savedSession == nil { savedSession = (session.category, session.mode, session.categoryOptions) }
        try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker, .allowBluetoothHFP])
        try session.setActive(true)
        if let selectedInput, let port = session.availableInputs?.first(where: { $0.uid == selectedInput.id }) {
            try session.setPreferredInput(port)
        } else {
            try session.setPreferredInput(nil)
        }
    }

    /// Puts back the category playback had before recording; the take player and mix activate it when they play.
    private func restoreSession() {
        guard let saved = savedSession else { return }
        savedSession = nil
        do {
            try AVAudioSession.sharedInstance().setCategory(saved.category, mode: saved.mode, options: saved.options)
        } catch {
            log.error("Couldn’t restore the audio session: \(error.localizedDescription, privacy: .public)")
        }
    }

    private static func availableInputs() -> [Input] {
        (AVAudioSession.sharedInstance().availableInputs ?? []).map { Input(id: $0.uid, name: $0.portName) }
    }

    private static func systemInputName() -> String? {
        AVAudioSession.sharedInstance().currentRoute.inputs.first?.portName
    }
    #else
    private static func availableInputs() -> [Input] {
        var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices,
                                                 mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size) == noErr else {
            return []
        }
        var devices = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &devices) == noErr else {
            return []
        }
        return devices.compactMap { device in
            guard hasInput(device), let uid = string(kAudioDevicePropertyDeviceUID, of: device),
                  let name = deviceName(device) else { return nil }
            return Input(id: uid, name: name)
        }
    }

    private static func systemInputName() -> String? {
        var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultInputDevice,
                                                 mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        var device = AudioDeviceID(0)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &device) == noErr,
              device != kAudioObjectUnknown else { return nil }
        return deviceName(device)
    }

    private static func deviceID(uid: String) -> AudioDeviceID? {
        var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyTranslateUIDToDevice,
                                                 mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        var device = AudioDeviceID(0)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var key: Unmanaged<CFString>? = Unmanaged.passRetained(uid as CFString)
        defer { key?.release() }
        let status = withUnsafeMutablePointer(to: &key) { pointer in
            AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address,
                                       UInt32(MemoryLayout<Unmanaged<CFString>?>.size), pointer, &size, &device)
        }
        return status == noErr && device != kAudioObjectUnknown ? device : nil
    }

    private static func deviceName(_ device: AudioDeviceID) -> String? {
        string(kAudioObjectPropertyName, of: device)
    }

    private static func hasInput(_ device: AudioDeviceID) -> Bool {
        var address = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams, mScope: kAudioObjectPropertyScopeInput,
                                                 mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        return AudioObjectGetPropertyDataSize(device, &address, 0, nil, &size) == noErr && size > 0
    }

    private static func string(_ selector: AudioObjectPropertySelector, of device: AudioDeviceID) -> String? {
        var address = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                                 mElement: kAudioObjectPropertyElementMain)
        var value: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(device, &address, 0, nil, &size, &value) == noErr, let value else { return nil }
        return value.takeRetainedValue() as String
    }
    #endif
}

/// Receives the input's buffers on the engine's tap thread: measures their level and, while recording, writes them
/// to the take's file, up to the limit.
final class ClipRecorderTap: @unchecked Sendable {
    enum Event: Sendable {
        /// New levels, the recording they belong to (nil while only monitoring), and the frames written so far.
        case levels([Float], recording: Int?, written: AVAudioFramePosition)
        /// The recording numbered so reached the limit.
        case reachedLimit(recording: Int)
        case failed(String, recording: Int)
    }

    /// The channels the file keeps: mono from a mono input, otherwise the first two.
    let fileChannels: AVAudioChannelCount
    private let format: AVAudioFormat
    private let window: Int
    private let events: AsyncStream<Event>.Continuation
    private let lock = NSLock()
    // Guarded by `lock`.
    private var file: AVAudioFile?
    private var written: AVAudioFramePosition = 0
    private var limit: AVAudioFramePosition = 0
    private var recording = 0
    private var scratch: AVAudioPCMBuffer?
    private var squares: Float = 0
    private var counted = 0

    init(format: AVAudioFormat, levelsPerSecond: Int, events: AsyncStream<Event>.Continuation) {
        self.format = format
        fileChannels = min(format.channelCount, 2)
        window = max(1, Int(format.sampleRate) / max(1, levelsPerSecond))
        self.events = events
    }

    var block: AVAudioNodeTapBlock {
        { [self] buffer, _ in receive(buffer) }
    }

    /// Starts writing every buffer to `file`, up to `limit` frames, as recording number `recording`.
    func begin(_ file: AVAudioFile, limit: AVAudioFramePosition, recording: Int = 0) {
        lock.withLock {
            self.file = file
            self.limit = limit
            self.recording = recording
            written = 0
        }
    }

    /// Stops writing, closes the file and returns the frames in it.
    @discardableResult
    func end() -> AVAudioFramePosition {
        lock.withLock {
            file?.close()
            file = nil
            return written
        }
    }

    /// Ends writing and the event stream: the engine is going away.
    func close() {
        end()
        events.finish()
    }

    func receive(_ buffer: AVAudioPCMBuffer) {
        guard let channels = buffer.floatChannelData, buffer.format.channelCount == format.channelCount else { return }
        let frames = Int(buffer.frameLength)
        guard frames > 0 else { return }
        lock.lock()
        defer { lock.unlock() }
        // Levels, `window` frames at a time, carried across buffers.
        var batch: [Float] = []
        var offset = 0
        while offset < frames {
            let take = min(window - counted, frames - offset)
            var sum: Float = 0
            for channel in 0..<Int(format.channelCount) {
                var meanSquare: Float = 0
                vDSP_measqv(channels[channel] + offset, 1, &meanSquare, vDSP_Length(take))
                sum += meanSquare * Float(take)
            }
            squares += sum / Float(format.channelCount)
            counted += take
            offset += take
            if counted == window {
                batch.append(ClipRecorder.level(meanSquare: squares / Float(window)))
                squares = 0
                counted = 0
            }
        }
        guard let file else {
            if !batch.isEmpty { events.yield(.levels(batch, recording: nil, written: written)) }
            return
        }
        let room = max(0, limit - written)
        let count = Int(min(AVAudioFramePosition(frames), room))
        if count > 0 {
            do {
                try file.write(from: slice(buffer, frames: count))
                written += AVAudioFramePosition(count)
            } catch {
                self.file = nil
                events.yield(.failed(error.localizedDescription, recording: recording))
                return
            }
        }
        // Levels past the limit aren't in the file; they only move the meter.
        let kept = count == frames ? batch.count : Int((Double(batch.count) * Double(count) / Double(frames)).rounded(.up))
        if kept > 0 { events.yield(.levels(Array(batch.prefix(kept)), recording: recording, written: written)) }
        if kept < batch.count { events.yield(.levels(Array(batch.dropFirst(kept)), recording: nil, written: written)) }
        if written >= limit {
            file.close()
            self.file = nil
            events.yield(.reachedLimit(recording: recording))
        }
    }

    /// The buffer as the file wants it: its first `fileChannels` channels and `frames` frames.
    private func slice(_ buffer: AVAudioPCMBuffer, frames: Int) -> AVAudioPCMBuffer {
        if fileChannels == format.channelCount, frames == Int(buffer.frameLength) { return buffer }
        if scratch == nil || Int(scratch!.frameCapacity) < frames {
            let layout = AVAudioFormat(standardFormatWithSampleRate: format.sampleRate, channels: fileChannels)
            scratch = layout.flatMap { AVAudioPCMBuffer(pcmFormat: $0, frameCapacity: AVAudioFrameCount(max(frames, 4_800))) }
        }
        guard let scratch, let source = buffer.floatChannelData, let target = scratch.floatChannelData else { return buffer }
        for channel in 0..<Int(fileChannels) {
            target[channel].update(from: source[channel], count: frames)
        }
        scratch.frameLength = AVAudioFrameCount(frames)
        return scratch
    }
}
