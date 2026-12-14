import CryptoKit
import XCTest
@testable import CantisMobile

/// The in-app model download: which published file fills each place in the mobile folder, from which repo and
/// commit, what it is checked against, and the checks themselves. Network checks are opt-in with
/// `CANTIS_NETWORK_TESTS=1` (`TEST_RUNNER_CANTIS_NETWORK_TESTS=1` through xcodebuild) and fetch only small files.
@MainActor
final class MobileModelPlanTests: XCTestCase {
    private var folder: URL!

    override func setUpWithError() throws {
        folder = URL.temporaryDirectory.appending(path: "MobileModelPlanTests-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: folder)
    }

    private func catalog() throws -> MobileModelCatalog { try .bundled() }

    // MARK: The plan

    func testFlashHasIndependentPinnedAndVerifiedFiles() throws {
        func unavailable() throws -> MobileModelCatalog { throw MobileModelDownloadError.catalog }
        let plan = try MobilePack.flash.downloadPlan(unavailable())
        XCTAssertEqual(plan.count, 7)
        XCTAssertEqual(plan.reduce(Int64.zero) { $0 + $1.bytes }, 7_715_665_321)
        XCTAssertEqual(plan.map(\.path), MobilePack.flash.requiredPaths)
        XCTAssertTrue(plan.contains { $0.path == "LICENSE" })
        for file in plan {
            XCTAssertEqual(file.source, file.path)
            XCTAssertEqual(file.repo, "ACE-Music/ACE-Music-V1-Flash")
            XCTAssertTrue(file.url.path.contains("/resolve/\(FlashCheckpoint.pack.revision)/"))
            guard case let .sha256(hash) = file.check else { return XCTFail("Missing digest") }
            XCTAssertEqual(hash.count, 64)
        }
        let files = MobileModelFiles(profile: .flash, documents: folder)
        XCTAssertEqual(files.model.lastPathComponent, "Flash")
        XCTAssertFalse(files.isInstalled)
        try FileManager.default.createDirectory(at: files.model, withIntermediateDirectories: true)
        try Data([1]).write(to: files.model.appending(path: "LICENSE"))
        XCTAssertThrowsError(try FlashCheckpoint.validate(in: files.model))
        XCTAssertFalse(files.isInstalled)
    }

    func testDetailedFolderComesFromTheSFTPackAndTurboTextAndAudio() throws {
        let catalog = try catalog()
        let plan = try MobilePack.sft.downloadPlan(catalog)
        let paths = plan.map(\.path)
        XCTAssertEqual(Set(paths).count, paths.count, "Each file is fetched once")
        XCTAssertEqual(Set(paths), Set(MobilePack.sft.requiredPaths + ["text/text_added_tokens.json"]),
                       "The download fills exactly the folder prepare_mobile_model.py makes")
        XCTAssertFalse(paths.contains { $0.contains("CoreAIDecoder") }, "The app bundles the decoder programs")

        for file in plan where file.path.hasPrefix("CoreAI/") {
            XCTAssertEqual(file.repo, "Team-AER/ace-step-v1.5-sft-mlx", file.path)
            XCTAssertEqual(file.revision, catalog.sft.revision, file.path)
            XCTAssertEqual(file.source, "coreai/" + file.path.dropFirst("CoreAI/".count), file.path)
            let listed = try XCTUnwrap(catalog.sft.files.first { "CoreAI/" + $0.path == file.path })
            XCTAssertEqual(file.check, .sha256(listed.sha256), file.path)
            XCTAssertEqual(file.bytes, listed.bytes, file.path)
        }
        func file(_ path: String) throws -> MobileModelFile { try XCTUnwrap(plan.first { $0.path == path }, path) }

        let dit = try file("dit/dit_weights.safetensors")
        XCTAssertEqual(dit.repo, catalog.sft.repo)
        XCTAssertEqual(dit.revision, catalog.sft.revision)
        XCTAssertEqual(dit.check, .stageWeights(manifest: "CoreAI/dit/CoreAIConditioner/manifest.json"))
        XCTAssertEqual(dit.url.absoluteString,
                       "https://huggingface.co/Team-AER/ace-step-v1.5-sft-mlx/resolve/\(catalog.sft.revision)/dit/dit_weights.safetensors")
        XCTAssertEqual(try file("dit/silence_latent.safetensors").repo, catalog.sft.repo)
        XCTAssertEqual(try file("dit/silence_latent.safetensors").check, .size)

        let text = try file("text/text_weights.safetensors")
        XCTAssertEqual(text.repo, "Team-AER/ace-step-v1.5-mlx")
        XCTAssertEqual(text.revision, catalog.turbo.revision, "Text weights are pinned to the Turbo pack's commit")
        XCTAssertEqual(text.check, .stageWeights(manifest: "CoreAI/text/CoreAITextEncoder/manifest.json"))
        let vae = try file("vae/vae_weights.safetensors")
        XCTAssertEqual(vae.repo, catalog.turbo.repo)
        XCTAssertEqual(vae.check, .stageWeights(manifest: "CoreAI/vae/CoreAIAudioVAE/manifest.json"))
        for path in ["text/text_vocab.json", "text/text_merges.txt", "text/text_added_tokens.json"] {
            XCTAssertEqual(try file(path).repo, catalog.turbo.repo, path)
            XCTAssertEqual(try file(path).revision, catalog.turbo.revision, path)
            XCTAssertEqual(try file(path).check, .size, path)
        }

        // A stage's manifest arrives before its weights, which are checked against it.
        for weights in plan {
            guard case let .stageWeights(manifest) = weights.check else { continue }
            let manifestIndex = try XCTUnwrap(plan.firstIndex { $0.path == manifest })
            XCTAssertLessThan(manifestIndex, try XCTUnwrap(plan.firstIndex(of: weights)))
        }

        let total = plan.reduce(0) { $0 + $1.bytes }
        XCTAssertEqual(Double(total), Double(MobilePack.sft.approximateBytes), accuracy: 0.02 * 9.5e9,
                       "The documented size matches the files")
    }

    func testFastAddOnFetchesOnlyItsConditionerAndDecoderWeights() throws {
        let catalog = try catalog()
        let plan = try MobilePack.turbo.downloadPlan(catalog)
        XCTAssertEqual(Set(plan.map(\.path)), Set(MobilePack.turbo.requiredPaths))
        XCTAssertTrue(plan.allSatisfy { $0.repo == "Team-AER/ace-step-v1.5-mlx" && $0.revision == catalog.turbo.revision })
        XCTAssertFalse(plan.contains { $0.path.hasPrefix("text/") || $0.path.hasPrefix("vae/") },
                       "Fast reuses the Detailed installation's text and audio files")
        let conditioner = try XCTUnwrap(plan.first { $0.path == "CoreAI/dit/CoreAIConditioner/Conditioner.aimodel/main.mlirb" })
        let listed = try XCTUnwrap(catalog.turbo.files.first { $0.path == "dit/CoreAIConditioner/Conditioner.aimodel/main.mlirb" })
        XCTAssertEqual(conditioner.check, .sha256(listed.sha256))
        XCTAssertEqual(plan.first { $0.path == "dit/dit_weights.safetensors" }?.check,
                       .stageWeights(manifest: "CoreAI/dit/CoreAIConditioner/manifest.json"))
        XCTAssertEqual(Double(plan.reduce(0) { $0 + $1.bytes }), Double(MobilePack.turbo.approximateBytes), accuracy: 0.02 * 6.4e9)
    }

    func testACatalogMissingAPackFileIsRefused() throws {
        let catalog = try catalog()
        let damaged = MobileModelCatalog(
            sft: .init(repo: catalog.sft.repo, revision: catalog.sft.revision,
                       files: catalog.sft.files.filter { !$0.path.hasSuffix("CoreAITextEncoder/Conditioning.aimodel/main.hash") }),
            turbo: catalog.turbo)
        XCTAssertThrowsError(try MobilePack.sft.downloadPlan(damaged)) { XCTAssertEqual($0 as? MobileModelDownloadError, .catalog) }
        XCTAssertNoThrow(try MobilePack.turbo.downloadPlan(damaged), "Fast doesn't use the text encoder program")
        XCTAssertThrowsError(try MobileModelCatalog(data: Data(#"{"formatVersion": 2, "packs": {}}"#.utf8)))
    }

    func testAJobContinuesOnlyWithTheSameFileList() throws {
        let catalog = try catalog()
        let plan = try MobilePack.sft.downloadPlan(catalog)
        let moved = MobileModelCatalog(sft: .init(repo: catalog.sft.repo, revision: String(repeating: "0", count: 40),
                                                  files: catalog.sft.files), turbo: catalog.turbo)
        XCTAssertEqual(MobileModelDownloads.jobMarker(for: plan), MobileModelDownloads.jobMarker(for: plan))
        XCTAssertNotEqual(MobileModelDownloads.jobMarker(for: plan),
                          MobileModelDownloads.jobMarker(for: try MobilePack.sft.downloadPlan(moved)))
    }

    func testTaskDescriptionsNameAPackAndAPathInsideIt() {
        let description = MobileModelSessionDelegate.describe(.sft, "CoreAI/dit/CoreAIConditioner/null.f32")
        XCTAssertEqual(MobileModelSessionDelegate.parse(description)?.0, .sft)
        XCTAssertEqual(MobileModelSessionDelegate.parse(description)?.1, "CoreAI/dit/CoreAIConditioner/null.f32")
        XCTAssertNil(MobileModelSessionDelegate.parse("SFT|../Documents/escape"))
        XCTAssertNil(MobileModelSessionDelegate.parse("SFT|/etc/hosts"))
        XCTAssertNil(MobileModelSessionDelegate.parse("Other|dit/x"))
        XCTAssertNil(MobileModelSessionDelegate.parse(nil))
    }

    // MARK: Checks

    private func write(_ text: String, to path: String, in root: URL) throws -> URL {
        let url = root.appending(path: path)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: url)
        return url
    }

    private func digest(_ text: String) -> String { MobileModelCheck.hex(Data(SHA256.hash(data: Data(text.utf8)))) }

    func testFilesAreCheckedAgainstTheirPublishedDigestSizeAndStageManifest() async throws {
        let installed = folder.appending(path: "SFT")
        let arrived = folder.appending(path: "Arrived")
        let weights = "weights for the conditioner"
        _ = try write(#"{"formatVersion": 1, "weightsSHA256": "\#(digest(weights))"}"#,
                      to: "CoreAI/dit/CoreAIConditioner/manifest.json", in: installed)
        let weightsFile = try write(weights, to: "dit/dit_weights.safetensors", in: arrived)
        func plan(_ check: MobileModelFile.Check, bytes: Int, path: String = "dit/dit_weights.safetensors") -> MobileModelFile {
            MobileModelFile(repo: "r", revision: "v", source: path, path: path, bytes: Int64(bytes), check: check)
        }
        let stage = MobileModelFile.Check.stageWeights(manifest: "CoreAI/dit/CoreAIConditioner/manifest.json")
        try await MobileModelCheck.verify(plan(stage, bytes: weights.utf8.count), at: weightsFile, folder: installed)
        try await MobileModelCheck.verify(plan(.sha256(digest(weights)), bytes: weights.utf8.count), at: weightsFile, folder: installed)
        try await MobileModelCheck.verify(plan(.size, bytes: weights.utf8.count), at: weightsFile, folder: installed)

        func assertDamaged(_ file: MobileModelFile, _ message: String) async {
            do {
                try await MobileModelCheck.verify(file, at: weightsFile, folder: installed)
                XCTFail(message)
            } catch {
                XCTAssertEqual(error as? MobileModelDownloadError, .damaged(file.path), message)
            }
        }
        await assertDamaged(plan(.size, bytes: weights.utf8.count + 1), "A file of the wrong size fails")
        await assertDamaged(plan(.sha256(digest("other")), bytes: weights.utf8.count), "A file with the wrong digest fails")
        _ = try write(#"{"formatVersion": 1, "weightsSHA256": "\#(digest("other weights"))"}"#,
                      to: "CoreAI/dit/CoreAIConditioner/manifest.json", in: installed)
        await assertDamaged(plan(stage, bytes: weights.utf8.count), "Weights that don't match their stage's manifest fail")
        _ = try write(#"{"formatVersion": 2, "weightsSHA256": "\#(digest(weights))"}"#,
                      to: "CoreAI/dit/CoreAIConditioner/manifest.json", in: installed)
        await assertDamaged(plan(stage, bytes: weights.utf8.count), "A manifest in an unknown format fails")
    }

    func testTheFolderIsCheckedWholeBeforeItIsInstalled() throws {
        let program = "compiled program"
        let programDigest = Data(SHA256.hash(data: Data(program.utf8)))
        let stage = "CoreAI/vae/CoreAIAudioVAE"
        let manifest = #"{"formatVersion": 1, "weightsSHA256": "00"}"#
        _ = try write(program, to: stage + "/Codec.aimodel/main.mlirb", in: folder)
        let hashURL = folder.appending(path: stage + "/Codec.aimodel/main.hash")
        try programDigest.write(to: hashURL)
        _ = try write(manifest, to: stage + "/manifest.json", in: folder)
        let plan = [
            MobileModelFile(repo: "r", revision: "v", source: "m", path: stage + "/manifest.json", bytes: Int64(manifest.utf8.count), check: .sha256("x")),
            MobileModelFile(repo: "r", revision: "v", source: "p", path: stage + "/Codec.aimodel/main.mlirb", bytes: Int64(program.utf8.count),
                            check: .sha256(MobileModelCheck.hex(programDigest))),
            MobileModelFile(repo: "r", revision: "v", source: "h", path: stage + "/Codec.aimodel/main.hash", bytes: 32, check: .sha256("y")),
        ]
        XCTAssertNoThrow(try MobileModelCheck.verifyFolder(folder, plan: plan))

        try Data(SHA256.hash(data: Data("another program".utf8))).write(to: hashURL)
        XCTAssertThrowsError(try MobileModelCheck.verifyFolder(folder, plan: plan), "main.hash must name the checked program")
        try programDigest.write(to: hashURL)
        try FileManager.default.removeItem(at: folder.appending(path: stage + "/manifest.json"))
        XCTAssertThrowsError(try MobileModelCheck.verifyFolder(folder, plan: plan), "A missing file fails")
    }

    // MARK: Published files (opt-in)

    private var networkTests: Bool { ProcessInfo.processInfo.environment["CANTIS_NETWORK_TESTS"] == "1" }

    func testPublishedFlashFilesMatchMobilePlan() async throws {
        try XCTSkipUnless(networkTests, "Set CANTIS_NETWORK_TESTS=1 to check the Flash release")
        for file in try MobilePack.flash.downloadPlan(catalog()) {
            if file.bytes < 7_000_000 {
                let (temporary, response) = try await URLSession.shared.download(from: file.url)
                XCTAssertEqual((response as? HTTPURLResponse)?.statusCode, 200, file.path)
                try await MobileModelCheck.verify(file, at: temporary, folder: folder)
            } else {
                var request = URLRequest(url: file.url)
                request.httpMethod = "HEAD"
                let (_, response) = try await URLSession.shared.data(for: request, delegate: NoRedirects())
                let http = try XCTUnwrap(response as? HTTPURLResponse)
                XCTAssertEqual(http.value(forHTTPHeaderField: "X-Linked-Size").flatMap(Int64.init), file.bytes, file.path)
                let digest = http.value(forHTTPHeaderField: "X-Linked-ETag")?.trimmingCharacters(in: CharacterSet(charactersIn: "\""))
                XCTAssertEqual(file.check, .sha256(try XCTUnwrap(digest)), file.path)
            }
        }
    }

    /// Fetches the three stage manifests and one program hash at the pinned commits and checks them as a download
    /// would. The weights' digests the manifests name are compared with Hugging Face's own record of the files.
    func testPublishedSmallFilesMatchThePlan() async throws {
        try XCTSkipUnless(networkTests, "Set CANTIS_NETWORK_TESTS=1 to fetch published files")
        let plan = try MobilePack.sft.downloadPlan(catalog())
        let installed = folder.appending(path: "SFT")
        for file in plan where file.path.hasSuffix("/manifest.json") || file.path.hasSuffix("/main.hash") {
            let (temporary, response) = try await URLSession.shared.download(from: file.url)
            XCTAssertEqual((response as? HTTPURLResponse)?.statusCode, 200, file.url.absoluteString)
            try await MobileModelCheck.verify(file, at: temporary, folder: installed)
            let target = installed.appending(path: file.path)
            try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try FileManager.default.moveItem(at: temporary, to: target)
        }
        for file in plan {
            guard case let .stageWeights(manifest) = file.check else { continue }
            let stage = try JSONDecoder().decode(MobileModelCheck.StageManifest.self,
                                                 from: Data(contentsOf: installed.appending(path: manifest)))
            var request = URLRequest(url: file.url)
            request.httpMethod = "HEAD"
            let delegate = NoRedirects()
            let (_, response) = try await URLSession.shared.data(for: request, delegate: delegate)
            let http = try XCTUnwrap(response as? HTTPURLResponse)
            XCTAssertEqual(http.value(forHTTPHeaderField: "X-Linked-Size").flatMap(Int64.init), file.bytes, file.path)
            XCTAssertEqual(http.value(forHTTPHeaderField: "X-Linked-ETag")?.trimmingCharacters(in: CharacterSet(charactersIn: "\"")),
                           stage.weightsSHA256, "\(file.path) at the pinned commit is the file its manifest names")
        }
    }

    /// The real background session, delegate, checks and install, with a plan cut down to four small published
    /// files so no weights are fetched.
    func testBackgroundDownloadInstallsCheckedFiles() async throws {
        try XCTSkipUnless(networkTests, "Set CANTIS_NETWORK_TESTS=1 to fetch published files")
        let small = try MobilePack.sft.downloadPlan(catalog()).filter {
            $0.path.hasSuffix("/manifest.json") || $0.path.hasSuffix("Conditioner.aimodel/main.hash")
        }
        XCTAssertEqual(small.count, 4)
        let documents = folder.appending(path: "Documents", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: documents, withIntermediateDirectories: true)
        let downloads = MobileModelDownloads(root: folder.appending(path: "Model downloads"), documents: documents,
                                             identifier: "app.aer.cantis.tests.\(UUID())", plan: { _ in small })
        downloads.download(.sft)
        let deadline = Date.now.addingTimeInterval(90)
        while downloads.installs == 0, Date.now < deadline {
            if let message = downloads.activity?.stoppedMessage { XCTFail(message); return }
            try await Task.sleep(for: .milliseconds(250))
        }
        XCTAssertEqual(downloads.installs, 1, "The download should finish and install")
        XCTAssertNil(downloads.activity)
        for file in small {
            let installed = documents.appending(path: "SFT").appending(path: file.path)
            XCTAssertEqual(try MobileModelCheck.size(of: installed), file.bytes, file.path)
        }
        let excluded = try documents.appending(path: "SFT").resourceValues(forKeys: [.isExcludedFromBackupKey])
        XCTAssertEqual(excluded.isExcludedFromBackup, true, "Model folders stay out of iCloud backup")
        XCTAssertFalse(FileManager.default.fileExists(atPath: downloads.folders.job(.sft).path), "The staging folder goes")
    }

    /// A published file that doesn't match the plan stops the download, is set aside, and nothing is installed.
    func testAMismatchedDownloadStopsAndInstallsNothing() async throws {
        try XCTSkipUnless(networkTests, "Set CANTIS_NETWORK_TESTS=1 to fetch published files")
        let manifest = try XCTUnwrap(try MobilePack.sft.downloadPlan(catalog()).first { $0.path.hasSuffix("CoreAIAudioVAE/manifest.json") })
        let wrong = MobileModelFile(repo: manifest.repo, revision: manifest.revision, source: manifest.source, path: manifest.path,
                                    bytes: manifest.bytes, check: .sha256(String(repeating: "0", count: 64)))
        let documents = folder.appending(path: "Documents", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: documents, withIntermediateDirectories: true)
        let downloads = MobileModelDownloads(root: folder.appending(path: "Model downloads"), documents: documents,
                                             identifier: "app.aer.cantis.tests.\(UUID())", plan: { _ in [wrong] })
        downloads.download(.sft)
        let deadline = Date.now.addingTimeInterval(60)
        while downloads.activity?.stoppedMessage == nil, Date.now < deadline { try await Task.sleep(for: .milliseconds(250)) }
        let message = try XCTUnwrap(downloads.activity?.stoppedMessage)
        XCTAssertTrue(message.contains("didn’t match"), message)
        XCTAssertEqual(downloads.installs, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: documents.appending(path: "SFT").path), "Nothing partial is installed")
        XCTAssertFalse(FileManager.default.fileExists(atPath: downloads.folders.arrived(.sft).appending(path: wrong.path).path))
        downloads.cancel()
        XCTAssertNil(downloads.activity)
        XCTAssertFalse(FileManager.default.fileExists(atPath: downloads.folders.job(.sft).path), "Cancel removes what was fetched")
    }
}

private final class NoRedirects: NSObject, URLSessionTaskDelegate, Sendable {
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest) async -> URLRequest? { nil }
}
