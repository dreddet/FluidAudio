import AVFoundation
@preconcurrency import CoreML
import Foundation

/// Pure chunk-layout math for the unified offline (15 s window) batch path.
///
/// Long audio is split into frame-aligned windows that fit the fixed 15 s
/// encoder export, overlapping by 2 s so adjacent windows can be merged with
/// `ChunkProcessor.mergeChunks` (the same overlap-dedup machinery the TDT
/// pipeline uses).
struct UnifiedBatchLayout {
    let config: UnifiedConfig

    /// Fixed encoder window (15 s @ 16 kHz).
    var windowSamples: Int { 15 * config.sampleRate }
    /// Frame-aligned audio decoded per window.
    var chunkSamples: Int { windowSamples / config.frameSamples * config.frameSamples }
    /// Frame-aligned overlap between adjacent windows (2 s).
    var overlapSamples: Int {
        let requested = 2 * config.sampleRate
        return min(requested, chunkSamples / 2) / config.frameSamples * config.frameSamples
    }
    var strideSamples: Int { chunkSamples - overlapSamples }

    /// Start offsets (frame-aligned) of every window needed to cover `totalSamples`.
    func chunkStarts(totalSamples: Int) -> [Int] {
        guard totalSamples > 0 else { return [] }
        var starts = [0]
        var start = strideSamples
        while start < totalSamples {
            // A window is only needed if it adds samples beyond the previous one.
            if start + overlapSamples < totalSamples {
                starts.append(start)
            }
            start += strideSamples
        }
        return starts
    }
}

/// Offline batch ASR manager for Parakeet Unified 0.6B (FastConformer-RNNT).
///
/// Uses the full-attention 15 s offline encoder (better WER than the chunked
/// streaming export: 1.82% vs 2.15% on LibriSpeech test-clean) and transcribes
/// long audio with overlapping windows: each window is decoded independently
/// with a fresh RNNT state, then adjacent token streams are merged on the 2 s
/// overlap via `ChunkProcessor.mergeChunks` (time-tolerant token matching with
/// SentencePiece word-boundary splicing).
public actor UnifiedAsrManager {
    private let logger = AppLogger(category: "UnifiedOffline")

    private var encoder: MLModel?
    private var decoder: MLModel?
    private var jointDecision: MLModel?
    private var rnntDecoder: UnifiedRnntDecoder?
    private var tokenizer: Tokenizer?

    // Log-mel features are computed natively in Swift (`AudioMelSpectrogram` +
    // NeMo per_feature normalization); the model ships no CoreML preprocessor.
    private var swiftMel: UnifiedMelExtractor?

    private let audioConverter = AudioConverter()
    public let config: UnifiedConfig
    public let encoderPrecision: UnifiedEncoderPrecision
    private let layout: UnifiedBatchLayout

    // Buffered audio for the StreamingAsrManager conformance (batch-on-finish).
    private var bufferedSamples: [Float] = []
    private var lastTranscript: String = ""
    private var partialCallback: (@Sendable (String) -> Void)?

    public private(set) var mlConfiguration: MLModelConfiguration

    public init(
        configuration: MLModelConfiguration? = nil,
        config: UnifiedConfig = UnifiedConfig(),
        encoderPrecision: UnifiedEncoderPrecision = .int8
    ) {
        self.mlConfiguration = configuration ?? MLModelConfigurationUtils.defaultConfiguration()
        self.config = config
        self.encoderPrecision = encoderPrecision
        self.layout = UnifiedBatchLayout(config: config)
    }

    // MARK: - Loading

    /// Load models from a directory containing the parakeet_unified_* bundles and vocab.json.
    public func loadModels(from directory: URL) async throws {
        logger.info("Loading Parakeet Unified offline CoreML models from \(directory.path)...")

        let names = ModelNames.ParakeetUnified.self
        // See StreamingUnifiedAsrManager: per-token decoder/joint stay on CPU;
        // only the encoder uses ANE/GPU. Mel is computed in Swift.
        let cpuConfig = MLModelConfiguration()
        cpuConfig.computeUnits = .cpuOnly
        // int8 encoders must not route to the GPU: under `.all` CoreML sends
        // the quantized ops to MPSGraph, which fails its MLIR pass and
        // aborts ("MPSGraphExecutable.mm: Error: MLIR pass manager failed").
        // Coerce the known-bad int8 default to CPU+ANE; fp16 runs fine on the
        // GPU, so its `.all` choice is left untouched.
        let encoderConfig: MLModelConfiguration
        if encoderPrecision == .int8, mlConfiguration.computeUnits == .all {
            encoderConfig = MLModelConfiguration()
            encoderConfig.computeUnits = .cpuAndNeuralEngine
        } else {
            encoderConfig = mlConfiguration
        }
        self.encoder = try await MLModel.load(
            contentsOf: directory.appendingPathComponent(
                names.offlineEncoderFile(precision: encoderPrecision)),
            configuration: encoderConfig
        )
        self.decoder = try await MLModel.load(
            contentsOf: directory.appendingPathComponent(names.decoderFile),
            configuration: cpuConfig
        )
        self.jointDecision = try await MLModel.load(
            contentsOf: directory.appendingPathComponent(names.jointDecisionFile),
            configuration: cpuConfig
        )
        self.tokenizer = try Tokenizer(vocabPath: directory.appendingPathComponent(names.vocab))
        self.rnntDecoder = try UnifiedRnntDecoder(
            decoderModel: decoder!, jointDecisionModel: jointDecision!, config: config
        )
        self.swiftMel = UnifiedMelExtractor(windowSamples: layout.windowSamples, nMels: config.melFeatures)

        logger.info("Parakeet Unified offline models loaded (15 s window, 2 s overlap).")
    }

    /// Download models from HuggingFace (if needed) and load them.
    /// Uses the "offline" variant set, which includes the full-attention
    /// 15 s encoder instead of the streaming one.
    public func loadModels(
        to directory: URL? = nil,
        configuration: MLModelConfiguration? = nil,
        progressHandler: ProgressHandler? = nil
    ) async throws {
        if let configuration {
            self.mlConfiguration = configuration
        }

        let repo = Repo.parakeetUnified
        let modelsBaseDir =
            directory
            ?? FileManager.default.urls(
                for: .applicationSupportDirectory, in: .userDomainMask
            ).first!
            .appendingPathComponent("FluidAudio", isDirectory: true)
            .appendingPathComponent("Models", isDirectory: true)

        let cacheDir = modelsBaseDir.appendingPathComponent(repo.folderName)
        let encoderPath = cacheDir.appendingPathComponent(
            ModelNames.ParakeetUnified.offlineEncoderFile(precision: encoderPrecision))

        if !FileManager.default.fileExists(atPath: encoderPath.path) {
            logger.info("Downloading Parakeet Unified offline models to \(modelsBaseDir.path)...")
            try await ModelHub.download(
                repo, to: modelsBaseDir,
                variant: encoderPrecision == .fp16 ? "offline-fp16" : "offline",
                progressHandler: progressHandler)
        } else {
            logger.info("Using cached Parakeet Unified offline models at \(cacheDir.path)")
        }

        try await loadModels(from: cacheDir)
    }

    // MARK: - Batch API

    /// Transcribe 16 kHz mono samples of arbitrary length using overlapping
    /// 15 s windows.
    public func transcribe(_ samples: [Float]) async throws -> String {
        guard let tokenizer = tokenizer else { throw ASRError.notInitialized }
        let merged = try await mergedTokenWindows(samples, tokenizer: tokenizer)
        return tokenizer.decode(ids: merged.map(\.token))
    }

    /// Like `transcribe(_:)`, but also returns per-token timings (start/end seconds + confidence)
    /// for the same merged token stream — so callers can build sentence segments, align diarization,
    /// and seek playback without a separate forced-alignment pass. Frame→seconds uses the same
    /// `frameSamples / sampleRate` (80 ms) constant as the TDT path. RNNT tokens carry no intrinsic
    /// duration; each token's `endTime` is its start + one frame (NOT back-filled to the next
    /// token's start — that would erase the silence gaps a downstream sentence segmenter relies on
    /// to detect pauses, collapsing everything across a quiet stretch into one giant segment).
    public func transcribeWithTokenTimings(_ samples: [Float]) async throws
        -> (text: String, tokenTimings: [TokenTiming])
    {
        guard let tokenizer = tokenizer else { throw ASRError.notInitialized }
        let merged = try await mergedTokenWindows(samples, tokenizer: tokenizer)
        let text = tokenizer.decode(ids: merged.map(\.token))
        let secondsPerFrame = Double(config.frameSamples) / Double(config.sampleRate)
        var timings: [TokenTiming] = []
        timings.reserveCapacity(merged.count)
        for w in merged {
            guard let piece = tokenizer.piece(forId: w.token) else { continue }
            let start = Double(w.timestamp) * secondsPerFrame
            timings.append(
                TokenTiming(
                    token: piece, tokenId: w.token,
                    startTime: start, endTime: start + secondsPerFrame,
                    confidence: w.confidence))
        }
        return (text, timings)
    }

    /// Full overlapping-window decode → merged, seam-deduped token stream. Shared by the text-only
    /// and timed transcribe paths so both see identical tokens.
    private func mergedTokenWindows(_ samples: [Float], tokenizer: Tokenizer) async throws
        -> [ChunkProcessor.TokenWindow]
    {
        var merged: [ChunkProcessor.TokenWindow] = []
        // Reuse the TDT overlap merger to dedupe adjacent windows.
        let merger = ChunkProcessor(audioSamples: samples)
        let spliceSafeTokenIds = ChunkProcessor.spliceSafeTokenIds(vocabulary: tokenizer.vocabulary)
        let caseVariantIds = ChunkProcessor.caseVariantCanonicalIds(vocabulary: tokenizer.vocabulary)

        // Fixed-stride 15 s / 2 s grid. Silence-aligned starts were measured to
        // cost ~1 WER point on the 15 s offline encoder (Earnings-22 long-form)
        // with no artifact benefit, so the seam artifacts (#706) are handled
        // purely by the merge: case-folded matching + word-level collapse below.
        for chunkStart in layout.chunkStarts(totalSamples: samples.count) {
            let chunkEnd = min(chunkStart + layout.chunkSamples, samples.count)
            let windowTokens = try await transcribeWindow(
                samples: samples, chunkStart: chunkStart, chunkEnd: chunkEnd
            )
            merged =
                merged.isEmpty
                ? windowTokens
                : merger.mergeChunks(
                    merged,
                    windowTokens,
                    spliceSafeTokenIds: spliceSafeTokenIds,
                    caseVariantIds: caseVariantIds
                )
        }

        merged.sort { $0.timestamp < $1.timestamp }
        return merger.collapseSeamWordDuplicates(merged, vocabulary: tokenizer.vocabulary)
    }

    /// Transcribe an audio buffer (any format; resampled to 16 kHz mono).
    public func transcribe(_ buffer: AVAudioPCMBuffer) async throws -> String {
        let samples = try audioConverter.resampleBuffer(buffer)
        return try await transcribe(samples)
    }

    private func transcribeWindow(
        samples: [Float], chunkStart: Int, chunkEnd: Int
    ) async throws -> [ChunkProcessor.TokenWindow] {
        guard let swiftMel = swiftMel, let encoder = encoder, let rnntDecoder = rnntDecoder
        else {
            throw ASRError.notInitialized
        }

        let validCount = chunkEnd - chunkStart

        // Window → mel (native Swift `AudioMelSpectrogram` + per_feature norm).
        var buffer = [Float](repeating: 0, count: layout.windowSamples)
        samples.withUnsafeBufferPointer { src in
            buffer.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress!.update(from: src.baseAddress! + chunkStart, count: validCount)
            }
        }
        let (mel, melLength) = try swiftMel.features(window: buffer, validCount: validCount)

        let encoderOutput = try await encoder.prediction(
            from: UnifiedEncoderFeatureProvider(mel: mel, melLength: melLength)
        )
        guard let encoded = encoderOutput.featureValue(for: "encoder")?.multiArrayValue,
            let encodedLength = encoderOutput.featureValue(for: "encoder_length")?.multiArrayValue
        else {
            throw ASRError.processingFailed("Unified encoder failed to produce output")
        }

        // Each window decodes independently from a fresh RNNT state; the
        // overlap merge reconciles the seams (same design as the TDT path).
        try rnntDecoder.reset()
        let encoderLength = min(encodedLength[0].intValue, encoded.shape[2].intValue)
        let emissions = try rnntDecoder.decode(
            encoded: encoded,
            frameRange: 0..<encoderLength,
            globalFrameOffset: chunkStart / config.frameSamples
        )
        return emissions.map { (token: $0.token, timestamp: $0.frame, confidence: $0.prob, duration: 0) }
    }

    // MARK: - Reset / Cleanup

    public func reset() async throws {
        bufferedSamples.removeAll()
        lastTranscript = ""
        try rnntDecoder?.reset()
    }

    public func cleanup() async {
        try? await reset()
        encoder = nil
        decoder = nil
        jointDecision = nil
        rnntDecoder = nil
        swiftMel = nil
        tokenizer = nil
        logger.info("UnifiedAsrManager resources cleaned up")
    }
}

// MARK: - StreamingAsrManager Conformance (batch-on-finish)

/// Conformance so the offline batch path is reachable through the same
/// engine-variant plumbing (CLI `--parakeet-variant parakeet-unified-offline-15s`).
/// Audio is buffered as it arrives and transcribed in one overlapping-window
/// batch at `finish()` — there are no incremental partial results.
extension UnifiedAsrManager: StreamingAsrManager {
    public var displayName: String {
        "Parakeet Unified 0.6B (offline 15s batch)"
    }

    public func loadModels() async throws {
        try await loadModels(to: nil, configuration: nil, progressHandler: nil)
    }

    public func appendAudio(_ buffer: AVAudioPCMBuffer) throws {
        let converted = try audioConverter.resampleBuffer(buffer)
        bufferedSamples.append(contentsOf: converted)
    }

    public func processBufferedAudio() async throws {
        // Batch engine: all decoding happens in finish().
    }

    public func finish() async throws -> String {
        let transcript = try await transcribe(bufferedSamples)
        bufferedSamples.removeAll()
        lastTranscript = transcript
        partialCallback?(transcript)
        return transcript
    }

    public func getPartialTranscript() -> String {
        lastTranscript
    }

    public func setPartialTranscriptCallback(_ callback: @escaping @Sendable (String) -> Void) {
        self.partialCallback = callback
    }
}
