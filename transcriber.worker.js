import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

env.allowLocalModels = false;
env.useBrowserCache = true;

let transcriberPromise;

self.onmessage = async (event) => {
  const { audio, sampleRate } = event.data || {};
  try {
    if (!(audio instanceof ArrayBuffer)) {
      throw new Error("The audio transfer failed. Please refresh the page and try again.");
    }
    if (sampleRate !== 16000) {
      throw new Error("Audio must be prepared at 16 kHz before transcription.");
    }

    // Make a standalone typed array for Transformers.js. Its ASR pipeline
    // accepts a Float32Array waveform, not a { raw, sampling_rate } wrapper.
    const waveform = new Float32Array(audio);
    if (waveform.length < 16000) {
      throw new Error("The captured audio is too short or empty.");
    }

    if (!transcriberPromise) {
      transcriberPromise = pipeline(
        "automatic-speech-recognition",
        "onnx-community/whisper-tiny",
        {
          dtype: "q8",
          device: "wasm",
          progress_callback: (progress) => {
            self.postMessage({ type: "progress", progress });
          }
        }
      );
    }

    self.postMessage({ type: "status", message: "Loading Whisper speech recognition…" });
    const transcriber = await transcriberPromise;
    self.postMessage({ type: "status", message: "Whisper is analysing the audio. Keep this page open…" });

    const result = await transcriber(waveform, {
      chunk_length_s: 30,
      stride_length_s: 5
    });

    const text = typeof result === "string" ? result : (result?.text || "");
    if (!text.trim()) {
      throw new Error("Whisper finished but did not detect any spoken words. Check that the video has audible speech.");
    }
    self.postMessage({ type: "complete", text, chunks: result?.chunks || [] });
  } catch (error) {
    transcriberPromise = null;
    self.postMessage({
      type: "error",
      message: error?.message || "The transcription engine could not start.",
      detail: error?.stack || ""
    });
  }
};
