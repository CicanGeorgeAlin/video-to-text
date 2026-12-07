import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2";

env.allowLocalModels = false;
env.useBrowserCache = true;

let transcriberPromise;

self.onmessage = async (event) => {
  const { audio, sampleRate } = event.data;
  try {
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
    self.postMessage({ type: "status", message: "Preparing the transcription model…" });
    const transcriber = await transcriberPromise;
    self.postMessage({ type: "status", message: "Transcribing locally on this device…" });
    // Audio is already resampled to 16 kHz in the browser.
    // Transformers.js v3 expects a Float32Array directly for raw audio.
    const waveform = new Float32Array(audio);
    if (sampleRate !== 16000) {
      throw new Error("Audio must be resampled to 16 kHz before transcription.");
    }
    const result = await transcriber(
      waveform,
      { chunk_length_s: 30, stride_length_s: 5 }
    );
    self.postMessage({ type: "complete", text: result.text || "", chunks: result.chunks || [] });
  } catch (error) {
    transcriberPromise = null;
    self.postMessage({ type: "error", message: error?.message || "The transcription engine could not start." });
  }
};
