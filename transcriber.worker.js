import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

env.allowLocalModels = false;
env.useBrowserCache = true;

let transcriberPromise;

async function getTranscriber() {
  if (!transcriberPromise) {
    // Use the canonical Xenova Whisper model used in the Transformers.js
    // ASR examples. Avoid forcing a quantization override while diagnosing.
    transcriberPromise = pipeline(
      "automatic-speech-recognition",
      "Xenova/whisper-tiny",
      {
        device: "wasm",
        progress_callback: (progress) => {
          self.postMessage({ type: "progress", progress });
        }
      }
    ).catch((error) => {
      transcriberPromise = null;
      throw error;
    });
  }
  return transcriberPromise;
}

self.onmessage = async (event) => {
  let stage = "checking audio";
  try {
    const { audio, sampleRate } = event.data || {};
    if (!(audio instanceof ArrayBuffer)) {
      throw new Error("Audio transfer failed: the worker did not receive an ArrayBuffer.");
    }
    if (sampleRate !== 16000) {
      throw new Error("Audio sample rate is " + sampleRate + " Hz; Whisper requires 16000 Hz.");
    }

    const waveform = new Float32Array(audio);
    if (waveform.length < 16000) {
      throw new Error("Captured audio is empty or shorter than one second.");
    }
    let peak = 0;
    for (let i = 0; i < waveform.length; i += 100) {
      const value = Math.abs(waveform[i]);
      if (value > peak) peak = value;
    }
    if (peak < 0.00001) {
      throw new Error("The captured audio is silent. The video played, but its audio track was not captured.");
    }

    stage = "loading Whisper model";
    self.postMessage({ type: "status", stage: "model", message: "Loading Whisper model (first use can take a few minutes)…" });
    const transcriber = await getTranscriber();

    stage = "running speech recognition";
    self.postMessage({ type: "status", stage: "inference", message: "Audio received (" + Math.round(waveform.length / sampleRate) + " seconds). Transcribing on this device…" });

    const result = await transcriber(waveform, {
      chunk_length_s: 30,
      stride_length_s: 5
    });

    const text = typeof result === "string" ? result : (result && result.text) || "";
    if (!text.trim()) {
      throw new Error("Whisper completed but returned no words. Check that the video contains clear speech.");
    }
    self.postMessage({ type: "complete", text, chunks: result && result.chunks || [] });
  } catch (error) {
    transcriberPromise = null;
    self.postMessage({
      type: "error",
      message: "[" + stage + "] " + (error && error.message || String(error)),
      detail: error && error.stack || ""
    });
  }
};
