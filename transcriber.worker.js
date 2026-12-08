import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

env.allowLocalModels = false;
env.useBrowserCache = true;

let transcriberPromise;

async function getTranscriber() {
  if (!transcriberPromise) {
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
    if (waveform.length < sampleRate) {
      throw new Error("Captured audio is empty or shorter than one second.");
    }
    let peak = 0;
    for (let i = 0; i < waveform.length; i += 100) {
      peak = Math.max(peak, Math.abs(waveform[i]));
    }
    if (peak < 0.00001) {
      throw new Error("The captured audio is silent. The video played, but its audio track was not captured.");
    }

    stage = "loading Whisper model";
    self.postMessage({ type: "status", stage: "model", message: "Loading Whisper model (first use can take a few minutes)…" });
    const transcriber = await getTranscriber();

    // Process short, independent audio windows. This avoids the pipeline's
    // internal long-audio chunk/stride path, which was throwing subarray errors
    // on some mobile browsers.
    const samplesPerChunk = 30 * sampleRate;
    const totalChunks = Math.ceil(waveform.length / samplesPerChunk);
    const parts = [];

    stage = "running speech recognition";
    self.postMessage({
      type: "status",
      stage: "inference",
      message: "Audio received (" + Math.round(waveform.length / sampleRate) + " seconds). Transcribing in " + totalChunks + " short sections…"
    });

    for (let index = 0; index < totalChunks; index++) {
      const start = index * samplesPerChunk;
      const end = Math.min(start + samplesPerChunk, waveform.length);
      const chunk = waveform.slice(start, end);
      const result = await transcriber(chunk);
      const text = typeof result === "string" ? result : (result && result.text) || "";
      if (text.trim()) parts.push(text.trim());
      self.postMessage({
        type: "chunk-progress",
        current: index + 1,
        total: totalChunks
      });
    }

    const finalText = parts.join("\\n\\n").trim();
    if (!finalText) {
      throw new Error("Whisper completed but returned no words. Check that the video contains clear speech.");
    }
    self.postMessage({ type: "complete", text: finalText });
  } catch (error) {
    transcriberPromise = null;
    self.postMessage({
      type: "error",
      message: "[" + stage + "] " + (error && error.message || String(error)),
      detail: error && error.stack || ""
    });
  }
};
