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

function cleanRepeatedSpeech(text) {
  // Whisper can loop a phrase when a chunk contains silence or unclear audio.
  // Collapse only an exact repeated run of 5–12 words occurring at least 3 times.
  const tokens = text.split(/(\\s+)/);
  const words = [];
  for (let i = 0; i < tokens.length; i++) {
    if (tokens[i] && !/^\\s+$/.test(tokens[i])) words.push({ tokenIndex: i, value: tokens[i] });
  }
  const remove = new Set();
  for (let start = 0; start < words.length; start++) {
    for (let size = 5; size <= 12 && start + size * 3 <= words.length; size++) {
      const norm = (v) => v.toLowerCase().replace(/^[^\\p{L}\\p{N}]+|[^\\p{L}\\p{N}]+$/gu, "");
      const phrase = words.slice(start, start + size).map(x => norm(x.value)).join(" ");
      if (!phrase.trim()) continue;
      let repeats = 1;
      while (start + (repeats + 1) * size <= words.length) {
        const next = words.slice(start + repeats * size, start + (repeats + 1) * size).map(x => norm(x.value)).join(" ");
        if (next !== phrase) break;
        repeats++;
      }
      if (repeats >= 3) {
        for (let n = 1; n < repeats; n++) {
          for (let j = 0; j < size; j++) remove.add(words[start + n * size + j].tokenIndex);
        }
        start += repeats * size - 1;
        break;
      }
    }
  }
  return tokens.filter((_, i) => !remove.has(i)).join("").replace(/\\s+([,.;!?])/g, "$1").trim();
}

function chunkRms(samples) {
  let sum = 0;
  for (let i = 0; i < samples.length; i += 4) sum += samples[i] * samples[i];
  return Math.sqrt(sum / Math.max(1, Math.ceil(samples.length / 4)));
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
      // Skip near-silent sections rather than asking Whisper to invent words.
      if (chunkRms(chunk) >= 0.001) {
        const result = await transcriber(chunk);
        const text = typeof result === "string" ? result : (result && result.text) || "";
        if (text.trim()) parts.push(cleanRepeatedSpeech(text.trim()));
      }
      self.postMessage({
        type: "chunk-progress",
        current: index + 1,
        total: totalChunks
      });
    }

    const finalText = parts.join("\n\n").trim();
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
