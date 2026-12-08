import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

env.allowLocalModels = false;
env.useBrowserCache = true;

let transcriberPromise;

async function getTranscriber() {
  if (!transcriberPromise) {
    transcriberPromise = pipeline(
      "automatic-speech-recognition",
      "Xenova/whisper-base",
      {
        device: "wasm",
        dtype: "q8",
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
  const words = text.trim().split(/\s+/);
  const normalise = (word) => word.toLowerCase().replace(/^[^a-z0-9]+|[^a-z0-9]+$/gi, "");
  const output = [];

  for (let i = 0; i < words.length;) {
    let repeatedSize = 0;
    let repeatedCount = 0;

    for (let size = Math.min(12, Math.floor((words.length - i) / 3)); size >= 4; size--) {
      const phrase = words.slice(i, i + size).map(normalise).join(" ");
      if (!phrase) continue;
      let count = 1;
      while (i + (count + 1) * size <= words.length) {
        const next = words.slice(i + count * size, i + (count + 1) * size).map(normalise).join(" ");
        if (next !== phrase) break;
        count++;
      }
      if (count >= 3) {
        repeatedSize = size;
        repeatedCount = count;
        break;
      }
    }

    if (repeatedSize) {
      output.push(...words.slice(i, i + repeatedSize));
      i += repeatedSize * repeatedCount;
    } else {
      output.push(words[i]);
      i++;
    }
  }

  return output.join(" ").replace(/\s+([,.;!?])/g, "$1").trim();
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

    stage = "loading Whisper Base model";
    self.postMessage({
      type: "status",
      stage: "model",
      message: "Loading the improved Whisper Base model. Its first download is larger than the previous model…"
    });
    const transcriber = await getTranscriber();

    const samplesPerChunk = 30 * sampleRate;
    const totalChunks = Math.ceil(waveform.length / samplesPerChunk);
    const parts = [];

    stage = "running speech recognition";
    self.postMessage({
      type: "status",
      stage: "inference",
      message: "Whisper Base is transcribing " + Math.round(waveform.length / sampleRate) + " seconds of audio in " + totalChunks + " sections…"
    });

    for (let index = 0; index < totalChunks; index++) {
      const start = index * samplesPerChunk;
      const end = Math.min(start + samplesPerChunk, waveform.length);
      const chunk = waveform.slice(start, end);

      if (chunkRms(chunk) >= 0.001) {
        const result = await transcriber(chunk, {
          language: "english",
          task: "transcribe",
          repetition_penalty: 1.15,
          no_repeat_ngram_size: 3
        });
        const text = typeof result === "string" ? result : (result && result.text) || "";
        if (text.trim()) parts.push(cleanRepeatedSpeech(text.trim()));
      }

      self.postMessage({ type: "chunk-progress", current: index + 1, total: totalChunks });
    }

    const finalText = parts.join("\n\n").trim();
    if (!finalText) {
      throw new Error("Whisper Base completed but returned no words. Check that the video contains clear speech.");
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
