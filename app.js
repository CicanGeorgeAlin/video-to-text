const fileInput = document.getElementById("video");
const video = document.getElementById("preview");
const urlInput = document.getElementById("videoUrl");
const startButton = document.getElementById("start");
const statusLine = document.getElementById("status");
const filename = document.getElementById("filename");
const resultPanel = document.getElementById("resultPanel");
const transcript = document.getElementById("transcript");
const copyButton = document.getElementById("copyTranscript");
const downloadButton = document.getElementById("downloadTranscript");
const progressWrap = document.getElementById("progressWrap");
const progressStage = document.getElementById("progressStage");
const progressPercent = document.getElementById("progressPercent");
const progressBar = document.getElementById("progressBar");
const progressNote = document.getElementById("progressNote");

let selectedFile = null;
let sourceMode = "file";
let objectUrl = null;
let worker = null;
let busy = false;

function setStatus(message) {
  statusLine.textContent = message;
}
function setBusy(value) {
  busy = value;
  startButton.disabled = value;
  startButton.textContent = value ? "Processing video…" : "Transcribe video";
}
function showProgress(stage, percent = null, note = "") {
  progressWrap.hidden = false;
  progressStage.textContent = stage;
  progressNote.textContent = note;
  if (percent === null) {
    progressPercent.textContent = "";
    progressBar.classList.add("indeterminate");
    progressBar.style.width = "38%";
  } else {
    const value = Math.max(0, Math.min(100, Math.round(percent)));
    progressPercent.textContent = value + "%";
    progressBar.classList.remove("indeterminate");
    progressBar.style.width = value + "%";
  }
}
function getWorker() {
  if (!worker) {
    worker = new Worker("./transcriber.worker.js?v=20261208-5", { type: "module" });
    worker.onmessage = ({ data }) => {
      if (data.type === "status") {
        setStatus(data.message);
        if (data.stage === "inference") showProgress("Transcribing speech", null, "Whisper is working on your device. This stage can take several minutes; keep this page open.");
        else if (data.stage === "model") showProgress("Loading speech model", null, "The first download may take a few minutes. Later runs may reuse the cached model.");
      }
      if (data.type === "chunk-progress") {
        const pct = Math.round((data.current / data.total) * 100);
        setStatus("Transcribing section " + data.current + " of " + data.total + "…");
        showProgress("Transcribing audio", pct, "Completed " + data.current + " of " + data.total + " audio sections.");
      }
      if (data.type === "progress") {
        const p = data.progress || {};
        if (p.status === "progress" && Number.isFinite(p.progress)) {
          const pct = Math.round(p.progress);
          setStatus("Downloading the speech model… " + pct + "%");
          showProgress("Downloading speech model", pct, "The model is being downloaded to your browser.");
        } else if (p.status === "done") {
          setStatus("Speech model ready. Starting transcription…");
          showProgress("Starting transcription", null, "Preparing the audio for speech recognition.");
        } else if (p.status === "initiate") {
          setStatus("Preparing speech model files…");
          showProgress("Preparing speech model", null, "Getting the model files ready.");
        }
      }
      if (data.type === "complete") {
        transcript.value = data.text || "No speech was detected.";
        resultPanel.hidden = false;
        setBusy(false);
        showProgress("Transcript ready", 100, "Your transcript is shown below. You can copy it or download it as a text file.");
        setStatus("Finished. Your video audio was processed in this browser.");
      }
      if (data.type === "error") {
        setBusy(false);
        progressBar.classList.remove("indeterminate");
        setStatus("Transcription failed: " + data.message + (data.detail ? " — " + data.detail.split("\n").slice(0, 2).join(" ") : ""));
      }
    };
    worker.onerror = (error) => {
      setBusy(false);
      setStatus("The transcription worker failed to load. Refresh the page and try again.");
      console.error(error);
    };
  }
  return worker;
}

fileInput.addEventListener("change", () => {
  selectedFile = fileInput.files?.[0] || null;
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  if (!selectedFile) {
    video.style.display = "none";
    filename.textContent = "";
    return;
  }
  if (!selectedFile.type.startsWith("video/")) {
    selectedFile = null;
    fileInput.value = "";
    setStatus("Please choose a video file.");
    return;
  }
  objectUrl = URL.createObjectURL(selectedFile);
  video.crossOrigin = "anonymous";
  video.src = objectUrl;
  sourceMode = "file";
  video.style.display = "block";
  filename.textContent = selectedFile.name;
  urlInput.value = "";
  resultPanel.hidden = true;
  setStatus("Video selected. Press Transcribe video when ready.");
});

urlInput.addEventListener("change", () => {
  const value = urlInput.value.trim();
  if (!value) return;
  let parsed;
  try { parsed = new URL(value); } catch {
    setStatus("Please paste a valid video URL beginning with https://");
    return;
  }
  if (!["https:", "http:"].includes(parsed.protocol)) {
    setStatus("Please use a public http or https video link.");
    return;
  }
  selectedFile = null;
  fileInput.value = "";
  sourceMode = "url";
  video.pause();
  video.crossOrigin = "anonymous";
  video.src = parsed.href;
  video.style.display = "block";
  filename.textContent = "Video link: " + parsed.hostname;
  resultPanel.hidden = true;
  setStatus("Loading video link… If it does not preview, the host may block browser access or the link may not point directly to a video file.");
  video.load();
  video.onloadedmetadata = () => setStatus("Video link loaded. Press Transcribe video when ready.");
  video.onerror = () => setStatus("This link could not be opened as a video. Use a direct MP4/WebM link that permits browser access, or upload the file.");
});

function resampleTo16k(buffer) {
  const targetRate = 16000;
  const channels = [];
  for (let c = 0; c < buffer.numberOfChannels; c++) channels.push(buffer.getChannelData(c));
  const sourceLength = buffer.length;
  const outputLength = Math.floor(sourceLength * targetRate / buffer.sampleRate);
  const output = new Float32Array(outputLength);
  const ratio = buffer.sampleRate / targetRate;
  for (let i = 0; i < outputLength; i++) {
    const position = i * ratio;
    const left = Math.floor(position);
    const right = Math.min(left + 1, sourceLength - 1);
    const fraction = position - left;
    let sample = 0;
    for (const channel of channels) {
      sample += channel[left] * (1 - fraction) + channel[right] * fraction;
    }
    output[i] = sample / channels.length;
  }
  return output;
}

async function captureVideoAudio(onProgress) {
  const capture = video.captureStream || video.mozCaptureStream;
  if (!capture) throw new Error("This browser cannot capture audio from the selected video. Try the latest Chrome browser.");
  const stream = capture.call(video);
  const audioTracks = stream.getAudioTracks();
  if (!audioTracks.length) {
    stream.getTracks().forEach(track => track.stop());
    throw new Error("No audio track was found in this video.");
  }
  const audioStream = new MediaStream(audioTracks);
  const mimeType = ["audio/webm;codecs=opus", "audio/webm"].find(type => MediaRecorder.isTypeSupported(type));
  if (!mimeType) throw new Error("This browser does not support audio recording for extraction.");
  const recorder = new MediaRecorder(audioStream, { mimeType });
  const chunks = [];
  recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
  const stopped = new Promise((resolve, reject) => {
    recorder.onstop = resolve;
    recorder.onerror = () => reject(new Error("Could not capture the video's audio."));
  });
  recorder.start(1000);
  const updateCaptureProgress = () => {
    if (Number.isFinite(video.duration) && video.duration > 0) {
      onProgress(Math.min(100, (video.currentTime / video.duration) * 100));
    }
  };
  video.addEventListener("timeupdate", updateCaptureProgress);
  onProgress(0);
  video.currentTime = 0;
  try {
    await video.play();
  } catch {
    recorder.stop();
    stream.getTracks().forEach(track => track.stop());
    throw new Error("Video playback was blocked. Press play on the preview once, then try again.");
  }
  await new Promise((resolve, reject) => {
    video.onended = resolve;
    video.onerror = () => reject(new Error("The video could not be decoded by this browser."));
  }).finally(() => {
    video.onended = null;
    video.onerror = null;
    video.removeEventListener("timeupdate", updateCaptureProgress);
  });
  onProgress(100);
  recorder.stop();
  await stopped;
  stream.getTracks().forEach(track => track.stop());
  return new Blob(chunks, { type: mimeType });
}

startButton.addEventListener("click", async () => {
  if (busy) return;
  if (!selectedFile && !(sourceMode === "url" && video.src)) {
    setStatus("Paste a direct video link or choose a video file first.");
    return;
  }
  if (!("MediaRecorder" in window) || !("AudioContext" in window || "webkitAudioContext" in window)) {
    setStatus("Your browser does not support local audio extraction. Please try an up-to-date Chrome browser.");
    return;
  }
  setBusy(true);
  resultPanel.hidden = true;
  try {
    if (video.readyState < 1) {
      setStatus("Loading video information…");
      await new Promise((resolve, reject) => {
        const onReady = () => { cleanup(); resolve(); };
        const onError = () => { cleanup(); reject(new Error("The browser could not read this video. Try another MP4 video.")); };
        const cleanup = () => {
          video.removeEventListener("loadedmetadata", onReady);
          video.removeEventListener("error", onError);
        };
        video.addEventListener("loadedmetadata", onReady, { once: true });
        video.addEventListener("error", onError, { once: true });
        video.load();
      });
    }
    const duration = Number.isFinite(video.duration) ? video.duration : 0;
    if (duration > 600) throw new Error("For this first test, videos must be 10 minutes or shorter.");
    if (!duration) throw new Error("The video duration could not be read. Wait for the preview to load, then try again.");
    setStatus("Capturing audio from your video…");
    showProgress("Capturing video audio", 0, "This stage plays the video from start to finish. Keep the page open.");
    const audioBlob = await captureVideoAudio((pct) => {
      showProgress("Capturing video audio", pct, "Reading the video audio in real time. This takes approximately as long as the video.");
    });
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    const context = new AudioContextClass();
    try {
      const decoded = await context.decodeAudioData(await audioBlob.arrayBuffer());
      showProgress("Preparing audio", null, "Converting the captured sound into the format Whisper needs.");
      const audio16k = resampleTo16k(decoded);
      if (!audio16k.length) throw new Error("No usable audio was found in this video.");
      showProgress("Audio ready", 100, "Audio captured successfully. Loading Whisper next.");
      setStatus("Audio ready. Loading the speech recognition model…");
      showProgress("Sending audio to Whisper", 100, "Audio is ready. Waiting for the speech model.");
      getWorker().postMessage({ audio: audio16k.buffer, sampleRate: 16000 }, [audio16k.buffer]);
    } finally {
      await context.close();
    }
  } catch (error) {
    setBusy(false);
    setStatus(error?.message || "Something went wrong while preparing this video.");
  }
});

copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(transcript.value);
    setStatus("Transcript copied to clipboard.");
  } catch {
    transcript.select();
    setStatus("Select the transcript and copy it using your browser menu.");
  }
});

downloadButton.addEventListener("click", () => {
  const blob = new Blob([transcript.value], { type: "text/plain;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "videototext-transcript.txt";
  link.click();
  URL.revokeObjectURL(link.href);
});
