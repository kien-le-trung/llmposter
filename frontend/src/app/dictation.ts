const silenceMs = 5_000;

interface Recognition {
  continuous: boolean;
  onstart: (() => void) | null;
  onspeechstart: (() => void) | null;
  onspeechend: (() => void) | null;
  onresult: ((event: SpeechRecognitionEvent) => void) | null;
  onerror: ((event: SpeechRecognitionErrorEvent) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
  abort(): void;
}

export function recognitionConstructor() {
  const browser = window as Window & {
    SpeechRecognition?: new () => Recognition;
    webkitSpeechRecognition?: new () => Recognition;
  };
  return browser.SpeechRecognition ?? browser.webkitSpeechRecognition;
}

export function createDictation(recognition: Recognition, callbacks: {
  onStart: () => void;
  onText: (text: string) => void;
  onLevel: (level: number) => void;
  onEnd: (message: string) => void;
}) {
  let stream: MediaStream | undefined;
  let audioContext: AudioContext | undefined;
  let analyser: AnalyserNode | undefined;
  let waveformFrame: number | undefined;
  let silenceTimer: number | undefined;
  let restartTimer: number | undefined;
  let recognizing = false;
  let started = false;
  let stopping = false;
  let finished = false;
  let disposed = false;
  let message = "";

  function releaseMicrophone() {
    if (waveformFrame !== undefined) window.cancelAnimationFrame(waveformFrame);
    if (audioContext) void audioContext.close().catch(() => {});
    stream?.getTracks().forEach((track) => track.stop());
    waveformFrame = undefined;
    analyser = undefined;
    audioContext = undefined;
    stream = undefined;
  }

  function finish() {
    if (finished) return;
    finished = true;
    if (!disposed) callbacks.onEnd(message);
  }

  function stop() {
    if (stopping || finished) return;
    stopping = true;
    window.clearTimeout(silenceTimer);
    window.clearTimeout(restartTimer);
    releaseMicrophone();
    callbacks.onLevel(0);
    if (recognizing) recognition.stop();
    else finish();
  }

  function startSilenceTimer() {
    window.clearTimeout(silenceTimer);
    silenceTimer = window.setTimeout(stop, silenceMs);
  }

  function startRecognition() {
    try {
      recognition.start();
      recognizing = true;
    } catch {
      message = "Could not start dictation. Try again or type your comment.";
      stop();
    }
  }

  function showWaveform(input: AnalyserNode) {
    const samples = new Float32Array(input.fftSize);
    let level = 0;
    function update() {
      input.getFloatTimeDomainData(samples);
      const meanSquare = samples.reduce((sum, sample) => sum + sample * sample, 0) / samples.length;
      const amplitude = Math.min(1, Math.sqrt(meanSquare) * 7);
      level = level * 0.65 + amplitude * 0.35;
      callbacks.onLevel(level);
      waveformFrame = window.requestAnimationFrame(update);
    }
    waveformFrame = window.requestAnimationFrame(update);
  }

  recognition.continuous = true;
  recognition.onstart = () => {
    if (stopping || started) return;
    started = true;
    if (analyser) showWaveform(analyser);
    startSilenceTimer();
    callbacks.onStart();
  };
  recognition.onspeechstart = () => {
    window.clearTimeout(silenceTimer);
    silenceTimer = undefined;
  };
  recognition.onspeechend = () => {
    if (!stopping) startSilenceTimer();
  };
  recognition.onresult = (event) => {
    if (disposed || finished) return;
    const parts = [];
    for (let index = event.resultIndex; index < event.results.length; index += 1) {
      const result = event.results[index];
      if (result.isFinal) parts.push(result[0].transcript.trim());
    }
    const text = parts.filter(Boolean).join(" ");
    if (text) callbacks.onText(text);
  };
  recognition.onerror = (event) => {
    if (stopping || event.error === "no-speech") return;
    message = event.error === "not-allowed" || event.error === "service-not-allowed"
      ? "Microphone access was denied. Allow access in your browser or type your comment."
      : "Dictation failed. Try again or type your comment.";
    stop();
  };
  recognition.onend = () => {
    recognizing = false;
    if (stopping) {
      finish();
      return;
    }
    // Browsers can close recognition before the player's pause is over.
    if (silenceTimer === undefined) startSilenceTimer();
    restartTimer = window.setTimeout(startRecognition, 100);
  };

  async function start() {
    if (navigator.mediaDevices?.getUserMedia && typeof AudioContext !== "undefined") {
      try {
        const context = new AudioContext();
        audioContext = context;
        void context.resume().catch(() => {});
        const microphone = await navigator.mediaDevices.getUserMedia({ audio: true });
        if (stopping) {
          microphone.getTracks().forEach((track) => track.stop());
          return;
        }
        stream = microphone;
        analyser = context.createAnalyser();
        analyser.fftSize = 512;
        context.createMediaStreamSource(stream).connect(analyser);
      } catch (error) {
        releaseMicrophone();
        if (stopping) return;
        if (error instanceof DOMException && error.name === "NotAllowedError") {
          message = "Microphone access was denied. Allow access in your browser or type your comment.";
          stop();
          return;
        }
      }
    }
    startRecognition();
  }

  function dispose() {
    disposed = true;
    stopping = true;
    window.clearTimeout(silenceTimer);
    window.clearTimeout(restartTimer);
    if (recognizing) recognition.abort();
    releaseMicrophone();
    finish();
  }

  return { start, stop, dispose, get active() { return !finished; } };
}
