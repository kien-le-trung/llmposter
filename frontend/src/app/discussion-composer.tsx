import { FormEvent, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createDictation, recognitionConstructor } from "./dictation";
import type { ReactNode, Ref } from "react";

const commentLimit = 500;
const listeningStatus = "Listening…";

export function DiscussionComposer({ draft, onChange, busy, onSubmit, inputRef, replyPreview }: {
  draft: string;
  onChange: (value: string) => void;
  busy: boolean;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
  inputRef: Ref<HTMLTextAreaElement>;
  replyPreview: ReactNode;
}) {
  const latestDraft = useRef(draft);
  const session = useRef<ReturnType<typeof createDictation> | null>(null);
  const waveform = useRef<HTMLSpanElement>(null);
  const [supported, setSupported] = useState(false);
  const [listening, setListening] = useState(false);
  const [status, setStatus] = useState("");

  useEffect(() => { setSupported(Boolean(recognitionConstructor())); }, []);
  useLayoutEffect(() => { latestDraft.current = draft; }, [draft]);
  useLayoutEffect(() => () => { session.current?.dispose(); }, []);

  function toggleDictation() {
    if (session.current?.active) {
      session.current.stop();
      if (session.current.active) setStatus("Finishing dictation…");
      return;
    }
    const Constructor = recognitionConstructor();
    if (!Constructor || busy) return;
    session.current?.dispose();
    setListening(true);
    setStatus("Starting microphone...");

    let receivedText = false;
    let shortened = false;
    session.current = createDictation(new Constructor(), {
      onStart() {
        setStatus(listeningStatus);
      },
      onText(text) {
        receivedText = true;
        const current = latestDraft.current;
        const separator = current && !/\s$/.test(current) ? " " : "";
        const combined = current + separator + text;
        shortened ||= combined.length > commentLimit;
        latestDraft.current = combined.slice(0, commentLimit);
        onChange(latestDraft.current);
      },
      onLevel(level) {
        waveform.current?.style.setProperty("--mic-level", level.toFixed(3));
      },
      onEnd(message) {
        setListening(false);
        setStatus(message || (shortened ? "Dictation shortened to fit the 500-character limit."
          : !receivedText ? "No speech detected. Try again." : ""));
      },
    });
    void session.current.start();
  }

  return <form className="game-form" onSubmit={(event) => {
    if (session.current?.active) event.preventDefault();
    else onSubmit(event);
  }}>
    {replyPreview}
    <label className="field"><span>Your comment</span>
      <textarea ref={inputRef} maxLength={commentLimit} value={draft} disabled={busy}
        onChange={(event) => {
          latestDraft.current = event.target.value;
          if (!listening) setStatus("");
          onChange(event.target.value);
        }}
        placeholder="Ask a question or share a suspicion..." />
    </label>
    <div className="composer-actions"><span>{draft.length}/{commentLimit}</span>
      <div className="actions">
        {supported && <button type="button" className="secondary-button" disabled={busy}
          onClick={toggleDictation}>{listening ? "Stop dictation" : "Dictate"}</button>}
        <button type="submit" disabled={busy || listening || !draft.trim()}>{busy ? "Sending..." : "Send"}</button>
      </div>
    </div>
    <p className="game-status dictation-status" role="status" hidden={!status}>
      {status === listeningStatus && <span className="dictation-waveform" aria-hidden="true" ref={waveform}>
        <span /><span /><span /><span /><span />
      </span>}
      {status}
    </p>
  </form>;
}
