"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { type Encoder, FPS, generate, getInfo, type Run, type Segment, vote } from "@/lib/api";
import { ALL, GROUPS } from "@/lib/prompts";
import { Stage } from "@/lib/stage";

type Mode = "compare" | "live" | "blind";
type Round = { ids: string[]; segments: Segment[]; seed: number; voted?: string };
type Job = { ids: string[]; segments: Segment[]; seed: number; session?: string; cut?: number };

const MODES: { id: Mode; label: string }[] = [
  { id: "compare", label: "Compare" },
  { id: "live", label: "Live" },
  { id: "blind", label: "Blind test" },
];
const randomSeed = () => Math.floor(Math.random() * 10000);

export default function Page() {
  const host = useRef<HTMLDivElement>(null);
  const stage = useRef<Stage>(null);
  const scrub = useRef<HTMLInputElement>(null);
  const clock = useRef<HTMLSpanElement>(null);
  /** Goes up on every mode change, so late answers for the previous mode are dropped. */
  const turn = useRef(0);
  const live = useRef({ on: false, session: "", text: "", queued: "", busy: false, seed: 0, lag: 0.3 });

  const [encoders, setEncoders] = useState<Encoder[]>([]);
  const [pair, setPair] = useState<string[]>([]);
  const [mode, setMode] = useState<Mode>("compare");
  const [segments, setSegments] = useState<Segment[]>(GROUPS[2].items[0]);
  const [seed, setSeed] = useState(7);
  const [runs, setRuns] = useState<Run[]>([]);
  const [shown, setShown] = useState<Segment[]>([]);
  const [part, setPart] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [overlay, setOverlay] = useState(false);
  const [liveText, setLiveText] = useState("");
  const [round, setRound] = useState<Round>();
  const [tally, setTally] = useState<Record<string, number>>({});

  const run = useCallback(async (job: Job) => {
    const mine = turn.current;
    setBusy(true);
    setError("");
    try {
      const out = await generate({ ...job, encoders: job.ids });
      if (mine !== turn.current) return;
      stage.current?.append(out.cut, out.poses);
      setRuns(out.runs);
      return out;
    } catch (e) {
      if (mine === turn.current) setError(e instanceof Error ? e.message : "The server did not answer.");
    } finally {
      if (mine === turn.current) setBusy(false);
    }
  }, []);

  const compare = useCallback(
    async (ids: string[], segs: Segment[], s: number) => {
      const clean = segs.filter((x) => x.text.trim());
      if (!clean.length) return;
      if (await run({ ids, segments: clean, seed: s })) {
        setShown(clean);
        setPlaying(true);
      }
    },
    [run],
  );

  /** Extends the live motion. A new prompt replaces everything after the frame being shown. */
  const extendLive = useCallback(
    async (text: string, isNew: boolean) => {
      const l = live.current;
      if (l.busy) {
        if (isNew) l.queued = text;
        return;
      }
      l.busy = true;
      // Splice where playback will be when the answer arrives, or the figures would jump.
      const cut = isNew && l.session ? Math.ceil(stage.current!.frame + l.lag * FPS) + 4 : undefined;
      const sent = performance.now();
      const out = await run({
        ids: pair,
        segments: [{ text, frames: l.session ? 60 : 120 }],
        seed: l.seed,
        session: l.session || undefined,
        cut,
      });
      l.busy = false;
      l.lag = 0.5 * l.lag + 0.5 * ((performance.now() - sent) / 1000);
      if (!l.on) return;
      if (out) {
        l.session = out.session;
        l.text = text;
        if (isNew) setShown([{ text, frames: 0 }]);
      } else l.on = false;
      if (l.queued) {
        const next = l.queued;
        l.queued = "";
        extendLive(next, true);
      }
    },
    [pair, run],
  );

  const nextRound = useCallback(async () => {
    const ids = Math.random() < 0.5 ? pair : [pair[1], pair[0]];
    const next = { ids, segments: ALL[Math.floor(Math.random() * ALL.length)], seed: randomSeed() };
    setRound(undefined);
    if (await run(next)) {
      setShown(next.segments);
      setRound(next);
      setPlaying(true);
    }
  }, [pair, run]);

  useEffect(() => {
    const s = new Stage(host.current!);
    stage.current = s;
    Promise.all([getInfo(), s.load()])
      .then(([info]) => {
        setEncoders(info.encoders);
        const ids = info.encoders.map((e) => e.id);
        const first = [ids[0], ids[1] ?? ids[0]];
        setPair(first);
        compare(first, GROUPS[2].items[0], 7);
      })
      .catch(() => setError("The motion server is not reachable. Start ardy_lite.serve, then reload."));
    return () => s.dispose();
  }, [compare]);

  useEffect(() => {
    const s = stage.current;
    if (!s) return;
    s.onFrame = (frame, total) => {
      if (scrub.current) {
        scrub.current.max = String(total - 1);
        scrub.current.value = String(frame);
      }
      if (clock.current) clock.current.textContent = `${(frame / FPS).toFixed(1)} / ${(total / FPS).toFixed(1)} s`;
      let end = 0;
      const at = shown.findIndex((x) => frame < (end += x.frames));
      setPart(at < 0 ? Math.max(shown.length - 1, 0) : at);
      const l = live.current;
      if (l.on && l.session && !l.busy && total - frame < 45) extendLive(l.text, false);
    };
  }, [shown, extendLive]);

  useEffect(() => {
    if (stage.current) Object.assign(stage.current, { playing, speed, loop: mode !== "live" });
  }, [playing, speed, mode]);

  const changeMode = (next: Mode) => {
    if (next === mode) return;
    turn.current++;
    setBusy(false);
    live.current.on = false;
    live.current = { on: false, session: "", text: "", queued: "", busy: false, seed: 0, lag: live.current.lag };
    setMode(next);
    setRound(undefined);
    setOverlay(false);
    stage.current?.setOverlay(false);
    if (next === "blind") nextRound();
    else if (mode === "blind") compare(pair, segments, seed); // the blind figures may be in swapped order
  };

  const sendLive = (text: string) => {
    if (!text.trim()) return;
    if (!live.current.on) live.current = { ...live.current, on: true, session: "", seed: randomSeed() };
    setPlaying(true);
    setLiveText("");
    extendLive(text, true);
  };

  const castVote = (choice: "left" | "right" | "same") => {
    if (!round) return;
    const winner = choice === "same" ? "same" : round.ids[choice === "left" ? 0 : 1];
    setTally((t) => ({ ...t, [winner]: (t[winner] ?? 0) + 1 }));
    setRound({ ...round, voted: winner });
    vote({
      left: round.ids[0],
      right: round.ids[1],
      vote: winner,
      text: round.segments.map((s) => s.text).join(" | "),
      seed: round.seed,
    });
  };

  const hidden = mode === "blind" && !round?.voted;
  const sides = mode === "blind" ? (round?.ids ?? pair) : pair;
  const name = (id: string) => encoders.find((e) => e.id === id)?.label ?? id;
  const edit = (i: number, change: Partial<Segment>) =>
    setSegments(segments.map((s, k) => (k === i ? { ...s, ...change } : s)));

  return (
    <main>
      <div className="stage" ref={host} />

      <header>
        {[0, 1].map((side) => {
          const enc = encoders.find((e) => e.id === sides[side]);
          return (
            <div key={side} className={`encoder side${side}`}>
              <i />
              {mode === "compare" && encoders.length > 0 ? (
                <select
                  aria-label={side ? "Encoder on the right" : "Encoder on the left"}
                  value={pair[side]}
                  onChange={(e) => {
                    const next = pair.map((p, k) => (k === side ? e.target.value : p));
                    setPair(next);
                    compare(next, segments, seed);
                  }}
                >
                  {encoders.map((e) => (
                    <option key={e.id} value={e.id}>
                      {e.label}
                    </option>
                  ))}
                </select>
              ) : (
                <b>{hidden ? (side ? "Right" : "Left") : enc?.label}</b>
              )}
              {!hidden && enc && (
                <small>
                  {[
                    enc.gb > 0 && `${enc.gb.toFixed(1)} GB`,
                    runs[side]?.id === enc.id && `${Math.round(runs[side].encodeMs)} ms to read the prompt`,
                  ]
                    .filter(Boolean)
                    .join(", ")}
                </small>
              )}
            </div>
          );
        })}
      </header>

      <p className="caption" aria-live="polite">
        {shown[part]?.text}
        {shown.length > 1 && (
          <small>
            Prompt {part + 1} of {shown.length}
          </small>
        )}
      </p>

      <section className="panel" aria-busy={busy}>
        <div className="bar">
          <div className="modes" role="tablist">
            {MODES.map((m) => (
              <button key={m.id} role="tab" aria-selected={mode === m.id} onClick={() => changeMode(m.id)}>
                {m.label}
              </button>
            ))}
          </div>
          <div className="transport">
            <button onClick={() => setPlaying(!playing)}>{playing ? "Pause" : "Play"}</button>
            {mode !== "live" && (
              <input
                ref={scrub}
                type="range"
                min={0}
                step={0.1}
                defaultValue={0}
                aria-label="Position in the motion"
                onChange={(e) => {
                  setPlaying(false);
                  if (stage.current) stage.current.frame = Number(e.target.value);
                }}
              />
            )}
            <span ref={clock} className="clock" />
            <button onClick={() => setSpeed(speed === 1 ? 0.5 : speed === 0.5 ? 0.25 : 1)} title="Playback speed">
              {speed}×
            </button>
            {mode === "compare" && (
              <button
                aria-pressed={overlay}
                onClick={() => {
                  setOverlay(!overlay);
                  stage.current?.setOverlay(!overlay);
                }}
              >
                Overlay
              </button>
            )}
          </div>
        </div>

        {mode === "compare" && (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              compare(pair, segments, seed);
            }}
          >
            {segments.map((s, i) => (
              <div className="prompt" key={i}>
                <input
                  type="text"
                  value={s.text}
                  aria-label={`Prompt ${i + 1}`}
                  placeholder="A person …"
                  onChange={(e) => edit(i, { text: e.target.value })}
                />
                <select
                  aria-label={`Length of prompt ${i + 1}`}
                  value={s.frames}
                  onChange={(e) => edit(i, { frames: Number(e.target.value) })}
                >
                  {[2, 3, 4, 6, 8, 10].map((n) => (
                    <option key={n} value={n * FPS}>
                      {n} s
                    </option>
                  ))}
                </select>
                {segments.length > 1 && (
                  <button type="button" aria-label={`Remove prompt ${i + 1}`} onClick={() => setSegments(segments.filter((_, k) => k !== i))}>
                    Remove
                  </button>
                )}
              </div>
            ))}
            <div className="actions">
              <button className="go" disabled={busy || !pair.length}>
                {busy ? "Generating…" : "Generate"}
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => {
                  const s = randomSeed();
                  setSeed(s);
                  compare(pair, segments, s);
                }}
              >
                Try another take
              </button>
              {segments.length < 6 && (
                <button type="button" onClick={() => setSegments([...segments, { text: "", frames: 3 * FPS }])}>
                  Add a following prompt
                </button>
              )}
              <label>
                Seed
                <input type="number" min={0} value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
              </label>
            </div>
            <div className="presets">
              {GROUPS.map((g) => (
                <select
                  key={g.name}
                  value=""
                  aria-label={g.name}
                  onChange={(e) => {
                    const item = g.items[Number(e.target.value)];
                    setSegments(item);
                    compare(pair, item, seed);
                  }}
                >
                  <option value="" disabled>
                    {g.name}
                  </option>
                  {g.items.map((item, i) => (
                    <option key={i} value={i}>
                      {item.map((s) => s.text).join(" → ")}
                    </option>
                  ))}
                </select>
              ))}
            </div>
          </form>
        )}

        {mode === "live" && (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendLive(liveText);
            }}
          >
            <div className="prompt">
              <input
                type="text"
                autoFocus
                value={liveText}
                aria-label="Next prompt"
                placeholder="Type what they should do next, then press Enter"
                onChange={(e) => setLiveText(e.target.value)}
              />
              <button className="go">Send</button>
            </div>
            <div className="chips">
              {["A person stands idle.", "A person waves with the right hand.", "A person walks forward.", "A person bows politely.",
                "A person dances around with joy.", "A person lowers themselves to the ground and sits.", "A person jumps up and down."].map((t) => (
                <button type="button" key={t} onClick={() => sendLive(t)}>
                  {t.replace("A person ", "").replace(".", "")}
                </button>
              ))}
            </div>
          </form>
        )}

        {mode === "blind" && (
          <div className="blind">
            {round?.voted ? (
              <p>
                {round.voted === "same" ? "You saw no clear winner." : `You picked ${name(round.voted)}.`} Left was{" "}
                {name(round.ids[0])}, right was {name(round.ids[1])}.
              </p>
            ) : (
              <p>{round ? "Which one follows the prompt better?" : "Preparing the next pair…"}</p>
            )}
            <div className="actions">
              {round?.voted ? (
                <button className="go" onClick={nextRound}>
                  Next pair
                </button>
              ) : (
                <>
                  <button className="pick0" disabled={!round} onClick={() => castVote("left")}>
                    Left
                  </button>
                  <button disabled={!round} onClick={() => castVote("same")}>
                    About the same
                  </button>
                  <button className="pick1" disabled={!round} onClick={() => castVote("right")}>
                    Right
                  </button>
                </>
              )}
              <span className="tally">
                {[...pair, "same"].map((id) => `${id === "same" ? "No difference" : name(id)}: ${tally[id] ?? 0}`).join("   ")}
              </span>
            </div>
          </div>
        )}
        {error && <p className="error">{error}</p>}
      </section>
    </main>
  );
}
