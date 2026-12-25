export type Encoder = { id: string; label: string; gb: number };
export type Info = { checkpoint: string; encoders: Encoder[] };
export type Segment = { text: string; frames: number };
export type Run = { id: string; encodeMs: number; motionMs: number };
export type Generated = { session: string; cut: number; frames: number; runs: Run[]; poses: Float32Array[] };

export const FPS = 30;
export const JOINTS = 77;
/** Per joint: position xyz, then global rotation quaternion xyzw. */
export const STRIDE = JOINTS * 7;

function unpack(buf: ArrayBuffer) {
  const n = new DataView(buf).getUint32(0, true);
  return { head: JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))), offset: 4 + n };
}

export async function getInfo(): Promise<Info> {
  return (await fetch("/api/info")).json();
}

export async function generate(body: {
  encoders: string[];
  seed: number;
  segments: Segment[];
  session?: string;
  cut?: number;
}): Promise<Generated> {
  const res = await fetch("/api/generate", { method: "POST", body: JSON.stringify(body) });
  if (!res.ok) throw new Error(`The server could not generate this motion (${res.status}).`);
  const buf = await res.arrayBuffer();
  const { head, offset } = unpack(buf);
  const size = head.frames * STRIDE;
  const poses = head.runs.map((_: Run, i: number) => new Float32Array(buf, offset + i * size * 4, size));
  return { ...head, poses };
}

export async function getSkin() {
  const buf = await (await fetch("/api/skin")).arrayBuffer();
  const { head, offset } = unpack(buf);
  let at = offset;
  const take = <T,>(make: (b: ArrayBuffer, o: number, n: number) => T, key: string, bytes: number) => {
    const part = make(buf, at, head[key]);
    at += head[key] * bytes;
    return part;
  };
  const f32 = (b: ArrayBuffer, o: number, n: number) => new Float32Array(b, o, n);
  return {
    position: take(f32, "position", 4),
    inverse: take(f32, "inverse", 4),
    weight: take(f32, "weight", 4),
    index: take((b, o, n) => new Uint32Array(b, o, n), "index", 4),
    joint: take((b, o, n) => new Uint16Array(b, o, n), "joint", 2),
  };
}

export const vote = (body: object) => fetch("/api/vote", { method: "POST", body: JSON.stringify(body) });
