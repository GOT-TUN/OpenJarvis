import { create } from 'zustand';
import { synthesizeSpeech, fetchTtsHealth } from './api';
import { toSpeakableText } from './message-text';

export type TtsState = 'idle' | 'loading' | 'speaking';

/**
 * Voice output is a single shared resource: one utterance at a time, for the
 * whole app. The state lives in one store rather than per component, because a
 * per-component hook would give every message its own audio element -- two
 * replies would then talk over each other, and autoplay would make that the
 * normal case rather than the exception.
 */
interface TtsStore {
  state: TtsState;
  /** id of the message currently loading or speaking, if any. */
  speakingId: string | null;
  error: string | null;
  /** Message whose read-aloud attempt failed, if any. */
  errorId: string | null;
  /** null until the health probe has answered. */
  available: boolean | null;
  /** Last message spoken by autoplay, so a re-render never repeats it. */
  autoSpokenId: string | null;
  speak: (id: string, text: string) => Promise<void>;
  stop: () => void;
  ensureHealth: () => Promise<void>;
  markAutoSpoken: (id: string) => void;
}

// Playback handles are not render state -- keeping them out of the store avoids
// re-rendering every subscriber when an audio element is swapped.
let audio: HTMLAudioElement | null = null;
let objectUrl: string | null = null;
let controller: AbortController | null = null;
let token = 0;
let healthProbe: Promise<void> | null = null;
/** Resolves the current chunk's playback wait, so stop()/teardown unblocks it. */
let playSettle: (() => void) | null = null;

/**
 * Long replies are synthesized in sentence-sized chunks and played back in
 * sequence. A single request for a whole long reply is fragile: the speech
 * API caps request size, and one long generation can fail or time out where
 * several short ones succeed. Chunking also lets the first sentence start
 * speaking while the rest is still being synthesized.
 */
const MAX_CHUNK_CHARS = 400;

function splitSpeakableChunks(text: string, maxChars: number = MAX_CHUNK_CHARS): string[] {
  if (text.length <= maxChars) return [text];
  const segments = text.match(/[^。！？.!?]+(?:[。！？.!?]+["'」』）)]*)?/g) ?? [text];
  const chunks: string[] = [];
  let current = '';
  const push = () => {
    if (current) {
      chunks.push(current);
      current = '';
    }
  };
  for (const raw of segments) {
    let segment = raw.trim();
    if (!segment) continue;
    while (segment.length > maxChars) {
      push();
      chunks.push(segment.slice(0, maxChars));
      segment = segment.slice(maxChars);
    }
    if (current && current.length + segment.length > maxChars) push();
    current += current && !/[。！？.!?\s]$/.test(current) ? ` ${segment}` : segment;
  }
  push();
  return chunks.length ? chunks : [text];
}

/** Only a stream ending in the active conversation may trigger autoplay. */
export function shouldAutoplayFinishedReply(
  previousStreamingConversationId: string | null,
  activeId: string | null,
  streamIsActive: boolean,
  lastMessage: { id: string; role: string } | undefined,
  autoSpokenId: string | null,
): boolean {
  return previousStreamingConversationId !== null
    && previousStreamingConversationId === activeId
    && !streamIsActive
    && lastMessage !== undefined
    && lastMessage.role === 'assistant'
    && lastMessage.id !== autoSpokenId;
}

function teardown(): void {
  if (audio) {
    // Detach first: clearing src re-runs the media load algorithm, which fails
    // on an empty source and dispatches an `error` event. With the handler
    // still attached that surfaces as a bogus "Playback failed" after every
    // successful utterance.
    audio.onended = null;
    audio.onerror = null;
    audio.pause();
    audio.src = '';
    audio = null;
  }
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
  if (controller) {
    controller.abort();
    controller = null;
  }
  if (playSettle) {
    const settle = playSettle;
    playSettle = null;
    settle();
  }
}

export const useTtsStore = create<TtsStore>((set, get) => ({
  state: 'idle',
  speakingId: null,
  error: null,
  errorId: null,
  available: null,
  autoSpokenId: null,

  ensureHealth: () => {
    if (healthProbe) return healthProbe;
    healthProbe = fetchTtsHealth()
      .then((health) => {
        set({ available: health.available });
        if (!health.available) healthProbe = null;
      })
      .catch(() => {
        set({ available: false });
        healthProbe = null;
      });
    return healthProbe;
  },

  markAutoSpoken: (id: string) => set({ autoSpokenId: id }),

  speak: async (id: string, text: string) => {
    const trimmed = toSpeakableText(text);
    if (!trimmed) return;

    // Bump before teardown so a synthesis still in flight is both aborted and
    // fenced off by the token, even if the abort loses the race.
    token += 1;
    const mine = token;
    teardown();
    set({ state: 'loading', speakingId: id, error: null, errorId: null });

    const ac = new AbortController();
    controller = ac;

    try {
      const chunks = splitSpeakableChunks(trimmed);
      let pending: Promise<Blob> = synthesizeSpeech(chunks[0], { signal: ac.signal });

      for (let i = 0; i < chunks.length; i += 1) {
        const blob = await pending;
        if (mine !== token) return;

        // Prefetch the next chunk while this one plays.
        if (i + 1 < chunks.length) {
          pending = synthesizeSpeech(chunks[i + 1], { signal: ac.signal });
          // If this utterance is superseded before the prefetch is awaited,
          // its rejection must not surface as unhandled.
          pending.catch(() => {});
        }

        const url = URL.createObjectURL(blob);
        objectUrl = url;
        const el = new Audio(url);
        audio = el;

        let chunkError: unknown = null;
        await new Promise<void>((resolve) => {
          playSettle = resolve;
          el.onended = () => resolve();
          el.onerror = () => {
            chunkError = new Error('Playback failed');
            resolve();
          };
          el.play().then(
            () => {
              if (mine === token) set({ state: 'speaking', speakingId: id });
            },
            (playErr: unknown) => {
              chunkError = playErr;
              resolve();
            },
          );
        });
        playSettle = null;
        if (mine !== token) return;

        // Release this chunk's element without aborting the controller:
        // the prefetched synthesis for the next chunk is still using it.
        el.onended = null;
        el.onerror = null;
        el.pause();
        if (audio === el) audio = null;
        URL.revokeObjectURL(url);
        if (objectUrl === url) objectUrl = null;

        if (chunkError) throw chunkError;
      }

      teardown();
      set({ state: 'idle', speakingId: null });
    } catch (err) {
      if (mine !== token) return;
      if (err instanceof DOMException && err.name === 'AbortError') return;
      teardown();
      // Autoplay policies (notably iOS) reject play() until the user has
      // interacted with playback. That is expected behaviour, not an error
      // worth surfacing as a red alert under the message.
      if (err instanceof DOMException && err.name === 'NotAllowedError') {
        set({ state: 'idle', speakingId: null });
        return;
      }
      set({
        state: 'idle',
        speakingId: null,
        error: err instanceof Error ? err.message : 'Speech synthesis failed',
        errorId: id,
      });
    }
  },

  stop: () => {
    token += 1;
    teardown();
    set({ state: 'idle', speakingId: null, error: null, errorId: null });
  },
}));

/** Test seam: reset module-level playback handles between cases. */
export function __resetTtsForTests(): void {
  teardown();
  token = 0;
  healthProbe = null;
  useTtsStore.setState({
    state: 'idle',
    speakingId: null,
    error: null,
    errorId: null,
    available: null,
    autoSpokenId: null,
  });
}
