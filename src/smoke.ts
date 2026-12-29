/**
 * Desktop-only lazy facade for the Navier-Stokes pointer fluid smoke engine.
 *
 * Mobile / coarse-pointer devices hide the canvas and return immediately, so
 * smoke-engine-*.js is never fetched, parsed, or cached on phones. On desktop,
 * the engine loads on the first non-touch pointermove while buffering in-flight
 * coalesced pointer coordinates so the opening mouse sweep renders cleanly,
 * respecting live pointer/motion/contrast/forced-colors queries and retry on
 * transient offline chunk failures.
 */
export interface PointerSample {
  x: number;
  y: number;
}

type LoaderState = 'idle' | 'loading' | 'loaded' | 'disposed';

const MAX_PENDING_POINTS = 16;
const MAX_LOAD_RETRIES = 3;
const MIN_SAMPLE_DIST_SQ = 0.25;

interface DesktopMediaGuards {
  fine: MediaQueryList;
  reduced: MediaQueryList;
  forced: MediaQueryList;
  contrast: MediaQueryList;
}

function isSmokeEnabled(mqls: DesktopMediaGuards): boolean {
  return (
    mqls.fine.matches &&
    !mqls.reduced.matches &&
    !mqls.forced.matches &&
    !mqls.contrast.matches
  );
}

function canAcceptMove(e: PointerEvent, mqls: DesktopMediaGuards): boolean {
  return (
    e.pointerType !== 'touch' &&
    isSmokeEnabled(mqls) &&
    !document.body.classList.contains('overlay-open')
  );
}

function createMediaGuards(fine: MediaQueryList): DesktopMediaGuards {
  return {
    fine,
    reduced: window.matchMedia('(prefers-reduced-motion: reduce)'),
    forced: window.matchMedia('(forced-colors: active)'),
    contrast: window.matchMedia('(prefers-contrast: more)'),
  };
}

function setMediaSyncListeners(
  mqls: DesktopMediaGuards,
  handler: () => void,
  attach: boolean,
): void {
  const list = [mqls.fine, mqls.reduced, mqls.forced, mqls.contrast];
  for (const mql of list) {
    if (attach) {
      mql.addEventListener('change', handler);
    } else {
      mql.removeEventListener('change', handler);
    }
  }
}

function pushEventSamples(target: PointerSample[], e: PointerEvent): void {
  const coalesced = e.getCoalescedEvents?.() ?? null;
  const events = coalesced && coalesced.length > 0 ? coalesced : [e];
  for (const pt of events) {
    const prev = target.length > 0 ? target[target.length - 1] : undefined;
    if (prev) {
      const dx = pt.clientX - prev.x;
      const dy = pt.clientY - prev.y;
      if (dx * dx + dy * dy < MIN_SAMPLE_DIST_SQ) continue;
    }
    target.push({ x: pt.clientX, y: pt.clientY });
    if (target.length > MAX_PENDING_POINTS) {
      target.shift();
    }
  }
}

export function startSmoke(canvas: HTMLCanvasElement): () => void {
  const fine = window.matchMedia('(hover: hover) and (pointer: fine)');
  if (!fine.matches) {
    canvas.hidden = true;
    return () => {};
  }

  const mqls = createMediaGuards(fine);

  let state: LoaderState = 'idle';
  let retries = 0;
  let stopEngine: (() => void) | null = null;
  let pendingPoints: PointerSample[] = [];

  canvas.style.visibility = 'hidden';

  const detachLoaderListeners = (): void => {
    document.removeEventListener('pointermove', boot);
    document.removeEventListener('pointermove', collect);
    window.removeEventListener('online', onOnline);
    setMediaSyncListeners(mqls, sync, false);
  };

  const collect = (e: PointerEvent): void => {
    if (state !== 'loading' || !canAcceptMove(e, mqls)) return;
    pushEventSamples(pendingPoints, e);
  };

  const onOnline = (): void => {
    if (state !== 'idle') return;
    sync();
  };

  const loadEngine = (): void => {
    void import('./smoke-engine')
      .then(({ startSmokeEngine }) => {
        const batch = pendingPoints;
        pendingPoints = [];
        detachLoaderListeners();
        if (state === 'disposed') return;
        state = 'loaded';
        stopEngine = startSmokeEngine(canvas, batch);
      })
      .catch(() => {
        document.removeEventListener('pointermove', collect);
        pendingPoints = [];
        if (state === 'disposed') return;
        retries += 1;
        state = 'idle';
        canvas.hidden = true;
        canvas.style.visibility = 'hidden';
        if (retries < MAX_LOAD_RETRIES) {
          if (navigator.onLine) {
            sync();
          } else {
            window.addEventListener('online', onOnline, { once: true });
          }
        }
      });
  };

  const boot = (e: PointerEvent): void => {
    if (state !== 'idle' || !canAcceptMove(e, mqls)) return;
    state = 'loading';
    document.removeEventListener('pointermove', boot);
    pendingPoints = [];
    pushEventSamples(pendingPoints, e);
    document.addEventListener('pointermove', collect, { passive: true });
    loadEngine();
  };

  const sync = (): void => {
    if (state !== 'idle') return;
    const enabled = isSmokeEnabled(mqls);
    canvas.hidden = !enabled;
    canvas.style.visibility = 'hidden';
    if (enabled) {
      document.addEventListener('pointermove', boot, { passive: true });
    } else {
      document.removeEventListener('pointermove', boot);
    }
  };

  setMediaSyncListeners(mqls, sync, true);
  sync();

  return () => {
    state = 'disposed';
    pendingPoints = [];
    detachLoaderListeners();
    stopEngine?.();
    stopEngine = null;
  };
}
