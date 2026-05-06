"use client";

import { type MouseEvent, type PointerEvent, useEffect, useRef, useState } from "react";
import {
  computePathState,
  distance,
  integrateAgent,
  wrapAngle,
  type AgentState,
  type PathProgress,
  type PathState,
  type TrailPoint,
  type Vec2
} from "./lib/control";

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));
import { TrailBuffer } from "./lib/trail-buffer";

type Gains = {
  p: number;
  i: number;
  d: number;
  lookahead: number;
};

type PathMode = "demo" | "user";
type AgentTracePoint = Vec2 & {
  t: number;
};

const defaults: Gains = { p: 0.8, i: 0.05, d: 0.3, lookahead: 60 };
const ranges = {
  p: { min: 0, max: 3, step: 0.01 },
  i: { min: 0, max: 0.5, step: 0.005 },
  d: { min: 0, max: 1, step: 0.01 },
  lookahead: { min: 10, max: 200, step: 1 }
} satisfies Record<keyof Gains, { min: number; max: number; step: number }>;

const controls: Array<{ name: keyof Gains; label: string; unit?: string }> = [
  { name: "p", label: "P" },
  { name: "i", label: "I" },
  { name: "d", label: "D" },
  { name: "lookahead", label: "lookahead", unit: "px" }
];

/** Solve a 3×3 linear system A·x = b via partial-pivoted Gaussian elimination.
 *  Returns null if the system is singular (degenerate sample window). */
function solve3x3(A: number[][], b: number[]): [number, number, number] | null {
  const M: number[][] = [
    [A[0][0], A[0][1], A[0][2], b[0]],
    [A[1][0], A[1][1], A[1][2], b[1]],
    [A[2][0], A[2][1], A[2][2], b[2]]
  ];
  for (let i = 0; i < 3; i += 1) {
    let pivot = i;
    for (let k = i + 1; k < 3; k += 1) {
      if (Math.abs(M[k][i]) > Math.abs(M[pivot][i])) pivot = k;
    }
    if (pivot !== i) {
      const tmp = M[i];
      M[i] = M[pivot];
      M[pivot] = tmp;
    }
    if (Math.abs(M[i][i]) < 1e-12) return null;
    for (let k = i + 1; k < 3; k += 1) {
      const factor = M[k][i] / M[i][i];
      for (let j = i; j < 4; j += 1) M[k][j] -= factor * M[i][j];
    }
  }
  const x: [number, number, number] = [0, 0, 0];
  for (let i = 2; i >= 0; i -= 1) {
    let sum = M[i][3];
    for (let j = i + 1; j < 3; j += 1) sum -= M[i][j] * x[j];
    x[i] = sum / M[i][i];
  }
  return x;
}

/** Adjacent time-delta with a robust window — clamps a looped-path
 *  wraparound (negative Δt) and idle-pause (huge Δt) to the typical 16 ms
 *  frame interval. Matches the renderer's adjDt helper. */
function adjDtBetween(a: { t: number }, b: { t: number }): number {
  const d = b.t - a.t;
  if (d > 4 && d < 240) return d;
  return 16;
}

/** Compute the cubic-Bezier control points for segment p1→p2 of a Catmull-
 *  Rom curve in time parameterization, with optional polynomial-fit
 *  boundary overrides matching the renderer. This is the single source of
 *  truth used by both the renderer (for canvas drawing) and the densifier
 *  (for sampling the curve into a closely-spaced polyline). */
function segmentBezierControls(
  trail: { x: number; y: number; t: number }[],
  i: number,
  segCount: number,
  looped: boolean,
  startTan: { x: number; y: number } | null,
  endTan: { x: number; y: number } | null
): { c1x: number; c1y: number; c2x: number; c2y: number } {
  const n = trail.length;
  const at = (idx: number) =>
    looped
      ? trail[((idx % n) + n) % n]
      : trail[Math.max(0, Math.min(n - 1, idx))];
  const p0 = at(i - 1);
  const p1 = at(i);
  const p2 = at(i + 1);
  const p3 = at(i + 2);
  const dt01 = adjDtBetween(p0, p1);
  const dt12 = adjDtBetween(p1, p2);
  const dt23 = adjDtBetween(p2, p3);
  const dt02 = dt01 + dt12;
  const dt13 = dt12 + dt23;
  let m1x = (p2.x - p0.x) / dt02;
  let m1y = (p2.y - p0.y) / dt02;
  let m2x = (p3.x - p1.x) / dt13;
  let m2y = (p3.y - p1.y) / dt13;
  if (startTan && endTan) {
    const segChord = Math.hypot(p2.x - p1.x, p2.y - p1.y);
    const scale = segChord / Math.max(1, dt12);
    if (i === 0 && looped) {
      m1x = startTan.x * scale;
      m1y = startTan.y * scale;
    }
    if (i === segCount - 1 && looped) {
      m1x = endTan.x * scale;
      m1y = endTan.y * scale;
      m2x = startTan.x * scale;
      m2y = startTan.y * scale;
    } else if (i === segCount - 2 && looped) {
      m2x = endTan.x * scale;
      m2y = endTan.y * scale;
    }
  }
  // Cardinal-tensioned controls — same TENSION = 0.5 used by the
  // open-path densifier in lib/path-densify.ts. Without it the
  // Catmull-Rom Bezier overshoots at sharp polyline corners (control
  // points jut outside the chord), and the rendered curve / dense
  // sample stream both inherit a fish-hook loop that the lookahead
  // jerks through. Skipping it on the polyfit-overridden boundary
  // segments would mismatch the open path's tension and produce a
  // visible kink at the seam, so apply uniformly.
  const TANGENT_SCALE = 0.5;
  return {
    c1x: p1.x + (m1x * dt12 * TANGENT_SCALE) / 3,
    c1y: p1.y + (m1y * dt12 * TANGENT_SCALE) / 3,
    c2x: p2.x - (m2x * dt12 * TANGENT_SCALE) / 3,
    c2y: p2.y - (m2y * dt12 * TANGENT_SCALE) / 3
  };
}

/** Build a stadium-shaped closed loop (two parallel straight segments
 *  joined by semicircular endcaps) around the line from `start` to `end`.
 *  Used when a too-straight stroke can't be smoothly auto-closed by a
 *  Bezier — the polyfit-tangent closure overshoots wildly because both
 *  endpoint tangents point along the same line direction. The stadium
 *  gives the user a clean closed geometry that matches the line they
 *  drew (parallel sides preserve the "line-ness" of the input) while
 *  exercising the controller's cornering behaviour at the rounded ends.
 *
 *  Output samples are roughly evenly spaced (~5 px) along arc length and
 *  carry monotonic synthetic timestamps so the renderer's adjDt logic
 *  doesn't fall back to its 16 ms default.
 */
function makeStadiumLoop(
  start: { x: number; y: number },
  end: { x: number; y: number },
  halfWidth: number
): { x: number; y: number; t: number }[] {
  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const len = Math.hypot(dx, dy);
  if (len < 1) return [];
  // Unit forward (along the user's line) and left-perpendicular (math conv).
  const ux = dx / len;
  const uy = dy / len;
  const px = -uy;
  const py = ux;
  const r = halfWidth;
  const out: { x: number; y: number; t: number }[] = [];
  let synthT = 0;
  const STEP = 5;
  const push = (x: number, y: number) => {
    out.push({ x, y, t: synthT });
    synthT += 16;
  };
  const lineSteps = Math.max(2, Math.ceil(len / STEP));
  const arcSteps = Math.max(8, Math.ceil((Math.PI * r) / STEP));

  // (1) Top straight: from start + r·perp to end + r·perp, length = len.
  for (let i = 0; i < lineSteps; i += 1) {
    const t = i / lineSteps;
    push(start.x + r * px + ux * len * t, start.y + r * py + uy * len * t);
  }
  // (2) End semicircle around `end`: parametrise a point as
  //     end + r·cos(θ)·u + r·sin(θ)·perp, sweep θ from +π/2 down to −π/2
  //     so the arc bulges outward from `end` (through the +u side).
  for (let i = 0; i < arcSteps; i += 1) {
    const theta = Math.PI / 2 - (Math.PI * i) / arcSteps;
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    push(end.x + r * c * ux + r * s * px, end.y + r * c * uy + r * s * py);
  }
  // (3) Bottom straight: from end − r·perp back to start − r·perp.
  for (let i = 0; i < lineSteps; i += 1) {
    const t = i / lineSteps;
    push(end.x - r * px - ux * len * t, end.y - r * py - uy * len * t);
  }
  // (4) Start semicircle around `start`: bulges outward through the −u
  //     side, returning to the seam at start + r·perp.
  for (let i = 0; i < arcSteps; i += 1) {
    const theta = -Math.PI / 2 + (Math.PI * i) / arcSteps;
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    push(start.x - r * c * ux + r * s * px, start.y - r * c * uy + r * s * py);
  }
  return out;
}

/** Sample the rendered Catmull-Rom Bezier into a dense polyline at ~4 px
 *  spacing. Used after a user stroke closes so that:
 *    - the closest-point projection (which operates on straight segments
 *      between consecutive points) lands on the visible curve, and
 *    - the lookahead walks the actual rendered path, not its sparse
 *      sample chord polygon.
 *  The most visible symptom of *not* doing this is the indigo dot drifting
 *  off the closing segment — that segment has a long chord between
 *  trail[n-1] and trail[0], and its rendered Bezier arcs far away from
 *  that chord. */
function densifyPath(
  sparse: { x: number; y: number; t: number }[],
  looped: boolean
): { x: number; y: number; t: number }[] {
  const n = sparse.length;
  if (n < 2) return sparse.slice();
  let startTan: { x: number; y: number } | null = null;
  let endTan: { x: number; y: number } | null = null;
  if (looped) {
    const w = Math.min(6, n);
    startTan = fitBoundaryTangent(sparse.slice(0, w), true);
    endTan = fitBoundaryTangent(sparse.slice(n - w), false);
  }
  const at = (idx: number) =>
    looped
      ? sparse[((idx % n) + n) % n]
      : sparse[Math.max(0, Math.min(n - 1, idx))];
  const segCount = looped ? n : n - 1;
  const targetStep = 4; // px between dense samples
  const out: { x: number; y: number; t: number }[] = [];
  // Synthetic monotonic timestamps. Linearly interpolating p1.t→p2.t
  // would go backwards across the looped wraparound (p2.t < p1.t for the
  // closing segment), and although the rendering path handles negative
  // Δt via adjDt's clamp, downstream code that assumes monotonic time
  // shouldn't have to. 16 ms/sample mirrors a typical frame interval.
  let synthT = sparse[0].t;
  for (let i = 0; i < segCount; i += 1) {
    const p1 = at(i);
    const p2 = at(i + 1);
    const ctrls = segmentBezierControls(sparse, i, segCount, looped, startTan, endTan);
    // Length estimate: average of chord and control-polygon length —
    // de Casteljau's bound says the true arc length lies between these.
    const chord = Math.hypot(p2.x - p1.x, p2.y - p1.y);
    const polyLen =
      Math.hypot(ctrls.c1x - p1.x, ctrls.c1y - p1.y) +
      Math.hypot(ctrls.c2x - ctrls.c1x, ctrls.c2y - ctrls.c1y) +
      Math.hypot(p2.x - ctrls.c2x, p2.y - ctrls.c2y);
    const segLen = (chord + polyLen) / 2;
    const steps = Math.max(1, Math.round(segLen / targetStep));
    for (let s = 0; s < steps; s += 1) {
      const t = s / steps;
      const u = 1 - t;
      const u2 = u * u;
      const t2 = t * t;
      const x = u2 * u * p1.x + 3 * u2 * t * ctrls.c1x + 3 * u * t2 * ctrls.c2x + t2 * t * p2.x;
      const y = u2 * u * p1.y + 3 * u2 * t * ctrls.c1y + 3 * u * t2 * ctrls.c2y + t2 * t * p2.y;
      out.push({ x, y, t: synthT });
      synthT += 16;
    }
  }
  if (!looped) out.push({ ...sparse[n - 1], t: synthT });
  return out;
}

/** Least-squares quadratic fit through `points` parameterized by cumulative
 *  chord length, returning the unit tangent at either the first sample
 *  (`atFirst = true`) or the last sample. Fits x(s) = a + b·s + c·s² and
 *  y(s) similarly, then evaluates dx/ds and dy/ds at the requested boundary.
 *  Handles uneven sample spacing (variable pen speed) correctly because s
 *  is geometric, not temporal. Falls back to a chord secant on degenerate
 *  inputs (≤ 2 points or coincident samples). */
function fitBoundaryTangent(
  points: { x: number; y: number; t: number }[],
  atFirst: boolean
): { x: number; y: number } {
  const k = points.length;
  if (k < 2) return { x: 1, y: 0 };

  if (k === 2) {
    const dx = points[1].x - points[0].x;
    const dy = points[1].y - points[0].y;
    const mag = Math.hypot(dx, dy) || 1;
    return { x: dx / mag, y: dy / mag };
  }

  const s: number[] = new Array(k);
  s[0] = 0;
  for (let i = 1; i < k; i += 1) {
    s[i] = s[i - 1] + Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y);
  }
  const sMax = s[k - 1];
  if (sMax < 1e-9) return { x: 1, y: 0 };

  // Normal-equation moments. S_j = Σ s_i^j; T_x_j = Σ s_i^j · x_i.
  let S0 = k;
  let S1 = 0;
  let S2 = 0;
  let S3 = 0;
  let S4 = 0;
  let TX0 = 0;
  let TX1 = 0;
  let TX2 = 0;
  let TY0 = 0;
  let TY1 = 0;
  let TY2 = 0;
  for (let i = 0; i < k; i += 1) {
    const si = s[i];
    const si2 = si * si;
    S1 += si;
    S2 += si2;
    S3 += si2 * si;
    S4 += si2 * si2;
    TX0 += points[i].x;
    TX1 += si * points[i].x;
    TX2 += si2 * points[i].x;
    TY0 += points[i].y;
    TY1 += si * points[i].y;
    TY2 += si2 * points[i].y;
  }

  const A = [
    [S0, S1, S2],
    [S1, S2, S3],
    [S2, S3, S4]
  ];
  const xCoeffs = solve3x3(A, [TX0, TX1, TX2]);
  const yCoeffs = solve3x3(A, [TY0, TY1, TY2]);

  if (!xCoeffs || !yCoeffs) {
    // Singular Gram matrix — fall back to a long-baseline secant.
    const a = points[0];
    const b = points[k - 1];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const mag = Math.hypot(dx, dy) || 1;
    return { x: dx / mag, y: dy / mag };
  }

  const sEval = atFirst ? 0 : sMax;
  const dxds = xCoeffs[1] + 2 * xCoeffs[2] * sEval;
  const dyds = yCoeffs[1] + 2 * yCoeffs[2] * sEval;
  const mag = Math.hypot(dxds, dyds) || 1;
  return { x: dxds / mag, y: dyds / mag };
}

export function HeroToy({ compact = false }: { compact?: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const errorCanvasRef = useRef<HTMLCanvasElement | null>(null);
  // Mobile-touch diagnostics. Enabled by visiting the page with
  // ?debug=touch — renders a tiny readout over the canvas summarising
  // each touch sequence (start / move-count / end-or-cancel) and the
  // branch finalizeUserPath() took. The ref is updated imperatively so
  // touchmove doesn't cause re-renders while drawing.
  const debugRef = useRef<HTMLDivElement | null>(null);
  const debugCountersRef = useRef({ start: 0, move: 0, end: 0, cancel: 0 });
  const [debugEnabled, setDebugEnabled] = useState(false);
  useEffect(() => {
    if (typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.search);
    if (params.get("debug") === "touch") setDebugEnabled(true);
  }, []);
  const writeDebug = (text: string) => {
    if (debugRef.current) debugRef.current.textContent = text;
  };
  const formatCounters = () => {
    const c = debugCountersRef.current;
    return `s${c.start} m${c.move} e${c.end} c${c.cancel}`;
  };
  const trailRef = useRef(new TrailBuffer(Number.POSITIVE_INFINITY));
  const agentTraceRef = useRef<AgentTracePoint[]>([]);
  const lookaheadRef = useRef<Vec2 | null>(null);
  const pathProgressRef = useRef<PathProgress | null>(null);
  const errorHistoryRef = useRef<{ t: number; ey: number }[]>([]);
  const pathStateRef = useRef<PathState | null>(null);
  const resetRef = useRef<(() => void) | null>(null);
  const gainRef = useRef(defaults);
  const agentRef = useRef<AgentState>({ x: 80, y: 120, theta: 0.2, v: 0 });
  const errorRef = useRef({ integralCross: 0, prevEphi: 0 });
  const pointerRef = useRef<Vec2 | null>(null);
  const pointerTimeRef = useRef(0);
  const pathModeRef = useRef<PathMode>("demo");
  const drawingRef = useRef(false);
  const pathClosedRef = useRef(false);
  const pointerDownRef = useRef<{ point: Vec2; moved: boolean; t: number; pointerId: number } | null>(null);
  const suppressNextClickRef = useRef(false);
  const setpointRef = useRef<{ point: Vec2; since: number; origin: Vec2 | null } | null>(null);
  const [gains, setGains] = useState(defaults);
  // Live readout of the controller's Frenet-frame errors. Throttled to
  // ~120 ms of update via lastReadoutAtRef so we don't re-render at 60 Hz.
  const [errorReadout, setErrorReadout] = useState({ ex: 0, ey: 0, ephi: 0 });
  const lastReadoutAtRef = useRef(0);

  useEffect(() => {
    gainRef.current = gains;
  }, [gains]);

  // iOS / Mobile touch handling. Three things make this work:
  //
  //   1. Native (non-passive) listeners. React's synthetic touch events
  //      are passive — preventDefault() inside onTouchMove silently does
  //      nothing, so the page scrolls under the canvas instead of the
  //      canvas owning the drag. Native addEventListener with
  //      { passive: false } is the only reliable fix.
  //
  //   2. We do the drawing here, in the touch handlers. Pointer events on
  //      iOS Chrome / Safari can quietly drop pointermove deliveries
  //      after a setPointerCapture call (a long-standing WebKit quirk),
  //      so we don't trust them on touch — the pointer handlers below
  //      explicitly skip events with pointerType === "touch" and let
  //      these listeners do all the work.
  //
  //   3. data-lenis-prevent on the canvas (in JSX) tells the smooth-
  //      scroll library to ignore wheel/touch events that originate
  //      inside it — otherwise Lenis processes the gesture for page
  //      scroll first.
  //
  // touchStart / touchMove / touchEnd / touchCancel mirror the pointer
  // handlers but use native TouchEvent. They write to a local touchState,
  // not pointerDownRef, to keep the two paths fully independent.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    let touchState: { point: Vec2; t: number; moved: boolean } | null = null;

    const getPoint = (touch: Touch): Vec2 => {
      const rect = canvas.getBoundingClientRect();
      return { x: touch.clientX - rect.left, y: touch.clientY - rect.top };
    };

    const onStart = (event: TouchEvent) => {
      debugCountersRef.current = { start: debugCountersRef.current.start + 1, move: 0, end: 0, cancel: 0 };
      writeDebug(`${formatCounters()} touches=${event.touches.length}`);
      if (event.touches.length !== 1) {
        writeDebug(`${formatCounters()} BAIL multi-touch`);
        return;
      }
      event.preventDefault();
      // stopPropagation: with Lenis's syncTouch enabled, the smooth-scroll
      // library has document-level touch listeners. Even data-lenis-prevent
      // can still let touchmoves bubble up to Lenis after the touch has
      // started — which would steal the gesture mid-drag and interrupt
      // path drawing. Stopping propagation keeps the canvas's gesture
      // entirely local. data-lenis-prevent stays as a safety net.
      event.stopPropagation();
      const point = getPoint(event.touches[0]);
      const now = performance.now();
      touchState = { point, t: now, moved: false };
      pointerRef.current = point;
      pointerTimeRef.current = now;
    };

    const onMove = (event: TouchEvent) => {
      debugCountersRef.current.move += 1;
      if (!touchState || event.touches.length !== 1) {
        if (debugCountersRef.current.move % 8 === 0) {
          writeDebug(`${formatCounters()} mv-skip touches=${event.touches.length} hasState=${touchState ? 1 : 0}`);
        }
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      const point = getPoint(event.touches[0]);
      const now = performance.now();
      // Lower the move-threshold from 5 → 3 so smaller mobile drags
      // reliably trigger the drawing flow. With finger input on a 300 px
      // canvas a 5 px threshold can feel too high (some short strokes
      // never trip the drag flag and get treated as taps).
      if (!touchState.moved && distance(touchState.point, point) > 3) {
        touchState.moved = true;
        beginUserPath(touchState.point, touchState.t);
        drawingRef.current = true;
        addUserPoint(point, now);
      } else if (touchState.moved && drawingRef.current) {
        addUserPoint(point, now);
      }
      pointerRef.current = point;
      pointerTimeRef.current = now;
    };

    const onEnd = (event: TouchEvent) => {
      debugCountersRef.current.end += 1;
      if (!touchState) {
        writeDebug(`${formatCounters()} end-no-state`);
        return;
      }
      event.stopPropagation();
      writeDebug(`${formatCounters()} end moved=${touchState.moved ? 1 : 0} drawing=${drawingRef.current ? 1 : 0}`);
      if (touchState.moved) {
        if (drawingRef.current) finalizeUserPath();
        // Suppress the synthetic click that iOS fires after a drag.
        suppressNextClickRef.current = true;
      } else {
        // Tap = set a goal-point.
        setpointRef.current = {
          point: touchState.point,
          since: performance.now(),
          origin: pointerRef.current
        };
      }
      drawingRef.current = false;
      touchState = null;
    };

    const onCancel = () => {
      debugCountersRef.current.cancel += 1;
      writeDebug(
        `${formatCounters()} CANCEL drawing=${drawingRef.current ? 1 : 0} hadState=${touchState ? 1 : 0}`
      );
      // touchcancel often fires when iOS / Lenis decides another gesture
      // takes priority. Even if the user hadn't quite tripped the move
      // threshold, finalize whatever was in progress so the trail isn't
      // left half-cleared (which is what triggered the demo-fallback
      // restoration in finalizeUserPath).
      if (touchState && drawingRef.current) finalizeUserPath();
      drawingRef.current = false;
      touchState = null;
    };

    canvas.addEventListener("touchstart", onStart, { passive: false });
    canvas.addEventListener("touchmove", onMove, { passive: false });
    canvas.addEventListener("touchend", onEnd);
    canvas.addEventListener("touchcancel", onCancel);
    return () => {
      canvas.removeEventListener("touchstart", onStart);
      canvas.removeEventListener("touchmove", onMove);
      canvas.removeEventListener("touchend", onEnd);
      canvas.removeEventListener("touchcancel", onCancel);
    };
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let frame = 0;
    let last = performance.now();

    const seed = (w: number, h: number, now: number) => {
      const points = Array.from({ length: 180 }, (_, index) => {
        const u = index / 180;
        const a = u * Math.PI * 2;
        return {
          x: w * (0.5 + Math.sin(a) * 0.34),
          y: h * (0.45 + Math.sin(a * 2) * 0.18),
          t: now + index * 16
        };
      });
      trailRef.current.seed(points);
      agentRef.current = { x: points[0].x, y: points[0].y, theta: 0, v: 0 };
      agentTraceRef.current = [];
      lookaheadRef.current = null;
      pathProgressRef.current = { index: 0, u: 0 };
      pathStateRef.current = null;
      pathModeRef.current = "demo";
      drawingRef.current = false;
      pathClosedRef.current = true;
      // Also clear per-stroke controller state — the integrator and the
      // error-plot history would otherwise carry over from whatever the
      // user had been doing before pressing reset.
      errorRef.current = { integralCross: 0, prevEphi: 0 };
      errorHistoryRef.current = [];
      setpointRef.current = null;
    };

    // Expose the demo-reset action to the JSX layer. Captures the
    // current canvas size at call time so it works after layout
    // changes too (e.g. resize between mount and reset click).
    resetRef.current = () => {
      const rect = canvas.getBoundingClientRect();
      seed(rect.width, rect.height, performance.now());
    };

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      // Only re-seed the demo path on resize. If the user is mid-drag or
      // has already drawn their own path, we keep their trail intact —
      // mobile browsers fire ResizeObserver during touch drags (URL bar
      // showing/hiding, etc.) and seeding would wipe the user's stroke
      // mid-gesture, causing finalizeUserPath to see pathMode === "demo"
      // on touchend and bail out (auto-close didn't happen).
      if (pathModeRef.current === "demo") {
        seed(rect.width, rect.height, performance.now());
      }
      const errorCanvas = errorCanvasRef.current;
      if (errorCanvas) {
        const errCtx = errorCanvas.getContext("2d");
        const errRect = errorCanvas.getBoundingClientRect();
        errorCanvas.width = Math.max(1, Math.floor(errRect.width * dpr));
        errorCanvas.height = Math.max(1, Math.floor(errRect.height * dpr));
        errCtx?.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
    };

    resize();
    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(canvas);
    if (errorCanvasRef.current) resizeObserver.observe(errorCanvasRef.current);

    const render = (now: number) => {
      const rect = canvas.getBoundingClientRect();
      const dt = Math.min(0.04, Math.max(0.001, (now - last) / 1000));
      last = now;
      const w = rect.width;
      const h = rect.height;
      let trail = trailRef.current.get(now);
      if (pathModeRef.current === "demo" && trail.length < 2) {
        seed(w, h, now);
        trail = trailRef.current.get(now);
      }

      ctx.clearRect(0, 0, w, h);
      // Faint per-frame fill in the page's paper colour fades trails toward
      // the background — direction follows the theme automatically.
      const paper = getComputedStyle(document.documentElement)
        .getPropertyValue("--paper")
        .trim() || "#08090F";
      ctx.fillStyle = paper;
      ctx.globalAlpha = 0.04;
      ctx.fillRect(0, 0, w, h);
      ctx.globalAlpha = 1;

      // The toy is the main interactive demo of the page — it always
      // animates, regardless of `prefers-reduced-motion`. Background
      // elements (mesh gradient, glyph drift, Lenis smooth-scroll) all
      // still honour the preference, so users who set it get the calmer
      // ambient page; the toy is opt-in interactive content.
      {
        const setpoint = setpointRef.current;
        let target: Vec2 | null = null;
        let pathState: PathState | null = null;

        if (setpoint) {
          target = setpoint.point;
          pathStateRef.current = null;
          // Clear the setpoint once the agent has reached it (distance
          // < 6) — no minimum-dwell time. The previous 800 ms hold made
          // a click feel like a hard "stop and stay" command; here we
          // want the click to read as "swing by this point and resume
          // the path", which matches the tone of the rest of the demo.
          // Also still clear if the user has pulled their pointer well
          // away (>30 px from where they clicked) — that's a clear
          // "cancel the goal" gesture.
          if (
            distance(agentRef.current, setpoint.point) < 6 ||
            (pointerRef.current && setpoint.origin && distance(pointerRef.current, setpoint.origin) > 30)
          ) {
            setpointRef.current = null;
            // Force a fresh full closest-segment search next frame. The
            // agent has wandered off-path while chasing the setpoint, so
            // pathProgressRef holds a stale segment index — its ±28
            // search window centred on that stale index would miss the
            // agent's actual closest segment and the lookahead would
            // snap to whatever segment is at the edge of the window.
            pathProgressRef.current = null;
          }
        } else {
          const trailLooped = pathClosedRef.current && trail.length > 4;
          pathState = computePathState(
            trail,
            agentRef.current,
            gainRef.current.lookahead,
            trailLooped,
            pathProgressRef.current
          );
          target = pathState?.target ?? null;
          pathStateRef.current = pathState;
          pathProgressRef.current = pathState?.progress ?? pathProgressRef.current;
        }
        lookaheadRef.current = target;

        if (target) {
          const Ld = Math.max(1, gainRef.current.lookahead);
          // Pure-pursuit feed-forward: ω_pp = (2 v sin α) / Ld, where α is the
          // angle from the agent's heading to the lookahead point. This is the
          // geometrically-derived pure-pursuit law — it makes the agent ride a
          // circular arc that exactly intercepts the lookahead.
          const dxL = target.x - agentRef.current.x;
          const dyL = target.y - agentRef.current.y;
          const distL = Math.max(1, Math.hypot(dxL, dyL));
          const alpha = wrapAngle(Math.atan2(dyL, dxL) - agentRef.current.theta);
          // Speed schedule: continuous deceleration as the agent
          // approaches its target — lower bound is 0, not the 28 px/s
          // floor we had earlier. The floor was there to prevent
          // idle-oscillation around the end of a path, but it also made
          // it impossible for the agent to actually reach a setpoint
          // (distance bottomed out at ~12 px because the speed floor
          // kept overshooting). Without a floor, vTarget rolls smoothly
          // to zero as distL→0 and the agent stops cleanly without ever
          // needing a hard-brake special case.
          const vTarget = clamp(distL * 2.35, 0, 175);
          const omegaPP = (2 * vTarget * Math.sin(alpha)) / Ld;

          // Frenet-frame corrections. When we have a real path projection
          // (i.e. not a free-floating setpoint), use the cross-track and
          // heading errors to refine on top of pure pursuit. Without these,
          // pure pursuit alone leaves a steady-state offset on tight curves
          // and can't reject lateral disturbances.
          let omegaCorr = 0;
          if (pathState) {
            const eyNorm = pathState.ey / Ld;
            errorRef.current.integralCross = clamp(
              errorRef.current.integralCross + eyNorm * dt,
              -3,
              3
            );
            // Sign convention (see computePathState): ey > 0 ⇒ agent is to the
            // left of the forward tangent, so the corrective ω must be
            // negative to bend the heading back toward the path.
            const Kp = gainRef.current.p;
            const Ki = gainRef.current.i;
            const Kphi = gainRef.current.d;
            omegaCorr =
              -Kp * eyNorm
              - Ki * errorRef.current.integralCross
              + Kphi * pathState.ephi;
            errorRef.current.prevEphi = pathState.ephi;

            // Track ey for the error plot — this is the actual tracking error
            // the controller is trying to drive to zero.
            const history = errorHistoryRef.current;
            history.push({ t: now, ey: pathState.ey });
            while (history.length > 0 && now - history[0].t > 6000) history.shift();
          } else {
            // Free-floating setpoint: bleed off integrator so it doesn't wind
            // up while the controller is in a different mode.
            errorRef.current.integralCross *= Math.max(0, 1 - dt * 2);
          }

          // ω_pp scales with vTarget so it naturally goes to zero with
          // it; the Frenet correction is also zero during setpoint mode
          // (pathState is null) so the agent doesn't spin in place when
          // stopped.
          const angularVelocity = clamp(omegaPP + omegaCorr, -5.5, 5.5);
          const linearVelocity = vTarget;
          agentRef.current = integrateAgent(agentRef.current, { angularVelocity, linearVelocity }, dt);
          agentRef.current.x = Math.min(w - 8, Math.max(8, agentRef.current.x));
          agentRef.current.y = Math.min(h - 8, Math.max(8, agentRef.current.y));
          const trace = agentTraceRef.current;
          const lastTrace = trace.at(-1);
          if (!lastTrace || distance(lastTrace, agentRef.current) > 3) {
            trace.push({ x: agentRef.current.x, y: agentRef.current.y, t: now });
          }
          agentTraceRef.current = trace.filter((point) => now - point.t < 6500).slice(-320);

          // Throttle the React state update for the live readout — once
          // every ~120 ms is plenty and avoids re-rendering at 60 Hz.
          if (pathState && now - lastReadoutAtRef.current > 120) {
            lastReadoutAtRef.current = now;
            setErrorReadout({ ex: pathState.ex, ey: pathState.ey, ephi: pathState.ephi });
          }
        }
      }

      const trace = agentTraceRef.current;
      for (let index = 0; index < trace.length; index += 1) {
        const point = trace[index];
        const alpha = Math.max(0, 1 - (now - point.t) / 6500) * 0.58;
        if (alpha <= 0) continue;
        ctx.beginPath();
        ctx.fillStyle = `rgba(98, 123, 175,${alpha})`;
        ctx.arc(point.x, point.y, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }

      if (trail.length >= 2) {
        const n = trail.length;
        const looped = pathClosedRef.current && n > 4;
        const at = (idx: number) => {
          if (looped) return trail[((idx % n) + n) % n];
          return trail[Math.max(0, Math.min(n - 1, idx))];
        };
        // Adjacent time-delta only — clamp to a sensible window so a looped
        // wraparound (negative Δt) and idle pauses (huge Δt) both fall back
        // to a typical frame interval. Wider deltas like dt02, dt13 are
        // built additively from these, keeping internal consistency.
        const adjDt = (a: TrailPoint, b: TrailPoint) => {
          const d = b.t - a.t;
          if (d > 4 && d < 240) return d;
          return 16;
        };

        // For a closed user stroke, the standard Catmull-Rom tangents at
        // trail[0] and trail[n-1] are computed from the *wraparound* chord
        // (trail[1] − trail[n-1]) and (trail[0] − trail[n-2]), which point
        // along the long closing chord rather than along the actual pen
        // direction at those samples — that's what produces the visible
        // kink at the join. Fix: fit a least-squares quadratic in
        // cumulative chord-length parameter through the first / last few
        // samples and use the polynomial's derivative at the boundary as
        // the tangent direction. Then override the Catmull-Rom tangent at
        // every place trail[0] or trail[n-1] appears (closing segment +
        // first regular segment + last regular segment) so all three
        // share the same direction at the boundary → G¹ continuous.
        let startTan: { x: number; y: number } | null = null;
        let endTan: { x: number; y: number } | null = null;
        if (looped && pathModeRef.current === "user") {
          const window = Math.min(6, n);
          startTan = fitBoundaryTangent(trail.slice(0, window), true);
          endTan = fitBoundaryTangent(trail.slice(n - window), false);
        }

        ctx.save();
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.lineWidth = 4;
        ctx.strokeStyle = "rgba(98, 123, 175,0.95)";
        ctx.shadowColor = "rgba(98, 123, 175,0.55)";
        ctx.shadowBlur = 10;
        ctx.beginPath();
        ctx.moveTo(trail[0].x, trail[0].y);
        if (n === 2) {
          ctx.lineTo(trail[1].x, trail[1].y);
        } else {
          // Catmull-Rom in time parameterization, converted to cubic Bezier.
          // For segment p1 → p2 with phantom neighbors p0, p3:
          //   tangent at p1 = (p2 - p0) / (t2 - t0)
          //   tangent at p2 = (p3 - p1) / (t3 - t1)
          //   Bezier control = endpoint ± tangent * dt12 / 3
          // This guarantees the curve passes through every sample and the
          // segment's spatial scale is determined by the actual time gap, so
          // dense pen samples produce tighter curves than fast strokes do.
          const segCount = looped ? n : n - 1;
          for (let i = 0; i < segCount; i += 1) {
            const p0 = at(i - 1);
            const p1 = at(i);
            const p2 = at(i + 1);
            const p3 = at(i + 2);
            const dt01 = adjDt(p0, p1);
            const dt12 = adjDt(p1, p2);
            const dt23 = adjDt(p2, p3);
            const dt02 = dt01 + dt12;
            const dt13 = dt12 + dt23;
            let m1x = (p2.x - p0.x) / dt02;
            let m1y = (p2.y - p0.y) / dt02;
            let m2x = (p3.x - p1.x) / dt13;
            let m2y = (p3.y - p1.y) / dt13;

            // Boundary-tangent override for closed user strokes. The scale
            //   v = chord / dt12
            // makes c1 = p1 + v·dt12/3 = p1 + tan_unit · chord / 3, i.e. the
            // bezier control sits ~1/3 of the segment chord ahead of the
            // endpoint along the locally-fit tangent — same magnitude
            // discipline as uniform Catmull-Rom on evenly-spaced points.
            if (startTan && endTan) {
              const segChord = Math.hypot(p2.x - p1.x, p2.y - p1.y);
              const scale = segChord / Math.max(1, dt12);
              if (i === 0) {
                // First segment: tangent at p1 = trail[0] — use start fit.
                m1x = startTan.x * scale;
                m1y = startTan.y * scale;
              }
              if (i === segCount - 1) {
                // Closing segment: p1 = trail[n-1], p2 = trail[0]. Both
                // tangents come from the local fits; same direction at the
                // joins as the first/last regular segments → G¹ smooth.
                m1x = endTan.x * scale;
                m1y = endTan.y * scale;
                m2x = startTan.x * scale;
                m2y = startTan.y * scale;
              } else if (i === segCount - 2) {
                // Last regular segment: tangent at p2 = trail[n-1] — use
                // end fit.
                m2x = endTan.x * scale;
                m2y = endTan.y * scale;
              }
            }

            // Same TENSION = 0.5 cardinal scaling as the densifier
            // (lib/path-densify.ts and segmentBezierControls). Keeps
            // the rendered curve and the algorithm's polyline view of
            // it visually identical so the lookahead dot stays on the
            // ink the user sees.
            const TANGENT_SCALE = 0.5;
            const c1x = p1.x + (m1x * dt12 * TANGENT_SCALE) / 3;
            const c1y = p1.y + (m1y * dt12 * TANGENT_SCALE) / 3;
            const c2x = p2.x - (m2x * dt12 * TANGENT_SCALE) / 3;
            const c2y = p2.y - (m2y * dt12 * TANGENT_SCALE) / 3;
            ctx.bezierCurveTo(c1x, c1y, c2x, c2y, p2.x, p2.y);
          }
        }
        ctx.stroke();
        ctx.restore();
      }

      const pathState = pathStateRef.current;
      if (pathState && !setpointRef.current) {
        // Cross-track-error visual: a thin segment from the agent down to its
        // closest projection on the path, with a small dot at the projection
        // and a short arrow showing the path tangent at that point.
        ctx.save();
        ctx.strokeStyle = "rgba(98, 123, 175,0.85)";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(agentRef.current.x, agentRef.current.y);
        ctx.lineTo(pathState.closest.x, pathState.closest.y);
        ctx.stroke();

        ctx.fillStyle = "rgba(98, 123, 175,0.95)";
        ctx.beginPath();
        ctx.arc(pathState.closest.x, pathState.closest.y, 3.2, 0, Math.PI * 2);
        ctx.fill();

        const tlen = 22;
        const tx = pathState.tangent.x * tlen;
        const ty = pathState.tangent.y * tlen;
        ctx.strokeStyle = "rgba(98, 123, 175,0.7)";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(pathState.closest.x, pathState.closest.y);
        ctx.lineTo(pathState.closest.x + tx, pathState.closest.y + ty);
        ctx.stroke();
        // Arrowhead
        const ang = Math.atan2(ty, tx);
        const ah = 5;
        ctx.beginPath();
        ctx.moveTo(pathState.closest.x + tx, pathState.closest.y + ty);
        ctx.lineTo(
          pathState.closest.x + tx - ah * Math.cos(ang - Math.PI / 7),
          pathState.closest.y + ty - ah * Math.sin(ang - Math.PI / 7)
        );
        ctx.moveTo(pathState.closest.x + tx, pathState.closest.y + ty);
        ctx.lineTo(
          pathState.closest.x + tx - ah * Math.cos(ang + Math.PI / 7),
          pathState.closest.y + ty - ah * Math.sin(ang + Math.PI / 7)
        );
        ctx.stroke();
        ctx.restore();
      }

      const lookahead = lookaheadRef.current;
      if (lookahead && !setpointRef.current) {
        ctx.save();
        ctx.setLineDash([5, 8]);
        ctx.beginPath();
        ctx.strokeStyle = "rgba(98, 123, 175,0.72)";
        ctx.lineWidth = 1.2;
        ctx.moveTo(agentRef.current.x, agentRef.current.y);
        ctx.lineTo(lookahead.x, lookahead.y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.strokeStyle = "rgba(98, 123, 175,0.95)";
        ctx.fillStyle = "rgba(98, 123, 175,0.18)";
        ctx.shadowColor = "rgba(98, 123, 175,0.8)";
        ctx.shadowBlur = 14;
        ctx.lineWidth = 2;
        ctx.arc(lookahead.x, lookahead.y, 11, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }

      const setpoint = setpointRef.current;
      if (setpoint) {
        ctx.beginPath();
        ctx.strokeStyle = "rgba(98, 123, 175,0.75)";
        ctx.lineWidth = 1.5;
        ctx.arc(setpoint.point.x, setpoint.point.y, 10, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Agent heading arrow — pink shaft + filled triangle pointing along
      // agent.theta. Rendered before the agent body so the disc overlays
      // the arrow base, making it look like the arrow is emitted from the
      // agent. Compared to the indigo path-tangent arrow at the closest
      // point, the angle between the two arrows is exactly eᵩ.
      {
        const hLen = 26;
        const ang = agentRef.current.theta;
        const hx = agentRef.current.x + Math.cos(ang) * hLen;
        const hy = agentRef.current.y + Math.sin(ang) * hLen;
        ctx.save();
        ctx.strokeStyle = "rgba(98, 123, 175,0.95)";
        ctx.lineWidth = 2;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(agentRef.current.x, agentRef.current.y);
        ctx.lineTo(hx, hy);
        ctx.stroke();
        const ah = 7;
        ctx.fillStyle = "rgba(98, 123, 175,0.95)";
        ctx.beginPath();
        ctx.moveTo(hx, hy);
        ctx.lineTo(hx - ah * Math.cos(ang - Math.PI / 6), hy - ah * Math.sin(ang - Math.PI / 6));
        ctx.lineTo(hx - ah * Math.cos(ang + Math.PI / 6), hy - ah * Math.sin(ang + Math.PI / 6));
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }

      ctx.beginPath();
      ctx.fillStyle = "#627BAF";
      ctx.shadowColor = "rgba(98, 123, 175,0.65)";
      ctx.shadowBlur = 18;
      ctx.arc(agentRef.current.x, agentRef.current.y, 9, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      const errorCanvas = errorCanvasRef.current;
      if (errorCanvas) {
        const errCtx = errorCanvas.getContext("2d");
        if (errCtx) {
          // Read theme-driven colours so the plot stays legible in both
          // light and dark modes against the lava-lamp glass background.
          const root = getComputedStyle(document.documentElement);
          const plotBg = root.getPropertyValue("--plot-bg").trim() || "rgba(11,16,32,0.55)";
          const plotGrid = root.getPropertyValue("--plot-grid").trim() || "rgba(245,245,245,0.18)";
          const plotAxis = root.getPropertyValue("--plot-axis").trim() || "rgba(245,245,245,0.5)";
          const plotText = root.getPropertyValue("--plot-text").trim() || "rgba(245,245,245,0.78)";
          const traceColor = root.getPropertyValue("--trace").trim() || "rgba(98, 123, 175,1)";

          const errRect = errorCanvas.getBoundingClientRect();
          const ew = errRect.width;
          const eh = errRect.height;
          errCtx.clearRect(0, 0, ew, eh);
          errCtx.fillStyle = plotBg;
          errCtx.fillRect(0, 0, ew, eh);

          const padL = 36;
          const padR = 10;
          const padT = 12;
          const padB = 16;
          const plotW = Math.max(1, ew - padL - padR);
          const plotH = Math.max(1, eh - padT - padB);
          const windowMs = 6000;
          // Auto-scale ey range based on the lookahead — a good rule of thumb
          // is that the cross-track error should stay well inside Ld; this
          // keeps the plot readable across slider settings.
          const eyMax = Math.max(20, gainRef.current.lookahead * 0.6);

          // Frame
          errCtx.strokeStyle = plotAxis;
          errCtx.lineWidth = 1;
          errCtx.beginPath();
          errCtx.moveTo(padL, padT);
          errCtx.lineTo(padL, padT + plotH);
          errCtx.lineTo(padL + plotW, padT + plotH);
          errCtx.stroke();

          // Zero line (path)
          const zeroY = padT + plotH / 2;
          errCtx.strokeStyle = plotGrid;
          errCtx.setLineDash([3, 4]);
          errCtx.beginPath();
          errCtx.moveTo(padL, zeroY);
          errCtx.lineTo(padL + plotW, zeroY);
          errCtx.stroke();
          errCtx.setLineDash([]);

          errCtx.fillStyle = plotText;
          errCtx.font = "10px var(--font-body), system-ui, sans-serif";
          errCtx.textBaseline = "middle";
          errCtx.textAlign = "right";
          errCtx.fillText(`+${Math.round(eyMax)}`, padL - 4, padT);
          errCtx.fillText("0", padL - 4, zeroY);
          errCtx.fillText(`−${Math.round(eyMax)}`, padL - 4, padT + plotH);
          errCtx.textAlign = "left";
          errCtx.textBaseline = "top";
          errCtx.fillText("cross-track error eᵧ (px)", padL + 4, 0);
          errCtx.textAlign = "right";
          errCtx.fillText("now", padL + plotW, padT + plotH + 2);
          errCtx.textAlign = "left";
          errCtx.fillText("−6s", padL, padT + plotH + 2);

          const history = errorHistoryRef.current;
          if (history.length >= 2) {
            errCtx.strokeStyle = traceColor;
            errCtx.lineWidth = 1.8;
            errCtx.beginPath();
            for (let i = 0; i < history.length; i += 1) {
              const sample = history[i];
              const age = now - sample.t;
              if (age > windowMs) continue;
              const x = padL + plotW * (1 - age / windowMs);
              const yClamped = Math.max(-eyMax, Math.min(eyMax, sample.ey));
              const y = zeroY - (yClamped / eyMax) * (plotH / 2);
              if (i === 0) errCtx.moveTo(x, y);
              else errCtx.lineTo(x, y);
            }
            errCtx.stroke();

            const latest = history[history.length - 1];
            const yLatest = Math.max(-eyMax, Math.min(eyMax, latest.ey));
            const lx = padL + plotW;
            const ly = zeroY - (yLatest / eyMax) * (plotH / 2);
            errCtx.beginPath();
            errCtx.fillStyle = traceColor;
            errCtx.shadowColor = traceColor;
            errCtx.shadowBlur = 8;
            errCtx.arc(lx, ly, 2.8, 0, Math.PI * 2);
            errCtx.fill();
            errCtx.shadowBlur = 0;
          }
        }
      }

      frame = requestAnimationFrame(render);
    };

    frame = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(frame);
      resizeObserver.disconnect();
      resetRef.current = null;
    };
  }, []);

  const updateGain = (name: keyof Gains, value: number) => {
    setGains((current) => ({ ...current, [name]: value }));
  };

  const canvasPoint = (event: PointerEvent<HTMLCanvasElement> | MouseEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  };

  const resetAgentForStroke = (point: Vec2) => {
    agentRef.current = {
      x: point.x - 24,
      y: point.y,
      theta: 0,
      v: 0
    };
    agentTraceRef.current = [];
    lookaheadRef.current = null;
    pathProgressRef.current = null;
    pathStateRef.current = null;
    errorRef.current = { integralCross: 0, prevEphi: 0 };
    errorHistoryRef.current = [];
  };

  const beginUserPath = (point: Vec2, now: number) => {
    trailRef.current.clear();
    resetAgentForStroke(point);
    pathModeRef.current = "user";
    pathClosedRef.current = false;
    setpointRef.current = null;
    trailRef.current.add(point.x, point.y, now, 12);
  };

  const restoreDemoPath = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const now = performance.now();
    const w = rect.width;
    const h = rect.height;
    const seedPoints = Array.from({ length: 180 }, (_, index) => {
      const u = index / 180;
      const a = u * Math.PI * 2;
      return {
        x: w * (0.5 + Math.sin(a) * 0.34),
        y: h * (0.45 + Math.sin(a * 2) * 0.18),
        t: now + index * 16
      };
    });
    trailRef.current.seed(seedPoints);
    agentRef.current = { x: seedPoints[0].x, y: seedPoints[0].y, theta: 0, v: 0 };
    agentTraceRef.current = [];
    lookaheadRef.current = null;
    pathProgressRef.current = { index: 0, u: 0 };
    pathStateRef.current = null;
    pathModeRef.current = "demo";
    pathClosedRef.current = true;
    errorRef.current = { integralCross: 0, prevEphi: 0 };
    errorHistoryRef.current = [];
    setpointRef.current = null;
  };

  const finalizeUserPath = () => {
    if (pathModeRef.current !== "user") {
      writeDebug(`${formatCounters()} fin: not-user mode=${pathModeRef.current}`);
      return;
    }
    const points = trailRef.current.get();
    // Need at least the first and last sample to do anything meaningful.
    // The 5-sample minimum that used to live here was for the *Bezier*
    // closure (polyfit needs enough samples to be stable); the stadium
    // path only uses `first` and `last`, so push the 5-sample gate
    // further down where it actually applies.
    if (points.length < 2) {
      writeDebug(`${formatCounters()} fin: demo (n<2 n=${points.length})`);
      restoreDemoPath();
      return;
    }

    // Decide between Bezier closure and stadium-track synthesis. The
    // discriminator is the *sagitta* — the maximum perpendicular
    // deviation of any sample from the start-to-end chord — divided by
    // chord length. It directly measures how much the stroke departs
    // from a line, independent of arc length:
    //   • straight or near-straight stroke: sagitta/chord ≈ 0      → stadium
    //   • quarter-circle:                   sagitta/chord ≈ 0.21   → Bezier
    //   • half-circle:                      sagitta/chord ≈ 0.50   → Bezier
    //   • U / scribble:                     sagitta/chord > 0.20   → Bezier
    // chord/arc on its own misclassified gentle curves and was too
    // coarse — a quarter-circle's chord/arc is ≈ 0.90 which overlapped
    // with "barely-curved" strokes that overshoot the Bezier closure.
    let arcLen = 0;
    for (let i = 1; i < points.length; i += 1) {
      arcLen += Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y);
    }
    if (arcLen < 1) {
      writeDebug(`${formatCounters()} fin: demo (arcLen<1 n=${points.length})`);
      restoreDemoPath();
      return;
    }
    const first = points[0];
    const last = points[points.length - 1];
    const chord = Math.hypot(last.x - first.x, last.y - first.y);

    // Sagitta: max |(p − first) · perp(chord̂)|.
    let sagitta = 0;
    if (chord > 1) {
      const ux = (last.x - first.x) / chord;
      const uy = (last.y - first.y) / chord;
      for (let i = 0; i < points.length; i += 1) {
        const dx = points[i].x - first.x;
        const dy = points[i].y - first.y;
        const dev = Math.abs(dx * uy - dy * ux);
        if (dev > sagitta) sagitta = dev;
      }
    } else {
      // Endpoints coincident — the path is a self-closing scribble; the
      // sagitta-vs-chord ratio is meaningless, but it's clearly closed.
      sagitta = arcLen;
    }
    const sagittaRatio = chord > 1 ? sagitta / chord : Number.POSITIVE_INFINITY;

    if (sagittaRatio < 0.12) {
      // Near-straight stroke. Synthesize a stadium-shaped track around
      // the user's line so the agent has a real closed loop to follow.
      //
      // Mobile-friendly thresholds: even a tiny stroke (chord ≥ 4 px)
      // becomes a stadium. Smaller chords are padded so the resulting
      // track is at least walkable. The previous chord<10 cutoff was
      // tuned for desktop pens — finger-drawn strokes on mobile sit
      // around 5–15 px chord on a 300 px canvas and were getting
      // rejected to the demo fallback, which looked like "auto-close
      // not working." Now any real drag produces a usable loop.
      if (chord < 4) {
        writeDebug(`${formatCounters()} fin: demo (chord<4 chord=${chord.toFixed(1)} n=${points.length})`);
        restoreDemoPath();
        return;
      }
      const usableChord = Math.max(chord, 12);
      const halfWidth = Math.max(20, Math.min(60, usableChord * 0.45));
      const stadium = makeStadiumLoop(first, last, halfWidth);
      if (stadium.length >= 5) {
        trailRef.current.seed(stadium);
        pathClosedRef.current = true;
        pathProgressRef.current = null;
        writeDebug(
          `${formatCounters()} fin: STADIUM chord=${chord.toFixed(1)} ratio=${sagittaRatio.toFixed(2)} n=${points.length}`
        );
      } else {
        writeDebug(`${formatCounters()} fin: demo (stadium-empty chord=${chord.toFixed(1)})`);
        restoreDemoPath();
      }
      return;
    }

    // Curved stroke: drop the threshold from 5 → 3 so short curved
    // mobile strokes don't fall to the demo fallback. densifyPath
    // handles small-n loops fine; the polyfit tangent estimate just
    // becomes a chord secant for n=2-3, which is what we want anyway
    // when the input is too sparse for a meaningful quadratic fit.
    if (points.length < 3) {
      writeDebug(`${formatCounters()} fin: demo (n<3 for bezier n=${points.length})`);
      restoreDemoPath();
      return;
    }

    // Replace sparse pen samples with a ~4 px-spaced
    // sampling along the actual rendered Bezier curve (closing-segment
    // polyfit override included, matching the renderer exactly). This
    // unifies the geometry the algorithm sees with the geometry the user
    // sees: the closest-point projection now lands on the visible curve
    // instead of on the chord polygon between sparse samples — most
    // importantly along the long closing segment, where the chord is far
    // from the rendered arc.
    const dense = densifyPath(points, true);
    trailRef.current.seed(dense);
    pathClosedRef.current = true;
    // Force a fresh closest-segment search next frame now that the path
    // topology and sample density have both changed.
    pathProgressRef.current = null;
    writeDebug(
      `${formatCounters()} fin: BEZIER chord=${chord.toFixed(1)} ratio=${sagittaRatio.toFixed(2)} n=${points.length}→${dense.length}`
    );
  };

  const addUserPoint = (point: Vec2, now: number) => {
    trailRef.current.add(point.x, point.y, now, 12);
  };

  return (
    <div className={compact ? "w-full" : "w-full"}>
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <span className="text-[12px] font-semibold uppercase tracking-[0.18em] text-ink">
          pure pursuit · path following
        </span>
        <div className="flex items-baseline gap-3">
          <span className="text-[11px] text-ink-soft">
            drag to draw a path · click to set a goal
          </span>
          <button
            type="button"
            onClick={() => resetRef.current?.()}
            className="text-[11px] uppercase tracking-[0.16em] text-mark transition-colors hover:text-ink focus-visible:text-ink focus-visible:outline-none"
            aria-label="Reset to default infinity path"
          >
            ↻ reset
          </button>
        </div>
      </div>
      <div className="relative">
      <canvas
        ref={canvasRef}
        aria-label="path-following control toy"
        // touch-none: prevent the browser from claiming the gesture (page
        //   scroll, pinch-zoom, double-tap-zoom) so pointer events keep
        //   flowing on touchscreens. Without this, mobile drags get
        //   cancelled the moment the finger moves and the user can't draw.
        // select-none: prevent text-selection from kicking in on long
        //   press over the canvas on iOS Safari and on desktop drag-drag.
        // data-lenis-prevent: tells the smooth-scroll library to ignore
        //   wheel/touch events that originate inside this canvas, so the
        //   page doesn't try to scroll while the user is drawing a path.
        // overscroll-none: belt-and-suspenders against iOS scroll-chaining.
        className={`block w-full cursor-crosshair touch-none select-none overscroll-none rounded-md border border-mark/35 bg-[var(--canvas-bg)] shadow-[0_10px_32px_rgba(0,0,0,0.5),0_0_60px_-12px_rgba(98, 123, 175,0.30)] ${compact ? "h-[260px]" : "h-[300px] md:h-[440px]"}`}
        data-lenis-prevent
        // Inline touch-action repeated as a defensive duplicate — some iOS
        // Chrome versions occasionally drop Tailwind utility classes on
        // first paint; an inline style is harder for the engine to ignore.
        style={{ touchAction: "none" }}
        role="img"
        onClick={(event) => {
          if (suppressNextClickRef.current) {
            suppressNextClickRef.current = false;
            return;
          }
          const point = canvasPoint(event);
          setpointRef.current = { point, since: performance.now(), origin: pointerRef.current };
        }}
        onKeyDown={(event) => {
          if (event.key === "Escape") {
            setpointRef.current = null;
            // Match the in-render setpoint-clear path — the agent's
            // closest segment is unknown to the controller until the
            // next full search.
            pathProgressRef.current = null;
          }
        }}
        onPointerDown={(event) => {
          // Touch is handled by the native touchstart/move/end listeners
          // in the useEffect above (more reliable on iOS than the pointer
          // events, which can drop deliveries silently after capture).
          if (event.pointerType === "touch") return;
          // Only handle the primary pointer — secondary touches in a
          // multi-finger gesture should be ignored, otherwise a second
          // finger coming down mid-stroke would clobber the path.
          if (!event.isPrimary) return;
          // Capture the pointer so subsequent move/up events route to
          // this canvas even when the finger leaves its bounds. Mobile
          // browsers especially route pointermove to whatever element
          // is under the finger by default, which loses samples and
          // fires pointerleave prematurely. setPointerCapture is the
          // documented fix.
          try {
            event.currentTarget.setPointerCapture(event.pointerId);
          } catch {
            // Capture isn't available (very old WebView, or the pointer
            // already lost) — fall back to the un-captured behaviour
            // and rely on pointerleave to clean up.
          }
          const point = canvasPoint(event);
          const t = performance.now();
          pointerDownRef.current = { point, moved: false, t, pointerId: event.pointerId };
          pointerRef.current = point;
          pointerTimeRef.current = t;
          // Don't begin a user path here — wait for actual movement. A
          // bare click should set a goal-point setpoint without erasing
          // whatever path is already loaded (demo or a previous user
          // stroke), otherwise the agent ends up stranded on a 1-sample
          // trail when the setpoint clears.
        }}
        onPointerMove={(event) => {
          if (event.pointerType === "touch") return;
          const down = pointerDownRef.current;
          if (!down || event.pointerId !== down.pointerId) return;
          const point = canvasPoint(event);
          const now = performance.now();
          if (!down.moved && distance(down.point, point) > 5) {
            down.moved = true;
            // Drag confirmed. Seed the trail with the original
            // pointer-down sample (using its real timestamp so the
            // TrailBuffer's time-parameterized EMA sees the actual
            // hold-then-move interval), then add the current point.
            beginUserPath(down.point, down.t);
            drawingRef.current = true;
            addUserPoint(point, now);
          } else if (down.moved && drawingRef.current) {
            addUserPoint(point, now);
          }
          pointerRef.current = point;
          pointerTimeRef.current = now;
        }}
        onPointerUp={(event) => {
          if (event.pointerType === "touch") return;
          const down = pointerDownRef.current;
          if (!down || event.pointerId !== down.pointerId) return;
          suppressNextClickRef.current = down.moved;
          if (drawingRef.current) finalizeUserPath();
          drawingRef.current = false;
          pointerDownRef.current = null;
          try {
            event.currentTarget.releasePointerCapture(event.pointerId);
          } catch {
            // Release can throw if capture was already lost — safe to ignore.
          }
        }}
        onPointerCancel={(event) => {
          if (event.pointerType === "touch") return;
          // Mobile-specific: the OS or browser preempts the pointer
          // (incoming notification, native gesture recogniser, scroll
          // chaining). Treat it the same as pointerup — finalize what
          // the user drew so far rather than discarding it.
          const down = pointerDownRef.current;
          if (!down || event.pointerId !== down.pointerId) return;
          suppressNextClickRef.current = down.moved;
          if (drawingRef.current) finalizeUserPath();
          drawingRef.current = false;
          pointerDownRef.current = null;
          try {
            event.currentTarget.releasePointerCapture(event.pointerId);
          } catch {
            // Already released.
          }
        }}
        onPointerLeave={(event) => {
          // CRITICAL: skip touch pointers. The native touchstart/move/end
          // listeners above own all touch state — including drawingRef.
          // iOS dispatches a synthetic pointerleave (with
          // pointerType="touch") during a touch drag whenever the canvas
          // reflows (URL bar show/hide, ResizeObserver tick, etc.) and
          // sometimes also right before touchend. Without this guard,
          // the cleanup branch below sees pointerDownRef === null
          // (because onPointerDown skipped touch), drawingRef === true
          // (set by the native touchmove handler), and flips
          // drawingRef = false mid-stroke — so by the time touchend
          // fires, finalizeUserPath() is gated out and the user's path
          // never auto-closes. Symptom in the ?debug=touch overlay was
          // `end moved=1 drawing=0`.
          if (event.pointerType === "touch") return;
          // With pointer capture set in onPointerDown, pointermove
          // continues firing while the finger is outside the canvas, so
          // we must NOT treat pointerleave as drag-end. Only act here
          // as a defensive cleanup if something went wrong upstream
          // (capture failed, drag was never started).
          if (!pointerDownRef.current && drawingRef.current) {
            drawingRef.current = false;
          }
        }}
        tabIndex={0}
      />
      {debugEnabled && (
        <div
          ref={debugRef}
          // Mobile-touch debug overlay (?debug=touch). Pointer-events
          // none so it never absorbs the gesture. White text on a
          // semi-opaque dark backdrop so it's legible over both light
          // and dark canvases. Word-break for long readouts.
          className="pointer-events-none absolute left-1 top-1 max-w-[calc(100%-8px)] rounded-sm bg-black/70 px-1.5 py-0.5 font-mono text-[10px] leading-tight text-white"
          style={{ wordBreak: "break-all" }}
        >
          (touch debug active — draw to see flow)
        </div>
      )}
      </div>
      <canvas
        ref={errorCanvasRef}
        aria-label="cross-track error over time"
        className="mt-3 block h-[88px] w-full rounded-md border border-mark/30 bg-[var(--canvas-bg)] shadow-[0_8px_24px_rgba(0,0,0,0.4),0_0_40px_-12px_rgba(98, 123, 175,0.22)]"
        role="img"
      />
      {/* Live Frenet-frame error readout. No label heading — the values
          stand on their own. Each numeric span has a fixed minimum width
          plus tabular-nums so the row never shifts when values change
          width (was the cause of "lines jumping" on mobile). */}
      <div className="mt-2 flex flex-wrap items-baseline justify-end gap-x-4 gap-y-1 font-mono text-[11px] tabular-nums">
        <span className="inline-flex items-baseline gap-1.5">
          <span className="text-ink-soft">eₓ</span>
          <span className="inline-block min-w-[36px] text-right text-ink">{errorReadout.ex.toFixed(1)}</span>
          <span className="text-ink-soft">px</span>
        </span>
        <span className="inline-flex items-baseline gap-1.5">
          <span className="text-ink-soft">eᵧ</span>
          <span className="inline-block min-w-[36px] text-right text-ink">{errorReadout.ey.toFixed(1)}</span>
          <span className="text-ink-soft">px</span>
        </span>
        <span className="inline-flex items-baseline gap-1.5">
          <span className="text-ink-soft">eᵩ</span>
          <span className="inline-block min-w-[36px] text-right text-ink">{errorReadout.ephi.toFixed(2)}</span>
          <span className="text-ink-soft">rad</span>
        </span>
      </div>
      <div className="mx-auto mt-4 grid max-w-[560px] grid-cols-2 gap-x-5 gap-y-3 md:grid-cols-4" data-testid="hero-sliders">
        {controls.map(({ name, label, unit }) => (
          <label key={name} className="grid gap-1">
            <span
              className="flex items-center justify-between text-[11px] font-medium leading-none tracking-[-0.02em]"
              style={{ color: "var(--ink-soft)" }}
            >
              <span>{label}</span>
              <span>
                {gains[name].toFixed(name === "lookahead" ? 0 : 2)}
                {unit ?? ""}
              </span>
            </span>
            <input
              aria-label={name === "lookahead" ? "Lookahead" : name.toUpperCase()}
              className="h-5 w-full"
              // Inline `accent-color: var(--mark)` instead of Tailwind's
              // `accent-mark` utility — the utility-class → CSS-var chain
              // can lag behind the theme toggle on iOS, leaving the slider
              // thumb stuck at the previous theme's accent until the next
              // interaction. Inline var() resolves at every paint.
              style={{ accentColor: "var(--mark)" }}
              max={ranges[name].max}
              min={ranges[name].min}
              step={ranges[name].step}
              title={`${label}: ${gains[name].toFixed(name === "lookahead" ? 0 : 2)}${unit ?? ""}`}
              type="range"
              value={gains[name]}
              onChange={(event) => updateGain(name, Number(event.target.value))}
              onKeyDown={(event) => {
                if (!event.shiftKey) return;
                const direction = event.key === "ArrowRight" || event.key === "ArrowUp" ? 1 : event.key === "ArrowLeft" || event.key === "ArrowDown" ? -1 : 0;
                if (!direction) return;
                event.preventDefault();
                updateGain(name, Math.min(ranges[name].max, Math.max(ranges[name].min, gains[name] + direction * ranges[name].step * 10)));
              }}
            />
          </label>
        ))}
      </div>
    </div>
  );
}
