import type { TrailPoint } from "./control";
import { densifyOpenPath } from "./path-densify";

// Smoothing time-constant for the time-parameterized one-pole low-pass
// applied as new pen samples come in. With tau ≈ 18 ms, a typical 16 ms
// pointer event gives α ≈ 1 - e^(-16/18) ≈ 0.59 — so pen tremor at high
// event rates is filtered, while a long pause (large Δt → α → 1) snaps
// straight to the new sample with no perceptible lag. The smoothing
// runs on the *raw* sample stream; the densification step then rounds
// any remaining sharp corners via Catmull-Rom interpolation.
const SMOOTHING_TAU_MS = 18;

/**
 * Holds a stream of pen samples and exposes a *densified* view of them.
 *
 * Internally we keep two structures:
 *  - `raw`: the EMA-smoothed pen samples as they arrive. This is the
 *    source of truth.
 *  - `cachedDense`: a Catmull-Rom-densified polyline computed from
 *    `raw`. This is what `get()` returns. Cache is invalidated whenever
 *    `raw` changes (via `add` or `prune`).
 *
 * Why densify? The renderer draws a Catmull-Rom Bezier through the
 * samples, but the lookahead and closest-point projection walk the
 * straight-chord polyline between consecutive samples. If the polyline
 * is sparse (fast pen) or has sharp angles (corners), the lookahead's
 * tangent snaps at every segment crossing — visibly "jumping". By
 * densifying along the same Catmull-Rom curve the renderer would draw,
 * the polyline that the algorithm sees *is* the visible curve to within
 * sub-pixel error, and the lookahead glides smoothly even through
 * sharp drawn corners.
 */
export class TrailBuffer {
  private raw: TrailPoint[] = [];
  private cachedDense: TrailPoint[] | null = null;
  private readonly ttl: number;
  private lastRaw: TrailPoint | null = null;

  constructor(ttl = 2000) {
    this.ttl = ttl;
  }

  add(x: number, y: number, t: number, minDistance = 3) {
    if (this.lastRaw && Math.hypot(x - this.lastRaw.x, y - this.lastRaw.y) < minDistance) {
      return;
    }
    let sx = x;
    let sy = y;
    if (this.lastRaw) {
      const dt = Math.max(1, t - this.lastRaw.t);
      const alpha = 1 - Math.exp(-dt / SMOOTHING_TAU_MS);
      sx = this.lastRaw.x + (x - this.lastRaw.x) * alpha;
      sy = this.lastRaw.y + (y - this.lastRaw.y) * alpha;
    }
    const point = { x: sx, y: sy, t };
    this.raw.push(point);
    this.lastRaw = point;
    this.cachedDense = null;
    this.prune(t);
  }

  /**
   * Replace contents with a pre-built path. Used for the demo seed,
   * stadium synthesis, and the post-finalize Bezier closure — all of
   * which produce points that are *already* dense, so we skip the
   * densification step and treat the seeded array as both the raw
   * source and the dense output.
   */
  seed(points: TrailPoint[]) {
    const copy = points.slice();
    this.raw = copy;
    this.cachedDense = copy;
    this.lastRaw = points.at(-1) ?? null;
  }

  prune(now: number) {
    if (!Number.isFinite(this.ttl)) return;
    const filtered = this.raw.filter((point) => now - point.t <= this.ttl);
    if (filtered.length !== this.raw.length) {
      this.raw = filtered;
      this.cachedDense = null;
      this.lastRaw = filtered.at(-1) ?? null;
    }
  }

  get(now?: number): TrailPoint[] {
    if (typeof now === "number") this.prune(now);
    if (this.cachedDense === null) {
      this.cachedDense =
        this.raw.length >= 2 ? densifyOpenPath(this.raw) : this.raw.slice();
    }
    return this.cachedDense;
  }

  clear() {
    this.raw = [];
    this.cachedDense = [];
    this.lastRaw = null;
  }
}
