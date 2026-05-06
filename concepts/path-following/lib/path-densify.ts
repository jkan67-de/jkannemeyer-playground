import type { TrailPoint } from "./control";

// Adjacent time-delta with a robust window — clamps a wraparound (negative
// Δt, only possible on looped paths) and idle-pause (huge Δt) to a
// typical 16 ms frame interval. Mirrors the renderer's adjDt helper so
// the densified curve matches what the canvas Bezier code produces.
function adjDt(a: TrailPoint, b: TrailPoint): number {
  const d = b.t - a.t;
  if (d > 4 && d < 240) return d;
  return 16;
}

// Cardinal-spline tension applied to the Catmull-Rom Bezier control
// magnitudes. T=0 reproduces full Catmull-Rom (which overshoots at
// sharp corners — for a uniform 90° corner the curve loops 3-5 px
// outside the polyline); T=1 collapses to linear interpolation (no
// smoothing). T=0.5 cuts overshoot roughly in half while preserving
// most of the rounding on genuinely smooth strokes. The dense polyline
// then no longer traces a fish-hook through every sharp corner, so
// the lookahead's tangent doesn't swing through that loop as it
// crosses the corner — which was the "lookahead jump" you were seeing.
const TENSION = 0.5;
const TANGENT_SCALE = 1 - TENSION;

/**
 * Cardinal-tensioned Catmull-Rom densification of an open polyline, in
 * time parameterization.
 *
 * For each segment p1→p2 we compute Catmull-Rom tangents using the
 * neighboring samples p0 and p3 (clamping at the boundaries by
 * duplicating the endpoints), scale them by (1−TENSION) to suppress
 * sharp-corner overshoot, convert to a cubic Bezier, and sample the
 * curve at roughly `targetStep` pixel spacing along its length.
 *
 * Both the renderer and the algorithm consume the dense output, so the
 * geometry the user sees and the geometry the controller projects onto
 * are the same curve. The tension parameter is the only knob that
 * controls smooth-vs-faithful: lower → rounder corners (and bigger
 * overshoot at sharp ones), higher → tighter to the user's polyline.
 */
export function densifyOpenPath(raw: TrailPoint[], targetStep = 4): TrailPoint[] {
  if (raw.length < 2) return raw.slice();

  const at = (idx: number) => raw[Math.max(0, Math.min(raw.length - 1, idx))];
  const out: TrailPoint[] = [];

  for (let i = 0; i < raw.length - 1; i += 1) {
    const p0 = at(i - 1);
    const p1 = at(i);
    const p2 = at(i + 1);
    const p3 = at(i + 2);

    const dt01 = adjDt(p0, p1);
    const dt12 = adjDt(p1, p2);
    const dt23 = adjDt(p2, p3);
    const dt02 = dt01 + dt12;
    const dt13 = dt12 + dt23;

    const m1x = (p2.x - p0.x) / dt02;
    const m1y = (p2.y - p0.y) / dt02;
    const m2x = (p3.x - p1.x) / dt13;
    const m2y = (p3.y - p1.y) / dt13;

    // Cardinal-tensioned control points. The TANGENT_SCALE factor is
    // what prevents overshoot at sharp corners — without it the
    // (p2−p0) tangent at a 90° vertex points at the angle bisector
    // with full chord-half magnitude, and the resulting Bezier loops
    // outside the polyline as it tries to honour both endpoint
    // tangents.
    const c1x = p1.x + (m1x * dt12 * TANGENT_SCALE) / 3;
    const c1y = p1.y + (m1y * dt12 * TANGENT_SCALE) / 3;
    const c2x = p2.x - (m2x * dt12 * TANGENT_SCALE) / 3;
    const c2y = p2.y - (m2y * dt12 * TANGENT_SCALE) / 3;

    // Length estimate: average of chord and control-polygon length —
    // de Casteljau says the true arc length is bounded between these.
    const chord = Math.hypot(p2.x - p1.x, p2.y - p1.y);
    const polyLen =
      Math.hypot(c1x - p1.x, c1y - p1.y) +
      Math.hypot(c2x - c1x, c2y - c1y) +
      Math.hypot(p2.x - c2x, p2.y - c2y);
    const segLen = (chord + polyLen) / 2;
    const steps = Math.max(1, Math.round(segLen / targetStep));

    for (let s = 0; s < steps; s += 1) {
      const t = s / steps;
      const u = 1 - t;
      const u2 = u * u;
      const t2 = t * t;
      const x = u2 * u * p1.x + 3 * u2 * t * c1x + 3 * u * t2 * c2x + t2 * t * p2.x;
      const y = u2 * u * p1.y + 3 * u2 * t * c1y + 3 * u * t2 * c2y + t2 * t * p2.y;
      out.push({ x, y, t: p1.t + (p2.t - p1.t) * t });
    }
  }

  // Final endpoint (the loop above stops at t < 1 of the last segment).
  out.push({ ...raw[raw.length - 1] });
  return out;
}
