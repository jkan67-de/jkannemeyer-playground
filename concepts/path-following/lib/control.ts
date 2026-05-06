export type Vec2 = {
  x: number;
  y: number;
};

export type TrailPoint = Vec2 & {
  t: number;
};

export type PathProgress = {
  index: number;
  u: number;
};

export type LookaheadResult = {
  target: Vec2;
  progress: PathProgress;
};

export type PIDGains = {
  p: number;
  i: number;
  d: number;
};

export type AgentState = {
  x: number;
  y: number;
  theta: number;
  v: number;
};

export type AgentControl = {
  angularVelocity: number;
  linearVelocity: number;
};

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

export function wrapAngle(angle: number) {
  let a = angle;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

export function crossTrackPID(
  error: number,
  prevError: number,
  integral: number,
  gains: PIDGains,
  dt = 1 / 60
) {
  const derivative = dt > 0 ? (error - prevError) / dt : 0;
  const angularVelocity = gains.p * error + gains.i * integral + gains.d * derivative;
  return clamp(angularVelocity, -5.5, 5.5);
}

export function distance(a: Vec2, b: Vec2) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function projectPointToSegment(point: Vec2, a: TrailPoint, b: TrailPoint) {
  const vx = b.x - a.x;
  const vy = b.y - a.y;
  const lenSq = vx * vx + vy * vy;
  if (lenSq === 0) return { point: { x: a.x, y: a.y }, u: 0 };
  const u = clamp(((point.x - a.x) * vx + (point.y - a.y) * vy) / lenSq, 0, 1);
  return {
    point: { x: a.x + vx * u, y: a.y + vy * u },
    u
  };
}

function segmentCount(trail: TrailPoint[], loop: boolean) {
  if (trail.length < 2) return 0;
  return loop ? trail.length : trail.length - 1;
}

function pointAt(trail: TrailPoint[], index: number) {
  return trail[index % trail.length];
}

function normalizedSegmentIndex(index: number, count: number) {
  return ((index % count) + count) % count;
}

export function findLookaheadPointWithProgress(
  trail: TrailPoint[],
  agentPos: Vec2,
  lookaheadDist: number,
  loop = false,
  previous?: PathProgress | null,
  searchRadius = 28
): LookaheadResult | null {
  if (trail.length === 0) return null;
  if (trail.length === 1) {
    return { target: { x: trail[0].x, y: trail[0].y }, progress: { index: 0, u: 0 } };
  }

  const count = segmentCount(trail, loop);
  if (count === 0) return null;

  let closest = {
    index: 0,
    u: 0,
    point: { x: trail[0].x, y: trail[0].y },
    dist: Number.POSITIVE_INFINITY
  };

  const candidates: number[] = [];
  if (previous && loop) {
    for (let offset = -searchRadius; offset <= searchRadius; offset += 1) {
      candidates.push(normalizedSegmentIndex(previous.index + offset, count));
    }
  } else if (previous) {
    const start = Math.max(0, previous.index - searchRadius);
    const end = Math.min(count - 1, previous.index + searchRadius);
    for (let i = start; i <= end; i += 1) candidates.push(i);
  } else {
    for (let i = 0; i < count; i += 1) candidates.push(i);
  }

  for (const rawIndex of candidates) {
    const i = normalizedSegmentIndex(rawIndex, count);
    const projected = projectPointToSegment(agentPos, pointAt(trail, i), pointAt(trail, i + 1));
    const d = distance(agentPos, projected.point);
    if (d < closest.dist) {
      closest = { index: i, u: projected.u, point: projected.point, dist: d };
    }
  }

  // Progress tracks where the agent is on the path (closest projection),
  // not where the lookahead point is. Next-frame search must stay centered
  // on the agent — otherwise a long lookahead pushes the search window
  // ahead of the agent and the closest-point query snaps to a far-off
  // segment, causing the lookahead to jump.
  const progress: PathProgress = {
    index: normalizedSegmentIndex(closest.index, count),
    u: closest.u
  };

  let remaining = lookaheadDist;
  let current = closest.point;
  let index = closest.index;
  let guard = 0;

  while (guard < count + 1) {
    const next = pointAt(trail, index + 1);
    const segmentLength = distance(current, next);
    if (segmentLength >= remaining) {
      const ratio = segmentLength === 0 ? 0 : remaining / segmentLength;
      return {
        target: {
          x: current.x + (next.x - current.x) * ratio,
          y: current.y + (next.y - current.y) * ratio
        },
        progress
      };
    }

    remaining -= segmentLength;
    index += 1;
    guard += 1;

    if (!loop && index >= count) {
      const last = trail[trail.length - 1];
      return { target: { x: last.x, y: last.y }, progress };
    }

    current = pointAt(trail, index);
  }

  const fallback = loop ? trail[0] : trail[trail.length - 1];
  return { target: { x: fallback.x, y: fallback.y }, progress };
}

export function findLookaheadPoint(trail: TrailPoint[], agentPos: Vec2, lookaheadDist: number, loop = false): Vec2 | null {
  return findLookaheadPointWithProgress(trail, agentPos, lookaheadDist, loop)?.target ?? null;
}

export type PathState = {
  /** Lookahead target the agent should chase. */
  target: Vec2;
  /** Closest point on the path to the agent (Frenet origin). */
  closest: Vec2;
  /** Unit tangent at the closest point, pointing along the path's forward direction. */
  tangent: Vec2;
  /** Path progress, indexed at the closest segment. */
  progress: PathProgress;
  /** Along-track error: signed displacement from the projected closest point along the tangent.
   *  In a pure projection this is ≈ 0 — included for completeness and for cases where the
   *  closest point falls at a segment endpoint (clamped projection). */
  ex: number;
  /** Cross-track error: signed perpendicular distance from agent to path.
   *  Positive when the agent is to the left of the forward tangent (math convention). */
  ey: number;
  /** Heading error: wrapped angle between the path tangent and the agent's heading. */
  ephi: number;
};

export function computePathState(
  trail: TrailPoint[],
  agent: AgentState,
  lookaheadDist: number,
  loop = false,
  previous?: PathProgress | null,
  searchRadius = 28
): PathState | null {
  const lookahead = findLookaheadPointWithProgress(trail, agent, lookaheadDist, loop, previous, searchRadius);
  if (!lookahead) return null;

  const count = segmentCount(trail, loop);
  if (count === 0) {
    return {
      target: lookahead.target,
      closest: { x: agent.x, y: agent.y },
      tangent: { x: Math.cos(agent.theta), y: Math.sin(agent.theta) },
      progress: lookahead.progress,
      ex: 0,
      ey: 0,
      ephi: 0
    };
  }

  const i = lookahead.progress.index;
  const a = pointAt(trail, i);
  const b = pointAt(trail, i + 1);
  const projected = projectPointToSegment(agent, a, b);
  const vx = b.x - a.x;
  const vy = b.y - a.y;
  const len = Math.hypot(vx, vy);
  // Degenerate segment — fall back to an arbitrary tangent so callers don't have to null-check
  // every Frenet term. ey/ephi will be near-zero for a trail of coincident points anyway.
  const tx = len > 0 ? vx / len : 1;
  const ty = len > 0 ? vy / len : 0;

  const dx = agent.x - projected.point.x;
  const dy = agent.y - projected.point.y;
  // Project (agent - closest) onto the tangent and the left-normal.
  // Left-normal in math coords is perp_left(T) = (-ty, tx).
  const ex = dx * tx + dy * ty;
  const ey = -dx * ty + dy * tx;

  const tangentAngle = Math.atan2(ty, tx);
  const ephi = wrapAngle(tangentAngle - agent.theta);

  return {
    target: lookahead.target,
    closest: projected.point,
    tangent: { x: tx, y: ty },
    progress: lookahead.progress,
    ex,
    ey,
    ephi
  };
}

export function integrateAgent(state: AgentState, control: AgentControl, dt: number): AgentState {
  const derivative = (s: AgentState) => ({
    x: control.linearVelocity * Math.cos(s.theta),
    y: control.linearVelocity * Math.sin(s.theta),
    theta: control.angularVelocity,
    v: (control.linearVelocity - s.v) * 7
  });

  const k1 = derivative(state);
  const k2 = derivative({
    x: state.x + (k1.x * dt) / 2,
    y: state.y + (k1.y * dt) / 2,
    theta: state.theta + (k1.theta * dt) / 2,
    v: state.v + (k1.v * dt) / 2
  });
  const k3 = derivative({
    x: state.x + (k2.x * dt) / 2,
    y: state.y + (k2.y * dt) / 2,
    theta: state.theta + (k2.theta * dt) / 2,
    v: state.v + (k2.v * dt) / 2
  });
  const k4 = derivative({
    x: state.x + k3.x * dt,
    y: state.y + k3.y * dt,
    theta: state.theta + k3.theta * dt,
    v: state.v + k3.v * dt
  });

  return {
    x: state.x + (dt / 6) * (k1.x + 2 * k2.x + 2 * k3.x + k4.x),
    y: state.y + (dt / 6) * (k1.y + 2 * k2.y + 2 * k3.y + k4.y),
    theta: wrapAngle(state.theta + (dt / 6) * (k1.theta + 2 * k2.theta + 2 * k3.theta + k4.theta)),
    v: state.v + (dt / 6) * (k1.v + 2 * k2.v + 2 * k3.v + k4.v)
  };
}
