import { describe, expect, it } from "vitest";
import { computePathState, crossTrackPID, findLookaheadPoint, findLookaheadPointWithProgress, integrateAgent } from "./control";

describe("control helpers", () => {
  it("computes bounded pid angular velocity", () => {
    const result = crossTrackPID(2, 0, 0.1, { p: 3, i: 0.5, d: 1 }, 0.016);
    expect(result).toBeLessThanOrEqual(5.5);
  });

  it("finds a lookahead point along the nearest trail projection", () => {
    const target = findLookaheadPoint(
      [
        { x: 0, y: 0, t: 0 },
        { x: 100, y: 0, t: 1 },
        { x: 200, y: 0, t: 2 }
      ],
      { x: 25, y: 20 },
      50
    );
    expect(target?.x).toBeCloseTo(75);
    expect(target?.y).toBeCloseTo(0);
  });

  it("progress tracks the agent's closest segment, not the lookahead segment", () => {
    // Long straight path. Agent is at segment 0. Lookahead distance reaches
    // past several segments. Returned progress.index must reflect where the
    // agent is (segment 0), not where the lookahead point lands — otherwise
    // a downstream search window centered on previous.index will exclude the
    // agent and the next closest-point query will snap.
    const trail = Array.from({ length: 12 }, (_, i) => ({ x: i * 50, y: 0, t: i }));
    const result = findLookaheadPointWithProgress(trail, { x: 8, y: 4 }, 200);
    expect(result).not.toBeNull();
    expect(result!.progress.index).toBe(0);
    expect(result!.target.x).toBeCloseTo(208);
  });

  it("computes Frenet-frame errors at the closest projection", () => {
    // Path runs along +x at y = 0. Agent sits 7 px below the path (y = 7) with
    // heading rotated +π/4 from the path tangent. ey is signed perp distance
    // (positive when agent is left of forward tangent in math coords; here y
    // increases downward so y=7 is "below" the path → ey is positive).
    const trail = [
      { x: 0, y: 0, t: 0 },
      { x: 100, y: 0, t: 1 },
      { x: 200, y: 0, t: 2 }
    ];
    const state = computePathState(
      trail,
      { x: 50, y: 7, theta: -Math.PI / 4, v: 0 },
      40
    );
    expect(state).not.toBeNull();
    expect(state!.closest.x).toBeCloseTo(50);
    expect(state!.closest.y).toBeCloseTo(0);
    expect(state!.tangent.x).toBeCloseTo(1);
    expect(state!.tangent.y).toBeCloseTo(0);
    expect(state!.ex).toBeCloseTo(0);
    expect(state!.ey).toBeCloseTo(7);
    // Tangent angle is 0, agent.theta is -π/4 → ephi = wrap(0 - (-π/4)) = π/4
    expect(state!.ephi).toBeCloseTo(Math.PI / 4);
  });

  it("integrates forward motion with rk4", () => {
    const next = integrateAgent({ x: 0, y: 0, theta: 0, v: 0 }, { linearVelocity: 100, angularVelocity: 0 }, 0.1);
    expect(next.x).toBeCloseTo(10);
    expect(next.y).toBeCloseTo(0);
  });
});
