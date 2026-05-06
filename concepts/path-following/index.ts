// Path-following playground concept.
//
// Interactive agent that pursues a hand-drawn open path using a PID
// cross-track controller against a forward-projected lookahead point.
// Self-contained: all supporting math (`./lib/control`,
// `./lib/trail-buffer`, `./lib/path-densify`) lives inside this folder.
// When the active study topic moves on — to pure pursuit, Stanley, MPC,
// etc. — that becomes a sibling concept folder, not an edit here.

export { HeroToy } from "./hero-toy";
export { Demo } from "./demo";
