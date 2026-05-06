"use client";

import dynamic from "next/dynamic";

// MDX wrapper around the path-following toy in compact mode.
//
// `dynamic(..., { ssr: false })` keeps the heavy canvas + pointer logic
// out of the server render — the toy mounts after hydration.

const HeroToy = dynamic(() => import("./hero-toy").then((m) => m.HeroToy), {
  ssr: false
});

export function Demo() {
  return (
    <div className="my-8 rounded-lg border border-rule bg-surface/70 p-4">
      <HeroToy compact />
    </div>
  );
}
