# edge — a staging area, not a branch

This is not a branch to work on. It is regenerated from scratch by
`rebuild-edge.sh`, which resets it to upstream main and re-applies everything
below. **Anything committed directly to edge is lost on the next rebuild.**

It exists so all the work in flight can be run together in one build, before
any of it has been merged upstream. To change something here, change it on the
branch it comes from and rebuild.

Built 2026-12-03 20:36 UTC on top of upstream main
`a6c27cc`.

## What is in it

- `swapchain-sample-count` — ours: MSAA crash (#398, fixes #369)
- `logging-improvements` — ours: logging, crash dialog, 32-bit loader message (#401)
- `action-origin-queries` — ours: action origin queries for binding hints (from #397)
- `long-button-slot` — ours: long button binding slot (from #397, also in #400)
- `hl2-vr-mod-things` — ours: PR #397 - quirks, tracing, synthesized velocity
- `superhot-vr` — ours: PR #400 - SUPERHOT grab/menu, with #394 HMD identity
- `overlay-srgb-double-encode` — ours: 2D overlays sRGB-encoded twice (#457)
- `overlay-app-support` — ours: let OpenVR overlay applications run (wayvr/wlx)
- `origin/pr/382` — prikhi: controller pose transformations (#303)
- `stage-override` — ours: SetStageOverride_Async for Alyx (wip)
- `frame-submit-failure` — ours: skip the frame when the runtime fails (alt-tab crash)
- `26c2606` — ours: w x r velocity for offset poses (cherry-picked)
- `10ab5d2` — ours: trace pose positions and velocities (cherry-picked)
- `72358fb` — ours: synthesize angular velocity, precise pose trace (cherry-picked)
- `dd60c69` — ours: 25ms velocity window (cherry-picked)
- `e7fa620` — ours: edge-dev WIP (keyboard stub, profile grace, seated zero) (cherry-picked)
- `b718f4e` — ours: resolve MSAA through a matching-format staging image (cherry-picked)
- `226724e` — ours: log submitted texture formats and copy paths (cherry-picked)
- `6dcdba1` — ours: XRIZER_TEST_PATTERN / XRIZER_SAMPLE_PIXELS colour probes (cherry-picked)

## Using it

    ./rebuild-edge.sh      regenerate this branch
    ./rebuild-install.sh   build and install into /opt/xrizer

Conflicts are resolved once by hand; git rerere replays them on later
rebuilds. Every branch merged here must be based on upstream main - basing one
on a previous edge drags that whole history back in as conflicts.
