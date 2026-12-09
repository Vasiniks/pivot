# PIVOT

A browser-based speedcubing instrument: capture a Rubik's Cube solve from your laptop
webcam, reconstruct every turn and rotation in 3D, replay it in sync with the footage,
and get deterministic analysis of how the solve could have been better.

Everything runs locally in the browser. No accounts, no smart cube, no server.

> **Status: early development.** See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the
> plan, risks and acceptance criteria. Features that are not yet implemented, or that are
> experimental (notably webcam move recognition), are labelled as such in the app.

## Workspace

| Package | Purpose |
|---|---|
| `packages/cube-engine` | Cube state, notation, moves, rotations, orientation, validation |
| `apps/web` | The web app (Vite + React + three.js) |

```sh
npm install
npm test          # unit tests
npm run dev       # web app
```

## License

MIT
