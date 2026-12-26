# Model Lab

Explore how a decoder-only transformer produces the next token. Select a block in the 3D model to see its inputs, its operation and where its output goes. The examples use illustrative values and run entirely in the browser.

## Explore the model

- Start with **Prefill** to follow “The cat sat” through the decoder. Switch to **Decode** to see how “on” attends to four positions using cached keys and values.
- Follow the ochre bypass pipes to see where each residual stream splits and rejoins. The blue return pipe carries the selected token back to the input.
- Choose **Compare** to inspect a dense feed-forward layer alongside a mixture of experts. The router selects two of sixteen experts per token, and a shared expert always runs.

Drag to orbit, scroll to zoom and select a label or tensor to move closer. Use **Space** to play or pause, **←** and **→** to step, **R** to reset the camera and **F** to enter Focus. **Escape** returns to the walkthrough.

## Run locally

Use Node.js 24 or newer, npm and a WebGL 2 browser.

```sh
npm ci
npm run dev
```

Open the local URL printed by Vite. To check changes and preview the production build, run these commands.

```sh
npm test
npm run build
npm run preview
```

Serve the contents of `dist/` on any static HTTP server. The build includes fonts and rendering assets.

## License

[MIT](LICENSE)
