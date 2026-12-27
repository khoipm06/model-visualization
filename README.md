# Model Lab

Explore how a decoder-only transformer produces the next token. Select a block in the 3D model to see its inputs, its operation and where its output goes. The examples use illustrative values and run entirely in the browser.

## Explore the model

- Start with **Prefill** to follow “The cat sat” through the decoder. Switch to **Decode** to see how “on” attends to four positions using cached keys and values.
- Follow the ochre bypass pipes to see where each residual stream splits and rejoins. The blue return pipe carries the selected token back to the input.
- Choose **Compare** to inspect a dense feed-forward layer alongside a mixture of experts. The router selects two of sixteen experts per token, and a shared expert always runs.

Drag to orbit, scroll to zoom and select a label or tensor to move closer. Use **Space** to play or pause, **←** and **→** to step, **R** to reset the camera and **F** to enter Focus. **Escape** returns to the walkthrough.

## Inspect an inference run

Select **Inference lab** to open the selected guide operation in a four-layer model with synthetic weights. The model runs locally on the CPU. In Compare, the lab starts on the Dense track.

- **Inspect** explains the current operation. Change the depth to see equations, tensor values or implementation details.
- **Memory** shows the KV cache. In MoE, adjust the number of resident experts per layer and compare cache hits and transfers. **HW** and the timeline use simulated hardware costs.
- **Profiles** estimates memory for Llama and Qwen architectures from metadata. Import a local Hugging Face `config.json` to inspect a supported configuration.
- **Save/Load** exports and restores experiments as JSON. A share link carries configuration settings only.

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
