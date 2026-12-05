# AROE Run Console

From this directory run `npm install` and `npm run build`. Start the backend from the repository root as described in ../backend/README.md. It serves out/ at / alongside the engine API.

The initial screen is an illustrative PDF + audio sample. Select New run to choose a starting case, edit the question, submit original files, or preview an example. Live runs use multipart POST /runs and server-sent events. Refreshing a live run reopens its durable snapshot and replays events. Run history stores recent run IDs in the current browser.

Click a graph node for route decisions, a module for its output, and a source reference to open a PDF page or play an audio excerpt. Timeline uses engine-reported timings. Sample timings and routes are illustrations. The fixture PDF and spoken WAV are bundled for offline use.

On a new Windows checkout, run `powershell -File ./prepare-examples.ps1` from frontend/ before building or running backend tests. This generates the fictional policy and spoken amendment locally.
