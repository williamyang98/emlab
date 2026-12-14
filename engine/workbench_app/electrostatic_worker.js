// Dedicated Web Worker for non-blocking 2D electrostatic (`faer` sparse LU) solves.
// Loaded as an ES module from `./electrostatic_worker.js` alongside the Trunk bundle.
let runJob = null;

self.onmessage = async (ev) => {
  const msg = ev.data;
  if (!msg || typeof msg !== "object") {
    return;
  }

  if (msg.type === "init") {
    try {
      const mod = await import(msg.moduleUrl);
      if (msg.wasmUrl) {
        await mod.default({ module_or_path: msg.wasmUrl });
      } else {
        await mod.default();
      }
      if (typeof mod.run_electrostatic_job !== "function") {
        throw new Error(
          `WASM module at ${msg.moduleUrl} does not export run_electrostatic_job`
        );
      }
      runJob = mod.run_electrostatic_job;
      self.postMessage({ type: "ready" });
    } catch (err) {
      console.error("[electrostatic_worker] init failed:", err);
      self.postMessage({
        type: "error",
        id: 0,
        message: `worker init failed (${msg.moduleUrl}): ${String(err)}`,
      });
    }
    return;
  }

  if (msg.type === "job") {
    if (!runJob) {
      self.postMessage({
        type: "error",
        id: msg.id,
        message: "electrostatic worker is not initialized",
      });
      return;
    }
    try {
      const out = runJob(new Uint8Array(msg.bytes));
      self.postMessage({ type: "result", id: msg.id, bytes: out.buffer }, [
        out.buffer,
      ]);
    } catch (err) {
      self.postMessage({
        type: "error",
        id: msg.id,
        message: String(err),
      });
    }
  }
};
