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
      await mod.default();
      runJob = mod.run_electrostatic_job;
      self.postMessage({ type: "ready" });
    } catch (err) {
      self.postMessage({
        type: "error",
        id: 0,
        message: `worker init failed: ${String(err)}`,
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
