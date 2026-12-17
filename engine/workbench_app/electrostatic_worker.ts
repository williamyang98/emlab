/// <reference lib="webworker" />

// Dedicated Web Worker for non-blocking 2D electrostatic (`faer` sparse Cholesky) solves.
// Compiled from TypeScript by Trunk's pre_build `tsc` hook into `gen/electrostatic_worker.js`
// and copied alongside the hashed Trunk WASM bundle.

interface WasmInitOptions {
  module_or_path?: string | URL;
}

interface ElectrostaticWasmModule {
  default: (options?: WasmInitOptions) => Promise<unknown>;
  run_electrostatic_job?: (input: Uint8Array) => Uint8Array;
}

type WorkerRequest =
  | { type: "init"; moduleUrl: string; wasmUrl?: string }
  | { type: "job"; id: number; bytes: ArrayBuffer };

type WorkerResponse =
  | { type: "ready" }
  | { type: "result"; id: number; bytes: ArrayBuffer }
  | { type: "error"; id: number; message: string };

const workerScope: DedicatedWorkerGlobalScope =
  self as unknown as DedicatedWorkerGlobalScope;

let runJob: ((input: Uint8Array) => Uint8Array) | null = null;

function post(msg: WorkerResponse, transfer?: Transferable[]): void {
  if (transfer) {
    workerScope.postMessage(msg, transfer);
  } else {
    workerScope.postMessage(msg);
  }
}

workerScope.onmessage = async (ev: MessageEvent<unknown>): Promise<void> => {
  const msg = ev.data as Partial<WorkerRequest> | null;
  if (!msg || typeof msg !== "object" || typeof msg.type !== "string") {
    return;
  }

  if (msg.type === "init" && typeof msg.moduleUrl === "string") {
    try {
      const mod = (await import(msg.moduleUrl)) as ElectrostaticWasmModule;
      if (typeof msg.wasmUrl === "string" && msg.wasmUrl.length > 0) {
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
      post({ type: "ready" });
    } catch (err) {
      console.error("[electrostatic_worker] init failed:", err);
      post({
        type: "error",
        id: 0,
        message: `worker init failed (${msg.moduleUrl}): ${String(err)}`,
      });
    }
    return;
  }

  if (msg.type === "job" && typeof msg.id === "number" && msg.bytes instanceof ArrayBuffer) {
    if (!runJob) {
      post({
        type: "error",
        id: msg.id,
        message: "electrostatic worker is not initialized",
      });
      return;
    }
    try {
      const out = runJob(new Uint8Array(msg.bytes));
      const buf = out.buffer as ArrayBuffer;
      post({ type: "result", id: msg.id, bytes: buf }, [buf]);
    } catch (err) {
      post({
        type: "error",
        id: msg.id,
        message: String(err),
      });
    }
  }
};
