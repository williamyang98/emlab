/// <reference lib="webworker" />

// A Web Worker of `job_pool`, whose page side is `engine/job_pool/src/web.rs`. It loads the same program as the page
// and runs the jobs that it gets.
// Compiled from TypeScript by Trunk's pre_build `tsc` hook into `gen/job_worker.js` and copied next to the program.

interface Program {
  default: (options?: { module_or_path?: string }) => Promise<unknown>;
  job_pool_run: (name: string, bytes: Uint8Array) => Uint8Array;
  job_pool_memory: () => Uint8Array;
  job_pool_share: (id: number, kind: string, bytes: Uint8Array) => void;
  job_pool_forget: (id: number) => void;
}

type PageMessage =
  | { type: "init"; moduleUrl: string; wasmUrl?: string }
  | { type: "share"; id: number; kind: string; bytes: ArrayBuffer }
  | { type: "forget"; id: number }
  | { type: "job"; name: string; bytes: ArrayBuffer };

type WorkerMessage =
  | { type: "ready" }
  | { type: "result"; bytes: ArrayBuffer; memory: ArrayBuffer }
  | { type: "lost"; message: string };

const scope = self as unknown as DedicatedWorkerGlobalScope & { jobPoolPanic?: string };
let program: Program | null = null;

function post(message: WorkerMessage, transfer: Transferable[] = []): void {
  scope.postMessage(message, transfer);
}

async function handle(message: PageMessage): Promise<void> {
  if (message.type === "init") {
    const loaded = (await import(message.moduleUrl)) as Program;
    await loaded.default(message.wasmUrl ? { module_or_path: message.wasmUrl } : undefined);
    program = loaded;
    post({ type: "ready" });
    return;
  }
  if (!program) {
    throw new Error("the worker has no program yet");
  }
  switch (message.type) {
    case "share":
      program.job_pool_share(message.id, message.kind, new Uint8Array(message.bytes));
      break;
    case "forget":
      program.job_pool_forget(message.id);
      break;
    case "job": {
      const bytes = program.job_pool_run(message.name, new Uint8Array(message.bytes)).buffer as ArrayBuffer;
      const memory = program.job_pool_memory().buffer as ArrayBuffer;
      post({ type: "result", bytes, memory }, [bytes, memory]);
      break;
    }
  }
}

scope.onmessage = async (event: MessageEvent<PageMessage>): Promise<void> => {
  try {
    await handle(event.data);
  } catch (error) {
    // The page ends this worker then: after a panic the program can't be used any more
    post({ type: "lost", message: scope.jobPoolPanic ?? String(error) });
  }
};
