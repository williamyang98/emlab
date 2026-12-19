// Keeps a list of every live GPU buffer and texture, which WebGPU itself does not offer.
//
// A resource leaves the list when it is destroyed or when the garbage collector takes it. Until
// then the browser may keep its memory, even if the program has no more use for it.

/** GPUDevice -> { resources: Map of id -> { label, bytes, texture }, bufferBytes, textureBytes } */
const devices = new WeakMap();
/** GPUBuffer or GPUTexture -> { memory: its device's value in `devices`, id } */
const entries = new WeakMap();
const collected = new FinalizationRegistry(remove);
let nextId = 0;
let installed = false;

/** Bytes for each texel; compressed formats, which take at most this, count as 1. */
function texelBytes(format) {
  const channels = /^(rgba|bgra|rg|r)(8|16|32)/.exec(format);
  if (channels) {
    const count = { r: 1, rg: 2, rgba: 4, bgra: 4 }[channels[1]];
    return (count * Number(channels[2])) / 8;
  }
  if (/^(rgb10a2|rg11b10|rgb9e5)/.test(format)) return 4;
  const depth = {
    stencil8: 1,
    depth16unorm: 2,
    depth24plus: 4,
    depth32float: 4,
    "depth24plus-stencil8": 4,
    "depth32float-stencil8": 8,
  };
  return depth[format] ?? 1;
}

function textureBytes(t) {
  let texels = 0;
  for (let mip = 0; mip < t.mipLevelCount; mip++) {
    const at = (size) => Math.max(1, size >> mip);
    const layers = t.dimension === "3d" ? at(t.depthOrArrayLayers) : t.depthOrArrayLayers;
    texels += at(t.width) * at(t.height) * layers;
  }
  return texels * t.sampleCount * texelBytes(t.format);
}

function add(device, resource, bytes, texture) {
  let memory = devices.get(device);
  if (!memory) {
    memory = { resources: new Map(), bufferBytes: 0, textureBytes: 0 };
    devices.set(device, memory);
  }
  const entry = { memory, id: nextId++ };
  memory.resources.set(entry.id, { label: resource.label, bytes, texture });
  memory[texture ? "textureBytes" : "bufferBytes"] += bytes;
  entries.set(resource, entry);
  collected.register(resource, entry);
}

/** Does nothing for an entry already removed: a destroyed resource is collected later too. */
function remove({ memory, id }) {
  const resource = memory.resources.get(id);
  if (!resource) return;
  memory.resources.delete(id);
  memory[resource.texture ? "textureBytes" : "bufferBytes"] -= resource.bytes;
}

/** Starts listing resources made from now on. Does nothing the second time, or without WebGPU. */
export function install() {
  if (installed || typeof GPUDevice === "undefined") return;
  installed = true;

  const { createBuffer, createTexture, destroy } = GPUDevice.prototype;
  GPUDevice.prototype.createBuffer = function (descriptor) {
    const buffer = createBuffer.call(this, descriptor);
    add(this, buffer, buffer.size, false);
    return buffer;
  };
  GPUDevice.prototype.createTexture = function (descriptor) {
    const texture = createTexture.call(this, descriptor);
    add(this, texture, textureBytes(texture), true);
    return texture;
  };
  GPUDevice.prototype.destroy = function () {
    const memory = devices.get(this);
    for (const id of [...(memory?.resources.keys() ?? [])]) remove({ memory, id });
    return destroy.call(this);
  };
  for (const type of [GPUBuffer, GPUTexture]) {
    const destroyResource = type.prototype.destroy;
    type.prototype.destroy = function () {
      const entry = entries.get(this);
      if (entry) remove(entry);
      return destroyResource.call(this);
    };
  }
}

/** The live resources of `device`, as [label, bytes], or undefined before `install`. */
export function live(device) {
  if (!installed) return undefined;
  return Array.from(devices.get(device)?.resources.values() ?? [], (r) => [r.label, r.bytes]);
}

/** Bytes in the live buffers and textures of `device`, as [buffers, textures]. */
export function totals(device) {
  const memory = devices.get(device);
  return [memory?.bufferBytes ?? 0, memory?.textureBytes ?? 0];
}
