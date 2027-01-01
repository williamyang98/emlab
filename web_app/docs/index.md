---
layout: page
title: Documentation
---

<section class="docs-home">
  <header class="docs-home__header">
    <h1 class="docs-home__title">Documentation</h1>
    <p class="docs-home__subtitle">The Python library, symbolically verified electromagnetic derivations, contributor workflows, and engineering invariants for Impedance Lab (EC-FDTD 3D).</p>
  </header>
  <div class="docs-home__grid">
    <a class="docs-card" href="./python/">
      <div class="docs-card__body">
        <h2 class="docs-card__title">Python Library</h2>
        <p class="docs-card__desc">Install <code>em_lab</code>, get an impedance, TDR or radiation pattern from a few lines of Python, and drive the GPU solver yourself. With a full API reference.</p>
      </div>
      <div class="docs-card__footer">
        <span class="docs-btn docs-btn--primary">Get Started</span>
      </div>
    </a>
    <a class="docs-card" href="./guide/connect_an_agent">
      <div class="docs-card__body">
        <h2 class="docs-card__title">Connect an AI Agent</h2>
        <p class="docs-card__desc">Let your own AI program see the desktop app over MCP, and ask it how to use it or to fill in a design for you.</p>
      </div>
      <div class="docs-card__footer">
        <span class="docs-btn docs-btn--primary">Connect</span>
      </div>
    </a>
    <a class="docs-card" href="./derivations/3d_ec_fdtd">
      <div class="docs-card__body">
        <h2 class="docs-card__title">Mathematical Derivations</h2>
        <p class="docs-card__desc">Step-by-step derivations for 3D FDTD, 3D EC-FDTD, CFS-CPML, and 3D Electrostatics, cross-referenced against SymPy-verified equations in <code>proofs/equations.tex</code>.</p>
      </div>
      <div class="docs-card__footer">
        <span class="docs-btn docs-btn--primary">Open Derivations</span>
      </div>
    </a>
    <a class="docs-card" href="./guide/contributing">
      <div class="docs-card__body">
        <h2 class="docs-card__title">Contributing Guide</h2>
        <p class="docs-card__desc">Workspace layout, environment setup, and build/test workflows across Rust, WebGPU/WASM, Python bindings, SymPy proofs, and the web app.</p>
      </div>
      <div class="docs-card__footer">
        <span class="docs-btn">Read Guide</span>
      </div>
    </a>
    <a class="docs-card" href="./pitfalls/">
      <div class="docs-card__body">
        <h2 class="docs-card__title">Pitfalls &amp; Invariants</h2>
        <p class="docs-card__desc">Hard-won solver, WebGPU, WASM, and build constraints (<code>PIT-NNN</code>) linked directly from inline <code>@pitfall(...)</code> annotations in source code.</p>
      </div>
      <div class="docs-card__footer">
        <span class="docs-btn">Browse Pitfalls</span>
      </div>
    </a>
  </div>
  <div class="docs-home__quick">
    <h3 class="docs-home__quick-title">Quick Links — Derivations</h3>
    <div class="docs-home__quick-links">
      <a class="docs-chip" href="./derivations/3d_fdtd">3D FDTD</a>
      <a class="docs-chip" href="./derivations/3d_ec_fdtd">3D EC-FDTD</a>
      <a class="docs-chip" href="./derivations/3d_ec_fdtd_cpml">3D EC-FDTD CPML</a>
      <a class="docs-chip" href="./derivations/3d_electrostatic">3D Electrostatic</a>
    </div>
  </div>
</section>
