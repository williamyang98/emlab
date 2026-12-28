"""
Import, simplify and print the equations derived
"""
from __future__ import annotations
import argparse
import sympy as sp
from typing import Callable, TextIO
from types import TracebackType
from dataclasses import dataclass
from pathlib import Path
import sys
from .primitives import Vector3, AXES
from .extras import expand_and_cancel

class LatexBase:
    def __init__(self, fp: TextIO) -> None:
        self.fp = fp

    def writeln(self, text: str) -> None:
        print(text, file=self.fp, flush=True)

class LatexDocumentBlock(LatexBase):
    def __init__(self, fp: TextIO) -> None:
        super().__init__(fp)

    def __enter__(self) -> None:
        self.writeln("\\begin{document}")

    def __exit__(self, type_: type[BaseException] | None, value: BaseException | None, traceback: TracebackType | None) -> None:
        self.writeln("\\end{document}")

class LatexAlignBlock(LatexBase):
    def __init__(self, fp: TextIO) -> None:
        super().__init__(fp)

    def __enter__(self) -> None:
        self.writeln("\\begin{align}")

    def __exit__(self, type_: type[BaseException] | None, value: BaseException | None, traceback: TracebackType | None) -> None:
        self.writeln("\\end{align}")

class LatexWriter(LatexBase):
    def __init__(self, fp: TextIO) -> None:
        super().__init__(fp)
        self.section_id = 0 
        self.subsection_id = 0
        self.equation_id = 0

    def write_init(self) -> None:
        self.writeln("\\pdfminorversion=4")
        self.writeln("\\documentclass[]{article}")
        self.writeln("\\usepackage[landscape, margin=1in]{geometry}")
        self.writeln("\\usepackage{amssymb,latexsym,amsmath,breqn}")

    def write_section_header(self, text: str, section_id: int) -> None:
        self.section_id = section_id
        self.subsection_id = 0
        self.equation_id = 0
        self.writeln("\\setcounter{{section}}{{{}}}".format(self.section_id-1))
        self.writeln("\\section{{{}}}".format(text))
    
    def write_subsection_header(self, text: str) -> None:
        self.subsection_id += 1
        self.equation_id = 0
        self.writeln("\\subsection{{{}}}".format(text))
    
    def write_equation(self, text: str) -> None:
        self.equation_id += 1
        self.writeln(f"\\begin{{dmath}}[number={{{self.section_id}.{self.subsection_id}.{self.equation_id}}}]")
        self.writeln(f"{text}")
        self.writeln("\\end{dmath}")

    def get_document_block(self) -> LatexDocumentBlock:
        return LatexDocumentBlock(self.fp)

    def get_align_block(self) -> LatexAlignBlock:
        return LatexAlignBlock(self.fp)

@dataclass(slots=True)
class Config:
    print_full: bool
    print_error: bool
    print_formatted: bool

@dataclass(frozen=True)
class Namespace:
    name: str
    title: str
    section_id: int

type Hook = Callable[[LatexWriter, Namespace, Config], None]
HOOKS: list[tuple[Namespace, Hook]] = []
def register_namespace(name: str, title: str, section_id: int) -> Callable[[Hook], Hook]:
    namespace = Namespace(name, title, section_id)
    def decorator(func: Hook) -> Hook:
        HOOKS.append((namespace, func))
        return func
    return decorator

def solve(expr: sp.Expr, target: sp.Expr) -> sp.Expr:
    solutions = sp.solve(expr, target)
    assert len(solutions) == 1, f"Expected a single solution but got {len(solutions)} solutions"
    solution = solutions[0]
    return solution

@register_namespace("maxwell", "Maxwell's Equations", 1)
def print_maxwell(writer: LatexWriter, namespace: Namespace, config: Config) -> None:
    from .maxwell import (
        curl_E, curl_H, div_E, div_H,
        ampere_maxwell_law, faraday_law, gauss_law, gauss_magnetic_law,
    )

    writer.write_section_header(namespace.title, namespace.section_id)
    writer.write_subsection_header("Equations")

    y_curl_H = Vector3.from_axes(lambda axis: solve(ampere_maxwell_law[axis], curl_H[axis]))
    y_curl_E = Vector3.from_axes(lambda axis: solve(faraday_law[axis], curl_E[axis]))
    y_div_E = solve(gauss_law, div_E)
    y_div_H = solve(gauss_magnetic_law, div_H)
    x_curl_H = Vector3.from_axes(lambda axis: sp.Symbol(f"(\\nabla \\times H)_{{{axis}}}"))
    x_curl_E = Vector3.from_axes(lambda axis: sp.Symbol(f"(\\nabla \\times E)_{{{axis}}}"))
    x_div_E = sp.Symbol("\\nabla \\cdot E")
    x_div_H = sp.Symbol("\\nabla \\cdot H")
    if config.print_full:
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(x_curl_H[axis]), sp.latex(y_curl_H[axis])))
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(x_curl_E[axis]), sp.latex(y_curl_E[axis])))
        writer.write_equation("{0} = {1}".format(sp.latex(x_div_E), sp.latex(y_div_E)))
        writer.write_equation("{0} = {1}".format(sp.latex(x_div_H), sp.latex(y_div_H)))


@register_namespace("fdtd", "Finite Difference Time Domain (FDTD)", 2)
def print_fdtd(writer: LatexWriter, namespace: Namespace, config: Config) -> None:
    from .fdtd import (
        E, H, J, rho, epsilon, mu, sigma,
        ampere_maxwell_law, faraday_law,
    )
    from .yee_grid import (
        i, j, k, n, dt, HALF,
        stagger_indices_along_edges, stagger_indices_along_faces,
        get_discrete_curl,
    )

    # staggered
    s_E: Vector3[sp.Expr] = stagger_indices_along_edges(E)
    s_H: Vector3[sp.Expr] = stagger_indices_along_faces(H).map(lambda _,value: value.subs(n, n+HALF))
    s_J: Vector3[sp.Expr] = stagger_indices_along_edges(J).map(lambda _,value: value.subs(n, n-HALF))
    s_epsilon: Vector3[sp.Expr] = stagger_indices_along_edges(Vector3.from_axes(lambda _: epsilon))
    s_sigma: Vector3[sp.Expr] = stagger_indices_along_edges(Vector3.from_axes(lambda _: sigma))

    # step 1: raw solve
    E_raw: Vector3[sp.Expr] = Vector3.from_axes(lambda axis: solve(ampere_maxwell_law[axis], s_E[axis]))
    E_raw = E_raw.map(lambda _,value: expand_and_cancel(value))
    H_raw: Vector3[sp.Expr] = Vector3.from_axes(lambda axis: solve(faraday_law[axis], s_H[axis]))
    H_raw = H_raw.map(lambda _,value: expand_and_cancel(value))

    writer.write_section_header(namespace.title, namespace.section_id)
    writer.write_subsection_header("Full expressions")
    if config.print_full:
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(s_E[axis]), sp.latex(E_raw[axis])))
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(s_H[axis]), sp.latex(H_raw[axis])))

    # step 2: manually simplify expression by extracting variables
    # stap 2.1: extract time invariant expressions to pre-compute in a bake step
    A0: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: sp.IndexedBase(f"A0_{axis}")[i, j, k])
    A0 = stagger_indices_along_edges(A0)
    A0_expr: Vector3[sp.Expr] = stagger_indices_along_edges(Vector3.from_axes(lambda _: (
        (2*epsilon - sigma*dt) / (2*epsilon + sigma*dt)
    )))
    A1: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: sp.IndexedBase(f"A1_{axis}")[i, j, k])
    A1 = stagger_indices_along_edges(A1)
    A1_expr: Vector3[sp.Expr] = stagger_indices_along_edges(Vector3.from_axes(lambda _: (
        (2*dt) / (2*epsilon + sigma*dt)
    )))
    A2: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: sp.IndexedBase(f"A2_{axis}")[i, j, k])
    A2 = stagger_indices_along_faces(A2)
    A2_expr: Vector3[sp.Expr] = stagger_indices_along_faces(Vector3.from_axes(lambda _: (
        dt / mu
    )))
    # step 2.2: useful time-variant symbols to extract for readability purposes
    cH: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: sp.IndexedBase(f"(\\nabla \\times H)_{axis}")[i, j, k, n])
    cH = stagger_indices_along_edges(cH).map(lambda _,value: value.subs(n, n-HALF))
    cH_expr: Vector3[sp.Expr] = stagger_indices_along_edges(get_discrete_curl(H))
    cH_expr = cH_expr.map(lambda _,value: value.subs(n, n-HALF))
    cE: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: sp.IndexedBase(f"(\\nabla \\times E)_{axis}")[i, j, k, n])
    cE = stagger_indices_along_faces(cE)
    cE_expr: Vector3[sp.Expr] = stagger_indices_along_faces(get_discrete_curl(E))
    # step 2.3: build symbol library
    symbols = {}
    for axis in AXES:
        symbols[A0[axis]] = A0_expr[axis]
    for axis in AXES:
        symbols[A1[axis]] = A1_expr[axis]
    for axis in AXES:
        symbols[A2[axis]] = A2_expr[axis]
    for axis in AXES:
        symbols[cH[axis]] = cH_expr[axis]
    for axis in AXES:
        symbols[cE[axis]] = cE_expr[axis]
    writer.write_subsection_header("Extracted symbols")
    if config.print_formatted:
        for symbol, expr in symbols.items():
            writer.write_equation("{0} = {1}".format(sp.latex(symbol), sp.latex(expr)))

    # step 3: build simplified expressions
    E_simp = Vector3.from_axes(lambda axis: (
        A0[axis]*s_E[axis].subs(n, n-1)  + A1[axis]*(cH[axis] - s_J[axis])
    ))
    H_simp = Vector3.from_axes(lambda axis: (
        s_H[axis].subs(n, n-1) - A2[axis]*cE[axis]
    ))

    writer.write_subsection_header("Formatted expressions")
    if config.print_formatted:
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(s_E[axis]), sp.latex(E_simp[axis])))
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(s_H[axis]), sp.latex(H_simp[axis])))

    # step 4: compute errors
    writer.write_subsection_header("Errors")
    if config.print_error:
        E_subs = E_simp.map(lambda _,value: value.subs(symbols))
        E_error = (E_raw-E_subs).map(lambda _,value: sp.simplify(value))
        H_subs = H_simp.map(lambda _,value: value.subs(symbols))
        H_error = (H_raw-H_subs).map(lambda _,value: sp.simplify(value))
        for axis in AXES:
            writer.write_equation("\\Delta {0} = {1}".format(sp.latex(s_E[axis]), sp.latex(E_error[axis])))
        for axis in AXES:
            writer.write_equation("\\Delta {0} = {1}".format(sp.latex(s_H[axis]), sp.latex(H_error[axis])))

@register_namespace("ec_fdtd", "Equivalent Circuit FDTD", 3)
def print_ec_fdtd(writer: LatexWriter, namespace: Namespace, config: Config) -> None:
    from .fdtd import (
        E, H, J, rho, epsilon, mu, sigma,
        ampere_maxwell_law, faraday_law,
    )
    from .ec_fdtd import (
        V, I, Is, C, L, R,
        E_subs, H_subs, J_subs, epsilon_subs, mu_subs, sigma_subs,
        ampere_maxwell_law, faraday_law
    )
    from .yee_grid import (
        i, j, k, n, dt, HALF,
        stagger_indices_along_edges, stagger_indices_along_faces,
        get_discrete_curl, get_discrete_loop_sum,
    )

    # step 0: print the substitution we used for the equivalent circuit
    s_E: Vector3[sp.Expr] = stagger_indices_along_edges(E)
    s_H: Vector3[sp.Expr] = stagger_indices_along_faces(H)
    s_J: Vector3[sp.Expr] = stagger_indices_along_edges(J)
    s_epsilon: Vector3[sp.Expr] = stagger_indices_along_edges(Vector3.from_axes(lambda _: epsilon))
    s_mu: Vector3[sp.Expr] = stagger_indices_along_faces(Vector3.from_axes(lambda _: mu))
    s_sigma: Vector3[sp.Expr] = stagger_indices_along_edges(Vector3.from_axes(lambda _: sigma))
    E_subs = stagger_indices_along_edges(E_subs)
    H_subs = stagger_indices_along_faces(H_subs)
    J_subs = stagger_indices_along_edges(J_subs)
    epsilon_subs = stagger_indices_along_edges(epsilon_subs)
    mu_subs = stagger_indices_along_faces(mu_subs)
    sigma_subs = stagger_indices_along_edges(sigma_subs)
    writer.write_section_header(namespace.title, namespace.section_id)
    writer.write_subsection_header("Equivalent circuit substitutions")
    if config.print_full:
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(s_E[axis]), sp.latex(E_subs[axis])))
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(s_H[axis]), sp.latex(H_subs[axis])))
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(s_epsilon[axis]), sp.latex(epsilon_subs[axis])))
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(s_mu[axis]), sp.latex(mu_subs[axis])))
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(s_sigma[axis]), sp.latex(sigma_subs[axis])))
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(s_J[axis]), sp.latex(J_subs[axis])))

    # staggered
    s_V: Vector3[sp.Expr] = stagger_indices_along_edges(V)
    s_I: Vector3[sp.Expr] = stagger_indices_along_faces(I).map(lambda _,value: value.subs(n, n+HALF))
    s_Is: Vector3[sp.Expr] = stagger_indices_along_edges(Is).map(lambda _,value: value.subs(n, n-HALF))

    # step 1: raw solve
    V_raw: Vector3[sp.Expr] = Vector3.from_axes(lambda axis: solve(ampere_maxwell_law[axis], s_V[axis]))
    V_raw = V_raw.map(lambda _,value: expand_and_cancel(value))
    I_raw: Vector3[sp.Expr] = Vector3.from_axes(lambda axis: solve(faraday_law[axis], s_I[axis]))
    I_raw = I_raw.map(lambda _,value: expand_and_cancel(value))

    writer.write_subsection_header("Full expressions")
    if config.print_full:
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(s_V[axis]), sp.latex(V_raw[axis])))
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(s_I[axis]), sp.latex(I_raw[axis])))

    # # step 2: manually simplify expression by extracting variables
    # # stap 2.1: extract time invariant expressions to pre-compute in a bake step
    A0: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: sp.IndexedBase(f"A0_{axis}")[i, j, k])
    A0 = stagger_indices_along_edges(A0)
    A0_expr: Vector3[sp.Expr] = stagger_indices_along_edges(Vector3.from_axes(lambda axis: (
        (2*dt*R[axis]) / (dt + 2*R[axis]*C[axis])
    )))
    A1: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: sp.IndexedBase(f"A1_{axis}")[i, j, k])
    A1 = stagger_indices_along_edges(A1)
    A1_expr: Vector3[sp.Expr] = stagger_indices_along_edges(Vector3.from_axes(lambda axis: (
        (-dt + 2*R[axis]*C[axis]) / (dt + 2*R[axis]*C[axis])
    )))
    A2: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: sp.IndexedBase(f"A2_{axis}")[i, j, k])
    A2 = stagger_indices_along_faces(A2)
    A2_expr: Vector3[sp.Expr] = stagger_indices_along_faces(Vector3.from_axes(lambda axis: (
        dt / L[axis]
    )))
    # # step 2.2: useful time-variant symbols to extract for readability purposes
    sum_I: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: sp.IndexedBase(f"\\sum I_{axis}")[i, j, k, n])
    sum_I = stagger_indices_along_edges(sum_I).map(lambda _,value: value.subs(n, n-HALF))
    sum_I_expr: Vector3[sp.Expr] = stagger_indices_along_edges(get_discrete_loop_sum(I))
    sum_I_expr = sum_I_expr.map(lambda _,value: value.subs(n, n-HALF))
    sum_V: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: sp.IndexedBase(f"\\sum V_{axis}")[i, j, k, n])
    sum_V = stagger_indices_along_faces(sum_V)
    sum_V_expr: Vector3[sp.Expr] = stagger_indices_along_faces(get_discrete_loop_sum(V))
    # step 2.3: build symbol library
    symbols = {}
    for axis in AXES:
        symbols[A0[axis]] = A0_expr[axis]
    for axis in AXES:
        symbols[A1[axis]] = A1_expr[axis]
    for axis in AXES:
        symbols[A2[axis]] = A2_expr[axis]
    for axis in AXES:
        symbols[sum_I[axis]] = sum_I_expr[axis]
    for axis in AXES:
        symbols[sum_V[axis]] = sum_V_expr[axis]
    writer.write_subsection_header("Extracted symbols")
    if config.print_formatted:
        for symbol, expr in symbols.items():
            writer.write_equation("{0} = {1}".format(sp.latex(symbol), sp.latex(expr)))

    # step 3: build simplified expressions
    V_simp = Vector3.from_axes(lambda axis: (
        A1[axis]*s_V[axis].subs(n, n-1) + A0[axis]*(s_Is[axis] - sum_I[axis] )
    ))
    I_simp = Vector3.from_axes(lambda axis: (
        s_I[axis].subs(n, n-1) + A2[axis]*sum_V[axis]
    ))
    writer.write_subsection_header("Formatted expressions")
    if config.print_formatted:
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(s_V[axis]), sp.latex(V_simp[axis])))
        for axis in AXES:
            writer.write_equation("{0} = {1}".format(sp.latex(s_I[axis]), sp.latex(I_simp[axis])))

    # step 3: compute errors
    writer.write_subsection_header("Errors")
    if config.print_error:
        V_subs = V_simp.map(lambda _,value: value.subs(symbols))
        V_error = (V_raw-V_subs).map(lambda _,value: sp.simplify(value))
        I_subs = I_simp.map(lambda _,value: value.subs(symbols))
        I_error = (I_raw-I_subs).map(lambda _,value: sp.simplify(value))
        for axis in AXES:
            writer.write_equation("\\Delta {0} = {1}".format(sp.latex(s_V[axis]), sp.latex(V_error[axis])))
        for axis in AXES:
            writer.write_equation("\\Delta {0} = {1}".format(sp.latex(s_I[axis]), sp.latex(I_error[axis])))

@register_namespace("upml_derivation", "Uniaxial Perfectly Matched Layer Derivation", 4)
def print_upml_derivation(writer: LatexWriter, namespace: Namespace, config: Config) -> None:
    from .upml import (
        j, w, epsilon_0, mu_0, epsilon_r, mu_r,
        s_coord, s_coord_expr, S_coord,
        upmls, upmls_basic, UpmlLaws,
    )

    writer.write_section_header(namespace.title, namespace.section_id)
    if not config.print_full:
        return
    
    latex_kwargs = { "imaginary_unit": "j" }
    def fmt_latex(expr: sp.Expr) -> str:
        return sp.latex(expr, **latex_kwargs)

    writer.write_subsection_header("Definitions for UPML")
    for axis in AXES:
        writer.write_equation("{0} = {1}".format(fmt_latex(s_coord[axis]), fmt_latex(s_coord_expr[axis])))

    S_expr = sp.Symbol("\\bar{S}")
    writer.write_equation("{0} = {1}".format(fmt_latex(S_expr), fmt_latex(S_coord)))
    writer.write_equation("S_e = {0}".format(fmt_latex(epsilon_r*S_expr)))
    writer.write_equation("S_m = {0}".format(fmt_latex(mu_r*S_expr)))
    writer.write_equation("{0} = {1}".format(
        fmt_latex(sp.Symbol("\\nabla \\times \\vec{H}")),
        fmt_latex(-j*w*epsilon_0*sp.Symbol("S_e")*sp.Symbol("\\vec{E}")),
    ))
    writer.write_equation("{0} = {1}".format(
        fmt_latex(sp.Symbol("\\nabla \\times \\vec{E}")),
        fmt_latex(-j*w*mu_0*sp.Symbol("S_m")*sp.Symbol("\\vec{H}")),
    ))

    for axis in AXES:
        writer.write_subsection_header(f"Full {axis}-axis UPML definition")
        upml: UpmlLaws = upmls[axis]
        for axis in AXES:
            writer.write_equation(fmt_latex(sp.Eq(upml.ampere_maxwell[axis], 0)))
        for axis in AXES:
            writer.write_equation(fmt_latex(sp.Eq(upml.faraday[axis], 0)))

    for axis in AXES:
        writer.write_subsection_header(f"Basic {axis}-axis UPML definition (\\kappa = 1, \\alpha = 0)")
        upml = upmls_basic[axis]
        for axis in AXES:
            writer.write_equation(fmt_latex(sp.Eq(upml.ampere_maxwell[axis], 0)))
        for axis in AXES:
            writer.write_equation(fmt_latex(sp.Eq(upml.faraday[axis], 0)))

@register_namespace("cpml", "Convolutional Perfectly Matched Layer (CPML)", 5)
def print_cpml(writer: LatexWriter, namespace: Namespace, config: Config) -> None:
    from .primitives import get_perpendicular_axes
    from .yee_grid import (
        i, j, k, n, dt, HALF, ijk,
        stagger_indices_along_edges, stagger_indices_along_faces,
    )
    from .ec_fdtd import V, I, Is, C, L, R
    from .cpml import (
        s_coord, s_coord_expr, inv_s_split_expr,
        b_coeff_expr, a_coeff_expr, Z_m_integral, m_lag,
        kappa_e, b_e, a_e, kappa_m, b_m, a_m,
        psi_e_staggered, psi_m_staggered, psi_e_subs, psi_m_subs,
        Psi_V_staggered, Psi_I_staggered,
        diff_I_ec, diff_V_ec,
        ampere_maxwell_ec_cpml, faraday_ec_cpml,
        Psi_V_recurrence_ec, Psi_I_recurrence_ec,
        _stagger_for_edge, _stagger_for_face, _m_coeff,
    )

    latex_kwargs = {"imaginary_unit": "j"}
    def fmt_latex(expr: sp.Expr) -> str:
        return sp.latex(expr, **latex_kwargs)

    writer.write_section_header(namespace.title, namespace.section_id)

    # 5.1 Stretched coordinates and recursive-convolution coefficients
    writer.write_subsection_header("Stretched coordinates and recursive-convolution coefficients")
    b_sym: Vector3[sp.Symbol] = Vector3.from_axes(lambda axis: sp.Symbol(f"b_{axis}"))
    a_sym: Vector3[sp.Symbol] = Vector3.from_axes(lambda axis: sp.Symbol(f"a_{axis}"))
    if config.print_full:
        for axis in AXES:
            writer.write_equation(f"{fmt_latex(s_coord[axis])} = {fmt_latex(s_coord_expr[axis])}")
        for axis in AXES:
            writer.write_equation(f"\\frac{{1}}{{{fmt_latex(s_coord[axis])}}} = {fmt_latex(inv_s_split_expr[axis])}")
        for axis in AXES:
            writer.write_equation(f"{fmt_latex(b_sym[axis])} = {fmt_latex(b_coeff_expr[axis])}")
        for axis in AXES:
            a_display = a_coeff_expr[axis].subs(b_coeff_expr[axis], b_sym[axis])
            writer.write_equation(f"{fmt_latex(a_sym[axis])} = {fmt_latex(a_display)}")

    # 5.2 Equivalent-circuit Psi substitutions
    writer.write_subsection_header("Equivalent-circuit auxiliary field substitutions")
    if config.print_full:
        for axis in AXES:
            for diff_axis in get_perpendicular_axes(axis):
                pair = (axis, diff_axis)
                lhs = psi_e_staggered[pair]
                rhs = _stagger_for_edge(psi_e_subs[pair], axis).subs(n, n - HALF)
                writer.write_equation(f"{fmt_latex(lhs)} = {fmt_latex(rhs)}")
        for axis in AXES:
            for diff_axis in get_perpendicular_axes(axis):
                pair = (axis, diff_axis)
                lhs = psi_m_staggered[pair]
                rhs = _stagger_for_face(psi_m_subs[pair], axis)
                writer.write_equation(f"{fmt_latex(lhs)} = {fmt_latex(rhs)}")

    # Reuse the EC-FDTD baked material coefficients A0, A1, A2 from Section 3.3
    A0: Vector3[sp.Expr] = stagger_indices_along_edges(
        Vector3.from_axes(lambda axis: sp.IndexedBase(f"A0_{axis}")[i, j, k])
    )
    A0_expr: Vector3[sp.Expr] = stagger_indices_along_edges(
        Vector3.from_axes(lambda axis: (2 * dt * R[axis]) / (dt + 2 * R[axis] * C[axis]))
    )
    A1: Vector3[sp.Expr] = stagger_indices_along_edges(
        Vector3.from_axes(lambda axis: sp.IndexedBase(f"A1_{axis}")[i, j, k])
    )
    A1_expr: Vector3[sp.Expr] = stagger_indices_along_edges(
        Vector3.from_axes(lambda axis: (-dt + 2 * R[axis] * C[axis]) / (dt + 2 * R[axis] * C[axis]))
    )
    A2: Vector3[sp.Expr] = stagger_indices_along_faces(
        Vector3.from_axes(lambda axis: sp.IndexedBase(f"A2_{axis}")[i, j, k])
    )
    A2_expr: Vector3[sp.Expr] = stagger_indices_along_faces(
        Vector3.from_axes(lambda axis: dt / L[axis])
    )

    # 5.3 Extracted symbols: directional differences, Psi recurrences, stretched loop sums
    from .cpml import AxisPair
    D_I_sym: dict[AxisPair, sp.Expr] = {}
    D_V_sym: dict[AxisPair, sp.Expr] = {}
    Psi_V_update_expr: dict[AxisPair, sp.Expr] = {}
    Psi_I_update_expr: dict[AxisPair, sp.Expr] = {}
    for axis in AXES:
        for diff_axis in get_perpendicular_axes(axis):
            pair = (axis, diff_axis)
            D_I_sym[pair] = _stagger_for_edge(
                sp.IndexedBase(f"D_{{I_{axis},{diff_axis}}}")[i, j, k, n], axis
            ).subs(n, n - HALF)
            D_V_sym[pair] = _stagger_for_face(
                sp.IndexedBase(f"D_{{V_{axis},{diff_axis}}}")[i, j, k, n], axis
            )
            Psi_V_update_expr[pair] = (
                b_e[diff_axis] * Psi_V_staggered[pair].subs(n, n - 1)
                + a_e[diff_axis] * D_I_sym[pair]
            )
            Psi_I_update_expr[pair] = (
                _m_coeff(b_m, diff_axis) * Psi_I_staggered[pair].subs(n, n - 1)
                + _m_coeff(a_m, diff_axis) * D_V_sym[pair]
            )

    sum_I_cpml: Vector3[sp.Expr] = stagger_indices_along_edges(
        Vector3.from_axes(lambda axis: sp.IndexedBase(f"\\widetilde{{\\sum I}}_{axis}")[i, j, k, n])
    ).map(lambda _, value: value.subs(n, n - HALF))
    sum_I_cpml_expr: Vector3[sp.Expr] = Vector3.from_axes(
        lambda axis: (
            D_I_sym[(axis, get_perpendicular_axes(axis)[0])] / kappa_e[get_perpendicular_axes(axis)[0]]
            + D_I_sym[(axis, get_perpendicular_axes(axis)[1])] / kappa_e[get_perpendicular_axes(axis)[1]]
            + Psi_V_staggered[(axis, get_perpendicular_axes(axis)[0])]
            + Psi_V_staggered[(axis, get_perpendicular_axes(axis)[1])]
        )
    )

    sum_V_cpml: Vector3[sp.Expr] = stagger_indices_along_faces(
        Vector3.from_axes(lambda axis: sp.IndexedBase(f"\\widetilde{{\\sum V}}_{axis}")[i, j, k, n])
    )
    sum_V_cpml_expr: Vector3[sp.Expr] = Vector3.from_axes(
        lambda axis: (
            D_V_sym[(axis, get_perpendicular_axes(axis)[0])] / _m_coeff(kappa_m, get_perpendicular_axes(axis)[0])
            + D_V_sym[(axis, get_perpendicular_axes(axis)[1])] / _m_coeff(kappa_m, get_perpendicular_axes(axis)[1])
            + Psi_I_staggered[(axis, get_perpendicular_axes(axis)[0])]
            + Psi_I_staggered[(axis, get_perpendicular_axes(axis)[1])]
        )
    )

    writer.write_subsection_header("Extracted symbols")
    if config.print_formatted:
        for axis in AXES:
            for diff_axis in get_perpendicular_axes(axis):
                pair = (axis, diff_axis)
                writer.write_equation(f"{fmt_latex(D_I_sym[pair])} = {fmt_latex(diff_I_ec[pair])}")
        for axis in AXES:
            for diff_axis in get_perpendicular_axes(axis):
                pair = (axis, diff_axis)
                writer.write_equation(f"{fmt_latex(D_V_sym[pair])} = {fmt_latex(diff_V_ec[pair])}")
        for axis in AXES:
            for diff_axis in get_perpendicular_axes(axis):
                pair = (axis, diff_axis)
                writer.write_equation(f"{fmt_latex(Psi_V_staggered[pair])} = {fmt_latex(Psi_V_update_expr[pair])}")
        for axis in AXES:
            for diff_axis in get_perpendicular_axes(axis):
                pair = (axis, diff_axis)
                writer.write_equation(f"{fmt_latex(Psi_I_staggered[pair])} = {fmt_latex(Psi_I_update_expr[pair])}")
        for axis in AXES:
            writer.write_equation(f"{fmt_latex(sum_I_cpml[axis])} = {fmt_latex(sum_I_cpml_expr[axis])}")
        for axis in AXES:
            writer.write_equation(f"{fmt_latex(sum_V_cpml[axis])} = {fmt_latex(sum_V_cpml_expr[axis])}")

    # 5.4 Formatted EC-FDTD CPML update equations
    s_V: Vector3[sp.Expr] = stagger_indices_along_edges(V)
    s_I: Vector3[sp.Expr] = stagger_indices_along_faces(I).map(lambda _, value: value.subs(n, n + HALF))
    s_Is: Vector3[sp.Expr] = stagger_indices_along_edges(Is).map(lambda _, value: value.subs(n, n - HALF))

    V_simp: Vector3[sp.Expr] = Vector3.from_axes(
        lambda axis: A1[axis] * s_V[axis].subs(n, n - 1) + A0[axis] * (s_Is[axis] - sum_I_cpml[axis])
    )
    I_simp: Vector3[sp.Expr] = Vector3.from_axes(
        lambda axis: s_I[axis].subs(n, n - 1) + A2[axis] * sum_V_cpml[axis]
    )

    writer.write_subsection_header("Formatted expressions")
    if config.print_formatted:
        for axis in AXES:
            writer.write_equation(f"{fmt_latex(s_V[axis])} = {fmt_latex(V_simp[axis])}")
        for axis in AXES:
            writer.write_equation(f"{fmt_latex(s_I[axis])} = {fmt_latex(I_simp[axis])}")

    # 5.5 Symbolic verification errors (must all simplify to 0)
    writer.write_subsection_header("Errors")
    if config.print_error:
        for axis in AXES:
            err_inv_s = sp.simplify(1 / s_coord_expr[axis] - inv_s_split_expr[axis])
            writer.write_equation(f"\\Delta \\frac{{1}}{{{fmt_latex(s_coord[axis])}}} = {fmt_latex(err_inv_s)}")
        for axis in AXES:
            err_zm = sp.simplify(Z_m_integral[axis] - (b_coeff_expr[axis]**m_lag) * a_coeff_expr[axis])
            writer.write_equation(f"\\Delta Z_{axis}(m) = {fmt_latex(err_zm)}")

        V_raw: Vector3[sp.Expr] = Vector3.from_axes(
            lambda axis: expand_and_cancel(solve(ampere_maxwell_ec_cpml[axis], s_V[axis]))
        )
        I_raw: Vector3[sp.Expr] = Vector3.from_axes(
            lambda axis: expand_and_cancel(solve(faraday_ec_cpml[axis], s_I[axis]))
        )
        symbols: dict[sp.Expr, sp.Expr] = {}
        for axis in AXES:
            symbols[A0[axis]] = A0_expr[axis]
            symbols[A1[axis]] = A1_expr[axis]
            symbols[A2[axis]] = A2_expr[axis]
            symbols[sum_I_cpml[axis]] = sum_I_cpml_expr[axis]
            symbols[sum_V_cpml[axis]] = sum_V_cpml_expr[axis]
        diff_symbols: dict[sp.Expr, sp.Expr] = {**{D_I_sym[p]: diff_I_ec[p] for p in D_I_sym}, **{D_V_sym[p]: diff_V_ec[p] for p in D_V_sym}}
        for axis in AXES:
            v_err = sp.simplify(V_raw[axis] - V_simp[axis].subs(symbols).subs(diff_symbols))
            writer.write_equation(f"\\Delta {fmt_latex(s_V[axis])} = {fmt_latex(v_err)}")
        for axis in AXES:
            i_err = sp.simplify(I_raw[axis] - I_simp[axis].subs(symbols).subs(diff_symbols))
            writer.write_equation(f"\\Delta {fmt_latex(s_I[axis])} = {fmt_latex(i_err)}")
        for axis in AXES:
            for diff_axis in get_perpendicular_axes(axis):
                pair = (axis, diff_axis)
                psi_v_raw = solve(Psi_V_recurrence_ec[pair], Psi_V_staggered[pair])
                psi_v_err = sp.simplify(psi_v_raw - Psi_V_update_expr[pair].subs(diff_symbols))
                writer.write_equation(f"\\Delta {fmt_latex(Psi_V_staggered[pair])} = {fmt_latex(psi_v_err)}")
        for axis in AXES:
            for diff_axis in get_perpendicular_axes(axis):
                pair = (axis, diff_axis)
                psi_i_raw = solve(Psi_I_recurrence_ec[pair], Psi_I_staggered[pair])
                psi_i_err = sp.simplify(psi_i_raw - Psi_I_update_expr[pair].subs(diff_symbols))
                writer.write_equation(f"\\Delta {fmt_latex(Psi_I_staggered[pair])} = {fmt_latex(psi_i_err)}")


@register_namespace("electrostatic", "Electrostatic (3D and 2D)", 6)
def print_electrostatic(writer: LatexWriter, namespace: Namespace, config: Config) -> None:
    from .yee_grid import i, j, k, HALF, dx, dy
    from . import electrostatic as es

    writer.write_section_header(namespace.title, namespace.section_id)

    # 6.1 Discrete field & voltage equations (3D and 2D)
    writer.write_subsection_header("Discrete field and voltage equations")
    if config.print_full:
        e_lhs = (
            sp.IndexedBase("E_x")[i + HALF, j, k],
            sp.IndexedBase("E_y")[i, j + HALF, k],
            sp.IndexedBase("E_z")[i, j, k + HALF],
        )
        # 6.1.1 - 6.1.3: E = -grad(V) on edges
        for lhs, rhs in zip(e_lhs, (es.E_3d_edges.x, es.E_3d_edges.y, es.E_3d_edges.z)):
            writer.write_equation(f"{sp.latex(lhs)} = {sp.latex(rhs)}")
        # 6.1.4: 3D discrete Gauss's law in voltage form
        writer.write_equation(f"{sp.latex(es.div_eps_grad_V_3d)} = -{sp.latex(es.rho_3d)}")
        # 6.1.5 - 6.1.6: 2D edge-averaged permittivities
        writer.write_equation(
            f"{sp.latex(es.eps_bar_2d_x_sym.subs(i, i + HALF))} = {sp.latex(es.eps_bar_2d_x_expr)}"
        )
        writer.write_equation(
            f"{sp.latex(es.eps_bar_2d_y_sym.subs(j, j + HALF))} = {sp.latex(es.eps_bar_2d_y_expr)}"
        )
        # 6.1.7: 2D discrete Gauss's law in integrated flux form
        writer.write_equation(f"{sp.latex(es.flux_2d_lhs)} = -{sp.latex(es.Q_prime_2d)}")

    # 6.2 Matrix form A*v = b
    writer.write_subsection_header("Matrix form")
    if config.print_formatted:
        # 6.2.1: 3D free-node matrix row (divergence form)
        writer.write_equation(
            "a_{m,n} = \\begin{cases} "
            f"{sp.latex(es.a_3d_diag)} & \\text{{if }} n = m = (i,j,k) \\\\ "
            f"{sp.latex(es.a_3d_xp)} & \\text{{if }} n = (i+1,j,k) \\text{{ and }} i < N_x \\\\ "
            f"{sp.latex(es.a_3d_xm)} & \\text{{if }} n = (i-1,j,k) \\text{{ and }} i > 0 \\\\ "
            f"{sp.latex(es.a_3d_yp)} & \\text{{if }} n = (i,j+1,k) \\text{{ and }} j < N_y \\\\ "
            f"{sp.latex(es.a_3d_ym)} & \\text{{if }} n = (i,j-1,k) \\text{{ and }} j > 0 \\\\ "
            f"{sp.latex(es.a_3d_zp)} & \\text{{if }} n = (i,j,k+1) \\text{{ and }} k < N_z \\\\ "
            f"{sp.latex(es.a_3d_zm)} & \\text{{if }} n = (i,j,k-1) \\text{{ and }} k > 0 \\\\ "
            "0 & \\text{otherwise} \\end{cases}"
        )
        # 6.2.2 - 6.2.3: 2D flux weights
        writer.write_equation(f"{sp.latex(es.w_x_sym.subs(i, i + HALF))} = {sp.latex(es.w_x_expr)}")
        writer.write_equation(f"{sp.latex(es.w_y_sym.subs(j, j + HALF))} = {sp.latex(es.w_y_expr)}")
        # 6.2.4: 2D free-node matrix row (integrated flux form)
        writer.write_equation(
            "a_{m,n} = \\begin{cases} "
            f"{sp.latex(es.a_2d_diag)} & \\text{{if }} n = m = (i,j) \\\\ "
            f"{sp.latex(es.a_2d_xp)} & \\text{{if }} n = (i+1,j) \\text{{ and }} i < N_x \\\\ "
            f"{sp.latex(es.a_2d_xm)} & \\text{{if }} n = (i-1,j) \\text{{ and }} i > 0 \\\\ "
            f"{sp.latex(es.a_2d_yp)} & \\text{{if }} n = (i,j+1) \\text{{ and }} j < N_y \\\\ "
            f"{sp.latex(es.a_2d_ym)} & \\text{{if }} n = (i,j-1) \\text{{ and }} j > 0 \\\\ "
            "0 & \\text{otherwise} \\end{cases}"
        )
        # 6.2.5: Charge-free RHS
        writer.write_equation("b_m = 0")
        # 6.2.6: Forcing voltage (Dirichlet) row
        writer.write_equation(
            "a_{m,n} = \\begin{cases} 1 & \\text{if } n = m \\\\ 0 & \\text{otherwise} \\end{cases}"
        )
        # 6.2.7: Forcing voltage RHS
        writer.write_equation("b_m = V_{in,m}")
        # 6.2.8 - 6.2.9: 2D cylindrical axisymmetric (r, z) flux weights
        writer.write_equation(f"{sp.latex(es.w_r_sym.subs(i, i + HALF))} = {sp.latex(es.w_r_expr)}")
        writer.write_equation(f"{sp.latex(es.w_z_sym.subs(j, j + HALF))} = {sp.latex(es.w_z_expr)}")
        # 6.2.10 - 6.2.13: The same weights where a conductor surface cuts the edge short
        writer.write_equation(f"{sp.latex(es.w_x_sym.subs(i, i + HALF))} = {sp.latex(es.w_x_cut_expr)}")
        writer.write_equation(f"{sp.latex(es.w_y_sym.subs(j, j + HALF))} = {sp.latex(es.w_y_cut_expr)}")
        writer.write_equation(f"{sp.latex(es.w_r_sym.subs(i, i + HALF))} = {sp.latex(es.w_r_cut_expr)}")
        writer.write_equation(f"{sp.latex(es.w_z_sym.subs(j, j + HALF))} = {sp.latex(es.w_z_cut_expr)}")

    # 6.3 Iterative solver (damped Jacobi with residuals)
    writer.write_subsection_header("Iterative solver")
    if config.print_formatted:
        # 6.3.1: Residual
        writer.write_equation("r_m^k = b_m - \\sum_n a_{m,n} v_n^k")
        # 6.3.2: Damped Jacobi update
        writer.write_equation("v_m^{k+1} = v_m^k + \\omega \\frac{r_m^k}{a_{m,m}}")

    # 6.4 Symbolic verification errors
    writer.write_subsection_header("Errors")
    if config.print_error:
        v_z_inv = es.div_eps_grad_V_3d.subs({
            es.V_3d.subs(k, k + 1): es.V_2d,
            es.V_3d.subs(k, k - 1): es.V_2d,
            es.V_3d.subs(i, i + 1): es.V_2d.subs(i, i + 1),
            es.V_3d.subs(i, i - 1): es.V_2d.subs(i, i - 1),
            es.V_3d.subs(j, j + 1): es.V_2d.subs(j, j + 1),
            es.V_3d.subs(j, j - 1): es.V_2d.subs(j, j - 1),
            es.V_3d: es.V_2d,
            es.eps_bar_3d.x.subs(i, i + HALF): es.eps_bar_2d_x_sym.subs(i, i + HALF),
            es.eps_bar_3d.x.subs(i, i - HALF): es.eps_bar_2d_x_sym.subs(i, i - HALF),
            es.eps_bar_3d.y.subs(j, j + HALF): es.eps_bar_2d_y_sym.subs(j, j + HALF),
            es.eps_bar_3d.y.subs(j, j - HALF): es.eps_bar_2d_y_sym.subs(j, j - HALF),
        })
        err_3d_2d = sp.simplify(v_z_inv - es.div_eps_grad_V_2d)
        writer.write_equation(f"\\Delta_{{3D \\to 2D}} = {sp.latex(err_3d_2d)}")

        flux_sub = es.flux_2d_lhs.subs({
            es.w_x_sym.subs(i, i + HALF): es.w_x_expr,
            es.w_x_sym.subs(i, i - HALF): es.w_x_expr.subs(i, i - 1),
            es.w_y_sym.subs(j, j + HALF): es.w_y_expr,
            es.w_y_sym.subs(j, j - HALF): es.w_y_expr.subs(j, j - 1),
        })
        err_flux = sp.simplify(flux_sub - dx * dy * es.div_eps_grad_V_2d)
        writer.write_equation(f"\\Delta_{{\\text{{flux}}}} = {sp.latex(err_flux)}")

        err_row_sum = sp.simplify(es.a_2d_diag + es.a_2d_xp + es.a_2d_xm + es.a_2d_yp + es.a_2d_ym)
        writer.write_equation(f"\\Delta_{{\\text{{row}}}} = {sp.latex(err_row_sum)}")

        err_jacobi = sp.simplify(es.jacobi_standard - es.jacobi_residual)
        writer.write_equation(f"\\Delta_{{\\text{{Jacobi}}}} = {sp.latex(err_jacobi)}")


@register_namespace("dielectric_loss", "Dielectric Loss (EC-FDTD)", 7)
def print_dielectric_loss(writer: LatexWriter, namespace: Namespace, config: Config) -> None:
    from . import dielectric_loss as loss
    from .yee_grid import n

    p = loss.p

    def write(lhs: sp.Expr | str, rhs: sp.Expr | int) -> None:
        left = lhs if isinstance(lhs, str) else sp.latex(lhs)
        writer.write_equation(f"{left} = {sp.latex(rhs)}")

    writer.write_section_header(namespace.title, namespace.section_id)

    # 7.1.1 - 7.1.2: The material
    writer.write_subsection_header("Material")
    if config.print_full:
        write(loss.shape, loss.shape_expr)
        write("\\varepsilon(\\omega)", loss.epsilon_expr)

    # 7.2.1 - 7.2.5: The circuit of an edge
    writer.write_subsection_header("Circuit of an edge")
    if config.print_full:
        write(loss.C, loss.C_expr)
        write(loss.K, loss.K_expr)
        write(loss.C_inf, loss.C_inf_expr)
        write("0", loss.current_law)
        write("0", loss.charge_law(p))

    # 7.3.1 - 7.3.8: Coefficients, the stored state, the lag, and the frequency that the steps make
    writer.write_subsection_header("Extracted symbols")
    if config.print_formatted:
        write(loss.b[p], loss.b_expr(p))
        write(loss.G[p], loss.G_expr(p))
        write(loss.C_step, loss.C_step_expr)
        write(loss.A0, loss.A0_expr)
        write(loss.A1, loss.A1_expr)
        write(loss.Q[p, n], loss.Q_def(p))
        write(f"{sp.latex(loss.D[p, n])} = {sp.latex(loss.D_def(p))}", loss.D_expr(p))
        write(loss.w_step, loss.w_step_expr)

    # 7.4.1 - 7.4.2: The update equations
    writer.write_subsection_header("Formatted expressions")
    if config.print_formatted:
        write(loss.V[n], loss.V_update)
        write(loss.Q[p, n], loss.Q_update(p))

    writer.write_subsection_header("Errors")
    if config.print_error:
        write(f"\\Delta {sp.latex(loss.V[n])}", loss.voltage_error())
        for term in range(1, loss.TOTAL_TERMS + 1):
            write(f"\\Delta {sp.latex(loss.Q[term, n])}", loss.state_error(term))
        write("\\Delta \\varepsilon(\\tilde{\\omega})", loss.material_error())


@register_namespace("copper_loss", "Copper Loss (EC-FDTD)", 8)
def print_copper_loss(writer: LatexWriter, namespace: Namespace, config: Config) -> None:
    from . import copper_loss as loss

    p = loss.p

    def write(lhs: sp.Expr | str, rhs: sp.Expr | int) -> None:
        left = lhs if isinstance(lhs, str) else sp.latex(lhs)
        writer.write_equation(f"{left} = {sp.latex(rhs)}")

    writer.write_section_header(namespace.title, namespace.section_id)

    # 8.1.1: The surface
    writer.write_subsection_header("Surface")
    if config.print_full:
        write(loss.Z_s, loss.Z_s_expr)

    # 8.2.1 - 8.2.2: The circuit of a face
    writer.write_subsection_header("Circuit of a face")
    if config.print_full:
        write("0", loss.voltage_law)
        write("0", loss.delay_law(p))

    # 8.3.1 - 8.3.6: Coefficients, the stored state and the lag
    writer.write_subsection_header("Extracted symbols")
    if config.print_formatted:
        write(loss.b[p], loss.b_expr(p))
        write(loss.H[p], loss.H_expr(p))
        write(loss.L_step, loss.L_step_expr)
        write(loss.Q[p, loss.NEW], loss.Q_def(p))
        write(f"{sp.latex(loss.D[p, loss.NEW])} = {sp.latex(loss.D_def(p))}", loss.D_expr(p))
        write(loss.A2, loss.A2_expr)

    # 8.4.1 - 8.4.2: The update equations
    writer.write_subsection_header("Formatted expressions")
    if config.print_formatted:
        write(loss.I[loss.NEW], loss.I_update)
        write(loss.Q[p, loss.NEW], loss.Q_update(p))

    writer.write_subsection_header("Errors")
    if config.print_error:
        write(f"\\Delta {sp.latex(loss.I[loss.NEW])}", loss.current_error())
        for term in range(1, loss.TOTAL_TERMS + 1):
            write(f"\\Delta {sp.latex(loss.Q[term, loss.NEW])}", loss.state_error(term))
        write("\\Delta Z_s(\\tilde{\\omega})", loss.surface_error())


def main() -> None:
    parent_folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Print derived equations",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-o", "--output", type=str, default=parent_folder / "equations.tex", help="Filepath for generated latex file. Provide - to output to stdout instead.")
    DEFAULT_NAMESPACES = [namespace.name for namespace, hook in HOOKS]
    parser.add_argument("-n", "--namespace", nargs="+", type=str, default=DEFAULT_NAMESPACES, choices=DEFAULT_NAMESPACES)
    parser.add_argument("--hide-formatted", action="store_true")
    parser.add_argument("--hide-full", action="store_true")
    parser.add_argument("--hide-error", action="store_true")
    args = parser.parse_args()

    config = Config(
        not args.hide_full,
        not args.hide_error,
        not args.hide_formatted,
    )

    def run(fp: TextIO) -> None:
        writer = LatexWriter(fp)
        writer.write_init()
        with writer.get_document_block():
            namespaces = set(args.namespace)
            for namespace, hook in HOOKS:
                if not namespace.name in namespaces:
                    continue
                hook(writer, namespace, config)

    if args.output == "-":
        run(sys.stdout)
    else:
        with open(args.output, "w+") as fp:
            run(fp)

if __name__ == "__main__":
    main()