from __future__ import annotations
import sympy as sp
from .primitives import Vector3, Axis, AXES
from .maxwell import (
    x, y, z, t, E, H, 
    curl_E, curl_H,
)
from .extras import expand_and_cancel
from dataclasses import dataclass
from typing import Any

tau = sp.Symbol("\\tau", real=True)
w = sp.Symbol("\\omega", real=True)
j = sp.I

xyz: Vector3[sp.Symbol] = Vector3(x,y,z)
sigma: Vector3[sp.Function] = Vector3.from_axes(lambda axis: sp.Function(f"\\sigma")(xyz[axis]))
kappa: Vector3[sp.Function] = Vector3.from_axes(lambda axis: sp.Function(f"\\kappa")(xyz[axis]))
alpha: Vector3[sp.Function] = Vector3.from_axes(lambda axis: sp.Function(f"\\alpha")(xyz[axis]))

epsilon_0 = sp.Symbol("\\varepsilon_0", real=True)
epsilon_r = sp.Symbol("\\varepsilon_r", real=True)
mu_0 = sp.Symbol("\\mu_0", real=True)
mu_r = sp.Symbol("\\mu_r", real=True)

# defining a stretched coordinate UPML
# For x-axis: s(x) = κ(x) + σ(x)/(α(x) + jωε0)
def get_upml_stretching_equation(axis: Axis) -> sp.Expr:
    # For a basic stretched coordinate κ(x) = 1, α(x) = 0, σ(x) > 0 (for lossy UPML to absorb energy)
    # return 1 + sigma[axis]/(j*w*epsilon_0)

    # If we let κ(x) != 1 and α(x) > 0 we have more control over the UPML's behaviour
    # κ(x) = 1 simplifies expression by removing a scaling term
    # α(x) = 0 avoids generating a time shifted indefinite integral
    # The inverse fourier transform with α(x) > 0 is:
    # F(w)/(jω+a) => range(-inf..t) ∫ f(T) exp(-a(t-T)) dT  
    # Essentially a decaying integrator which might be useful
    return kappa[axis] + sigma[axis]/(alpha[axis] + j*w*epsilon_0)

# stretched coordinate matrices
s_coord: Vector3[sp.Expr] = Vector3.from_axes(lambda axis: sp.Symbol(f"s_{{{axis}}}"))
S_coord: sp.Matrix = sp.Matrix([
    [s_coord.y*s_coord.z/s_coord.x, 0, 0],
    [0, s_coord.x*s_coord.z/s_coord.y, 0],
    [0, 0, s_coord.x*s_coord.y/s_coord.z],
])

# complex relative permittivity and permeability tensors for each direction
Se: sp.Matrix = epsilon_r*S_coord
Sm: sp.Matrix = mu_r*S_coord

# Here Vector3[T] denotes the UPML solution along the x,y,z directions
# Keep the curl operators in symbolic form for readability and easier for sympy's inverse fourier transform
curl_H_tensor: Vector3[sp.Symbol] = Vector3.from_axes(lambda axis: sp.Function(f"(\\nabla \\times H)_{{{axis}}}")(x,y,z,w))
curl_E_tensor: Vector3[sp.Symbol] = Vector3.from_axes(lambda axis: sp.Function(f"(\\nabla \\times E)_{{{axis}}}")(x,y,z,w))
E_tensor: Vector3[sp.Symbol] = Vector3.from_axes(lambda axis: sp.Function(f"E_{{{axis}}}")(x,y,z,w))
H_tensor: Vector3[sp.Symbol] = Vector3.from_axes(lambda axis: sp.Function(f"H_{{{axis}}}")(x,y,z,w))

# no electrical loss in this region and no external current density
# ∇xH = jω*ε0*Se*E 
ampere_maxwell_law: sp.Matrix = curl_H_tensor.into_matrix() - j*w*epsilon_0*Se*E_tensor.into_matrix()
# ∇xE = -jω*μ0*Sm*H
faraday_law: sp.Matrix = curl_E_tensor.into_matrix() + j*w*mu_0*Sm*H_tensor.into_matrix()

# multiply the expression for sympy to perform inverse fourier transform instead of tripping over itself
# (∇xH)x = jω*ε0*εr*1/Sx*Ex
# Sx*(∇xH)x = jω*ε0*εr*Ex
# For x-axis: Sx = κ(x) + σ(x)/(α(x) + jωε0)
# [κ(x) + σ(x)/(α(x) + jωε0)]*(∇xH)x = jω*ε0*εr*Ex
# κ(x)*(∇xH)x + σ(x)*(∇xH)x/(α(x) + jωε0) = jω*ε0*εr*Ex
def multiply_law_denominator_by_stretching_factor(law: sp.Matrix) -> sp.Matrix:
    assert sp.shape(law) == (3,1)
    assert len(AXES) == 3
    rows = []
    for index, axis in enumerate(AXES):
        stretch = s_coord[axis]
        old_row = law[index]
        new_row = old_row * stretch
        new_row = sp.expand(new_row)
        new_row = sp.cancel(new_row)
        rows.append(new_row)
    return sp.Matrix(rows)

# now we have our template for the UPML which we can substitute with the stretched coordinates depending on which axis we want it to absorb in
ampere_maxwell_law = multiply_law_denominator_by_stretching_factor(ampere_maxwell_law)
faraday_law = multiply_law_denominator_by_stretching_factor(faraday_law)

# step 1: get and substitute stretched coordinates for uniaxial perfectly matched layer along a specific axis
def get_upml_stretched_coordinates_along_axis(stretch_axis: Axis) -> dict[sp.Symbol, sp.Expr]:
    subs = {}
    for axis in AXES:
        if axis != stretch_axis:
            subs[s_coord[axis]] = 1
        else:
            subs[s_coord[axis]] = get_upml_stretching_equation(axis)
    return subs

# step 2: convert from frequency domain to time domain
def convert_law_to_time_domain(law: sp.Matrix) -> sp.Matrix:
    assert sp.shape(law) == (3,1)
    rows = []
    for index in range(3):
        old_row = law[index]
        new_row = sp.inverse_fourier_transform(old_row, w, t)
        rows.append(new_row)
    return sp.Matrix(rows)

# define our list of inverse fourier transform identities to convert from frequency to time domain
type InverseFourierTransformMap = tuple[sp.Expr, sp.Expr]
inverse_fourier_transform_identities: list[InverseFourierTransformMap] = []
def add_inverse_fourier_transform_identity(F: sp.Expr, axis: Axis) -> None:
    assert w in F.free_symbols, f"Expected frequency domain expression with {sp.latex(w)} but got {sp.latex(F)} with symbols {F.free_symbols}"
    f = F.subs(w, t)
    identities = inverse_fourier_transform_identities
    # F(w) => f(t)
    identities.append((F, f))

    # F(w)/w => j * range(-inf..t) ∫ f(T) dT  
    integral_range = (tau, -sp.oo, t)
    lhs = F/w
    rhs = j*sp.Integral(f.subs(t, tau), integral_range)
    identities.append((lhs, rhs))

    # w*F(w) => -j * df(t)/dt
    lhs = w*F
    rhs = -j*sp.diff(f, t)
    identities.append((lhs, rhs))

    # F(w)/(jω+a) => range(-inf..t) ∫ f(T) exp(-a(t-T)) dT
    # F(w)/(jwε0+α) = (1/ε0)*F(w)/(jw+α/ε0), a = α/ε0
    #               = (1/e0)*[range(-inf..t) ∫ f(T) exp(-a(t-T)) dT]
    a = alpha[axis]/epsilon_0
    lhs = F/(j*w*epsilon_0 + alpha[axis])
    rhs = (1/epsilon_0) * sp.Integral(f.subs(t, tau)*sp.exp(-a*(t-tau)), integral_range)
    identities.append((lhs, rhs))

    # wF(w)/(jw+a) = -j*jwF(w)/(jw+a)
    #              = -j*(jw + a - a)*F(w)/(jw+a)
    # wF(w)/(jw+a) = -jF(w) + j*a*F(w)/(jw+a)
    # wF(w)/(jw+a) => -j*f(t) + j*a* range(-inf..t) ∫ f(T) exp(-a(t-T)) dT
    # wF(w)/(jwε0+α) = (1/ε0)*w*F(w)/(jw+a), a = α/ε0
    # wF(w)/(jwε0+α) => -(j/ε0)*f(t) + (j*a/ε0)*[range(-inf..t) ∫ f(T) exp(-a(t-T)) dT]
    a = alpha[axis]/epsilon_0
    lhs = (w*F)/(j*w*epsilon_0 + alpha[axis])
    rhs = -(j/epsilon_0)*f + (j*a/epsilon_0)*sp.Integral(f.subs(t, tau)*sp.exp(-a*(t-tau)), integral_range)
    identities.append((lhs, rhs))

for tensor_axis in AXES:
    for stretch_axis in AXES:
        add_inverse_fourier_transform_identity(curl_H_tensor[tensor_axis], stretch_axis)
        add_inverse_fourier_transform_identity(curl_E_tensor[tensor_axis], stretch_axis)
        add_inverse_fourier_transform_identity(E_tensor[tensor_axis], stretch_axis)
        add_inverse_fourier_transform_identity(H_tensor[tensor_axis], stretch_axis)

# step 3: substitute inverse fourier transform identities since sympy doesn't know what they should be
def substitute_inverse_fourier_transform_identities(expr: sp.Expr) -> sp.Expr:
    def query(sub_expr: sp.Expr) -> bool:
        return isinstance(sub_expr, sp.integrals.transforms.InverseFourierTransform)

    def value(sub_expr: sp.integrals.transforms.InverseFourierTransform) -> sp.Expr:
        given_F, given_w, given_t = sub_expr.args
        assert given_w == w, f"Expected frequency domain {w} but got {given_w}"
        assert given_t == t, f"Expected time domain {t} but got {given_t}"
        for F, f in inverse_fourier_transform_identities:
            if F == given_F:
                return f
        raise Exception(f"Failed to find inverse fourier transform identity for {sp.latex(given_F)}")
        return sub_expr
    return expr.replace(query, value)

# step 4: final cleanup of time domain laws
def cleanup_time_domain_law(law: sp.Matrix) -> sp.Matrix:
    law = sp.expand(law, power_exp=False) # for decaying exponential integrator
    # law = expand_and_cancel(law)
    # law = sp.simplify(law)
    return law

@dataclass
class UpmlLaws:
    ampere_maxwell: Vector3[sp.Expr]
    faraday: Vector3[sp.Expr]

    def subs(self, *args: Any, **kwargs: Any) -> UpmlLaws:
        return UpmlLaws(
            self.ampere_maxwell.map(lambda _,value: value.subs(*args, **kwargs)),
            self.faraday.map(lambda _,value: value.subs(*args, **kwargs)),
        )

def get_upml_laws_along_axis(axis: Axis) -> Self:
    upml_stretched_coords = get_upml_stretched_coordinates_along_axis(axis)

    upml_ampere_maxwell_law = ampere_maxwell_law.subs(upml_stretched_coords)
    upml_ampere_maxwell_law = convert_law_to_time_domain(upml_ampere_maxwell_law)
    upml_ampere_maxwell_law = substitute_inverse_fourier_transform_identities(upml_ampere_maxwell_law)
    upml_ampere_maxwell_law = cleanup_time_domain_law(upml_ampere_maxwell_law)

    upml_faraday_law = faraday_law.subs(upml_stretched_coords)
    upml_faraday_law = convert_law_to_time_domain(upml_faraday_law)
    upml_faraday_law = substitute_inverse_fourier_transform_identities(upml_faraday_law)
    upml_faraday_law = cleanup_time_domain_law(upml_faraday_law)

    return UpmlLaws(
        Vector3.from_matrix(upml_ampere_maxwell_law),
        Vector3.from_matrix(upml_faraday_law),
    )

upmls: Vector3[UpmlLaws] = Vector3.from_axes(lambda axis: get_upml_laws_along_axis(axis))
upmls_basic: Vector3[UpmlLaws] = upmls.map(lambda axis,value: (
    # alpha = 0 means no exponential decay term in integrator
    # kappa = 1 
    # kappa controls the real component of the stretched coordinate
    # making kappa > 1 adds phase compression and improves absorption of evanescent waves but requires finer spatial resolution
    value.subs({
        kappa[axis]: 1,
        alpha[axis]: 0,
    })
))

upml = upmls.x

print(sp.latex(upml.ampere_maxwell.x, imaginary_unit="j"))
print("\\\\")
print(sp.latex(upml.ampere_maxwell.y, imaginary_unit="j"))
print("\\\\")
print(sp.latex(upml.ampere_maxwell.z, imaginary_unit="j"))
print("\\\\")
print(sp.latex(upml.faraday.x, imaginary_unit="j"))
print("\\\\")
print(sp.latex(upml.faraday.y, imaginary_unit="j"))
print("\\\\")
print(sp.latex(upml.faraday.z, imaginary_unit="j"))

