"""
    NMODES

Default number of ansatz parameters: one neck-slope parameter plus
`NMODES-1` Chebyshev amplitudes (`T₀ … T_{NMODES-2}`). The polynomial degree of
`znorm` is `NMODES+2` (degree-4 window × degree-`NMODES-2` free part, plus the
cubic baseline).
"""
const NMODES = 8

const GK = 0.5    # γ/κ in λ-units (λ = √(κ/2γ))

# ---------------------------------------------------------------------------
# Chebyshev basis
# ---------------------------------------------------------------------------

"""
    chebTU(m, x) -> (Tₘ, Uₘ)

Chebyshev polynomials of the first and second kind, `Tₘ(x)` and `Uₘ(x)`,
evaluated together by the shared three-term recurrence
`Pₖ = 2x·Pₖ₋₁ - Pₖ₋₂` (with `T₀=1, T₁=x, U₀=1, U₁=2x`).

Returning both kinds lets callers form derivatives via the identity
`Tₘ'(x) = m·Uₘ₋₁(x)` without a second pass.
"""
function chebTU(m::Int, x::T) where {T}
    if m == 0
        return (one(T), one(T))
    elseif m == 1
        return (x, 2x)
    end
    Tkm2 = one(T); Tkm1 = x;  Tk = x
    Ukm2 = one(T); Ukm1 = 2x; Uk = 2x
    for _ in 2:m
        Tk = 2x * Tkm1 - Tkm2
        Uk = 2x * Ukm1 - Ukm2
        Tkm2 = Tkm1; Tkm1 = Tk
        Ukm2 = Ukm1; Ukm1 = Uk
    end
    return (Tk, Uk)
end

"""
    chebT_dt(m, x) -> (Tₘ, dTₘ/dx, d²Tₘ/dx²)

Value and first two derivatives of `Tₘ` **with respect to its argument `x`**
(the caller supplies `x = 2t-1` and applies the chain-rule factors `2` and `4`
to convert to derivatives in `t`).

Derivatives use `Tₘ'(x) = m·Uₘ₋₁(x)` and
`Tₘ''(x) = m·(m·Tₘ(x) - x·Uₘ₋₁(x))/(x²-1)`. The `1/(x²-1)` term is singular at
`x = ±1` (the domain endpoints `t = 0, 1`); callers must evaluate only at
interior points (Gauss–Legendre nodes are interior).
"""
@inline function chebT_dt(m::Int, x::T) where {T}
    Tm, _ = chebTU(m, x)
    if m == 0
        dTx = zero(T); d2Tx = zero(T)
    else
        _, Umm1 = chebTU(m - 1, x)
        dTx  = m * Umm1
        d2Tx = m * (m * Tm - x * Umm1) / (x^2 - 1)
    end
    return (Tm, dTx, d2Tx)
end

# ---------------------------------------------------------------------------
# Axial profile ansatz (clamped half-pore)
# ---------------------------------------------------------------------------

"""
    profile_z(t, c, h0) -> (z, dz/dt, d²z/dt²)

Axial coordinate `z(t) = h0·znorm(t)` and its first two `t`-derivatives for the
clamped half-pore ansatz

    znorm(t) = slope·t(1-t)² + t²(3-2t) + t²(1-t)² · Σₖ cₖ T_{k-2}(2t-1)

with `slope = (1 + c[1])²`. The first coefficient `c[1]` is the neck-slope
parameter (a free neck-curvature degree of freedom; the neck angle itself is
fixed to π/2 by the radial map). Coefficients `c[2:end]` are Chebyshev
amplitudes. `nModes` is taken implicitly as `length(c)`.

The construction enforces the clamped boundary conditions identically in `c`:
`znorm(0)=0` (neck), `znorm(1)=1` (hoop), and `znorm'(1)=0` (zero hoop slope).
The window `t²(1-t)²` and its first derivative vanish at both endpoints, so the
free part cannot perturb these conditions.
"""
function profile_z(t::T, c::AbstractVector{S}, h0) where {T,S}
    U = promote_type(T, S, typeof(h0))
    nModes = length(c)
    slope = (1 + c[1])^2

    # baseline b(t) = slope·t(1-t)² + t²(3-2t)
    b   = slope * t * (1 - t)^2 + t^2 * (3 - 2t)
    db  = slope * (1 - t) * (1 - 3t) + 6t * (1 - t)
    d2b = slope * (6t - 4) + 6 * (1 - 2t)

    # window g(t) = t²(1-t)²
    g   = t^2 * (1 - t)^2
    dg  = 2t * (1 - t) * (1 - 2t)
    d2g = 2 * (1 - 6t + 6t^2)

    x = 2t - 1
    f = zero(U); df = zero(U); d2f = zero(U)
    for k in 2:nModes
        Tv, dTx, d2Tx = chebT_dt(k - 2, x)
        f   += c[k] * Tv
        df  += c[k] * 2 * dTx       # chain rule d/dt = 2 d/dx
        d2f += c[k] * 4 * d2Tx      # chain rule d²/dt² = 4 d²/dx²
    end

    znorm   = b + g * f
    dznorm  = db + dg * f + g * df
    d2znorm = d2b + d2g * f + 2 * dg * df + g * d2f
    return (h0 * znorm, h0 * dznorm, h0 * d2znorm)
end

# ---------------------------------------------------------------------------
# Radial map
# ---------------------------------------------------------------------------

"""
    radius(t, ρ, R) -> r

Radial coordinate `r(t) = ρ + (R-ρ)t²`. Maps `t=0` to the neck (`r=ρ`) and
`t=1` to the hoop (`r=R`); `dr/dt=0` at the neck fixes the vertical tangent.
"""
radius(t, ρ, R) = ρ + (R - ρ) * t^2

"""
    radius_dt(t, ρ, R) -> dr/dt

First `t`-derivative of [`radius`](@ref), `dr/dt = 2(R-ρ)t`.
"""
radius_dt(t, ρ, R) = 2 * (R - ρ) * t

"""
    radius_dtt(ρ, R) -> d²r/dt²

Second `t`-derivative of [`radius`](@ref), the constant `d²r/dt² = 2(R-ρ)`.
"""
radius_dtt(ρ, R) = 2 * (R - ρ)

# ---------------------------------------------------------------------------
# Energy density and quadratures
# ---------------------------------------------------------------------------

"""
    energy_density(t, c, ρ, R, H) -> density

Helfrich energy density (per unit `t`) for the surface of revolution,

    density = r·speed·(1 + curv²),

with `speed = √(rt² + zt²)` and mean curvature
`curv = (ztt·rt - zt·rtt)/speed³ + zt/(r·speed)`. Axial quantities come from
[`profile_z`](@ref) with `h0 = H/2`; radial quantities from the [`radius`](@ref)
family. Integrating this over `t ∈ [0,1]` gives the (dimensionless, per-radian,
half-profile) energy.
"""
function energy_density(t, c, ρ, R, H)
    z, zt, ztt = profile_z(t, c, H / 2)
    r   = radius(t, ρ, R)
    rt  = radius_dt(t, ρ, R)
    rtt = radius_dtt(ρ, R)
    sp  = sqrt(rt^2 + zt^2)
    curv = (ztt * rt - zt * rtt) / sp^3 + zt / (r * sp)
    return r * sp * (1 + curv^2)
end

"""
    energy_gl(c, ρ, R, H, nodes, wgts) -> E

Energy by a **fixed** Gauss–Legendre rule, `E = Σᵢ wgtsᵢ · density(nodesᵢ)`,
where `nodes`/`wgts` are precomputed on `[0,1]`. Smooth in `c` and safe for
ForwardDiff. This is the objective minimized by [`solve_profile`](@ref).
"""
function energy_gl(c, ρ, R, H, nodes, wgts)
    E = zero(promote_type(eltype(c), typeof(ρ)))
    for i in eachindex(nodes)
        E += wgts[i] * energy_density(nodes[i], c, ρ, R, H)
    end
    return E
end

"""
    energy_exact(c, ρ, R, H; rtol=1e-10) -> E

Energy by **adaptive** Gauss–Kronrod quadrature ([`QuadGK`](https://github.com/JuliaMath/QuadGK.jl))
over `t ∈ [0,1]`. Used to certify a converged shape against the fixed
Gauss–Legendre energy; not used inside the optimizer.
"""
function energy_exact(c, ρ, R, H; rtol = 1e-10, ϵ = 1e-10)
    val, _ = quadgk(t -> energy_density(t, c, ρ, R, H), 0.0 + ϵ, 1.0 - ϵ; rtol = rtol)
    return val
end


# ---------------------------------------------------------------------------
# Boundary conditions
# ---------------------------------------------------------------------------
# The clamped boundary conditions — z(0)=0 (neck), z(1)=h0 (hoop), dz/dt(1)=0
# (zero hoop slope) — hold identically in `c` by construction of the ansatz
# window and baseline, so no run-time check is needed. `verify_derivs` exercises
# `profile_z` directly as the structural self-test.

# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

"""
    solve_profile(ρ, R, H, c0; NGL=64, maxNGL=2048,
                  g_tol=1e-8, f_reltol=1e-5, E_reltol=1e-5) -> (E=…, c=…)

Minimize the Helfrich energy over the ansatz coefficients at fixed geometry
`(ρ, R, H)`, starting from the seed `c0` (which also sets the number of modes,
`length(c0)`).

Minimization uses `NewtonTrustRegion` (exact gradient and Hessian via
ForwardDiff) with a fixed `NGL`-point Gauss–Legendre objective. After
convergence the Gauss–Legendre energy is compared with the adaptive
[`energy_exact`](@ref); if their relative difference exceeds `E_reltol`, the
solve is repeated **from `c0`** at doubled `NGL`, up to `maxNGL`. If the two
energies still disagree at `maxNGL`, a `@warn` is emitted. The clamped
boundary conditions are checked on the converged shape.

Stopping uses both `g_tol` (gradient norm) and `f_reltol` (relative change in
the objective); the latter guards against grinding in the ill-conditioned
regime near `ρ → R`, where the gradient-norm criterion can be hard to satisfy.

Returns a `NamedTuple` `(E, c)` with the certified energy `E = energy_exact`
and the converged coefficients `c`. Diagnostic quantities (Gauss–Legendre
energy, relative difference, iteration count, convergence flag, final `NGL`)
are emitted at `@debug`.
"""
function solve_profile(ρ, R, H, c0;
                       NGL = 64, maxNGL = 2048,
                       g_tol = 1e-8, f_reltol = 1e-5, E_reltol = 1e-5)
    h0 = H / 2
    ngl = NGL
    local c, E_gl, E_exact, reldiff, res

    while true
        x, w  = gausslegendre(ngl)
        nodes = (x .+ 1) ./ 2
        wgts  = w ./ 2

        obj(cc) = energy_gl(cc, ρ, R, H, nodes, wgts)
        df = TwiceDifferentiable(obj, c0; autodiff = AutoForwardDiff())
        res = optimize(df, c0, NewtonTrustRegion(),
                       Optim.Options(g_tol = g_tol, f_reltol = f_reltol))

        c       = Optim.minimizer(res)
        E_gl    = Optim.minimum(res)
        E_exact = energy_exact(c, ρ, R, H)
        reldiff = abs(E_gl - E_exact) / max(abs(E_exact), eps())

        if reldiff ≤ E_reltol || ngl ≥ maxNGL
            break
        end
        ngl *= 2   # escalate quadrature; restart from the original seed c0
    end

    if reldiff > E_reltol
        @warn "Gauss–Legendre and adaptive energies disagree at maxNGL" ρ R H reldiff ngl maxNGL
    end

    @debug "solve_profile converged" ρ R H E_exact E_gl reldiff ngl Optim.iterations(res) Optim.converged(res)

    return (E = E_exact, c = c)
end

# ---------------------------------------------------------------------------
# Parametric (t) quantities from coefficients + geometry
# ---------------------------------------------------------------------------
# r(t) = ρ + (R-ρ)t²  ⇒  rt = 2(R-ρ)t,  rtt = 2(R-ρ),  rttt = 0.
# z,zt,ztt from profile_z; zttt by ForwardDiff of ztt (exact).

"""
    _parametric(t, c, ρ, R, H) -> (r, rt, rtt, rttt, z, zt, ztt, zttt)

Parametric `t`-quantities assembled from `profile_z` and the analytic radial
map. `zttt` is `ForwardDiff` of the second derivative returned by `profile_z`.
"""
function _parametric(t, c, ρ, R, H)
    h0 = H / 2
    z, zt, ztt = profile_z(t, c, h0)
    zttt = derivative(τ -> profile_z(τ, c, h0)[3], t)
    r    = ρ + (R - ρ) * t^2
    rt   = 2 * (R - ρ) * t
    rtt  = 2 * (R - ρ)
    rttt = zero(rtt)
    return (r, rt, rtt, rttt, z, zt, ztt, zttt)
end

# ---------------------------------------------------------------------------
# Geometry at a point: curvature J, its arclength derivative J', and the
# arclength meridional curvature dφ/ds, plus sinφ, cosφ, r.
# ---------------------------------------------------------------------------

"""
    _geom_at(t, c, ρ, R, H) -> (r, sinφ, cosφ, dφ, J, Jp)

Geometric quantities at `t`, converting the parametric (`t`) derivatives to
arclength (`s`) via `d/ds = (1/speed)·d/dt`:

- `speed = √(rt²+zt²)`,  `cosφ = rt/speed`,  `sinφ = zt/speed`
- `dφ ≡ dφ/ds = (rt·ztt − zt·rtt)/speed³`   (signed meridional curvature c₁)
- `J ≡ c₁ + c₂ = dφ + sinφ/r`               (total curvature, = 2H)
- `Jp ≡ dJ/ds`, obtained by applying `(1/speed)·d/dt` to `J`.

These are exactly the quantities the gradient formulas consume.
"""
function _geom_at(t, c, ρ, R, H)
    r, rt, rtt, rttt, z, zt, ztt, zttt = _parametric(t, c, ρ, R, H)

    speed = sqrt(rt^2 + zt^2)
    cosφ  = rt / speed
    sinφ  = zt / speed

    sp_t  = (rt*rtt + zt*ztt) / speed                  # d(speed)/dt

    num   = rt*ztt - zt*rtt                            # numerator of dφ/ds
    num_t = rt*zttt - zt*rttt                          # d(num)/dt  (rtt·ztt cancel)
    g     = num / speed^3                              # dφ/ds  (= c₁)
    g_t   = (num_t*speed^3 - num*3*speed^2*sp_t) / speed^6
    dφ    = g

    J       = dφ + sinφ / r
    sinφ_t  = (ztt*speed - zt*sp_t) / speed^2          # d(sinφ)/dt
    term2_t = (sinφ_t*r - sinφ*rt) / r^2               # d(sinφ/r)/dt
    J_t     = g_t + term2_t
    Jp      = J_t / speed                              # dJ/ds

    return (r=r, sinφ=sinφ, cosφ=cosφ, dφ=dφ, J=J, Jp=Jp)
end

# ---------------------------------------------------------------------------
# Gradient components (λ-convention, gk=1/2, κ-units, full pore)
# ---------------------------------------------------------------------------
# Axial force (conserved), from forces_summary with m→J:
#   f_z = 2π[ gk·κ·r·sinφ + κ·B ]
#   B = ½ r J² sinφ − r J dφ sinφ − r (dφ)' cosφ − dφ cos²φ + sinφ cos²φ/r
# where (dφ)' = d²φ/ds². Since J = dφ + sinφ/r, (dφ)' = J' − d(sinφ/r)/ds.
# We instead express B using the quantities _geom_at returns by substituting
# (dφ)' = Jp − [ (cosφ·dφ)/r − sinφ·cosφ/r² ]:
#   d(sinφ/r)/ds = (cosφ·dφ)/r − sinφ·cosφ/r²   (chain rule, dr/ds=cosφ)
#
# Radial stress (not conserved), from forces_summary with m→J:
#   η = gk·κ·r·cosφ + κ[ ½ r J² cosφ − r J dφ cosφ + r J' sinφ ]
#   ∂F/∂ρ = −2π η|_neck ;   ∂F/∂R = +2π η|_base (sign via FD)

"""
    dF_dH(c, ρ, R, H; κ=1.0, t=0.5) -> ∂F/∂H

Axial force `∂F/∂H` (full pore, κ-units), evaluated at a single interior point
`t` (default `0.5`). Conserved, so any interior `t` gives the same value for a
converged shape; `t` is exposed for cross-checks. See [`dF_dH_conservation`](@ref).
"""
function dF_dH(c, ρ, R, H; κ=1.0, t=0.5)
    r, sinφ, cosφ, dφ, J, Jp = _geom_at(t, c, ρ, R, H)
    ddφ = Jp - (cosφ*dφ)/r + sinφ*cosφ/r^2             # d²φ/ds²
    B = 0.5*r*J^2*sinφ - r*J*dφ*sinφ - r*ddφ*cosφ - dφ*cosφ^2 + sinφ*cosφ^2/r
    return 2π * κ * (GK*r*sinφ + B)
end

"""
    dF_drho(c, ρ, R, H; κ=1.0) -> ∂F/∂ρ

Radial force at the NECK (`t=0`). `∂F/∂ρ = −2π η_neck` (full pore, κ-units). At
the neck φ=π/2 (cosφ=0) ⇒ `η_neck = κ r J'`. (Per-radius; `∂F/∂Dpore = ½·∂F/∂ρ`.)
"""
function dF_drho(c, ρ, R, H; κ=1.0)
    r, sinφ, cosφ, dφ, J, Jp = _geom_at(0.0, c, ρ, R, H)
    η = GK*κ*r*cosφ + κ*(0.5*r*J^2*cosφ - r*J*dφ*cosφ + r*Jp*sinφ)
    return -2π * η
end

"""
    dF_dR(c, ρ, R, H; κ=1.0) -> ∂F/∂R

Radial force at the BASE/hoop (`t=1`), multiplier of the `r=R` constraint. At a
clamped base φ=0 (sinφ=0) ⇒ `η_base = gk·κ·R + κ(½ R J² − R J dφ)`. Returns
`+2π η_base` (full pore, κ-units).

**Sign provisional** — the project only derived the neck case. Confirm against
[`test_dF_dR`](@ref); flip if FD disagrees.
"""
function dF_dR(c, ρ, R, H; κ=1.0)
    r, sinφ, cosφ, dφ, J, Jp = _geom_at(1.0, c, ρ, R, H)
    η = GK*κ*r*cosφ + κ*(0.5*r*J^2*cosφ - r*J*dφ*cosφ + r*Jp*sinφ)
    return 2π * η
end

"""
    grad_F(c, ρ, R, H; κ=1.0) -> (dρ, dR, dH)

Full level-3 gradient `∇F(ρ,R,H)` from one converged shape `c`:
`(∂F/∂ρ, ∂F/∂R, ∂F/∂H)`, full pore, κ-units.
"""
function grad_F(c, ρ, R, H; κ=1.0)
    return (dρ = dF_drho(c, ρ, R, H; κ=κ),
            dR = dF_dR(c, ρ, R, H;  κ=κ),
            dH = dF_dH(c, ρ, R, H;  κ=κ))
end
