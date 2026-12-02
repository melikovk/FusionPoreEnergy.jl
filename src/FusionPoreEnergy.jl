module FusionPoreEnergy

using FastGaussQuadrature: gausslegendre
using QuadGK: quadgk
using Optim
using ForwardDiff
using ADTypes: AutoForwardDiff

export chebTU, chebT_dt,
       profile_z,
       radius, radius_dt, radius_dtt,
       energy_density, energy_gl, energy_exact,
       solve_profile

include("ChebyshevProfile.jl")
       
end
