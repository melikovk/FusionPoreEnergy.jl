function Rlandscape(Rbase,	γ,	Hmin; κ = 1e-19u"J", tol=1e-8, Hmax=Rbase, ε = 1e-2, continuation = true)
	Ek = 2π * κ / (kB*T) |> upreferred
	# Convert into dimensionless units
	ξ = sqrt(κ/(2γ)) |> upreferred
	Rbase = Rbase/ξ |> upreferred
	Hmin = Hmin/ξ |> upreferred
	Hmax = Hmax/ξ |> upreferred
	xs = cbrt.(range(-1.0, 1.0, 302)[2:end-1])
	rs = @. (xs + 1) / 2 * Rbase 
	# rs = range(0.0, Rbase, 302)[2:end-1]
	hs = range(Hmin, Hmax, 300)
	rplot = @. rs * ξ |> u"nm" |> ustrip
	hplot = @. hs * ξ |> u"nm" |> ustrip
	if continuation
		Es = Matrix{Float64}(undef, length(rs), length(hs))
		cs = Matrix{Float64}(undef, length(rs), nModes)
		E, c = solve_profile(rs[1], Rbase, hs[1], zeros(nModes))
		Es[1, 1] = Ek * E
		cs[1, :] = c
		for r_idx in 2:length(rs)
			E, c = solve_profile(rs[r_idx], Rbase, hs[1], c)
			Es[r_idx, 1] = Ek * E
			cs[r_idx, :] = c
		end
		for h_idx in 2:length(hs)
			for r_idx in 1:length(rs)
				E, c = solve_profile(rs[r_idx], Rbase, hs[h_idx], cs[r_idx, :])
				Es[r_idx, h_idx] = Ek * E
				cs[r_idx, :] = c
			end
		end
	else
		Es = [Ek*solve_profile(r, Rbase, h, zeros(nModes)).E for r in rs, h in hs]
	end
	(ρvals = rplot, Hvals = hplot, R = Rbase, Evals = Es)
end

function Hlandscape(H,	γ,	Rmin; κ = 1e-19u"J", tol=1e-8, Rmax=10*Rmin, ε = 1e-2, continuation = true, adhesion=1)
	Ek = 2π * κ / (kB*T) |> upreferred
	# Convert into dimensionless units
	ξ = sqrt(κ/(2γ)) |> upreferred
	Rmin = Rmin/ξ |> upreferred
	Rmax = Rmax/ξ |> upreferred
	H = H/ξ |> upreferred
	# xs = cbrt.(range(-1.0, 1.0, 302)[2:end-1])
	# rs = @. (xs + 1) / 2 * Rbase 
	rs = range(0.0, 1.0, 302)[2:end-1]
	Rs = range(Rmin, Rmax, 300)
	rplot = @. rs * (Rs') * ξ |> u"nm" |> ustrip
	Rplot = @. Rs * ξ |> u"nm" |> ustrip
	if continuation
		Es = [Ek*(solve_profile(r*R, R, H, zeros(nModes)).E - R^2 / 2 + adhesion*R^2/4) for r in rs, R in Rs]
		# Es = Matrix{Float64}(undef, length(rs), length(hs))
		# cs = Matrix{Float64}(undef, length(rs), nModes)
		# E, c = solve_profile(rs[1], Rbase, hs[1], zeros(nModes))
		# Es[1, 1] = Ek * E
		# cs[1, :] = c
		# for r_idx in 2:length(rs)
		# 	E, c = solve_profile(rs[r_idx], Rbase, hs[1], c)
		# 	Es[r_idx, 1] = Ek * E
		# 	cs[r_idx, :] = c
		# end
		# for h_idx in 2:length(hs)
		# 	for r_idx in 1:length(rs)
		# 		E, c = solve_profile(rs[r_idx], Rbase, hs[h_idx], cs[r_idx, :])
		# 		Es[r_idx, h_idx] = Ek * E
		# 		cs[r_idx, :] = c
		# 	end
		# end
	else
		Es = [Ek*(solve_profile(r, R, H, zeros(nModes)).E - R^2 / 2) for r in rs, R in Rs]
	end
	(ρvals = rplot, Rvals = Rplot, H = H, Evals = Es)
end
