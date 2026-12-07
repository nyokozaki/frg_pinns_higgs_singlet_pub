# Solve the discrete FRG equations with sparse Newton and Crank–Nicolson.
using DelimitedFiles, LinearAlgebra, SparseArrays, TOML

const EPS = 1e-10
const KLOOP = 1 / (12pi^2)

function loadcase(dir; load_initial=true)
    cfg = TOML.parsefile(joinpath(dir, "case.toml"))
    matrix(key) = readdlm(joinpath(dir, key * ".txt"), Float64)
    rho, sigma = vec(matrix("rho")), vec(matrix("sigma"))
    nr, ns = length(rho), length(sigma)
    # Sigma runs fastest, as in Python's C-order arrays.
    r, s = repeat(rho; inner=ns), repeat(sigma; outer=nr)
    ir, is = spdiagm(ones(nr)), spdiagm(ones(ns))
    dr, ds = sparse(matrix("dr")), sparse(matrix("ds"))
    ops = (kron(dr, is), kron(ir, ds), kron(sparse(matrix("drr")), is),
           kron(ir, sparse(matrix("dss"))), kron(dr, ds))
    times = vec(matrix("times"))
    tau = cfg["tau_uv"] .* exp.(-times)
    finite_T = cfg["finite_T"]
    ah = (2 .+ permutedims(matrix("eta_h"))) .* r
    as = (2 .+ permutedims(matrix("eta_s"))) .* s
    mix = 2 .* sqrt.(max.(r .* s, EPS))
    coupling = matrix("couplings")
    gauge_top = [begin
        g1, g2, yt = @view coupling[n, :]
        w, z, top = g2^2 * field / 2, (g1^2 + g2^2) * field / 2, yt^2 * field
        ew, ez, et = sqrt(1+w), sqrt(1+z), sqrt(1+top)
        fw, fz, ft = finite_T ? (coth(ew/(2tau[n])), coth(ez/(2tau[n])), tanh(et/(2tau[n]))) : (1., 1., 1.)
        6fw/ew + 3fz/ez - 12ft/et
    end for field in r, n in eachindex(times)]
    boundary = vec(matrix("boundary"))
    higgs_only = get(cfg, "higgs_only", false)
    case = (; r, s, ops, tau, ah, as, mix, gauge_top, finite_T, boundary, higgs_only,
            half_dt=diff(times)/2)
    cfg, case, load_initial ? permutedims(matrix("initial")) : nothing
end

function scalar_threshold(mass, tau, finite_T)
    squared = max(1 + mass, EPS)
    energy = sqrt(squared)
    factor = finite_T ? coth(energy/(2tau)) : 1.0
    value = factor / energy
    thermal_derivative = finite_T ? (1 - factor^2)/(2tau) : 0.0
    derivative = (1 + mass > EPS) ? (thermal_derivative - value)/(2squared) : 0.0
    value, derivative
end

function flow!(out, weights, case, u, n)
    case.higgs_only && return higgs_flow!(out, weights, case, u, n)
    ur, us, urr, uss, urs = map(op -> op*u, case.ops)
    tau = case.tau[n]
    @inbounds for i in eachindex(u)
        h = ur[i] + 2case.r[i]*urr[i]
        s = us[i] + 2case.s[i]*uss[i]
        mix = case.mix[i]*urs[i]
        disc = (h-s)^2 + 4mix^2
        split = sqrt(max(disc, EPS))
        gold, dg = scalar_threshold(ur[i], tau, case.finite_T)
        lower, dl = scalar_threshold((h+s-split)/2, tau, case.finite_T)
        upper, du = scalar_threshold((h+s+split)/2, tau, case.finite_T)
        loop = KLOOP * (3gold + lower + upper + case.gauge_top[i,n])
        out[i] = -4u[i] + case.ah[i,n]*ur[i] + case.as[i,n]*us[i] + clamp(loop, -2., 2.)
        if weights !== nothing
            active_loop = abs(loop) < 2 ? KLOOP : 0.0
            split_weight = disc > EPS ? (du-dl)/(2split) : 0.0
            common = (du+dl)/2
            dh = active_loop * (common + (h-s)*split_weight)
            ds = active_loop * (common - (h-s)*split_weight)
            weights[i,1] = case.ah[i,n] + 3active_loop*dg + dh
            weights[i,2] = case.as[i,n] + ds
            weights[i,3] = 2case.r[i]*dh
            weights[i,4] = 2case.s[i]*ds
            weights[i,5] = active_loop * case.mix[i] * 4mix * split_weight
        end
    end
end

function higgs_flow!(out, weights, case, u, n)
    ur, urr = case.ops[1]*u, case.ops[3]*u
    tau = case.tau[n]
    @inbounds for i in eachindex(u)
        h = ur[i] + 2case.r[i]*urr[i]
        gold, dg = scalar_threshold(ur[i], tau, case.finite_T)
        radial, dh = scalar_threshold(h, tau, case.finite_T)
        loop = KLOOP * (3gold + radial + case.gauge_top[i,n])
        out[i] = -4u[i] + case.ah[i,n]*ur[i] + clamp(loop, -2., 2.)
        if weights !== nothing
            active_loop = abs(loop) < 2 ? KLOOP : 0.0
            weights[i,1] = case.ah[i,n] + active_loop*(3dg + dh)
            weights[i,3] = 2case.r[i]*active_loop*dh
        end
    end
end

function residual!(residual, weights, case, states)
    previous_rhs, current_rhs = similar(case.boundary), similar(case.boundary)
    previous = case.boundary
    flow!(previous_rhs, nothing, case, previous, 1)
    for n in axes(states, 2)
        current = @view states[:,n]
        local_weights = weights === nothing ? nothing : view(weights, :, :, n)
        flow!(current_rhs, local_weights, case, current, n+1)
        @views @. residual[:,n] = current - previous - case.half_dt[n]*(previous_rhs + current_rhs)
        previous, previous_rhs, current_rhs = current, current_rhs, previous_rhs
    end
end

function jacobian_buffers(ops)
    N = size(first(ops), 1)
    pattern = sum(map(op -> abs.(op), ops)) + spdiagm(ones(N))
    rows, cols, _ = findnz(pattern)
    diagonal = Float64.(rows .== cols)
    coefficients = [op[i,j] for (i,j) in zip(rows, cols), op in ops]
    (; jacobian=pattern, block=copy(pattern), diagonal, coefficients)
end

function fill_jacobian!(buffers, weight)
    (; jacobian, diagonal, coefficients) = buffers
    @inbounds for k in eachindex(jacobian.nzval)
        row = jacobian.rowval[k]
        value = -4diagonal[k]
        for d in axes(coefficients, 2)
            value += weight[row,d]*coefficients[k,d]
        end
        jacobian.nzval[k] = value
    end
    jacobian
end

function check_linearization(buffers, weights, case, direction, expected)
    actual = similar(direction)
    previous_delta = zeros(size(direction, 1))
    previous_product, product = zero(previous_delta), similar(previous_delta)
    for n in axes(direction, 2)
        delta = @view direction[:,n]
        jacobian = fill_jacobian!(buffers, view(weights, :, :, n))
        mul!(product, jacobian, delta)
        @views @. actual[:,n] = delta - previous_delta - case.half_dt[n]*(product + previous_product)
        previous_delta = delta
        previous_product, product = product, previous_product
    end
    maximum(abs, actual - expected)
end

function newton_step!(step, residual, buffers, weights, case)
    (; block, diagonal) = buffers
    previous = zeros(size(residual, 1))
    previous_product = zero(previous)
    rhs = similar(previous)
    # The global Jacobian is block lower bidiagonal. Forward substitution here
    # solves for the Newton increments, with all Jacobian blocks at the old iterate.
    for n in axes(residual, 2)
        h = case.half_dt[n]
        jacobian = fill_jacobian!(buffers, view(weights, :, :, n))
        @. block.nzval = diagonal - h*jacobian.nzval
        @views @. rhs = -residual[:,n] + previous + h*previous_product
        delta = @view step[:,n]
        delta .= block \ rhs
        mul!(previous_product, jacobian, delta)
        previous = delta
    end
end

function solve(case, initial, buffers, tol, maxiter)
    current, trial, step = copy(initial), similar(initial), similar(initial)
    res, trial_res = similar(initial), similar(initial)
    weights = zeros(size(initial, 1), 5, size(initial, 2))
    history, step_sizes = Float64[], Float64[]
    status = "MaxIters"
    for iteration in 0:maxiter
        residual!(res, weights, case, current)
        norm_inf = maximum(abs, res)
        push!(history, norm_inf)
        println("iteration ", iteration, "  residual_inf ", norm_inf)
        flush(stdout)
        if norm_inf <= tol
            status = "Success"
            break
        end
        iteration == maxiter && break
        newton_step!(step, res, buffers, weights, case)
        accepted = false
        for halvings in 0:18
            alpha = 2.0^-halvings
            @. trial = current + alpha*step
            residual!(trial_res, nothing, case, trial)
            if maximum(abs, trial_res) < norm_inf * (1 - 1e-4*alpha)
                current, trial = trial, current
                push!(step_sizes, alpha)
                accepted = true
                break
            end
        end
        if !accepted
            status = "LineSearchFailed"
            break
        end
    end
    current, status, history, step_sizes
end

function main(dir)
    println("START ", basename(dir))
    flush(stdout)
    cfg, case, initial = loadcase(dir)
    matrix(key) = permutedims(readdlm(joinpath(dir, key * ".txt"), Float64))
    probe = matrix("probe")
    observed = similar(probe)
    weights = zeros(size(probe, 1), 5, size(probe, 2))
    buffers = jacobian_buffers(case.ops)
    residual!(observed, weights, case, probe)
    probe_difference = maximum(abs, observed - matrix("probe_residual"))
    jvp_difference = check_linearization(buffers, weights, case, matrix("direction"), matrix("probe_jvp"))
    println("probe difference ", probe_difference, "  JVP difference ", jvp_difference)
    probe_difference < 1e-11 || error("Python/Julia CN residual disagreement")
    jvp_difference < 1e-5 || error("Python directional difference and Julia Jacobian disagree")
    elapsed = @elapsed result = solve(case, initial, buffers, cfg["tol"], cfg["maxiter"])
    solution, status, history, step_sizes = result
    writedlm(joinpath(dir, "julia_solution.txt"), permutedims(solution))
    stats = (; status, probe_difference, jvp_difference, residual_inf=last(history),
             history, step_sizes, seconds=elapsed, julia_version=string(VERSION))
    open(joinpath(dir, "julia_stats.toml"), "w") do io
        TOML.print(io, Dict(string(key)=>value for (key,value) in pairs(stats)))
    end
    println("DONE ", basename(dir), " ", status, " ", elapsed, " s")
    flush(stdout)
end

function march(case, buffers, tol, maxiter)
    states = Matrix{Float64}(undef, length(case.boundary), length(case.tau))
    states[:, 1] .= case.boundary
    previous_rhs, current_rhs, trial_rhs = (similar(case.boundary) for _ in 1:3)
    residual, trial_residual = similar(previous_rhs), similar(previous_rhs)
    trial = similar(previous_rhs)
    weights = zeros(length(case.boundary), 5)
    (; block, diagonal) = buffers
    flow!(previous_rhs, nothing, case, case.boundary, 1)
    for n in eachindex(case.half_dt)
        h = case.half_dt[n]
        previous, current = view(states, :, n), view(states, :, n+1)
        # A field-independent predictor preserves the preceding slice's curvatures.
        current .= previous .+ 2h * (sum(previous_rhs)/length(previous_rhs))
        for iteration in 0:maxiter
            flow!(current_rhs, weights, case, current, n+1)
            @. residual = current - previous - h*(previous_rhs + current_rhs)
            norm_inf = maximum(abs, residual)
            norm_inf <= tol && break
            iteration == maxiter && error("CN step $n stalled with residual $norm_inf")
            jacobian = fill_jacobian!(buffers, weights)
            @. block.nzval = diagonal - h*jacobian.nzval
            step = block \ -residual
            accepted = false
            for halvings in 0:18
                alpha = 2.0^-halvings
                @. trial = current + alpha*step
                flow!(trial_rhs, nothing, case, trial, n+1)
                @. trial_residual = trial - previous - h*(previous_rhs + trial_rhs)
                if maximum(abs, trial_residual) < norm_inf * (1 - 1e-4*alpha)
                    current .= trial
                    accepted = true
                    break
                end
            end
            accepted || error("CN step $n line search stalled with residual $norm_inf")
        end
        previous_rhs, current_rhs = current_rhs, previous_rhs
    end
    states
end

function main_march(dir)
    cfg, case, _ = loadcase(dir; load_initial=false)
    states = march(case, jacobian_buffers(case.ops), cfg["tol"], cfg["maxiter"])
    writedlm(joinpath(dir, "julia_solution.txt"), permutedims(states))
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("usage: julia solve.jl CASE_DIRECTORY ...")
    BLAS.set_num_threads(1)
    if first(ARGS) == "--march"
        foreach(main_march, ARGS[2:end])
    else
        foreach(main, ARGS)
    end
end
