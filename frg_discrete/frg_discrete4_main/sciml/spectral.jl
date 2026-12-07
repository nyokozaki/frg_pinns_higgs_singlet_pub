# Chebyshev–Radau time collocation with the spatial operators in the input case.
include(joinpath(@__DIR__, "solve.jl"))

function slab_residual!(res, rhs, weights, case, states, previous, stages, integration)
    for (i, stage) in enumerate(stages)
        local_weights = weights === nothing ? nothing : view(weights, :, :, i)
        flow!(view(rhs, :, i), local_weights, case, view(states, :, i), stage)
    end
    mul!(res, rhs, transpose(integration))
    @. res = states - previous - res
end

function spectral_flow(case, quadrature, nodes, tol, maxiter)
    n = length(case.boundary)
    order = length(nodes)
    all_states = Matrix{Float64}(undef, n, length(case.tau))
    all_states[:, 1] .= case.boundary
    values, trial, rhs, trial_rhs, residual, trial_residual, step =
        (Matrix{Float64}(undef, n, order) for _ in 1:7)
    weights = Array{Float64}(undef, n, length(case.ops), order)
    linear_system = Matrix{Float64}(undef, n*order, n*order)
    integration = similar(quadrature)
    node_row = transpose(nodes)
    buffers = jacobian_buffers(case.ops)
    rhs_previous = similar(case.boundary)
    flow!(rhs_previous, nothing, case, case.boundary, 1)
    max_residual, updates = 0.0, 0
    for start in 1:order:length(case.tau)-1
        stages = start+1:start+order
        previous = view(all_states, :, start)
        dt = 2sum(view(case.half_dt, start:start+order-1))
        integration .= dt .* quadrature
        # A constant-in-field shift preserves the curvatures of the preceding slice.
        predictor = sum(rhs_previous)/n
        @. values = previous + dt*predictor*node_row
        for iteration in 0:maxiter
            slab_residual!(residual, rhs, weights, case, values, previous, stages, integration)
            norm = maximum(abs, residual)
            if norm <= tol
                max_residual = max(norm, max_residual)
                break
            end
            iteration == maxiter && error("spectral slab at stage $start stalled with residual $norm")
            for j in 1:order
                derivative = fill_jacobian!(buffers, view(weights, :, :, j))
                for i in 1:order
                    block = view(linear_system, (i-1)*n+1:i*n, (j-1)*n+1:j*n)
                    copyto!(block, derivative)
                    block .*= -integration[i,j]
                    if i == j
                        @inbounds for row in 1:n
                            block[row,row] += 1
                        end
                    end
                end
            end
            step .= -residual
            ldiv!(lu!(linear_system), vec(step))
            accepted = false
            for halvings in 0:18
                alpha = 2.0^-halvings
                @. trial = values + alpha*step
                slab_residual!(trial_residual, trial_rhs, nothing, case, trial, previous,
                               stages, integration)
                if maximum(abs, trial_residual) < norm*(1-1e-4*alpha)
                    values, trial = trial, values
                    accepted = true
                    updates += 1
                    break
                end
            end
            accepted || error("spectral slab at stage $start failed line search with residual $norm")
        end
        all_states[:, stages] .= values
        rhs_previous .= view(rhs, :, order)
    end
    all_states, max_residual, updates
end

function main_spectral(dir)
    cfg, case, _ = loadcase(dir; load_initial=false)
    matrix(name) = readdlm(joinpath(dir, name * ".txt"), Float64)
    quadrature, nodes = matrix("quadrature"), vec(matrix("nodes"))
    elapsed = @elapsed (states, norm, updates) =
        spectral_flow(case, quadrature, nodes, cfg["tol"], cfg["maxiter"])
    writedlm(joinpath(dir, "spectral_solution.txt"), permutedims(states))
    open(joinpath(dir, "spectral_stats.toml"), "w") do io
        TOML.print(io, Dict("residual_inf" => norm, "newton_updates" => updates,
                           "seconds" => elapsed, "julia_version" => string(VERSION)))
    end
    println(basename(dir), " residual_inf=", norm, " Newton updates=", updates,
            " elapsed=", elapsed, " s")
    flush(stdout)
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    isempty(ARGS) && error("usage: julia spectral.jl CASE_DIRECTORY ...")
    foreach(main_spectral, ARGS)
end
