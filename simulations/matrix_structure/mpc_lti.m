function results = mpc_lti()
%MPC_LTI Benchmark the computational performance of sparse LTI MPC.
%   RESULTS = MPC_LTI() compares five state-transition matrix structures
%   over six state dimensions using a primal active-set QP solver.
%   The benchmark records solver iterations, final assembled KKT sparsity,
%   empirical execution times and primal feasibility. It exports a CSV
%   table and three figures in PNG and vector PDF formats.
%   The measured times are empirical, not certified WCET bounds.

    close all;
    clc;
    rng(2026, 'twister');

    %% 1. Experimental configuration

    NXs = [3 6 9 20 50 100];
    N = 20;

    labels = {'Diagonal','Tridiagonal','Band-2','Random Sparse','Dense'};
    uMax = 1;

    % Use fewer repetitions for larger, more expensive QP instances.
    numBatches = 3;
    reps = [40 20 10 4 2 1];

    outDir = 'mpc_sparse_lti_figures';
    if ~exist(outDir, 'dir')
        mkdir(outDir);
    end

    nStructures = numel(labels);
    nCases = numel(NXs) * nStructures;

    %% 2. Result storage

    rows = repmat(struct( ...
        'Structure','', ...
        'StateDim',0, ...
        'InputDim',0, ...
        'QPVariables',0, ...
        'EqualityConstraints',0, ...
        'ZerosA_pct',0, ...
        'ZerosAeq_pct',0, ...
        'nnzA',0, ...
        'nnzAeq',0, ...
        'nnzKKT',0, ...
        'KKTSize',0, ...
        'KKT_Density_pct',0, ...
        'Iterations',0, ...
        'ActiveConstraints',0, ...
        'MeanTime_ms',0, ...
        'MedianTime_ms',0, ...
        'TimePerIteration_ms',0, ...
        'PrimalFeasErr',0), ...
        nCases, 1);

    medianMs    = nan(nStructures, numel(NXs));
    iters       = nan(nStructures, numel(NXs));
    nnzKKT_mat  = nan(nStructures, numel(NXs));

    plot_idx = 4;  % Use nx = 20 for the sparsity-pattern figure.
    models_saved = cell(1, nStructures);

    %% 3. Benchmark loop

    row = 0;

    for j = 1:numel(NXs)
        nx = NXs(j);
        nu = max(1, round(nx / 3));

        % Hold the Gaussian base matrix, B and x0 fixed across structures.
        baseGaussian = randn(nx);
        B = randn(nx, nu);
        Q = speye(nx);
        P = Q;
        R = 0.05 * speye(nu);
        x0 = 8 * randn(nx, 1);

        for s = 1:nStructures
            A = makeLTI(nx, s, baseGaussian);

            % Assemble the sparse MPC QP and its feasible initial iterate.
            [H, Aeq, beq, lb, ub, z0] = sparseMPC(A, B, Q, P, R, x0, N, uMax);

            n_vars = numel(lb);
            n_eq   = size(Aeq, 1);

            nnzA   = nnz(A);
            nnzAeq = nnz(Aeq);

            zeroPctA   = 100 * (1 - nnzA / numel(A));
            zeroPctAeq = 100 * (1 - nnzAeq / numel(Aeq));

            densityA_pct   = 100 * nnzA / numel(A);
            densityAeq_pct = 100 * nnzAeq / numel(Aeq);

            % Solve once to collect iteration and final KKT diagnostics.
            [z, it, W, KKT] = activeSetSparseQP(H, Aeq, beq, lb, ub, z0);

            nnzKKT  = nnz(KKT);
            KKTSize = size(KKT, 1);
            densityKKT_pct = 100 * nnzKKT / numel(KKT);

            % Verify equality feasibility and satisfaction of variable bounds.
            primalErr = norm(Aeq * z - beq, inf);
            assert(primalErr < 1e-6, 'Primal feasibility failed.');
            assert(all(z >= lb - 1e-7) && all(z <= ub + 1e-7), 'Bound constraints violated.');

            % Warm up the solver before timing; each solve is cold-started.
            activeSetSparseQP(H, Aeq, beq, lb, ub, z0);

            % Measure the mean solve time in each batch (milliseconds).
            tBatch = zeros(numBatches, 1);
            for b = 1:numBatches
                t0 = tic;
                for r = 1:reps(j)
                    activeSetSparseQP(H, Aeq, beq, lb, ub, z0);
                end
                tBatch(b) = 1000 * toc(t0) / reps(j);
            end

            % Report the median of the batch-averaged solve times.
            tMedian = median(tBatch);

            % Store the numerical results and plotting metrics.
            row = row + 1;
            rows(row).Structure           = labels{s};
            rows(row).StateDim             = nx;
            rows(row).InputDim             = nu;
            rows(row).QPVariables          = n_vars;
            rows(row).EqualityConstraints  = n_eq;
            rows(row).ZerosA_pct           = zeroPctA;
            rows(row).ZerosAeq_pct         = zeroPctAeq;
            rows(row).nnzA                 = nnzA;
            rows(row).nnzAeq               = nnzAeq;
            rows(row).nnzKKT               = nnzKKT;
            rows(row).KKTSize              = KKTSize;
            rows(row).KKT_Density_pct      = densityKKT_pct;
            rows(row).Iterations           = it;
            rows(row).ActiveConstraints    = numel(W);
            rows(row).MeanTime_ms          = mean(tBatch);
            rows(row).MedianTime_ms        = tMedian;
            rows(row).TimePerIteration_ms  = tMedian / max(1, it);
            rows(row).PrimalFeasErr        = primalErr;

            medianMs(s,j)   = tMedian;
            iters(s,j)      = it;
            nnzKKT_mat(s,j) = nnzKKT;

            if j == plot_idx
                models_saved{s} = A;
            end

            fprintf('%-14s nx=%3d nu=%2d | dens(A)=%6.2f%% dens(Aeq)=%6.2f%% | nnzKKT=%8d | it=%3d | %8.3f ms\n', ...
                labels{s}, nx, nu, densityA_pct, densityAeq_pct, nnzKKT, it, tMedian);
        end
    end

    %% 4. Export numerical results

    results = struct2table(rows);
    writetable(results, fullfile(outDir, 'results_mpc_sparse_lti.csv'));

    %% 5. Generate and export figures

    % Both two-panel figures use a common horizontal legend below the plots.
    % Keep MATLAB's default font and TeX interpreter, as in the spy plots.

    % Figure 1: solver execution time and active-set iteration count.
    fig1 = figure('Color', 'w', 'Position', [100 100 1100 420]);
    tl1 = tiledlayout(fig1, 1, 2, ...
        'TileSpacing', 'compact', 'Padding', 'compact');

    ax1 = nexttile(tl1);
    plotMetric(ax1, NXs, medianMs, ...
        'Median Solver Time (ms)', '(a) Solver Execution Time');

    ax2 = nexttile(tl1);
    plotMetric(ax2, NXs, iters, ...
        'Active-Set Iterations', '(b) Active-Set Iterations');
    yticks(ax2, 2:7);

    addSharedLegend(ax1, labels);
    exportFigure(fig1, outDir, '01_performance_scalability');

    % Figure 2: final assembled KKT sparsity and normalized iteration time.
    % The nonzero count excludes fill-in during matrix factorization.
    % The time ratio includes all timed solver operations and overhead.
    timePerIter = medianMs ./ max(iters, 1);

    fig2 = figure('Color', 'w', 'Position', [100 100 1100 420]);
    tl2 = tiledlayout(fig2, 1, 2, ...
        'TileSpacing', 'compact', 'Padding', 'compact');

    ax3 = nexttile(tl2);
    plotMetric(ax3, NXs, nnzKKT_mat, ...
        'nnz(KKT)', '(a) Nonzeros in Final KKT Matrix');

    ax4 = nexttile(tl2);
    plotMetric(ax4, NXs, timePerIter, ...
        'Time per Iteration (ms)', '(b) Normalized Iteration Time');

    addSharedLegend(ax3, labels);
    exportFigure(fig2, outDir, '02_kkt_analysis');

    % Figure 3: state-transition matrix sparsity patterns for nx = 20.
    nx_plot = NXs(plot_idx);
    fig3 = figure('Color', 'w', 'Position', [50 150 1400 320]);

    for s = 1:nStructures
        subplot(1, nStructures, s);
        spy(models_saved{s});
        title(['A: ' labels{s}]);
    end

    sgtitle(sprintf('Dynamic Matrix A Sparsity Patterns (n_x = %d)', nx_plot));
    exportFigure(fig3, outDir, '03_spy_A_nx20');

    fprintf('\nBenchmark complete. Results saved in: %s\n', outDir);

end

%% Local functions: plotting and export

function plotMetric(ax, NXs, values, yLabelText, titleText)
% Plot one curve per coupling structure using the default color order.
% Explicit linear axes match the presentation and Figure 1.
    hold(ax, 'on');
    for s = 1:size(values, 1)
        plot(ax, NXs, values(s,:), '-o', 'LineWidth', 1.6);
    end
    xlabel(ax, 'State Dimension (n_x)');
    ylabel(ax, yLabelText);
    title(ax, titleText);
    grid(ax, 'on');
    box(ax, 'on');
end

function addSharedLegend(ax, labels)
% Place a single legend in the bottom tile of the parent tiled layout.
    lgd = legend(ax, labels, ...
        'Orientation', 'horizontal', ...
        'NumColumns', numel(labels), ...
        'Box', 'off');
    lgd.Layout.Tile = 'south';
end

function exportFigure(fig, outDir, baseName)
% Save a PNG preview and a vector PDF for inclusion in the report.
    saveas(fig, fullfile(outDir, [baseName '.png']));
    exportgraphics(fig, fullfile(outDir, [baseName '.pdf']), ...
        'ContentType', 'vector');
end

%% Local functions: predictive model and QP construction

function A = makeLTI(nx, type, gauss)
% Apply a binary coupling mask to a common Gaussian matrix.
    [i, j] = ndgrid(1:nx, 1:nx);
    switch type
        case 1  % Diagonal
            mask = (i == j);
        case 2  % Tridiagonal
            mask = abs(i-j) <= 1;
        case 3  % Band-2
            mask = abs(i-j) <= 2;
        case 4                                      % Random sparse (target: 20%)
            % Retain all diagonal entries; sample off-diagonal entries without replacement.
            mask = eye(nx) > 0;
            [rr, cc] = find(i ~= j);
            budget = max(0, floor(0.20*nx*nx) - nx);
            chosen = randperm(numel(rr), budget);
            mask(sub2ind([nx, nx], rr(chosen), cc(chosen))) = true;
        case 5  % Dense
            mask = true(nx);
    end
    % Normalize the induced 2-norm to 0.95 and retain sparse storage.
    A0 = gauss .* mask;
    A  = sparse(0.95 * A0 / max(norm(A0, 2), eps));
end

function [H, Aeq, beq, lb, ub, z0] = sparseMPC(A, B, Q, P, R, x0, N, uMax)
% Construct the non-condensed QP:
%   minimize 0.5*z'*H*z, subject to Aeq*z = beq and lb <= z <= ub.
% The stage-wise decision vector is [x0; u0; x1; u1; ...; xN].
% The objective is one-half of the usual quadratic MPC cost, so its
% minimizer is unchanged. The initial state is fixed by an equality.
    nx = size(A, 1);
    nu = size(B, 2);
    n_vars = (N + 1) * nx + N * nu;

    % Assemble the block-diagonal Hessian.
    H_blocks = cell(1, 2*N + 1);
    for k = 1:N
        H_blocks{2*k - 1} = Q;
        H_blocks{2*k}     = R;
    end
    H_blocks{2*N + 1} = P;
    H = blkdiag(H_blocks{:});

    % Assemble the initial-state and dynamic equality constraints.
    n_eq = (N + 1) * nx;
    Aeq = spalloc(n_eq, n_vars, (N + 1)*nx + N*(nx*nx + nx*nu));
    beq = zeros(n_eq, 1);

    % Fix the initial predicted state.
    Aeq(1:nx, 1:nx) = speye(nx);
    beq(1:nx) = x0;

    % Enforce x(k+1) - A*x(k) - B*u(k) = 0 at each prediction stage.
    for k = 1:N
        row_idx    = k * nx + (1:nx);
        prev_x_idx = (k - 1) * (nx + nu) + (1:nx);
        prev_u_idx = (k - 1) * (nx + nu) + nx + (1:nu);
        curr_x_idx = k * (nx + nu) + (1:nx);

        Aeq(row_idx, prev_x_idx) = -A;
        Aeq(row_idx, prev_u_idx) = -B;
        Aeq(row_idx, curr_x_idx) = speye(nx);
    end

    % Impose box bounds on the inputs only.
    lb = -inf(n_vars, 1);
    ub =  inf(n_vars, 1);
    for k = 0:N-1
        u_idx = k * (nx + nu) + nx + (1:nu);
        lb(u_idx) = -uMax;
        ub(u_idx) =  uMax;
    end

    % Construct a feasible trajectory using zero control inputs.
    z0 = zeros(n_vars, 1);
    x_k = x0;
    z0(1:nx) = x_k;
    for k = 1:N
        x_k = A * x_k;
        z0(k * (nx + nu) + (1:nx)) = x_k;
    end
end

%% Local function: primal active-set QP solver

function [z, iterations, W, lastKKT] = activeSetSparseQP(H, Aeq, beq, lb, ub, z0)
% Solve a strictly convex equality- and bound-constrained QP.
% Assumes z0 satisfies Aeq*z0 = beq and the box bounds. Search directions
% lie in the null space of Aeq, so the equality RHS is implicit after
% initialization. The working set W stores indices of fixed variables.
% lastKKT is the final assembled reduced KKT matrix, not its factors.
    n = numel(lb);
    m = size(Aeq, 1);

    z = max(lb, min(ub, z0)); % Guard against bound violations at initialization.
    W = zeros(0, 1);

    % Original primal, dual and step tolerances.
    tolP    = 1e-9;
    tolD    = 1e-8;
    tolStep = 1e-9;

    maxIter = 4 * n + 50;
    lastKKT = sparse(0, 0);

    for iterations = 1:maxIter
        % Identify free variables and assemble the reduced KKT system.
        F = true(n, 1);
        F(W) = false;

        H_FF  = H(F, F);
        A_F   = Aeq(:, F);
        rhs_z = -H(F, :) * z;

        KKT = [H_FF, A_F'; A_F, sparse(m, m)];
        lastKKT = KKT;

        % Solve for the equality-feasible direction and multipliers.
        rhs = [rhs_z; zeros(m, 1)];
        sol = KKT \ rhs;

        p = zeros(n, 1);
        p(F) = sol(1:sum(F));
        lambda_eq = sol(sum(F)+1:end);

        % For a negligible direction, test bound multipliers for optimality.
        if norm(p, inf) <= tolStep
            grad = H * z + Aeq' * lambda_eq;

            if isempty(W)
                return;
            end

            % Lower and upper bounds have opposite multiplier signs.
            mu = zeros(numel(W), 1);
            for idx = 1:numel(W)
                i = W(idx);
                if abs(z(i) - lb(i)) < 1e-5
                    mu(idx) = grad(i);
                else
                    mu(idx) = -grad(i);
                end
            end

            [min_mu, drop_pos] = min(mu);
            if min_mu >= -tolD
                return;
            end

            % Release the bound with the most negative multiplier.
            W(drop_pos) = [];
            continue;
        end

        % Find the first blocking bound along the search direction.
        alpha   = 1;
        blocker = 0;

        for i = find(F)'
            if p(i) < -tolP && lb(i) > -inf
                a = (lb(i) - z(i)) / p(i);
                if a < alpha - tolStep
                    alpha = max(0, a);
                    blocker = i;
                end
            elseif p(i) > tolP && ub(i) < inf
                a = (ub(i) - z(i)) / p(i);
                if a < alpha - tolStep
                    alpha = max(0, a);
                    blocker = i;
                end
            end
        end

        % Update the iterate and add a blocking variable, if present.
        z = z + alpha * p;
        z = max(lb, min(ub, z)); % Limit the accumulation of bound-roundoff errors.

        if blocker ~= 0
            W(end+1, 1) = blocker;
        end
    end

    if iterations == maxIter
        warning('Active-set solver reached maxIter without convergence.');
    end
end
