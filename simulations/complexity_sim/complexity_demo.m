%% Empirical Active-Set Complexity in Linear MPC
% Double-integrator benchmark for a strictly convex condensed QP.
%
% Reference:
%   D. Arnström and D. Axehill (2022), A Unifying Complexity Certification
%   Framework for Active-Set Methods for Convex Quadratic Programming.
%
% Scope:
%   - Sample the initial-state domain and record active-set iteration counts.
%   - Group samples by their complete working-set sequences.
%   - Inspect one sampled maximizer and simulate closed-loop MPC.
%   - Export figures and numerical macros for the LaTeX report.
%
% This script implements a simplified primal active-set method. Finite-grid
% sampling illustrates the behavior targeted by formal certification; it
% does not implement Algorithm 2 or certify a worst-case upper bound.
%
% Run this script directly in MATLAB. Optimization Toolbox is optional and
% is used only for the independent quadprog comparison.

clear;
clc;
close all;


%% 1. Output directory
outDir = 'complexity_figures';

if ~exist(outDir,'dir')
    mkdir(outDir);
end

%% 2. Plant model and MPC configuration
% Exact zero-order-hold discretization of the double integrator.
% State: [position; velocity]. Input: acceleration.
Ts = 0.2;

Ad = [1 Ts;
      0 1];

Bd = [Ts^2/2;
      Ts];

nx = size(Ad,1);
nu = size(Bd,2);

% Prediction horizon, state/input weights, and symmetric input bound.
N = 5;

Q = diag([10 1]);
R = 0.1;
P = Q;

uMax = 1;

%% 3. Condensed parametric quadratic program
% Stacked prediction: X = Sx*theta + Su*U, with theta = x0.
% X contains x1,...,xN; U contains u0,...,u_(N-1).
[Sx,Su] = predictionMatrices(Ad,Bd,N);

% Cost: 0.5*U'*H*U + (F*theta)'*U, omitting parameter-only terms.
% The factor of two is consistent with the unscaled MPC stage cost.
Qbar = blkdiag(kron(eye(N-1),Q),P);
Rbar = kron(eye(N),R);

H = 2*(Su'*Qbar*Su + Rbar);
F = 2*Su'*Qbar*Sx;

nU = N*nu;

% Input bounds in inequality form: G*U <= h.
G = [ eye(nU);
     -eye(nU)];

h = uMax*ones(2*nU,1);

% Inspect strict convexity of the condensed QP.
eigH = eig(H);

fprintf('\n====================================================\n');
fprintf('QP PROPERTIES\n');
fprintf('====================================================\n');

fprintf('Minimum eigenvalue of H = %.6f\n',min(eigH));

if min(eigH) <= 0
    warning('H is not positive definite.');
else
    fprintf('H is positive definite -> strictly convex QP.\n');
    fprintf('The singular reduced-Hessian case is outside this benchmark.\n');
end

%% 4. Solver configuration and parameter grid
% Use a common feasible cold start for every QP instance.
solver.maxIter   = 100;
solver.primalTol = 1e-9;
solver.dualTol   = 1e-9;

% Feasible starting iterate
U0 = zeros(nU,1);

% Empty initial working set
W0 = [];

% Sample the initial position and velocity on a uniform Cartesian grid.
pGrid = linspace(-2,2,81);
vGrid = linspace(-1.5,1.5,81);

Np = numel(pGrid);
Nv = numel(vGrid);

iterationMap = zeros(Nv,Np);
sequenceStrings = cell(Nv,Np);

%% 5. Empirical parameter-space analysis
% Record the iteration count and the entire working-set path at each sample.
fprintf('\nRunning %d QPs over parameter grid...\n',Np*Nv);

for iv = 1:Nv
    for ip = 1:Np
        theta = [pGrid(ip);
                 vGrid(iv)];

        f = F*theta;

        [~,info] = primalActiveSetQP( ...
            H,f,G,h,U0,W0,solver);

        iterationMap(iv,ip) = info.iterations;
        sequenceStrings{iv,ip} = info.sequenceString;
    end
end
fprintf('Grid evaluation finished.\n');

%% 6. Sampled maximum and working-set trace
% MATLAB's max returns the first maximizer in column-major order.
% This maximum over the sampled grid is not a certified worst-case bound.
[NmaxGrid,idxWorst] = max(iterationMap(:));

[ivWorst,ipWorst] = ind2sub( ...
    size(iterationMap),idxWorst);

thetaWorst = [pGrid(ipWorst);
              vGrid(ivWorst)];

fprintf('\n====================================================\n');
fprintf('MAXIMUM OBSERVED ITERATION COUNT\n');
fprintf('====================================================\n');

fprintf('Nmax_grid = %d KKT/active-set iterations\n',NmaxGrid);

fprintf('theta_worst = [%.4f ; %.4f]\n', ...
    thetaWorst(1),thetaWorst(2));

% Solve the selected instance again and print its full trace.
fWorst = F*thetaWorst;

[Uworst,infoWorst] = primalActiveSetQP( ...
    H,fWorst,G,h,U0,W0,solver);

fprintf('\nWorking-set path at the sampled maximum:\n');

for k = 1:numel(infoWorst.sequence)
    fprintf('  W_%d = %s\n', ...
        k-1,workingSetString(infoWorst.sequence{k}));
end
fprintf('\nActive-set events:\n');

for k = 1:numel(infoWorst.events)
    fprintf('  Iteration %d: %s\n', ...
        k,infoWorst.events{k});
end
fprintf('\nOptimal input sequence:\n');
disp(Uworst);

%% 7. Grouping of sampled working-set sequences
% Identical complete sequences receive the same integer identifier.
% IDs are categorical labels, not ordered measures of complexity.
% No exact region boundaries or connectivity properties are computed.
allSequences = sequenceStrings(:);

[uniqueSequences,~,sequenceID] = unique(allSequences);

nSequences = numel(uniqueSequences);

sequenceMap = reshape(sequenceID,Nv,Np);

fprintf('Number of distinct sampled working-set paths = %d\n', ...
    nSequences);

%% 8. Parameter-space figures
% Figure 1: iteration-complexity map.
fig1 = figure('Color', 'w', 'Position', [100 100 800 600]);
ax1 = axes('Parent', fig1);
imagesc(ax1, pGrid, vGrid, iterationMap);
set(ax1, 'YDir', 'normal');
hold(ax1, 'on');

plot(ax1, thetaWorst(1), thetaWorst(2), 'kx', ...
    'MarkerSize', 12, 'LineWidth', 2);
xlabel(ax1, 'Initial Position (p_0)');
ylabel(ax1, 'Initial Velocity (v_0)');
title(ax1, 'Empirical Active-Set Complexity');
axis(ax1, 'tight');
box(ax1, 'on');

% Use a separate color for each observed integer iteration count.
minIter = min(iterationMap(:));
maxIter = max(iterationMap(:));
colormap(ax1, parula(maxIter - minIter + 1));
caxis(ax1, [minIter - 0.5, maxIter + 0.5]);
cb = colorbar(ax1);
cb.Ticks = minIter:maxIter;
ylabel(cb, 'Active-Set Iterations');

exportgraphics(fig1, fullfile(outDir, 'complexity_heatmap.pdf'), ...
    'ContentType', 'vector');

% Figure 2: categorical identifiers of sampled working-set sequences.
fig2 = figure('Color', 'w', 'Position', [100 100 800 600]);
ax2 = axes('Parent', fig2);
imagesc(ax2, pGrid, vGrid, sequenceMap);
set(ax2, 'YDir', 'normal');
xlabel(ax2, 'Initial Position (p_0)');
ylabel(ax2, 'Initial Velocity (v_0)');
title(ax2, sprintf('Sampled Working-Set Sequences (%d Paths)', nSequences));
axis(ax2, 'tight');
box(ax2, 'on');

% Retain the MATLAB parula palette; the IDs are not complexity ranks.
colormap(ax2, parula(nSequences));
caxis(ax2, [0.5, nSequences + 0.5]);
cb = colorbar(ax2);
ylabel(cb, 'Working-Set Sequence ID');

exportgraphics(fig2, fullfile(outDir, 'sequence_regions.pdf'), ...
    'ContentType', 'vector');

%% 9. Working-set path at the sampled maximum
% Figure 3: cardinality and membership of the working set after each update.
Wsize = cellfun(@numel, infoWorst.sequence);
solverStep = 0:(numel(Wsize)-1);

fig3 = figure('Color', 'w', 'Position', [100 100 900 450]);
ax3 = axes('Parent', fig3);
stairs(ax3, solverStep, Wsize, '-o', 'LineWidth', 1.5);
grid(ax3, 'on');
box(ax3, 'on');
xlabel(ax3, 'Working-Set Update');
ylabel(ax3, 'Working-Set Cardinality');
title(ax3, sprintf( ...
    'Sampled Maximum: \\theta = [%.3f, %.3f]^T', ...
    thetaWorst(1), thetaWorst(2)));
xlim(ax3, [-0.5, solverStep(end) + 0.5]);
xticks(ax3, solverStep);
ylim(ax3, [0, max(Wsize) + 1]);
yticks(ax3, 0:(max(Wsize) + 1));

% Disable TeX interpretation so that the set braces remain visible.
for k = 1:numel(Wsize)
    text(ax3, solverStep(k), Wsize(k) + 0.15, ...
        workingSetString(infoWorst.sequence{k}), ...
        'HorizontalAlignment', 'center', ...
        'Interpreter', 'none', 'FontSize', 8);
end

exportgraphics(fig3, fullfile(outDir, 'worst_case_path.pdf'), ...
    'ContentType', 'vector');

%% 10. Closed-loop MPC simulation
% Re-solve the condensed QP at each sampling instant and apply its first input.
% The same cold-start policy is retained for comparison with the grid study.
Nsim = 30;

xCL = zeros(nx,Nsim+1);
uCL = zeros(nu,Nsim);
iterationsCL = zeros(1,Nsim);

xCL(:,1) = [2;
            0];

for t = 1:Nsim
    theta = xCL(:,t);

    f = F*theta;

    [Uopt,infoCL] = primalActiveSetQP( ...
        H,f,G,h,U0,W0,solver);

    uCL(:,t) = Uopt(1);

    iterationsCL(t) = infoCL.iterations;

    xCL(:,t+1) = ...
        Ad*xCL(:,t) + Bd*uCL(:,t);
end
maxIterCL = max(iterationsCL);

%% 11. Closed-loop figure
% Figure 4: state trajectories and corresponding solver iteration counts.
timeX = 0:Ts:Nsim*Ts;
timeU = 0:Ts:(Nsim-1)*Ts;

fig4 = figure('Color', 'w', 'Position', [100 100 850 650]);
tl = tiledlayout(2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');

% (a) Closed-loop state trajectories.
ax4a = nexttile(tl);
hPosition = plot(ax4a, timeX, xCL(1,:), 'LineWidth', 1.5);
hold(ax4a, 'on');
hVelocity = plot(ax4a, timeX, xCL(2,:), 'LineWidth', 1.5);
yline(ax4a, 0, '--', 'HandleVisibility', 'off');
grid(ax4a, 'on');
box(ax4a, 'on');
xlabel(ax4a, 'Time (s)');
ylabel(ax4a, 'State');
title(ax4a, '(a) Closed-Loop MPC Regulation');

% Place the state legend outside the data area, using MATLAB's default font.
lgd = legend(ax4a, [hPosition, hVelocity], {'Position p', 'Velocity v'}, ...
    'Orientation', 'horizontal', 'NumColumns', 2, 'Box', 'off', ...
    'Location', 'southoutside');

% (b) Iterations of the QP solver at each control update.
ax4b = nexttile(tl);
stem(ax4b, timeU, iterationsCL, 'filled');
grid(ax4b, 'on');
box(ax4b, 'on');
xlabel(ax4b, 'Time (s)');
ylabel(ax4b, 'Active-Set Iterations');
title(ax4b, '(b) Online QP Complexity');
yticks(ax4b, 0:maxIterCL);
xlim(ax4a, [timeX(1), timeX(end)]);
xlim(ax4b, [timeX(1), timeX(end)]);

exportgraphics(fig4, fullfile(outDir, 'closed_loop_summary.pdf'), ...
    'ContentType', 'vector');

%% 12. Optional independent QP validation
% Compare the selected QP solution with quadprog when it is available.
% The comparison does not feed back into the benchmark results.
if exist('quadprog','file') == 2
    qpOptions = optimoptions( ...
        'quadprog', ...
        'Display','none');

    [Uquad,~,exitflag] = quadprog( ...
        H,fWorst,G,h,[],[],[],[],[],qpOptions);

    if exitflag > 0
        fprintf('\nquadprog validation error = %.3e\n', ...
            norm(Uquad-Uworst));
    end
end

%% 13. Export numerical results for LaTeX
% Preserve the existing macro names for compatibility with the report.
fid = fopen( ...
    fullfile(outDir,'simulation_results.tex'), ...
    'w');

fprintf(fid, ...
    '\\newcommand{\\NmaxGrid}{%d}\n', ...
    NmaxGrid);

fprintf(fid, ...
    '\\newcommand{\\WorstPosition}{%.3f}\n', ...
    thetaWorst(1));

fprintf(fid, ...
    '\\newcommand{\\WorstVelocity}{%.3f}\n', ...
    thetaWorst(2));

fprintf(fid, ...
    '\\newcommand{\\NumSequences}{%d}\n', ...
    nSequences);

fprintf(fid, ...
    '\\newcommand{\\MaxClosedLoopIter}{%d}\n', ...
    maxIterCL);

fclose(fid);

%% 14. Summary
fprintf('\n====================================================\n');
fprintf('SUMMARY\n');
fprintf('====================================================\n');

fprintf('Grid size                 : %d x %d\n',Np,Nv);
fprintf('Total grid QPs            : %d\n',Np*Nv);
fprintf('Maximum sampled iterations: %d\n',NmaxGrid);

fprintf('Sampled maximizer         : [%.3f, %.3f]^T\n', ...
    thetaWorst(1),thetaWorst(2));

fprintf('Unique working-set paths  : %d\n',nSequences);
fprintf('Closed-loop max iterations: %d\n',maxIterCL);

fprintf('\nFiles exported to: %s\n',outDir);

%% Local functions
function [Sx,Su] = predictionMatrices(A,B,N)
%PREDICTIONMATRICES Construct the stacked LTI prediction matrices.
%   X = Sx*x0 + Su*U, with X = [x1; ...; xN].

    nx = size(A,1);
    nu = size(B,2);

    Sx = zeros(N*nx,nx);
    Su = zeros(N*nx,N*nu);

    for i = 1:N
        Sx((i-1)*nx+1:i*nx,:) = A^i;

        for j = 1:i
            Su( ...
                (i-1)*nx+1:i*nx, ...
                (j-1)*nu+1:j*nu) = ...
                A^(i-j)*B;
        end
    end
end

function [z,info] = primalActiveSetQP( ...
    H,f,G,h,z0,W0,opts)
%PRIMALACTIVESETQP Solve a strictly convex inequality-constrained QP.
%   minimize 0.5*z'*H*z + f'*z subject to G*z <= h.
%   Simplified primal active-set method inspired by Arnstrom and Axehill.
%   Assumes H is positive definite, z0 is feasible, and the KKT systems
%   encountered are nonsingular. The singular reduced-Hessian case is
%   not implemented. Each iteration records its event and working-set
%   updates; the final optimality check is counted as an iteration.

    z = z0;
    W = sort(W0(:)');

    m = size(G,1);
    n = length(z);

    if any(G*z - h > opts.primalTol)
        error('Initial point is not primal feasible.');
    end
    sequence = {W};
    events = {};

    iter = 0;

    while true
        iter = iter + 1;

        if iter > opts.maxIter
            error('Maximum number of active-set iterations exceeded.');
        end
        % Equality-constrained QP / KKT solve

        if isempty(W)
            zStar = -H\f;

            lambda = [];
        else
            GW = G(W,:);
            hW = h(W);

            KKT = [ ...
                H,  GW';
                GW, zeros(length(W)) ];

            rhs = [ ...
                -f;
                 hW ];

            if rcond(KKT) < 1e-13
                error([ ...
                    'Singular KKT system encountered. ', ...
                    'Mode C is outside the baseline simulation.' ...
                    ]);
            end
            sol = KKT\rhs;

            zStar = sol(1:n);
            lambda = sol(n+1:end);
        end
        % Check candidate primal feasibility

        primalViolation = G*zStar-h;

        if all(primalViolation <= opts.primalTol)
            % Mode A:
            % candidate feasible -> inspect multipliers

            if isempty(W) || ...
               all(lambda >= -opts.dualTol)

                z = zStar;

                events{end+1} = 'optimal';

                break;
            else
                % Remove the constraint associated with the
                % most negative multiplier

                [~,localIndex] = min(lambda);

                removedConstraint = W(localIndex);

                W(localIndex) = [];

                z = zStar;

                events{end+1} = sprintf( ...
                    'remove %d',removedConstraint);

                sequence{end+1} = W;
            end
        else
            % Mode B:
            % candidate infeasible -> blocking constraint

            p = zStar-z;

            inactive = setdiff(1:m,W);

            alphaBest = inf;
            blockingConstraint = [];

            for ii = inactive
                denominator = G(ii,:)*p;

                if denominator > opts.primalTol
                    alpha = ...
                        (h(ii)-G(ii,:)*z) ...
                        / denominator;

                    if alpha >= -opts.primalTol && ...
                       alpha < alphaBest

                        alphaBest = alpha;
                        blockingConstraint = ii;
                    end
                end
            end
            if isempty(blockingConstraint)
                error('No blocking constraint found.');
            end
            alphaBest = max(0,min(1,alphaBest));

            z = z + alphaBest*p;

            W = sort([W blockingConstraint]);

            events{end+1} = sprintf( ...
                'add %d',blockingConstraint);

            sequence{end+1} = W;
        end
    end
    % Return solver information

    info.iterations = iter;
    info.finalWorkingSet = W;
    info.sequence = sequence;
    info.events = events;
    info.sequenceString = ...
        sequenceToString(sequence);
end

function str = sequenceToString(sequence)
%SEQUENCETOSTRING Encode an ordered working-set path as a text key.

    parts = cell(numel(sequence),1);

    for k = 1:numel(sequence)
        parts{k} = workingSetString(sequence{k});
    end
    str = strjoin(parts,' -> ');
end

function str = workingSetString(W)
%WORKINGSETSTRING Format the constraint indices as a set.

    if isempty(W)
        str = '{}';
    else
        tmp = sprintf('%d,',W);

        tmp(end) = [];

        str = ['{' tmp '}'];
    end
end
