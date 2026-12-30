function fos_truncation_3state()
% FOS_TRUNCATION_3STATE
% Illustrative discrete-time, three-state fractional-order system (FOS).
% Compares full available history with finite-memory approximations.
% No toolboxes required; compatible with standard MATLAB.
%
% Model: Delta^alpha x(k+1) = A*x(k) + B*u(k)
%         x(k+1) = sum_{j=0}^{k} A_j*x(k-j) + B*u(k)
% A_0 = A + diag(alpha), A_j = -D(alpha,j+1) for j >= 1.
% D(alpha,j) = diag(psi(alpha_1,j),...,psi(alpha_3,j)).
% Zero prehistory x(k) = 0 for k < 0; x(0) = x0.

clc; close all;

% Output directory for the vector figures used in the report.
outDir = 'fos_truncation_figures';
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

%% 1) Model and experiment settings
nx = 3;
N  = 180;                       % Number of simulated state updates
k_state = 0:N;                 % Time indices for x(k)
k_input = 0:N-1;               % Time indices for u(k)

alpha = [0.65; 0.80; 0.90];    % Fractional orders, 0 < alpha_i < 1
A = [-0.40, 0.08, 0.00;
      0.04,-0.48, 0.05;
      0.00, 0.06,-0.58];        % A is 3-by-3 (synthetic coupling)
B = [0.20; -0.15; 0.12];       % One input, B is 3-by-1
x0 = [0.60; -0.30; 0.40];      % Initial state x(0)

assert(isequal(size(A), [nx nx]));
assert(isequal(size(B), [nx 1]));
assert(all(alpha > 0 & alpha < 1));

% Piecewise-constant input (identical for all memory lengths).
u = zeros(1,N);
u(21:75)  =  0.9;             % k = 20,...,74
u(76:130) = -0.5;             % k = 75,...,129
u(131:N)  =  0.6;             % k = 130,...,N-1

% Retain L previous state samples, including the current sample x(k).
L_values = [1 2 5 10 20 40 80];
L_check = 10;                  % Used to check the augmented LTI model

%% 2) Fractional binomial coefficients (numerically stable recursion)
% psi(alpha,0) = 1 and
% psi(alpha,j) = ((j-1-alpha)/j) * psi(alpha,j-1), j >= 1.
% Column j+1 corresponds to lag j (MATLAB uses 1-based indices).
psi = zeros(nx,N+1);
psi(:,1) = ones(nx,1);
for j = 1:N
    psi(:,j+1) = ((j-1-alpha)/j) .* psi(:,j);
end

% Sanity checks: psi(alpha,1)=-alpha, A_0=A+diag(alpha).
assert(max(abs(psi(:,2)+alpha)) < 1e-12);
A0 = A + diag(alpha);

%% 3) Reference: full available history (not an empirical ground truth)
x_full = simulate_fos(A0,B,psi,u,x0,N);

%% 4) Truncated models and quantitative metrics
nL = numel(L_values);
x_trunc = cell(1,nL);
rmse = zeros(1,nL);
max_error = zeros(1,nL);
history_count = zeros(1,nL);

for q = 1:nL
    L = L_values(q);
    x_trunc{q} = simulate_fos(A0,B,psi,u,x0,L);

    d = x_full - x_trunc{q};
    rmse(q) = sqrt(mean(d(:).^2));
    max_error(q) = max(sqrt(sum(d.^2,1)));

    % Count retained lagged-state contributions across all N updates.
    % This is a structural proxy, NOT a FLOP count or an execution time.
    history_count(q) = sum(min(1:N,L));
end
full_count = sum(1:N);
relative_count = 100*history_count/full_count;

fprintf('\nThree-state FOS: alpha = [%.2f %.2f %.2f]\n',alpha);
fprintf('N = %d updates; full-history contributions = %d\n\n',N,full_count);
fprintf('   L        RMSE       Max ||error||_2     Lag contributions (%% full)\n');
fprintf('------------------------------------------------------------------\n');
for q=1:nL
    fprintf('%4d    %10.6f      %10.6f            %7.2f %%\n', ...
        L_values(q),rmse(q),max_error(q),relative_count(q));
end

%% 5) Figure 1: input and state trajectories
% The shared legend is placed outside the axes to avoid obscuring curves.
fig1 = figure('Name', 'FOS: complete vs truncated histories', ...
    'Color', 'w', 'Position', [100 100 1100 760]);
tiledlayout(4, 1, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = gobjects(4, 1);
ax(1) = nexttile;
stairs(k_input, u, 'k', 'LineWidth', 1.3);
grid on; box on;
ylabel('u(k)');
xlim([0 N]);
title('Applied Input');

L_plot = [2 10 40];
colors = lines(numel(L_plot));
for i = 1:nx
    ax(i+1) = nexttile;
    plot(k_state, x_full(i,:), 'k-', 'LineWidth', 1.7);
    hold on;
    for p = 1:numel(L_plot)
        q = find(L_values == L_plot(p), 1);
        plot(k_state, x_trunc{q}(i,:), '--', ...
            'Color', colors(p,:), 'LineWidth', 1.15);
    end
    grid on; box on;
    xlim([0 N]);
    ylabel(sprintf('x_%d(k)', i));
end
linkaxes(ax, 'x');
set(ax(1:3), 'XTickLabel', []);
xlabel(ax(4), 'Discrete-Time Index k');
lgd = legend(ax(2), 'Full history', 'L = 2', 'L = 10', 'L = 40', ...
    'Orientation', 'horizontal', 'NumColumns', 4, 'Box', 'off');
lgd.Layout.Tile = 'south';
exportgraphics(fig1, fullfile(outDir, '01_state_trajectories.pdf'), ...
    'ContentType', 'vector');

%% 6) Figure 2: approximation accuracy and retained contributions
fig2 = figure('Name', 'FOS: memory-accuracy trade-off', ...
    'Color', 'w', 'Position', [100 100 1100 420]);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
loglog(L_values, rmse, 'o-', 'LineWidth', 1.5, 'MarkerSize', 6);
grid on; box on;
xlabel('Memory Length L');
ylabel('Trajectory RMSE');
title('(a) Approximation Error');

nexttile;
semilogx(L_values, relative_count, 's-', 'LineWidth', 1.5, 'MarkerSize', 6);
grid on; box on;
xlabel('Memory Length L');
ylabel('Retained Contributions (% of Full)');
title('(b) Retained Historical Contributions');

exportgraphics(fig2, fullfile(outDir, '02_memory_fidelity.pdf'), ...
    'ContentType', 'vector');

%% 7) Figure 3: local truncation residual vs accumulated trajectory error
% Local residual uses the FULL trajectory in both the full and truncated
% one-step formulas. This differs from recursively simulating x_trunc.
q_check = find(L_values == L_check,1);
residual = zeros(nx,N+1);
for k = 0:N-1
    x_pred_from_full = A0*x_full(:,k+1)+B*u(k+1);
    for j = 1:min(k,L_check-1)
        x_pred_from_full = x_pred_from_full ...
            - psi(:,j+2).*x_full(:,k-j+1);
    end
    residual(:,k+2) = x_full(:,k+2)-x_pred_from_full;
end
local_norm = sqrt(sum(residual.^2,1));
trajectory_norm = sqrt(sum((x_full-x_trunc{q_check}).^2,1));

fig3 = figure('Name', 'FOS: local residual and accumulated error', ...
    'Color', 'w', 'Position', [100 100 1100 420]);
ax3 = axes('Parent', fig3);
plot(ax3, k_state, local_norm, 'LineWidth', 1.5);
hold(ax3, 'on');
plot(ax3, k_state, trajectory_norm, '--', 'LineWidth', 1.5);
grid(ax3, 'on'); box(ax3, 'on');
xlim(ax3, [0 N]);
xlabel(ax3, 'Discrete-Time Index k');
ylabel(ax3, 'Euclidean Norm');
title(ax3, sprintf('Local Residual and Trajectory Error (L = %d)', L_check));
legend(ax3, 'Local truncation residual', 'Trajectory discrepancy', ...
    'Location', 'southoutside', 'Orientation', 'horizontal', 'Box', 'off');
exportgraphics(fig3, fullfile(outDir, '03_local_accumulated_error.pdf'), ...
    'ContentType', 'vector');

%% 8) Verify the exact augmented LTI realization of the truncated model
% z(k) = [x(k); x(k-1); ...; x(k-L+1)] in R^(L*nx).
L = L_check;
F_L = zeros(L*nx,L*nx);
F_L(1:nx,1:nx) = A0;
for j=1:L-1
    cols = j*nx+(1:nx);
    F_L(1:nx,cols) = -diag(psi(:,j+2));
end
if L > 1
    F_L(nx+1:end,1:(L-1)*nx) = eye((L-1)*nx);
end
G_L = [B; zeros((L-1)*nx,1)];
C_L = [eye(nx), zeros(nx,(L-1)*nx)];

z = [x0; zeros((L-1)*nx,1)]; % Initial zero prehistory
x_aug = zeros(nx,N+1);
x_aug(:,1) = C_L*z;
for k=1:N
    z = F_L*z + G_L*u(k);
    x_aug(:,k+1) = C_L*z;
end

delta = x_aug-x_trunc{q_check};
max_lti_difference = max(abs(delta(:)));
fprintf('\nAugmented LTI vs truncated recurrence (L = %d): %.3e\n', ...
    L,max_lti_difference);
assert(max_lti_difference < 1e-10, ...
    'The augmented realization differs from the truncated recurrence.');

end

function x = simulate_fos(A0,B,psi,u,x0,L)
% Exact simulation of the truncated FOS recursion for the chosen L.
% When L >= N, every available historical term is retained.
N = numel(u);
nx = numel(x0);
x = zeros(nx,N+1);
x(:,1) = x0;

for k = 0:N-1
    next_state = A0*x(:,k+1) + B*u(k+1);
    % A_j = -D(alpha,j+1), j >= 1.
    for j = 1:min(k,L-1)
        next_state = next_state-psi(:,j+2).*x(:,k-j+1);
    end
    x(:,k+2) = next_state;
end
end
