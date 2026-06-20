function run_monte_carlo(n_trials, lambda)
% RUN_MONTE_CARLO  Detection-performance study for the four estimators.
%   Reproduces the comparison table (Projection / LMMSE / LASSO / MUSIC) over
%   an SNR sweep for the critically-sampled (N=P) and overcomplete (N>P) cases.
%
%   Usage:
%       run_monte_carlo            % 1000 trials, lambda = 0.05
%       run_monte_carlo(2000, 0.05)
%
% Reconstruction of the ECEN 601 final-project simulation from the original
% problem specification. Metric = average fraction of the k true frequencies
% missed (lower is better).

    if nargin < 1, n_trials = 1000; end
    if nargin < 2, lambda   = 0.05; end

    snr_grid = -4:2:8;
    configs = struct( ...
        'N', {32, 48}, 'P', {32, 32}, 'M', {16, 16}, 'k', {4, 4});

    for c = configs
        f = linspace(-0.5, 0.5 - 1/c.N, c.N);
        A = create_matrix(c.P, c.N, f);
        err = zeros(numel(snr_grid), 4);   % cols: Proj, LMMSE, LASSO, MUSIC

        for si = 1:numel(snr_grid)
            sig    = snr_to_sigma(snr_grid(si));
            sigma2 = sig^2;
            acc = zeros(1, 4);
            for t = 1:n_trials
                [s, support] = create_sparse_complex_array(c.N, c.k);
                x = A * s + create_z(c.P, sig);

                acc(1) = acc(1) + miss(support, projection_estimator(x, A, c.k), c.k);
                acc(2) = acc(2) + miss(support, lmmse_estimator(x, A, c.k, sigma2), c.k);
                acc(3) = acc(3) + miss(support, lasso_estimator(x, A, c.k, lambda), c.k);
                acc(4) = acc(4) + miss(support, music_estimator(x, c.M, f, c.k), c.k);
            end
            err(si, :) = acc / n_trials;
        end

        fprintf('\nN=%d, P=%d, M=%d, k=%d  (%d trials)\n', c.N, c.P, c.M, c.k, n_trials);
        fprintf('%8s %12s %12s %12s %12s\n', 'SNR_dB', 'Projection', 'LMMSE', 'LASSO', 'MUSIC');
        for si = 1:numel(snr_grid)
            fprintf('%8d %12.5f %12.5f %12.5f %12.5f\n', snr_grid(si), err(si, :));
        end
    end
end

function e = miss(support, est_support, k)
% Fraction of the k true frequencies not recovered.
    e = numel(setdiff(support, est_support)) / k;
end
