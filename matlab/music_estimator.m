function [est_support, Pmusic] = music_estimator(x, M, f, k)
% MUSIC_ESTIMATOR  MUltiple SIgnal Classification support estimate.
%   Builds the (M x M) covariance, separates the (M-k)-dim noise subspace,
%   evaluates the pseudo-spectrum over the candidate grid f, and returns the
%   k strongest peaks.
    R = create_covariance_matrix(x, M);
    [V, D] = eig(R);
    [~, order] = sort(real(diag(D)), 'ascend');   % ascending eigenvalues
    V = V(:, order);
    Vn = V(:, 1:M - k);                            % noise subspace

    m  = (0:M-1).';
    Am = exp(1j * 2 * pi * m * f);                 % (M x N) steering vectors
    proj = Vn' * Am;                               % (M-k x N)
    Pmusic = 1 ./ sum(abs(proj).^2, 1);            % 1 x N pseudo-spectrum

    [~, idx] = maxk(Pmusic, k);
    est_support = sort(idx(:)).';
end
