function est_support = lmmse_estimator(x, A, k, sigma2, s_power)
% LMMSE_ESTIMATOR  Regularized linear MMSE support estimate.
%   s_hat = s_power * A^H (s_power*A A^H + sigma2*I)^{-1} x , ranked by |s_hat|.
%   For the square (N = P) DFT dictionary this reduces to the projection
%   ranking; more generally A*A^H = N*I for the uniform grid, so the linear
%   MMSE estimate is proportional to the matched filter.
    if nargin < 5, s_power = 2; end
    P = size(A, 1);
    G = s_power * (A * A') + sigma2 * eye(P);
    s_hat = s_power * (A' * (G \ x));
    [~, idx] = maxk(abs(s_hat), k);
    est_support = sort(idx(:)).';
end
