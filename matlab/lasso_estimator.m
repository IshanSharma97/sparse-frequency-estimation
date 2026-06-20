function est_support = lasso_estimator(x, A, k, lambda)
% LASSO_ESTIMATOR  L1 sparse-recovery support estimate.
%   Solves a real-valued LASSO on the stacked real/imaginary system and ranks
%   atoms by the magnitude of the recovered complex coefficient.
%
%       [Re(A) -Im(A); Im(A) Re(A)] * [Re(s); Im(s)] = [Re(x); Im(x)]
%
%   Uses MATLAB's built-in LASSO. NOTE: MATLAB's `lambda` is normalized
%   differently from scikit-learn's `alpha`; tune if porting results.
    if nargin < 4, lambda = 0.05; end
    N  = size(A, 2);
    Ar = real(A);  Ai = imag(A);
    A_real = [Ar, -Ai; Ai, Ar];
    x_real = [real(x); imag(x)];

    B = lasso(A_real, x_real, 'Lambda', lambda, 'Standardize', false);
    mag = hypot(B(1:N), B(N+1:end));     % |s_hat_i|
    [~, idx] = maxk(mag, k);
    est_support = sort(idx(:)).';
end
