function est_support = projection_estimator(x, A, k)
% PROJECTION_ESTIMATOR  Matched-filter / periodogram support estimate.
%   Projects x onto every (equal-norm) dictionary atom and keeps the k
%   strongest responses.
    score = abs(A' * x);                 % |a_i^H x|
    [~, idx] = maxk(score, k);
    est_support = sort(idx(:)).';
end
