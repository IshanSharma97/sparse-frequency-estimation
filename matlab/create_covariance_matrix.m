function R = create_covariance_matrix(x, M)
% CREATE_COVARIANCE_MATRIX  (M x M) forward spatial-smoothing covariance
%   built from a single snapshot vector x by sliding a length-M window.
    P = length(x);
    L = P - M + 1;                       % number of windows
    X = zeros(M, L);
    for i = 1:M
        X(i, :) = x(i:i + L - 1).';      % i-th row = i-th sample of each window
    end
    R = (X * X') / L;
end
