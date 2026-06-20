function [s, support] = create_sparse_complex_array(N, k)
% CREATE_SPARSE_COMPLEX_ARRAY  k-sparse (N x 1) complex-Gaussian vector.
%   Returns the vector s and the sorted indices of its k non-zero entries.
    if k > N
        error('k cannot be greater than N.');
    end
    s = zeros(N, 1);
    support = sort(randperm(N, k));
    s(support) = randn(k, 1) + 1j * randn(k, 1);   % unit var per component
end
