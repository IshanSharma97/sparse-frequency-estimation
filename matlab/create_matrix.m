function A = create_matrix(P, N, f)
% CREATE_MATRIX  (P x N) dictionary of candidate complex exponentials.
%   The i-th column is [1, e^{j2*pi*f_i}, ..., e^{j2*pi*(P-1)*f_i}]^T.
%
%   P : number of samples (rows)
%   N : number of candidate frequencies (columns)
%   f : 1xN vector of candidate frequencies
    p = (0:P-1).';                       % (P x 1)
    A = exp(1j * 2 * pi * p * f);         % (P x N) via outer product
end
