function z = create_z(P, sig)
% CREATE_Z  Circularly-symmetric complex Gaussian noise (P x 1).
%   Each of the real and imaginary parts has standard deviation sig/sqrt(2),
%   so the total per-sample complex variance is sig^2.
    z = (sig / sqrt(2)) * (randn(P, 1) + 1j * randn(P, 1));
end
