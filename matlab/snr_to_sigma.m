function sig = snr_to_sigma(snr_db, sig_power)
% SNR_TO_SIGMA  Noise std `sig` for a target per-source SNR (dB).
%   Each active coefficient has E|s_i|^2 = sig_power (default 2). The total
%   complex noise variance is sig^2, so SNR = 10*log10(sig_power / sig^2).
    if nargin < 2, sig_power = 2; end
    sig = sqrt(sig_power / 10.^(snr_db / 10));
end
