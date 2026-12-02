function out = capGradsNotrigPhasorGC(out, cap)
%CAPGRADSNOTRIGPHASORGC  Overflow-safe per-learnable gradient cap (version notrigPhasorGC).
%   out = capGradsNotrigPhasorGC(out, cap) rescales out{2..7} (dL/dW1, W2, U, Q, b1,
%   b2 of phaseAwareLSTMNotrigPhasorGC.backward) to L2 norm <= cap. The norm is
%   taken in double with norm(), which rescales internally, so it cannot
%   overflow. Direction is kept; gradients under the cap are untouched; a
%   gradient with Inf or NaN is set to zero. out{1} (dL/dX) and any state
%   derivatives after out{7} are not changed. cap = Inf does nothing.
%
%   Why: the phase projection's gradients reach ~1e25 at T = 500.
%   trainNetwork's GradientThreshold (l2norm, 1.25) squares them in single,
%   the norm overflows to Inf, threshold/Inf = 0 and every update to the layer
%   is zero, so the layer never trains (see CLAUDE.md, the gradient bug).
%
%   If the environment variable PLSTM_GRADLOG names a file, each call also appends
%   its six pre-cap norms there (W1 W2 U Q b1 b2).
%   capGradsNotrigPhasorGC('stats') returns the pre-cap norms seen so far
%   ([calls x 6], NaN where absent); capGradsNotrigPhasorGC('reset') clears them.
persistent normsSeen
if ischar(out) || isstring(out)
    if strcmp(out, 'reset'), normsSeen = []; end
    out = normsSeen;
    return
end
if ~isfinite(cap), return; end
row = nan(1, 6);
for k = 2:min(7, numel(out))
    g = out{k};
    if isempty(g), continue; end
    wasDl = isa(g, 'dlarray');
    if wasDl, v = extractdata(g); else, v = g; end
    n = norm(double(gather(v(:))));
    row(k-1) = n;
    if ~isfinite(n)
        v = zeros(size(v), 'like', v);
    elseif n > cap
        v = v * cast(cap / n, 'like', v);
    else
        continue
    end
    if wasDl, out{k} = dlarray(v); else, out{k} = v; end
end
if size(normsSeen, 1) < 20000, normsSeen(end+1, :) = row; end
logFile = getenv('PLSTM_GRADLOG');                % optional: one line per call, survives path changes
if ~isempty(logFile)
    fid = fopen(logFile, 'a'); fprintf(fid, '%.6g %.6g %.6g %.6g %.6g %.6g\n', row); fclose(fid);
end
end
