function halfAngGCProbe()
% halfAngFastGC: did the phase layer train? Reads the saved fold nets (trains nothing).
% Init is exact: b1 = unit forget with row 2H zeroed (the original's quirk), b2 = pi/4 on rows
% H+1:2H and 0 elsewhere, U and Q have orthonormal columns. Rows 3H+1:4H of W2, Q, b2 are
% unused (zero gradient), so they must stay at init: a control.
addpath(fullfile(pwd,'replication','variants','halfAngFastGC'));
d = fullfile('cvalresults','cwl','DeepRNN','folds','cwl_N2_target-domain_DeepRNN_phase-lstm__halfAngFastGC');
f = dir(fullfile(d, 'fold*.mat'));
for i = 1:numel(f)
    S = load(fullfile(d, f(i).name));
    L = findPhase(S);
    if isempty(L)
        fprintf('[probe] %s: no phaseLSTM layer found (vars: %s)\n', f(i).name, strjoin(fieldnames(S), ', '));
        continue
    end
    H = L.NumHiddenUnits;
    b1 = g(L.b1); b2 = g(L.b2); Q = g(L.Q); U = g(L.U); W2 = g(L.W2);
    fprintf('[probe] %s: class %s, H %d, b1 %s, b2 %s, U %s, Q %s, W2 %s\n', f(i).name, class(L), H, ...
        mat2str(size(b1)), mat2str(size(b2)), mat2str(size(U)), mat2str(size(Q)), mat2str(size(W2)));
    b1 = b1(:); b2 = b2(:);
    bi = zeros(numel(b1), 1); bi(H+1:2*H-1) = 1;          % b1 init
    bi2 = zeros(numel(b2), 1); bi2(H+1:2*H) = pi/4;       % b2 init
    used = 1:3*H; unused = 3*H+1:numel(b2);
    fprintf('[probe] %s: |b1 - init| %.4g, |b2(used) - init| %.4g, |b2(unused) - init| %.4g (control, expect 0)\n', ...
        f(i).name, norm(b1 - bi), norm(b2(used) - bi2(used)), norm(b2(unused) - bi2(unused)));
    fprintf('[probe] %s: orthogonality drift |UtU - I| %.4g, |QtQ - I| %.4g\n', ...
        f(i).name, norm(U.'*U - eye(size(U,2)), 'fro'), norm(Q.'*Q - eye(size(Q,2)), 'fro'));
end
end

function v = g(v)
if isa(v, 'dlarray'), v = extractdata(v); end
v = double(gather(v));
end

function L = findPhase(S)
L = [];
for fn = fieldnames(S)'
    v = S.(fn{1});
    if isstruct(v)
        L = findPhase(v);
        if ~isempty(L), return; end
        continue
    end
    try, lay = v.Layers; catch, continue; end
    k = find(strcmp({lay.Name}, 'phaseLSTM'), 1);
    if ~isempty(k) && ~isempty(lay(k).W1)       % a trained net, not the untrained layer definition
        L = lay(k); fprintf('[probe] using %s (%s)\n', fn{1}, class(v)); return
    end
end
end
