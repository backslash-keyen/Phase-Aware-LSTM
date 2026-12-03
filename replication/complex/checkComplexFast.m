function checkComplexFast(dataFile)
%checkComplexFast  Parity of complexLSTMFast (complexBaseFast) against complexLSTM (complexBase).
%   Same seed -> same init; then Y, final states and the gradients of
%   L = sum(w.*Y) w.r.t. X, W1, W2, U, Q, b1, b2, on real
%   fold-1 target trials (F3-F7, 2 x 500), CPU and GPU. Then the time of one
%   forward + backward at mini-batch 234 on the GPU for both. Errors if parity fails.
if nargin < 1 || isempty(dataFile)
    dataFile = 'F:\Phase-Aware-LSTM-cwl-runs\_dr_ours\datasets\folds\CWL\NEC21_C2\targetdomain2\target_fold1.mat';
end
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'variants', 'complex', 'common'));
addpath(fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'utils', 'modelstuff', 'helpers'));   % initializeGlorot etc.
X = loadTrials(dataFile);                         % [2 B T] single
fprintf('data %s: %s\n', dataFile, mat2str(size(X)));
H = 61;
envs = {'cpu'}; if canUseGPU, envs{end+1} = 'gpu'; end
ok = true;
for e = 1:numel(envs)
    B = 32; if strcmp(envs{e}, 'gpu'), B = 234; end
    Xb = X(:, 1:B, :);
    rng(7, 'threefry'); netO = dlnetwork([sequenceInputLayer(2, 'Name', 'in'); complexLSTM(H, 'Name', 'p', 'OutputMode', 'sequence')]);
    rng(7, 'threefry'); netF = dlnetwork([sequenceInputLayer(2, 'Name', 'in'); complexLSTMFast(H, 'Name', 'p', 'OutputMode', 'sequence')]);
    for q = 1:height(netO.Learnables)
        assert(isequal(extractdata(gather(netO.Learnables.Value{q})), extractdata(gather(netF.Learnables.Value{q}))), 'init differs: %s', netO.Learnables.Parameter{q});
    end
    rng(1, 'twister'); w = randn(H, B, size(Xb, 3), 'single'); v = randn(H, B, 'single'); u = randn(H, B, 'single');
    Xd = dlarray(Xb, 'CBT');
    if strcmp(envs{e}, 'cpu')
        netO = dlupdate(@gather, netO); netF = dlupdate(@gather, netF);
    else
        netO = dlupdate(@gpuArray, netO); netF = dlupdate(@gpuArray, netF);
        Xd = gpuArray(Xd); w = gpuArray(w); v = gpuArray(v); u = gpuArray(u);
    end
    [yO, gO] = dlfeval(@lossGrads, netO, Xd, w, v, u);
    [yF, gF] = dlfeval(@lossGrads, netF, Xd, w, v, u);
    fprintf('\n[%s] B = %d, T = %d\n', envs{e}, B, size(Xb, 3));
    ok = report('Y', yO{1}, yF{1}) && ok;
    ok = report('dX', gO{end}, gF{end}) && ok;
    for q = 1:height(netO.Learnables)
        ok = report(['d' netO.Learnables.Parameter{q}], gO{q}, gF{q}) && ok;
    end
    if strcmp(envs{e}, 'gpu')
        tO = timeIt(netO, Xd, w, v, u); tF = timeIt(netF, Xd, w, v, u);
        fprintf('[gpu] forward+backward, B = 234: complexLSTM %.3f s, complexLSTMFast %.3f s (x%.1f)\n', tO, tF, tO / tF);
    end
end
if ~ok, error('checkComplexFast:parity', 'complexLSTMFast does not match complexLSTM.'); end
fprintf('\nPARITY OK\n');
end

function [ys, gs] = lossGrads(net, X, w, v, u)
Y = forward(net, X);
L = sum(stripdims(Y) .* w, 'all');   % trainNetwork never puts the states in the loss
gs = dlgradient(L, [net.Learnables.Value; {X}]);
gs = cellfun(@(g) double(gather(extractdata(g))), gs, 'UniformOutput', false);
ys = {double(gather(extractdata(stripdims(Y))))};
end

function ok = report(name, a, b)
r = max(abs(a(:) - b(:))) / max(max(abs(a(:))), 1e-12);
ok = r < 1e-3 || (max(abs(a(:))) == 0 && max(abs(b(:))) == 0);
fprintf('  %-6s rel max err %.2e  (max |ref| %.3g)  %s\n', name, r, max(abs(a(:))), ternary(ok, 'ok', 'FAIL'));
end

function t = timeIt(net, X, w, v, u)
dlfeval(@lossGrads, net, X, w, v, u); wait(gpuDevice);
tic; dlfeval(@lossGrads, net, X, w, v, u); wait(gpuDevice); t = toc;
end

function X = loadTrials(f)
S = load(f);
fn = fieldnames(S);
X = [];
for i = 1:numel(fn)
    x = S.(fn{i});
    if isstruct(x)
        sub = fieldnames(x);
        for j = 1:numel(sub), X = pick(x.(sub{j})); if ~isempty(X), return, end, end
    else
        X = pick(x); if ~isempty(X), return, end
    end
end
error('checkComplexFast:data', 'No 2-channel trials found in %s (fields: %s).', f, strjoin(fn, ', '));
end

function X = pick(x)
X = [];
if iscell(x) && ~isempty(x) && isnumeric(x{1}) && size(x{1}, 1) == 2
    X = single(cat(3, x{:}));                 % [2 T N]
    X = permute(X, [1 3 2]);                  % [2 N T]
elseif isnumeric(x) && ndims(x) == 3 && size(x, 1) == 2
    X = single(x);
    if size(x, 2) == 500 || size(x, 2) < size(x, 3), X = permute(X, [1 3 2]); end   % [2 T N] -> [2 N T]
elseif isnumeric(x) && ndims(x) >= 3 && any(size(x) == 2)
    d = find(size(x) == 2, 1); o = setdiff(1:ndims(x), d);
    X = single(permute(x, [d o]));
    X = reshape(X, 2, [], size(X, ndims(X)));
    if size(X, 3) < size(X, 2), X = permute(X, [1 3 2]); end
end
if ~isempty(X) && size(X, 2) < 234, X = []; end
end

function c = ternary(t, a, b)
if t, c = a; else, c = b; end
end
