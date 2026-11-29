function report = checkNotrigFastGC(varargin)
%CHECKNOTRIGFASTGC  Validate named version notrigFastGC against the autodiff notrig original.
%
% Short test (a few minutes). Reads no data, writes nothing. From the repository root:
%   addpath('replication/versions');
%   report = checkNotrigFastGC();
%
% Compares phaseAwareLSTMNotrigFastGC (replication/variants/notrigFastGC) with the
% verbatim original phaseAwareLSTM_notrig (3 Nov 2025, replication/versions/
% originals/25_notrig, renamed to a temporary class so nothing is shadowed):
%   1. fwd/grad  same weights and input, double precision, CPU and (if present) GPU:
%                largest relative difference of Y, the four final states and every
%                learnable gradient (autodiff through the original, hand-written
%                backward in the fast one, cap off: GradCap = Inf)
%   2. fd        central finite differences of the ORIGINAL's loss for a few entries
%                of every learnable, against the fast layer's gradient
%   3. cap       with GradCap = 1.25 every learnable gradient has L2 norm <= 1.25 and
%                the same direction as the uncapped gradient
%   4. train     trainNetwork with the tuned CWL C2 phase-aware options
%                (GradientThreshold 1.25), T = 500, from identical initial weights:
%                how far the phase layer's learnables move with the cap off (the old
%                behaviour) and on (the fix), and the largest pre-cap gradient norm
%   5. speed     one forward+backward at H 30, B 161, T 500, single, GPU if present,
%                for the fast layer and for the autodiff original
p = inputParser;
addParameter(p, 'H', 30);
addParameter(p, 'B', 8);
addParameter(p, 'C', 2);
addParameter(p, 'Tcheck', [20 100]);
addParameter(p, 'fdPerParam', 4);
addParameter(p, 'trainT', 500);
addParameter(p, 'trainN', 322);
addParameter(p, 'trainEpochs', 2);
addParameter(p, 'speed', true);
addParameter(p, 'seed', 0);
parse(p, varargin{:}); o = p.Results;

verDir  = fileparts(mfilename('fullpath'));
repDir  = fileparts(verDir);
rootDir = fileparts(repDir);
oldPath = path; restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
addpath(genpath(fullfile(rootDir, 'utils')));
addpath(fullfile(repDir, 'variants', 'notrigFastGC'), '-begin');
tmpRoot = tempname; mkdir(tmpRoot);
cleanTmp = onCleanup(@() rmdir(tmpRoot, 's')); %#ok<NASGU>
origFile = fullfile(verDir, 'originals', '25_notrig', 'phaseAwareLSTM_notrig.m');
if ~isfile(origFile)
    d = dir(fullfile(verDir, 'originals', '*notrig*', 'phaseAwareLSTM_notrig.m'));
    d = d(~contains({d.folder}, 'Oct25'));
    origFile = fullfile(d(1).folder, d(1).name);
end
origCtor = loadOriginal(origFile, tmpRoot);
fastCtor = @phaseAwareLSTMNotrigFastGC;
report = struct();
report.original = origFile;

% ---- 1. forward and gradients, cap off ------------------------------------
envs = {'cpu'};
if canUseGPU, envs{end+1} = 'gpu'; end
fprintf('\n1. forward and gradients vs the autodiff original (double, cap off)\n');
fprintf('%-5s %5s %10s %10s %10s   %s\n', 'env', 'T', 'Y', 'states', 'grad', 'worst learnable');
rows = {};
for e = envs
    for T = o.Tcheck
        [netO, netF, X, w] = pair(origCtor, fastCtor, o, T, Inf, e{1});
        [yo, so, go] = dlfeval(@lossAndGrads, netO, X, w);
        [yf, sf, gf] = dlfeval(@lossAndGrads, netF, X, w);
        dS = 0;
        for k = 1:height(so), dS = max(dS, rel(so.Value{k}, sf.Value{k})); end
        [dG, worst] = gradDiff(go, gf);
        fprintf('%-5s %5d %10.2e %10.2e %10.2e   %s\n', e{1}, T, rel(yo, yf), dS, dG, worst);
        rows(end+1, :) = {e{1}, T, rel(yo, yf), dS, dG}; %#ok<AGROW>
    end
end
report.fwdGrad = cell2table(rows, 'VariableNames', {'env', 'T', 'Y', 'states', 'grad'});

% ---- 2. finite differences of the original's loss --------------------------
fprintf('\n2. finite differences of the original''s loss vs the fast gradient (double, CPU, T %d)\n', o.Tcheck(1));
[netO, netF, X, w] = pair(origCtor, fastCtor, o, o.Tcheck(1), Inf, 'cpu');
[~, ~, gf] = dlfeval(@lossAndGrads, netF, X, w);
rng(o.seed + 7, 'twister');
fd = struct('param', {}, 'maxRel', {});
for k = 1:height(netO.Learnables)
    name = netO.Learnables.Parameter{k};
    v0 = extractdata(netO.Learnables.Value{k});
    g  = extractdata(gf.Value{strcmp(gf.Parameter, name)});
    idx = randperm(numel(v0), min(o.fdPerParam, numel(v0)));
    errs = zeros(size(idx));
    for i = 1:numel(idx)
        hstep = 1e-6 * max(1, abs(v0(idx(i))));
        Lp = lossAt(netO, k, v0, idx(i), +hstep, X, w);
        Lm = lossAt(netO, k, v0, idx(i), -hstep, X, w);
        num = (Lp - Lm) / (2*hstep);
        errs(i) = abs(num - g(idx(i))) / max([abs(num), abs(g(idx(i))), 1e-8]);
    end
    fd(end+1) = struct('param', name, 'maxRel', max(errs)); %#ok<AGROW>
    fprintf('   %-4s max rel err %.2e (%d entries)\n', name, max(errs), numel(idx));
end
report.fd = struct2table(fd);

% ---- 3. the cap -------------------------------------------------------------
fprintf('\n3. GradCap 1.25: norms and direction (double, CPU, T %d)\n', o.Tcheck(end));
[~, netF, X, w] = pair(origCtor, fastCtor, o, o.Tcheck(end), Inf, 'cpu');
w = w * 1e6;                                   % make every gradient larger than the cap
[~, ~, gOff] = dlfeval(@lossAndGrads, netF, X, w);
netC = setCap(netF, 1.25);
[~, ~, gOn] = dlfeval(@lossAndGrads, netC, X, w);
capRows = {};
for k = 1:height(gOn)
    a = double(extractdata(gOff.Value{k})); b = double(extractdata(gOn.Value{k}));
    na = norm(a(:)); nb = norm(b(:));
    cosAB = (a(:)' * b(:)) / max(na * nb, realmin);
    if na == 0, cosAB = 1; end
    capRows(end+1, :) = {gOn.Parameter{k}, na, nb, cosAB}; %#ok<AGROW>
    fprintf('   %-4s norm %.3e -> %.4f, cosine %.6f\n', gOn.Parameter{k}, na, nb, cosAB);
end
report.cap = cell2table(capRows, 'VariableNames', {'param', 'normOff', 'normOn', 'cosine'});

% ---- 4. does the phase layer train? ----------------------------------------
fprintf('\n4. trainNetwork, tuned phase-aware options, T %d: movement of the phase layer\n', o.trainT);
report.train = trainCheck(fastCtor, o);

% ---- 5. speed ----------------------------------------------------------------
if o.speed
    fprintf('\n5. one forward+backward, H %d, B 161, T 500, single, %s\n', o.H, ternary(canUseGPU, 'GPU', 'CPU'));
    report.secFast = timeIt(fastCtor, o);
    fprintf('   notrigFastGC          %.3f s\n', report.secFast);
    report.secOrig = timeIt(origCtor, o);
    fprintf('   original (autodiff)   %.3f s  (%.0fx)\n', report.secOrig, report.secOrig / report.secFast);
end
fprintf('\nExpected: Y, states and grad below about 1e-6; fd below about 1e-5; capped norms 1.25 with\n');
fprintf('cosine 1; with the cap off the phase layer barely moves, with it on it moves.\n\n');
end

% =============================================================================
function [netO, netF, X, w] = pair(origCtor, fastCtor, o, T, cap, env)
rng(o.seed, 'twister');
netO = dlnetwork([sequenceInputLayer(o.C, 'MinLength', T, 'Name', 'input'); ...
                  origCtor(o.H, 'Name', 'phaseLSTM', 'OutputMode', 'sequence')]);
netF = dlnetwork([sequenceInputLayer(o.C, 'MinLength', T, 'Name', 'input'); ...
                  fastCtor(o.H, 'Name', 'phaseLSTM', 'OutputMode', 'sequence', 'GradCap', cap)]);
netO = dlupdate(@(x) double(gather(x)), netO);
netF = copyLearnables(netO, netF);
X = randn(o.C, o.B, T);
w = reshape(sin(1:o.H*o.B*T), o.H, o.B, T);
if strcmp(env, 'gpu')
    netO = dlupdate(@gpuArray, netO); netF = dlupdate(@gpuArray, netF);
    X = gpuArray(X); w = gpuArray(w);
end
end

function net = setCap(net, cap)
L = net.Layers;
i = find(strcmp({L.Name}, 'phaseLSTM'));
lay = L(i); lay.GradCap = cap;
net = replaceLayer(net, 'phaseLSTM', lay);
net = initialize(net);                         % keeps the existing learnables
end

function ctor = loadOriginal(file, tmpRoot)
src = fileread(file);
cls = regexp(src, 'classdef\s+(\w+)', 'tokens', 'once'); cls = cls{1};
new = 'orig_notrig_check';
src = regexprep(src, ['\<' cls '\>'], new);
d = fullfile(tmpRoot, 'orig'); mkdir(d);
fid = fopen(fullfile(d, [new '.m']), 'w'); fwrite(fid, src); fclose(fid);
addpath(d); rehash;
ctor = str2func(new);
end

function netF = copyLearnables(netO, netF)
L = netF.Learnables;
for k = 1:height(L)
    j = find(strcmp(netO.Learnables.Parameter, L.Parameter{k}));
    L.Value{k} = netO.Learnables.Value{j};
end
netF.Learnables = L;
netF = dlupdate(@(x) double(gather(x)), netF);
end

function [Y, S, gL] = lossAndGrads(net, Xraw, w)
X = dlarray(Xraw, 'CBT');
[Y, S] = forward(net, X, 'Acceleration', 'none');
Y = stripdims(Y);
loss = sum(Y .* w, 'all');
gL = dlgradient(loss, net.Learnables);
Y = extractdata(Y);
end

function L = lossAt(net, k, v0, i, step, X, w)
v = v0; v(i) = v(i) + step;
net.Learnables.Value{k} = dlarray(v);
Y = predict(net, dlarray(X, 'CBT'), 'Acceleration', 'none');
L = double(sum(extractdata(stripdims(Y)) .* w, 'all'));
end

function [d, worst] = gradDiff(go, gf)
d = 0; worst = '';
for k = 1:height(go)
    b = gf.Value{strcmp(gf.Parameter, go.Parameter{k})};
    r = rel(go.Value{k}, b);
    if r > d, d = r; worst = go.Parameter{k}; end
end
end

function d = rel(a, b)
a = double(gather(extractdata(dlarray(a)))); b = double(gather(extractdata(dlarray(b))));
d = max(abs(a(:) - b(:))) / max(max(abs(a(:))), realmin);
end

function out = trainCheck(fastCtor, o)
% Synthetic two-class task where the class is a phase shift between the two
% channels (so the phase path carries the signal), T = trainT, z-scored.
rng(o.seed + 11, 'twister');
N = o.trainN; T = o.trainT;
t = (1:T) / 250;
Ys = categorical(randi(2, N, 1));
Xs = cell(N, 1);
for n = 1:N
    f = 6 + 6*rand; ph = pi/2 * (double(Ys(n)) - 1) + 0.3*randn;
    x = [sin(2*pi*f*t); sin(2*pi*f*t + ph)] + 0.5*randn(2, T);
    Xs{n} = single((x - mean(x, 2)) ./ std(x, 0, 2));
end
opts = get_trainingOptions_CWL_C2_PhaseAware();
opts.MaxEpochs = o.trainEpochs; opts.Plots = 'none'; opts.Verbose = false;
opts.Shuffle = 'never'; opts.OutputNetwork = 'last-iteration';
opts.ExecutionEnvironment = ternary(canUseGPU, 'gpu', 'cpu');
rng(o.seed + 12, 'twister');
init = fastCtor(o.H, 'Name', 'phaseLSTM', 'OutputMode', 'sequence');
init = initialize(init, networkDataLayout([o.C NaN NaN], 'CBT'));
caps = [Inf 1.25];
out = struct('cap', {}, 'relMove', {}, 'maxPreCapNorm', {}, 'trainAcc', {});
for cap = caps
    lay = init; lay.GradCap = cap;
    layers = [sequenceInputLayer(o.C, 'Name', 'input'); lay; ...
              lstmLayer(16, 'OutputMode', 'last', 'Name', 'lstm'); fullyConnectedLayer(2, 'Name', 'fc'); ...
              softmaxLayer('Name', 'sm'); classificationLayer('Name', 'out')];
    capGradsNotrigGC('reset');
    rng(o.seed + 13, 'twister');
    net = trainNetwork(Xs, Ys, layers, opts);
    norms = capGradsNotrigGC('stats');
    tl = net.Layers(strcmp({net.Layers.Name}, 'phaseLSTM'));
    mv = struct();
    for nm = {'W1', 'W2', 'U', 'Q', 'b1', 'b2'}
        a = double(gather(init.(nm{1}))); b = double(gather(tl.(nm{1})));
        if isa(a, 'dlarray'), a = extractdata(a); end
        if isa(b, 'dlarray'), b = extractdata(b); end
        mv.(nm{1}) = norm(b(:) - a(:)) / max(norm(a(:)), realmin);
    end
    acc = mean(classify(net, Xs) == Ys) * 100;
    if isempty(norms), mx = NaN; else, mx = max(norms(:)); end
    out(end+1) = struct('cap', cap, 'relMove', mv, 'maxPreCapNorm', mx, 'trainAcc', acc); %#ok<AGROW>
    fprintf('   GradCap %-5g  relative change W1 %.2e W2 %.2e U %.2e Q %.2e b1 %.2e b2 %.2e | largest grad norm %.2e | train acc %.1f%%\n', ...
        cap, mv.W1, mv.W2, mv.U, mv.Q, mv.b1, mv.b2, mx, acc);
end
end

function s = timeIt(ctor, o)
rng(1, 'twister');
args = {'Name', 'phaseLSTM', 'OutputMode', 'sequence'};
net = dlnetwork([sequenceInputLayer(o.C, 'MinLength', 500, 'Name', 'input'); ctor(o.H, args{:})]);
X = single(randn(o.C, 161, 500));
w = single(reshape(sin(1:o.H*161*500), o.H, 161, 500));
if canUseGPU, net = dlupdate(@gpuArray, net); X = gpuArray(X); w = gpuArray(w); end
ts = zeros(1, 3);
for i = 1:3
    tic; dlfeval(@lossAndGrads, net, X, w);
    if canUseGPU, wait(gpuDevice); end
    ts(i) = toc;
end
s = median(ts(2:end));
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
