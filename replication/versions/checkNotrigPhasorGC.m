function report = checkNotrigPhasorGC(varargin)
%CHECKNOTRIGPHASORGC  Validate named version notrigPhasorGC (unit-phasor feedback) before any run.
%
% Short test (a few minutes). Reads no data, writes nothing. From the repository root:
%   addpath('replication/versions');
%   report = checkNotrigPhasorGC();
%
% Compares phaseAwareLSTMNotrigPhasorGC (replication/variants/notrigPhasorGC) with
% notrigPhasorRef, an autodiff reference of the same model written from the formulas:
%   1. fwd/grad  same weights and input, double, CPU and (if present) GPU: largest relative
%                difference of Y, the four final states and every learnable gradient
%                (cap off), for a loss on Y (training never puts the final states in the loss)
%   2. fd        central finite differences of the reference's loss for a few entries of
%                every learnable, against the fast layer's gradient
%   3. cap       GradCap 1.25: every gradient norm <= 1.25, direction kept
%   4. gradsize  one forward+backward at H 30, B 161, T 500 on the synthetic phase task,
%                single, from the initial weights, cap off: pre-cap norm of every learnable
%                gradient, for each PhasorEps in 'epsList' and for notrigFastGC if present
%   5. speed     one forward+backward at H 30, B 161, T 500, single, GPU if present
% The learnability test (synthetic task, 60 epochs) is diagPhasorTrain.
p = inputParser;
addParameter(p, 'H', 30);
addParameter(p, 'B', 8);
addParameter(p, 'C', 2);
addParameter(p, 'Tcheck', [20 100]);
addParameter(p, 'fdPerParam', 4);
addParameter(p, 'eps', 0.3);
addParameter(p, 'epsList', [1e-2 0.1 0.3 1 3]);
addParameter(p, 'speed', true);
addParameter(p, 'seed', 0);
parse(p, varargin{:}); o = p.Results;

verDir  = fileparts(mfilename('fullpath'));
repDir  = fileparts(verDir);
rootDir = fileparts(repDir);
oldPath = path; restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
addpath(genpath(fullfile(rootDir, 'utils')));
addpath(fullfile(repDir, 'variants', 'notrigPhasorGC'), '-begin');
addpath(verDir);
nfDir = fullfile(repDir, 'variants', 'notrigFastGC');
hasNF = isfolder(nfDir);
if hasNF, addpath(nfDir, '-end'); end
refCtor  = @notrigPhasorRef;
fastCtor = @phaseAwareLSTMNotrigPhasorGC;
report = struct();

% ---- 1. forward and gradients, cap off ------------------------------------
envs = {'cpu'};
if canUseGPU, envs{end+1} = 'gpu'; end
fprintf('\n1. forward and gradients vs the autodiff reference (double, cap off, PhasorEps %g)\n', o.eps);
fprintf('%-5s %5s %6s %10s %10s %10s   %s\n', 'env', 'T', 'loss', 'Y', 'states', 'grad', 'worst learnable');
rows = {};
for e = envs
    for T = o.Tcheck
        for useStates = false   % state outputs are never in a training loss; the layer does not declare state derivatives
            [netR, netF, X, w, ws] = pair(refCtor, fastCtor, o, T, Inf, e{1});
            [yr, sr, gr] = dlfeval(@lossAndGrads, netR, X, w, ws, useStates);
            [yf, sf, gf] = dlfeval(@lossAndGrads, netF, X, w, ws, useStates);
            dS = 0;
            for k = 1:height(sr), dS = max(dS, rel(sr.Value{k}, sf.Value{k})); end
            [dG, worst] = gradDiff(gr, gf);
            lossName = ternary(useStates, 'Y+S', 'Y');
            fprintf('%-5s %5d %6s %10.2e %10.2e %10.2e   %s\n', e{1}, T, lossName, rel(yr, yf), dS, dG, worst);
            rows(end+1, :) = {e{1}, T, lossName, rel(yr, yf), dS, dG}; %#ok<AGROW>
        end
    end
end
report.fwdGrad = cell2table(rows, 'VariableNames', {'env', 'T', 'loss', 'Y', 'states', 'grad'});

% ---- 2. finite differences of the reference's loss -------------------------
fprintf('\n2. finite differences of the reference''s loss vs the fast gradient (double, CPU, T %d)\n', o.Tcheck(1));
[netR, netF, X, w, ws] = pair(refCtor, fastCtor, o, o.Tcheck(1), Inf, 'cpu');
[~, ~, gf] = dlfeval(@lossAndGrads, netF, X, w, ws, false);
rng(o.seed + 7, 'twister');
fd = struct('param', {}, 'maxRel', {});
for k = 1:height(netR.Learnables)
    name = netR.Learnables.Parameter{k};
    v0 = extractdata(netR.Learnables.Value{k});
    g  = extractdata(gf.Value{strcmp(gf.Parameter, name)});
    used = find(g ~= 0);                          % unused rows have zero gradient by construction
    idx = used(randperm(numel(used), min(o.fdPerParam, numel(used))));
    errs = zeros(size(idx));
    for i = 1:numel(idx)
        hstep = 1e-6 * max(1, abs(v0(idx(i))));
        Lp = lossAt(netR, k, v0, idx(i), +hstep, X, w);
        Lm = lossAt(netR, k, v0, idx(i), -hstep, X, w);
        num = (Lp - Lm) / (2*hstep);
        errs(i) = abs(num - g(idx(i))) / max([abs(num), abs(g(idx(i))), 1e-8]);
    end
    fd(end+1) = struct('param', name, 'maxRel', max([errs(:); 0])); %#ok<AGROW>
    fprintf('   %-4s max rel err %.2e (%d entries)\n', name, max([errs(:); 0]), numel(idx));
end
report.fd = struct2table(fd);

% ---- 3. the cap -------------------------------------------------------------
fprintf('\n3. GradCap 1.25: norms and direction (double, CPU, T %d)\n', o.Tcheck(end));
[~, netF, X, w, ws] = pair(refCtor, fastCtor, o, o.Tcheck(end), Inf, 'cpu');
w = w * 1e6;
[~, ~, gOff] = dlfeval(@lossAndGrads, netF, X, w, ws, false);
netC = setProp(netF, 'GradCap', 1.25);
[~, ~, gOn] = dlfeval(@lossAndGrads, netC, X, w, ws, false);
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

% ---- 4. gradient size at T 500 ---------------------------------------------
fprintf('\n4. pre-cap gradient norms, synthetic phase task, H %d, B 161, T 500, single, initial weights\n', o.H);
[Xs, Ys] = synthTask(o);
gsRows = {};
cands = num2cell(o.epsList);
if hasNF, cands{end+1} = 'nfgc'; end
for i = 1:numel(cands)
    rng(o.seed + 12, 'twister');
    if ischar(cands{i})
        lay = phaseAwareLSTMNotrigFastGC(o.H, 'Name', 'phaseLSTM', 'GradCap', Inf); lbl = 'notrigFastGC';
    else
        lay = fastCtor(o.H, 'Name', 'phaseLSTM', 'GradCap', Inf, 'PhasorEps', cands{i});
        lbl = sprintf('PhasorEps %g', cands{i});
    end
    nrm = gradSize(lay, Xs, Ys, o);
    gsRows(end+1, :) = {lbl, nrm, max(nrm)}; %#ok<AGROW>
    fprintf('   %-16s W1 %.2e W2 %.2e U %.2e Q %.2e b1 %.2e b2 %.2e | max %.2e\n', lbl, nrm, max(nrm));
end
report.gradSize = cell2table(gsRows, 'VariableNames', {'layer', 'norms', 'maxNorm'});

% ---- 5. speed ----------------------------------------------------------------
if o.speed
    fprintf('\n5. one forward+backward, H %d, B 161, T 500, single, %s\n', o.H, ternary(canUseGPU, 'GPU', 'CPU'));
    report.secFast = timeIt(fastCtor, o);
    fprintf('   notrigPhasorGC        %.3f s\n', report.secFast);
    report.secRef = timeIt(refCtor, o);
    fprintf('   reference (autodiff)  %.3f s  (%.0fx)\n', report.secRef, report.secRef / report.secFast);
end
fprintf('\nExpected: Y, states and grad below about 1e-6; fd below about 1e-5; capped norms 1.25 with cosine 1.\n\n');
end

% =============================================================================
function [netR, netF, X, w, ws] = pair(refCtor, fastCtor, o, T, cap, env)
rng(o.seed, 'twister');
args = {'Name', 'phaseLSTM', 'OutputMode', 'sequence', 'PhasorEps', o.eps};
netR = dlnetwork([sequenceInputLayer(o.C, 'MinLength', T, 'Name', 'input'); refCtor(o.H, args{:})]);
netF = dlnetwork([sequenceInputLayer(o.C, 'MinLength', T, 'Name', 'input'); fastCtor(o.H, args{:}, 'GradCap', cap)]);
netR = dlupdate(@(x) double(gather(x)), netR);
netF = copyLearnables(netR, netF);
X = randn(o.C, o.B, T);
w = reshape(sin(1:o.H*o.B*T), o.H, o.B, T);
ws = reshape(cos(1:4*o.H*o.B), o.H, o.B, 4);
if strcmp(env, 'gpu')
    netR = dlupdate(@gpuArray, netR); netF = dlupdate(@gpuArray, netF);
    X = gpuArray(X); w = gpuArray(w); ws = gpuArray(ws);
end
end

function net = setProp(net, prop, val)
L = net.Layers;
i = find(strcmp({L.Name}, 'phaseLSTM'));
lay = L(i); lay.(prop) = val;
net = replaceLayer(net, 'phaseLSTM', lay);
net = initialize(net);
end

function netF = copyLearnables(netR, netF)
L = netF.Learnables;
for k = 1:height(L)
    j = find(strcmp(netR.Learnables.Parameter, L.Parameter{k}));
    assert(isequal(size(netR.Learnables.Value{j}), size(L.Value{k})), 'size mismatch for %s', L.Parameter{k});
    L.Value{k} = netR.Learnables.Value{j};
end
netF.Learnables = L;
netF = dlupdate(@(x) double(gather(x)), netF);
end

function [Y, S, gL] = lossAndGrads(net, Xraw, w, ws, useStates)
X = dlarray(Xraw, 'CBT');
[Y, S] = forward(net, X, 'Acceleration', 'none');
Y = stripdims(Y);
loss = sum(Y .* w, 'all');
if useStates
    for k = 1:4
        loss = loss + sum(stripdims(S.Value{k}) .* ws(:,:,k), 'all');
    end
end
gL = dlgradient(loss, net.Learnables);
Y = extractdata(Y);
end

function L = lossAt(net, k, v0, i, step, X, w)
v = v0; v(i) = v(i) + step;
net.Learnables.Value{k} = dlarray(v);
Y = predict(net, dlarray(X, 'CBT'), 'Acceleration', 'none');
L = double(sum(extractdata(stripdims(Y)) .* w, 'all'));
end

function [d, worst] = gradDiff(gr, gf)
d = 0; worst = '';
for k = 1:height(gr)
    b = gf.Value{strcmp(gf.Parameter, gr.Parameter{k})};
    r = rel(gr.Value{k}, b);
    if r > d, d = r; worst = gr.Parameter{k}; end
end
end

function d = rel(a, b)
a = double(gather(extractdata(dlarray(a)))); b = double(gather(extractdata(dlarray(b))));
d = max(abs(a(:) - b(:))) / max(max(abs(a(:))), realmin);
end

function [Xs, Ys] = synthTask(o)
% the diagPhasorTrain / diagHalfAngTrain task, training half
rng(o.seed + 11, 'twister');
N = 322; T = 500;
t = (1:T) / 250;
Ys = categorical(randi(2, 2*N, 1));
Xs = cell(2*N, 1);
for n = 1:2*N
    f = 6 + 6*rand; ph = pi/2 * (double(Ys(n)) - 1) + 0.3*randn;
    x = [sin(2*pi*f*t); sin(2*pi*f*t + ph)] + 0.5*randn(2, T);
    Xs{n} = single((x - mean(x, 2)) ./ std(x, 0, 2));
end
Xs = Xs(1:N); Ys = Ys(1:N);
end

function nrm = gradSize(lay, Xs, Ys, o)
% Pre-cap gradient norms of the phase layer for one minibatch (161) through
% the diag head (lstmLayer 16 'last' + fc), cross-entropy loss.
net = dlnetwork([sequenceInputLayer(2, 'Name', 'input'); lay; ...
    lstmLayer(16, 'OutputMode', 'last', 'Name', 'lstm'); fullyConnectedLayer(2, 'Name', 'fc'); softmaxLayer('Name', 'sm')]);
X = single(cat(3, Xs{1:161}));                    % C x T x B
X = permute(X, [1 3 2]);                          % C x B x T
Tt = single(onehotencode(Ys(1:161)', 1));
if canUseGPU, net = dlupdate(@gpuArray, net); X = gpuArray(X); Tt = gpuArray(Tt); end
g = dlfeval(@ceGrads, net, dlarray(X, 'CBT'), Tt);
nrm = zeros(1, 6); nm = {'W1', 'W2', 'U', 'Q', 'b1', 'b2'};
for k = 1:6
    v = g.Value{strcmp(g.Layer, 'phaseLSTM') & strcmp(g.Parameter, nm{k})};
    nrm(k) = norm(double(gather(extractdata(v(:)))));
end
end

function g = ceGrads(net, X, Tt)
Y = forward(net, X);
loss = crossentropy(Y, Tt);
g = dlgradient(loss, net.Learnables);
end

function s = timeIt(ctor, o)
rng(1, 'twister');
args = {'Name', 'phaseLSTM', 'OutputMode', 'sequence'};
net = dlnetwork([sequenceInputLayer(o.C, 'MinLength', 500, 'Name', 'input'); ctor(o.H, args{:})]);
X = single(randn(o.C, 161, 500));
w = single(reshape(sin(1:o.H*161*500), o.H, 161, 500));
ws = single(zeros(o.H, 161, 4));
if canUseGPU, net = dlupdate(@gpuArray, net); X = gpuArray(X); w = gpuArray(w); ws = gpuArray(ws); end
ts = zeros(1, 3);
for i = 1:3
    tic; dlfeval(@lossAndGrads, net, X, w, ws, false);
    if canUseGPU, wait(gpuDevice); end
    ts(i) = toc;
end
s = median(ts(2:end));
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
