function T = diagGCBench(varargin)
%DIAGGCBENCH  Capped reruns of the older fast phase layers: parity check and synthetic learnability.
%
% Named versions fusedGC, halfAngMatchedGC and ver5FastGC (30 Nov 2026) are the fast fused
% layers fusedPhaseLSTM (v5, the released half-angle model), halfAngMatchedPhaseLSTM (d4) and
% ver5FastPhaseLSTM (ver5) with notrigFastGC's gradient cap built in. Two parts:
%
% 1. Parity (trains nothing): each capped layer with GradCap = Inf against its parent on the
%    same weights, forward Y and every learnable gradient (GPU if present, else CPU); and with
%    GradCap = 1.25 every learnable gradient has L2 norm <= 1.25 and the same direction.
% 2. Learnability: the synthetic task of diagHalfAngTrain (two classes = a pi/2 phase shift
%    between two channels, T 500, 322 train / 322 held out, tuned CWL C2 phase-aware options,
%    lstm(16) + fc head, 60 epochs). Trains a MATLAB lstmLayer(H) control in the slot, then each
%    capped version. "Learns" = held-out accuracy >= 70% (the lstmLayer reached 88%, chance 50%).
%
% From the repository root:  addpath('replication/versions'); T = diagGCBench();
p = inputParser;
addParameter(p, 'versions', {'fusedGC', 'halfAngMatchedGC', 'ver5FastGC'});
addParameter(p, 'H', 30);
addParameter(p, 'T', 500);
addParameter(p, 'N', 322);
addParameter(p, 'epochs', 60);
addParameter(p, 'seed', 0);
addParameter(p, 'learnThreshold', 70);
parse(p, varargin{:}); o = p.Results;
vers = cellstr(o.versions);

repDir  = fileparts(fileparts(mfilename('fullpath')));
rootDir = fileparts(repDir);
oldPath = path; restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
addpath(genpath(fullfile(rootDir, 'utils')));
par = struct('fusedGC', {{'fusedPhaseLSTM', @phaseAwareLSTMFused}}, ...
             'halfAngMatchedGC', {{'halfAngMatchedPhaseLSTM', @phaseAwareLSTMHalfAngMatched}}, ...
             'ver5FastGC', {{'ver5FastPhaseLSTM', @phaseAwareLSTMVer5Fast}});
for i = 1:numel(vers)
    addpath(fullfile(repDir, 'variants', vers{i}), '-end');
    addpath(fullfile(repDir, 'variants', par.(vers{i}){1}), '-end');
end
useGpu = canUseGPU();
nm = {'W1', 'W2', 'U', 'Q', 'b1', 'b2'};

%% 1. parity
fprintf('[gcb] parity on %s\n', ternary(useGpu, 'GPU', 'CPU'));
for i = 1:numel(vers)
  try
    rng(1, 'twister');
    P = initialize(par.(vers{i}){2}(o.H, 'Name', 'phaseLSTM'), networkDataLayout([2 NaN NaN], 'CBT'));
    G0 = gcLayer(vers{i}, o.H, Inf); G1 = gcLayer(vers{i}, o.H, 1.25);
    for k = 1:6, G0.(nm{k}) = P.(nm{k}); G1.(nm{k}) = P.(nm{k}); end
    rng(2, 'twister');
    X = dlarray(single(randn(2, 8, 120)), 'CBT');
    if useGpu, X = gpuArray(X); end
    [yP, gP] = lossGrads(P, X);
    [y0, g0] = lossGrads(G0, X);
    [~,  g1] = lossGrads(G1, X);
    dy = max(abs(yP - y0), [], 'all') / max(abs(yP), [], 'all');
    dg = 0; mxn = 0; cosMin = 1;
    for k = 1:6
        a = gP.(nm{k}); b = g0.(nm{k}); c = g1.(nm{k});
        dg = max(dg, norm(a(:) - b(:)) / max(norm(a(:)), realmin));
        mxn = max(mxn, norm(c(:)));
        if norm(a(:)) > 0 && norm(c(:)) > 0
            cosMin = min(cosMin, (a(:)' * c(:)) / (norm(a(:)) * norm(c(:))));
        end
    end
    fprintf('[gcb] %-16s cap Inf vs %s: Y rel %.2g, grads rel %.2g | cap 1.25: largest grad norm %.4g, min cosine %.6f\n', ...
        vers{i}, par.(vers{i}){1}, dy, dg, mxn, cosMin);
    assert(dy < 1e-5 && dg < 1e-4, 'diagGCBench:parity', '%s with GradCap Inf does not match %s.', vers{i}, par.(vers{i}){1});
    assert(mxn <= 1.25 * (1 + 1e-4), 'diagGCBench:cap', '%s: a capped gradient exceeds 1.25.', vers{i});
  catch e
    fprintf('[gcb] PARITY FAILED for %s: %s\n', vers{i}, e.message);
  end
end

%% 2. learnability
rng(o.seed + 11, 'twister');
t = (1:o.T) / 250;
Yall = categorical(randi(2, 2*o.N, 1));
Xall = cell(2*o.N, 1);
for n = 1:2*o.N
    f = 6 + 6*rand; ph = pi/2 * (double(Yall(n)) - 1) + 0.3*randn;
    x = [sin(2*pi*f*t); sin(2*pi*f*t + ph)] + 0.5*randn(2, o.T);
    Xall{n} = single((x - mean(x, 2)) ./ std(x, 0, 2));
end
Xs = Xall(1:o.N); Ys = Yall(1:o.N); Xh = Xall(o.N+1:end); Yh = Yall(o.N+1:end);

opts = get_trainingOptions_CWL_C2_PhaseAware();
opts.MaxEpochs = o.epochs; opts.Plots = 'none'; opts.Verbose = false;
opts.Shuffle = 'never'; opts.OutputNetwork = 'last-iteration';
opts.ExecutionEnvironment = 'auto';

runs = [{'lstm'}, vers];
rows = cell(numel(runs), 7);
for i = 1:numel(runs)
    rng(o.seed + 12, 'twister');
    capf = [];
    if strcmp(runs{i}, 'lstm')
        lay = lstmLayer(o.H, 'OutputMode', 'sequence', 'Name', 'phaseLSTM');
    else
        lay = initialize(gcLayer(runs{i}, o.H, 1.25), networkDataLayout([2 NaN NaN], 'CBT'));
        init = lay;
        capf = str2func(['capGrads' upper(runs{i}(1)) runs{i}(2:end)]);
        capf('reset');
    end
    layers = [sequenceInputLayer(2, 'Name', 'input'); lay; ...
              lstmLayer(16, 'OutputMode', 'last', 'Name', 'lstm'); fullyConnectedLayer(2, 'Name', 'fc'); ...
              softmaxLayer('Name', 'sm'); classificationLayer('Name', 'out')];
    rng(o.seed + 13, 'twister');
    tic; net = trainNetwork(Xs, Ys, layers, opts); sec = toc;
    accS = mean(classify(net, Xs) == Ys) * 100;
    accH = mean(classify(net, Xh) == Yh) * 100;
    mx = NaN; mv = NaN;
    if ~isempty(capf)
        nrm = capf('stats'); mx = max(nrm(:));
        tl = net.Layers(strcmp({net.Layers.Name}, 'phaseLSTM'));
        a = []; b = [];
        for k = 1:6
            va = gx(init.(nm{k})); vb = gx(tl.(nm{k}));
            a = [a; va(:)]; b = [b; vb(:)]; %#ok<AGROW>
        end
        mv = norm(b - a) / norm(a);
    end
    learns = accH >= o.learnThreshold;
    rows(i, :) = {runs{i}, accS, accH, learns, mx, mv, sec};
    fprintf('[gcb] %-16s acc train %5.1f%% held-out %5.1f%% learns %d | largest pre-cap grad norm %9.3g | phase layer moved %.3g (rel) | %.0f s\n', ...
        runs{i}, accS, accH, learns, mx, mv, sec);
end
T = cell2table(rows, 'VariableNames', {'run', 'trainAcc', 'heldOutAcc', 'learns', 'maxPreCapNorm', 'relMove', 'sec'});
end

function L = gcLayer(v, H, cap)
switch v
    case 'fusedGC',          L = phaseAwareLSTMFusedGC(H, 'Name', 'phaseLSTM', 'GradCap', cap);
    case 'halfAngMatchedGC', L = phaseAwareLSTMHalfAngMatchedGC(H, 'Name', 'phaseLSTM', 'GradCap', cap);
    case 'ver5FastGC',       L = phaseAwareLSTMVer5FastGC(H, 'Name', 'phaseLSTM', 'GradCap', cap);
    otherwise, error('diagGCBench:version', 'Unknown version %s.', v);
end
end

function [y, g] = lossGrads(L, X)
net = dlnetwork(L, X);
[y, g] = dlfeval(@lossFcn, net, X);
y = gx(y);
end

function [y, g] = lossFcn(net, X)
Y = forward(net, X);
w = dlarray(cast(reshape(sin(1:numel(Y)), size(Y)), 'like', extractdata(Y)));
loss = sum(Y .* w, 'all');
gr = dlgradient(loss, net.Learnables);
g = struct();
for k = 1:height(gr), g.(char(gr.Parameter(k))) = gx(gr.Value{k}); end
y = Y;
end

function v = gx(v)
if isa(v, 'dlarray'), v = extractdata(v); end
v = double(gather(v));
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
