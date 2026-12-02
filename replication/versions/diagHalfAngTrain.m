function T = diagHalfAngTrain(varargin)
%DIAGHALFANGTRAIN  Does the phase layer learn a learnable task? (diagnostic, trains small nets)
%
% Same synthetic task, head and tuned CWL C2 phase-aware options as checkHalfAngFastGC
% section 4 (two classes = a pi/2 phase shift between two channels, T = 500, 322 train /
% 322 held out, GradientThreshold 1.25 in the options and the layer's own cap 1.25). Trains:
%   lstm        MATLAB lstmLayer(H) in place of the phase layer (is the task learnable?)
%   hagc_pi4    halfAngFastGC, phase bias pi/4 (the version)
%   hagc_0      halfAngFastGC, phase bias 0 (the original's init)
%   hagc_pi2    halfAngFastGC, phase bias pi/2
%   nfgc        notrigFastGC (the benchmark version)
% and reports held-out accuracy, the largest pre-cap gradient norm and how far the
% phase layer moved. From the repository root:
%   addpath('replication/versions'); T = diagHalfAngTrain();
p = inputParser;
addParameter(p, 'H', 30);
addParameter(p, 'T', 500);
addParameter(p, 'N', 322);
addParameter(p, 'epochs', 60);
addParameter(p, 'seed', 0);
parse(p, varargin{:}); o = p.Results;

repDir  = fileparts(fileparts(mfilename('fullpath')));
rootDir = fileparts(repDir);
oldPath = path; restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
addpath(genpath(fullfile(rootDir, 'utils')));
addpath(fullfile(repDir, 'variants', 'halfAngFastGC'), '-begin');
addpath(fullfile(repDir, 'variants', 'notrigFastGC'), '-end');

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

runs = {'lstm', 'hagc_pi4', 'hagc_0', 'hagc_pi2', 'nfgc'};
rows = cell(numel(runs), 6);
for i = 1:numel(runs)
    rng(o.seed + 12, 'twister');
    switch runs{i}
        case 'lstm',     lay = lstmLayer(o.H, 'OutputMode', 'sequence', 'Name', 'phaseLSTM'); capf = [];
        case 'hagc_pi4', lay = phaseAwareLSTMHalfAngFastGC(o.H, 'Name', 'phaseLSTM', 'PhaseBias', pi/4); capf = @capGradsHalfAngGC;
        case 'hagc_0',   lay = phaseAwareLSTMHalfAngFastGC(o.H, 'Name', 'phaseLSTM', 'PhaseBias', 0);    capf = @capGradsHalfAngGC;
        case 'hagc_pi2', lay = phaseAwareLSTMHalfAngFastGC(o.H, 'Name', 'phaseLSTM', 'PhaseBias', pi/2); capf = @capGradsHalfAngGC;
        case 'nfgc',     lay = phaseAwareLSTMNotrigFastGC(o.H, 'Name', 'phaseLSTM');                     capf = @capGradsNotrigGC;
    end
    if ~isempty(capf)
        lay = initialize(lay, networkDataLayout([2 NaN NaN], 'CBT'));
        init = lay;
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
        for nm = {'W1', 'W2', 'U', 'Q', 'b1', 'b2'}
            va = gx(init.(nm{1})); vb = gx(tl.(nm{1}));
            a = [a; va(:)]; b = [b; vb(:)]; %#ok<AGROW>
        end
        mv = norm(b - a) / norm(a);
    end
    rows(i, :) = {runs{i}, accS, accH, mx, mv, sec};
    fprintf('[diag] %-9s acc train %5.1f%% held-out %5.1f%% | largest pre-cap grad norm %9.3g | phase layer moved %.3g (rel) | %.0f s\n', ...
        runs{i}, accS, accH, mx, mv, sec);
end
T = cell2table(rows, 'VariableNames', {'run', 'trainAcc', 'heldOutAcc', 'maxPreCapNorm', 'relMove', 'sec'});
end

function v = gx(v)
if isa(v, 'dlarray'), v = extractdata(v); end
v = double(gather(v));
end
