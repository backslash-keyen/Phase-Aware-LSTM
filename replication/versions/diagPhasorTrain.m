function T = diagPhasorTrain(varargin)
%DIAGPHASORTRAIN  Does a phase layer learn a learnable task? (diagnostic, trains small nets)
%
% The synthetic task of diagHalfAngTrain (PR 24), unchanged: two classes = a pi/2 phase shift
% between two channels (random frequency 6-12 Hz, phase jitter 0.3, noise 0.5), T = 500,
% 322 train / 322 held out, the tuned CWL C2 phase-aware options (GradientThreshold 1.25),
% 60 epochs, the same seeds, head lstmLayer(16,'last') + fc + softmax. Each run puts a
% different layer in the phase-layer slot:
%   lstm            MATLAB lstmLayer(H) (is the task learnable?)
%   npgc            notrigPhasorGC, default PhasorEps
%   npgc_eps<v>     notrigPhasorGC with PhasorEps = v (e.g. 'npgc_eps1e-6')
%   nfgc            notrigFastGC (atan2 feedback), if its variant folder is present
% Reports held-out accuracy, the largest and median pre-cap gradient norm of the phase
% layer and how far it moved from its initial weights. From the repository root:
%   addpath('replication/versions'); T = diagPhasorTrain('runs', {'lstm','npgc'});
p = inputParser;
addParameter(p, 'runs', {'lstm', 'npgc', 'nfgc'});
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
addpath(fullfile(repDir, 'variants', 'notrigPhasorGC'), '-begin');
nfDir = fullfile(repDir, 'variants', 'notrigFastGC');
hasNF = isfolder(nfDir);
if hasNF, addpath(nfDir, '-end'); end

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

runs = o.runs;
if ~hasNF, runs = runs(~strcmp(runs, 'nfgc')); end
rows = cell(numel(runs), 8);
for i = 1:numel(runs)
    rng(o.seed + 12, 'twister');
    r = runs{i};
    if strcmp(r, 'lstm')
        lay = lstmLayer(o.H, 'OutputMode', 'sequence', 'Name', 'phaseLSTM'); capf = [];
    elseif strcmp(r, 'nfgc')
        lay = phaseAwareLSTMNotrigFastGC(o.H, 'Name', 'phaseLSTM'); capf = @capGradsNotrigGC;
    elseif strcmp(r, 'npgc')
        lay = phaseAwareLSTMNotrigPhasorGC(o.H, 'Name', 'phaseLSTM'); capf = @capGradsNotrigPhasorGC;
    elseif startsWith(r, 'npgc_eps')
        lay = phaseAwareLSTMNotrigPhasorGC(o.H, 'Name', 'phaseLSTM', 'PhasorEps', str2double(extractAfter(r, 'npgc_eps')));
        capf = @capGradsNotrigPhasorGC;
    else
        error('diagPhasorTrain:run', 'Unknown run %s.', r);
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
    mx = NaN; md = NaN; mv = NaN;
    if ~isempty(capf)
        nrm = capf('stats');
        rowMax = max(nrm, [], 2);
        mx = max(rowMax); md = median(rowMax, 'omitnan');
        tl = net.Layers(strcmp({net.Layers.Name}, 'phaseLSTM'));
        a = []; b = [];
        for nm = {'W1', 'W2', 'U', 'Q', 'b1', 'b2'}
            va = gx(init.(nm{1})); vb = gx(tl.(nm{1}));
            a = [a; va(:)]; b = [b; vb(:)]; %#ok<AGROW>
        end
        mv = norm(b - a) / norm(a);
    end
    rows(i, :) = {r, accS, accH, mx, md, mv, sec, ''};
    fprintf('[diag] %-14s acc train %5.1f%% held-out %5.1f%% | pre-cap grad norm max %9.3g median %9.3g | phase layer moved %.3g (rel) | %.0f s\n', ...
        r, accS, accH, mx, md, mv, sec);
end
T = cell2table(rows(:, 1:7), 'VariableNames', {'run', 'trainAcc', 'heldOutAcc', 'maxPreCapNorm', 'medianPreCapNorm', 'relMove', 'sec'});
end

function v = gx(v)
if isa(v, 'dlarray'), v = extractdata(v); end
v = double(gather(v));
end
