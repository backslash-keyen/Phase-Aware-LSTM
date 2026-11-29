function P = gcBenchProbe(variant, varargin)
%GCBENCHPROBE  Did the phase layer of a capped rerun (fusedGC, halfAngMatchedGC, ver5FastGC) train?
%   Reads the saved fold nets of cwl_N2_target-domain_DeepRNN_phase-lstm__<variant> (trains
%   nothing). The biases b1 and b2 have a deterministic init, so the probe builds a fresh layer of
%   the same class, initialises it at the same size and reports how far b1 and b2 moved; U and Q
%   start with orthonormal columns, so it reports the drift from that. Prints the pre-cap gradient
%   norms when the cap's stats are still in memory (same MATLAB session as the training).
%
%   gcBenchProbe(variant, 'saveDir', 'F:\plstm_saved\<variant>') also saves the fold-1 trained
%   net there (fold1_net.mat). 'requireLearnedFold1', true raises an error when fold 1 collapsed
%   (test accuracy 50%) or the phase layer's biases did not move, so a dependent queue job waits.
%   Run from the run tree's root.
p = inputParser;
addParameter(p, 'saveDir', '');
addParameter(p, 'requireLearnedFold1', false);
parse(p, varargin{:}); o = p.Results;
addpath(fullfile(pwd, 'replication', 'variants', variant));
id = ['cwl_N2_target-domain_DeepRNN_phase-lstm__' variant];
d = fullfile('cvalresults', 'cwl', 'DeepRNN', 'folds', id);
f = dir(fullfile(d, 'fold*.mat'));
[~, ix] = sort(cellfun(@(s) sscanf(s, 'fold%d'), {f.name})); f = f(ix);

capf = str2func(['capGrads' upper(variant(1)) variant(2:end)]);
try
    n = capf('stats');
    nm = {'W1','W2','U','Q','b1','b2'};
    for k = 1:6
        if isempty(n), break; end
        fprintf('[gcb-probe] pre-cap grad norm %-2s: median %.3g, max %.3g, non-finite in %.0f%%, capped in %.0f%% of %d calls\n', ...
            nm{k}, median(n(:,k),'omitnan'), max(n(:,k)), 100*mean(~isfinite(n(:,k))), 100*mean(n(:,k) > 1.25), size(n,1));
    end
catch e
    fprintf('[gcb-probe] no gradient-norm stats: %s\n', e.message);
end

P = struct('fold', {}, 'accTest', {}, 'db1', {}, 'db2', {}, 'driftU', {}, 'driftQ', {});
for i = 1:numel(f)
    S = load(fullfile(d, f(i).name));
    [L, net] = findPhase(S);
    if isempty(L)
        fprintf('[gcb-probe] %s: no trained phaseLSTM layer found\n', f(i).name);
        continue
    end
    H = L.NumHiddenUnits; C = size(g(L.W1), 2);
    fresh = initialize(feval(class(L), H, 'Name', 'phaseLSTM'), networkDataLayout([C NaN NaN], 'CBT'));
    db1 = norm(g(L.b1) - g(fresh.b1)); db2 = norm(g(L.b2) - g(fresh.b2));
    U = g(L.U); Q = g(L.Q);
    dU = norm(U.'*U - eye(size(U,2)), 'fro'); dQ = norm(Q.'*Q - eye(size(Q,2)), 'fro');
    acc = NaN;
    if isfield(S, 'evals') && ~isempty(S.evals)
        ev = S.evals; if iscell(ev), ev = ev{end}; end
        if isfield(ev, 'accuracyTest'), acc = 100 * double(ev.accuracyTest); end
    end
    if isnan(acc), acc = foldLogAcc(id, sscanf(f(i).name, 'fold%d')); end
    fprintf('[gcb-probe] %s: class %s, H %d, test %.2f%%, |b1 - init| %.4g, |b2 - init| %.4g, drift |UtU - I| %.4g, |QtQ - I| %.4g\n', ...
        f(i).name, class(L), H, acc, db1, db2, dU, dQ);
    P(end+1) = struct('fold', sscanf(f(i).name, 'fold%d'), 'accTest', acc, 'db1', db1, 'db2', db2, 'driftU', dU, 'driftQ', dQ); %#ok<AGROW>
    if strcmp(f(i).name, 'fold1.mat') && ~isempty(o.saveDir)
        if ~isfolder(o.saveDir), mkdir(o.saveDir); end
        trainedNet = net; %#ok<NASGU>
        save(fullfile(o.saveDir, 'fold1_net.mat'), 'trainedNet', 'variant', 'id');
        fprintf('[gcb-probe] fold-1 net saved to %s\n', fullfile(o.saveDir, 'fold1_net.mat'));
    end
end
if o.requireLearnedFold1
    k = find([P.fold] == 1, 1);
    assert(~isempty(k), 'gcBenchProbe:noFold1', 'No fold-1 net for %s.', variant);
    assert(~(abs(P(k).accTest - 50) < 0.05), 'gcBenchProbe:collapsed', '%s fold 1 collapsed to one class (test 50%%).', variant);
    assert(P(k).db1 + P(k).db2 > 1e-6, 'gcBenchProbe:frozen', '%s fold 1: phase-layer biases did not move from init.', variant);
    fprintf('[gcb-probe] fold-1 gate passed for %s\n', variant);
end
end

function acc = foldLogAcc(id, fold)
acc = NaN;
fl = fullfile('replication', 'results', 'fold_log.csv');
if ~isfile(fl), return; end
t = readtable(fl, 'TextType', 'char', 'Delimiter', ',');
k = find(strcmp(t.id, id) & t.fold == fold, 1, 'last');
if ~isempty(k), acc = 100 * t.accTest(k); end
end

function v = g(v)
if isa(v, 'dlarray'), v = extractdata(v); end
v = double(gather(v));
end

function [L, net] = findPhase(S)
L = []; net = [];
for fn = fieldnames(S)'
    v = S.(fn{1});
    if isstruct(v)
        [L, net] = findPhase(v);
        if ~isempty(L), return; end
        continue
    end
    try, lay = v.Layers; catch, continue; end
    k = find(strcmp({lay.Name}, 'phaseLSTM'), 1);
    if ~isempty(k) && ~isempty(lay(k).W1)
        L = lay(k); net = v; return
    end
end
end
