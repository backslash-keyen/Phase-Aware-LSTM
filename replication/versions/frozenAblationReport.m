function T = frozenAblationReport(varargin)
%FROZENABLATIONREPORT  How much does training the phase layer add? (reads saved folds, trains nothing)
%
%   T = frozenAblationReport('folds', 1:3)
%   T = frozenAblationReport('folds', 1:3, 'freezeIntended', true)
%
% Compares, fold by fold on CWL 2-class DeepRNN Fp1-Fz transfer (our threefry
% source nets, the same fold files and seeds):
%   notrigFastGC          phase layer trained (PR 23 run tree)
%   notrigFastGCFrozen    the same, phase layer frozen at its init
%   halfAngFastGC         phase layer trained (PR 24 run tree)
%   halfAngFastGCFrozen   the same, phase layer frozen at its init
%   lstmPhaseSlot         plain lstmLayer in the phase slot, phase-aware options
%   ffnn, lstm, gru (released)  the released projection rows (DeepRNN options)
%
% With 'freezeIntended', true every run is its __freezeIntended twin (the
% DeepRNN lstm_1 / lstm_2 learn rate factors 0.1 / 0.2 actually applied), all
% from the ablation's own run tree.
%
% For every phase-layer net it also checks what the freeze claims: the largest
% learn rate factor on W1, W2, U, Q, b1, b2 (0 when frozen), the distance of b1
% and b2 from their exact init and the orthogonality drift of U and Q (all 0,
% up to single rounding, when frozen; nonzero when the layer trained).
% For every net it checks the source (backbone) layers against the fold's
% source net (model.pretrainedNet in the fold file): relative change ||W - W0|| / ||W0|| of lstm_1, lstm_2 and the
% largest of bn_1, bn_2, fc_class, and the learn rate factor on lstm_1 / lstm_2.
%
% Name-value: 'folds' (1:3), 'freezeIntended' (false), 'roots' (struct of
% run-tree roots, defaults are the PC trees), 'out' (CSV path, '' = none).
p = inputParser;
addParameter(p, 'folds', 1:3);
addParameter(p, 'freezeIntended', false);
addParameter(p, 'roots', struct());
addParameter(p, 'out', '');
parse(p, varargin{:});
o = p.Results;
r = struct('nfgc', 'F:\Phase-Aware-LSTM-phase-runs\_nfgc', 'hagc', 'F:\Phase-Aware-LSTM-phase-runs\_hagc', ...
           'frz', 'F:\Phase-Aware-LSTM-phase-runs\_frz', 'lstm', 'J:\Phase-Aware-LSTM\_tgt_ours');
for f = fieldnames(o.roots)', r.(f{1}) = o.roots.(f{1}); end

pid = 'cwl_N2_target-domain_DeepRNN_';
if o.freezeIntended
    fi = '__freezeIntended';
    runs = { ...
      'notrigFastGC',        r.frz, [pid 'phase-lstm' fi '__notrigFastGC'],        'notrig'
      'notrigFastGCFrozen',  r.frz, [pid 'phase-lstm' fi '__notrigFastGCFrozen'],  'notrig'
      'halfAngFastGC',       r.frz, [pid 'phase-lstm' fi '__halfAngFastGC'],       'halfAng'
      'halfAngFastGCFrozen', r.frz, [pid 'phase-lstm' fi '__halfAngFastGCFrozen'], 'halfAng'
      'lstmPhaseSlot',       r.frz, [pid 'phase-lstm' fi '__lstmPhaseSlot'],       ''
      'ffnn (released)',     r.frz, [pid 'ffnn' fi], ''
      'lstm (released)',     r.frz, [pid 'lstm' fi], ''
      'gru (released)',      r.frz, [pid 'gru' fi],  ''};
else
    runs = { ...
      'notrigFastGC',        r.nfgc, [pid 'phase-lstm__notrigFastGC'],        'notrig'
      'notrigFastGCFrozen',  r.frz,  [pid 'phase-lstm__notrigFastGCFrozen'],  'notrig'
      'halfAngFastGC',       r.hagc, [pid 'phase-lstm__halfAngFastGC'],       'halfAng'
      'halfAngFastGCFrozen', r.frz,  [pid 'phase-lstm__halfAngFastGCFrozen'], 'halfAng'
      'lstmPhaseSlot',       r.frz,  [pid 'phase-lstm__lstmPhaseSlot'],       ''
      'ffnn (released)',     r.lstm, [pid 'ffnn'], ''
      'lstm (released)',     r.lstm, [pid 'lstm'], ''
      'gru (released)',      r.lstm, [pid 'gru'],  ''};
end

rep = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(rep, 'variants', 'notrigFastGC'), '-end');    % layer classes, to load the nets
addpath(fullfile(rep, 'variants', 'halfAngFastGC'), '-end');

rows = {};
for k = 1:size(runs, 1)
    for i = o.folds(:)'
        file = fullfile(runs{k,2}, 'cvalresults', 'cwl', 'DeepRNN', 'folds', runs{k,3}, sprintf('fold%d.mat', i));
        e = struct('version', runs{k,1}, 'fold', i, 'accTrain', NaN, 'accVal', NaN, 'accTest', NaN, ...
                   'maxLRFactor', NaN, 'b1FromInit', NaN, 'b2FromInit', NaN, 'UOrthDrift', NaN, 'QOrthDrift', NaN, ...
                   'lstm1Change', NaN, 'lstm2Change', NaN, 'restChange', NaN, 'lstm1LRF', NaN, 'lstm2LRF', NaN, ...
                   'file', file);
        if ~isfile(file)
            rows{end+1} = e; %#ok<AGROW>
            continue
        end
        S = load(file);
        ev = findField(S, 'accuracyTest');
        if ~isempty(ev)
            e.accTrain = 100 * num(ev, 'accuracyTrain');
            e.accVal   = 100 * num(ev, 'accuracyVal');
            e.accTest  = 100 * num(ev, 'accuracyTest');
        end
        if ~isempty(runs{k,4})
            L = findPhase(S);
            if ~isempty(L)
                e = probe(e, L, runs{k,4});
            end
        end
        % model.layers is the untrained graph (source weights); trainedNet vs pretrainedNet (the fold's source net)
        if isfield(S, 'model') && isfield(S.model, 'trainedNet') && isfield(S.model, 'pretrainedNet')
            e = backbone(e, S.model.trainedNet, S.model.pretrainedNet);
        end
        rows{end+1} = e; %#ok<AGROW>
    end
end
T = struct2table([rows{:}], 'AsArray', true);

fprintf('\n| version | %s | mean (SD) | phase max LR factor | max |b - init| | max orth drift | lstm_1 / lstm_2 LR factor | max change lstm_1 / lstm_2 / rest |\n', ...
    strjoin(arrayfun(@(i) sprintf('fold %d', i), o.folds, 'UniformOutput', false), ' | '));
fprintf('|---|%s---|---|---|---|---|---|\n', repmat('---|', 1, numel(o.folds)));
for k = 1:size(runs, 1)
    t = T(strcmp(T.version, runs{k,1}), :);
    a = t.accTest;
    cells = arrayfun(@(x) sprintf('%.1f', x), a, 'UniformOutput', false);
    cells(isnan(a)) = {'-'};
    fprintf('| %s | %s | %.2f (%.2f) | %s | %s | %s | %s / %s | %s / %s / %s |\n', runs{k,1}, strjoin(cells', ' | '), ...
        mean(a, 'omitnan'), std(a, 'omitnan'), fmt(max(t.maxLRFactor)), ...
        fmt(max([t.b1FromInit; t.b2FromInit])), fmt(max([t.UOrthDrift; t.QOrthDrift])), ...
        fmt(max(t.lstm1LRF)), fmt(max(t.lstm2LRF)), fmt(max(t.lstm1Change)), fmt(max(t.lstm2Change)), fmt(max(t.restChange)));
end
if ~isempty(o.out)
    writetable(T, o.out);
    fprintf('[frozenAblation] wrote %s\n', o.out);
end
end

function e = probe(e, L, kind)
H = L.NumHiddenUnits;
f = 0;
for p = {'W1','W2','U','Q','b1','b2'}
    f = max(f, getLearnRateFactor(L, p{1}));
end
e.maxLRFactor = f;
b1 = g(L.b1); b2 = g(L.b2); U = g(L.U); Q = g(L.Q);
b1i = zeros(4*H, 1); b1i(H+1:2*H) = 1;          % initializeUnitForgetGate(4, H)
b2i = b1i;                                       % notrig: b2 = unit forget x 1
if strcmp(kind, 'halfAng')
    b1i(2*H:end) = 0;                            % the original's quirk: row 2H zeroed too
    b2i = b2i * pi/4;                            % halfAngFastGC phase bias
end
e.b1FromInit = norm(b1(:) - b1i);
e.b2FromInit = norm(b2(:) - b2i);
e.UOrthDrift = norm(U.'*U - eye(size(U,2)), 'fro');
e.QOrthDrift = norm(Q.'*Q - eye(size(Q,2)), 'fro');
end

function e = backbone(e, net, srcNet)
% relative change of the source layers from the fold's source net
if isempty(srcNet), return; end
names = {'lstm_1','lstm_2','bn_1','bn_2','fc_class'};
props = {'InputWeights','RecurrentWeights','Bias','Offset','Scale','Weights'};
ch = nan(1, numel(names));
for n = 1:numel(names)
    a = layerByName(net, names{n}); b = layerByName(srcNet, names{n});
    if isempty(a) || isempty(b), continue; end
    d = 0; z = 0;
    for q = props
        if isprop(a, q{1}) && ~isempty(a.(q{1}))
            va = g(a.(q{1})); vb = g(b.(q{1}));
            d = d + sum((va(:) - vb(:)).^2);
            z = z + sum(vb(:).^2);
        end
    end
    ch(n) = sqrt(d / z);
end
e.lstm1Change = ch(1); e.lstm2Change = ch(2); e.restChange = max(ch(3:end));
L1 = layerByName(net, 'lstm_1'); L2 = layerByName(net, 'lstm_2');
if ~isempty(L1), e.lstm1LRF = L1.InputWeightsLearnRateFactor; end
if ~isempty(L2), e.lstm2LRF = L2.InputWeightsLearnRateFactor; end
end

function L = layerByName(net, name)
lay = net.Layers;
k = find(strcmp({lay.Name}, name), 1);
if isempty(k), L = []; else, L = lay(k); end
end

function s = fmt(x)
if isnan(x), s = '-'; else, s = sprintf('%.3g', x); end
end

function x = num(s, f)
if isfield(s, f), x = double(s.(f)); else, x = NaN; end
end

function v = g(v)
if isa(v, 'dlarray'), v = extractdata(v); end
v = double(gather(v));
end

function s = findField(S, name)
% first struct (depth first) that has a field called name
s = [];
if ~isstruct(S), return; end
if isfield(S, name), s = S; return; end
for fn = fieldnames(S)'
    v = S.(fn{1});
    if iscell(v)
        for c = 1:numel(v)
            s = findField(v{c}, name);
            if ~isempty(s), return; end
        end
    elseif isstruct(v) && isscalar(v)
        s = findField(v, name);
        if ~isempty(s), return; end
    end
end
end

function L = findPhase(S)
% the trained phase layer named 'phaseLSTM' in any network inside S
L = [];
for fn = fieldnames(S)'
    v = S.(fn{1});
    if isstruct(v) && isscalar(v)
        L = findPhase(v);
        if ~isempty(L), return; end
        continue
    end
    try, lay = v.Layers; catch, continue; end
    k = find(strcmp({lay.Name}, 'phaseLSTM'), 1);
    if ~isempty(k) && isprop(lay(k), 'W1') && ~isempty(lay(k).W1)
        L = lay(k); return
    end
end
end
