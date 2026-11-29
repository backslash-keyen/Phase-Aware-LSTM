function T = frozenAblationReport(varargin)
%FROZENABLATIONREPORT  How much does training the phase layer add? (reads saved folds, trains nothing)
%
%   T = frozenAblationReport('folds', 1:3)
%
% Compares, fold by fold on CWL 2-class DeepRNN Fp1-Fz transfer (our threefry
% source nets, the same fold files and seeds):
%   notrigFastGC          phase layer trained (PR 23 run tree)
%   notrigFastGCFrozen    the same, phase layer frozen at its init
%   halfAngFastGC         phase layer trained (PR 24 run tree)
%   halfAngFastGCFrozen   the same, phase layer frozen at its init
%   lstmPhaseSlot         plain lstmLayer in the phase slot, phase-aware options
%   lstm (released)       the released LSTM projection row (DeepRNN options)
%
% For every phase-layer net it also checks what the freeze claims: the largest
% learn rate factor on W1, W2, U, Q, b1, b2 (0 when frozen), the distance of b1
% and b2 from their exact init and the orthogonality drift of U and Q (all 0,
% up to single rounding, when frozen; nonzero when the layer trained).
%
% Name-value: 'folds' (1:3), 'roots' (struct of run-tree roots, defaults are
% the PC trees), 'out' (CSV path, '' = none).
p = inputParser;
addParameter(p, 'folds', 1:3);
addParameter(p, 'roots', struct());
addParameter(p, 'out', '');
parse(p, varargin{:});
o = p.Results;
r = struct('nfgc', 'F:\Phase-Aware-LSTM-phase-runs\_nfgc', 'hagc', 'F:\Phase-Aware-LSTM-phase-runs\_hagc', ...
           'frz', 'F:\Phase-Aware-LSTM-phase-runs\_frz', 'lstm', 'J:\Phase-Aware-LSTM\_tgt_ours');
for f = fieldnames(o.roots)', r.(f{1}) = o.roots.(f{1}); end

pid = 'cwl_N2_target-domain_DeepRNN_phase-lstm';
runs = { ...
  'notrigFastGC',        r.nfgc, [pid '__notrigFastGC'],        'notrig'
  'notrigFastGCFrozen',  r.frz,  [pid '__notrigFastGCFrozen'],  'notrig'
  'halfAngFastGC',       r.hagc, [pid '__halfAngFastGC'],       'halfAng'
  'halfAngFastGCFrozen', r.frz,  [pid '__halfAngFastGCFrozen'], 'halfAng'
  'lstmPhaseSlot',       r.frz,  [pid '__lstmPhaseSlot'],       ''
  'lstm (released)',     r.lstm, 'cwl_N2_target-domain_DeepRNN_lstm', ''};

rep = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(rep, 'variants', 'notrigFastGC'), '-end');    % layer classes, to load the nets
addpath(fullfile(rep, 'variants', 'halfAngFastGC'), '-end');

rows = {};
for k = 1:size(runs, 1)
    for i = o.folds(:)'
        file = fullfile(runs{k,2}, 'cvalresults', 'cwl', 'DeepRNN', 'folds', runs{k,3}, sprintf('fold%d.mat', i));
        e = struct('version', runs{k,1}, 'fold', i, 'accTrain', NaN, 'accVal', NaN, 'accTest', NaN, ...
                   'maxLRFactor', NaN, 'b1FromInit', NaN, 'b2FromInit', NaN, 'UOrthDrift', NaN, 'QOrthDrift', NaN, ...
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
        rows{end+1} = e; %#ok<AGROW>
    end
end
T = struct2table([rows{:}], 'AsArray', true);

fprintf('\n| version | %s | mean (SD) | max LR factor | max |b - init| | max orth drift |\n', ...
    strjoin(arrayfun(@(i) sprintf('fold %d', i), o.folds, 'UniformOutput', false), ' | '));
fprintf('|---|%s---|---|---|---|\n', repmat('---|', 1, numel(o.folds)));
for k = 1:size(runs, 1)
    t = T(strcmp(T.version, runs{k,1}), :);
    a = t.accTest;
    cells = arrayfun(@(x) sprintf('%.1f', x), a, 'UniformOutput', false);
    cells(isnan(a)) = {'-'};
    fprintf('| %s | %s | %.2f (%.2f) | %s | %s | %s |\n', runs{k,1}, strjoin(cells', ' | '), ...
        mean(a, 'omitnan'), std(a, 'omitnan'), fmt(max(t.maxLRFactor)), ...
        fmt(max([t.b1FromInit; t.b2FromInit])), fmt(max([t.UOrthDrift; t.QOrthDrift])));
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
