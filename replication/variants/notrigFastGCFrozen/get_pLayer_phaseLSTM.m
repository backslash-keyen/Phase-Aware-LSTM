function layers = get_pLayer_phaseLSTM(model)
%GET_PLAYER_PHASELSTM  (replication variant 'notrigFastGCFrozen', opt-in; NAMED VERSION notrigFastGCFrozen)
% Ablation of named version notrigFastGC: the same network, the same phase layer and
% the same initialisation, but the phase layer is FROZEN at its init (learn
% rate factor 0 and L2 factor 0 on W1, W2, U, Q, b1, b2). Everything after the
% projection (the DeepRNN source layers, which the released code does not
% soft-freeze) trains exactly as in notrigFastGC, with the same options.
%
% Shadows get_pLayer_phaseLSTM ONLY when runReplication(..., 'variant', 'notrigFastGCFrozen')
% puts this folder first on the path, in front of replication/variants/notrigFastGC,
% whose builder and options routing (CWL_C2_PhaseAware, 20 epochs) are used
% unchanged. The released code and notrigFastGC are not changed.
layers = callOriginal_notrigFastGCFrozen('get_pLayer_phaseLSTM', model);   % = notrigFastGC's builder
k = find(strcmp({layers.Layers.Name}, 'phaseLSTM'));
L = layers.Layers(k);
assert(isscalar(L) && isa(L, 'phaseAwareLSTMNotrigFastGC'), ...
    'notrigFastGCFrozen: expected one phaseAwareLSTMNotrigFastGC layer named ''phaseLSTM''.');
for p = {'W1','W2','U','Q','b1','b2'}
    L = setLearnRateFactor(L, p{1}, 0);
    L = setL2Factor(L, p{1}, 0);
end
layers = replaceLayer(layers, 'phaseLSTM', L);
fprintf('[notrigFastGCFrozen] phase layer frozen at its init (learn rate and L2 factors 0)\n');
end
