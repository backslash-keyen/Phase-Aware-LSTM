function layers = get_pLayer_phaseLSTM(model)
%GET_PLAYER_PHASELSTM  (replication variant 'halfAngFastGCFrozen', opt-in; NAMED VERSION halfAngFastGCFrozen)
% Ablation of named version halfAngFastGC: the same network, the same phase layer and
% the same initialisation, but the phase layer is FROZEN at its init (learn
% rate factor 0 and L2 factor 0 on W1, W2, U, Q, b1, b2). Everything after the
% projection (the DeepRNN source layers, which the released code does not
% soft-freeze) trains exactly as in halfAngFastGC, with the same options.
%
% Shadows get_pLayer_phaseLSTM ONLY when runReplication(..., 'variant', 'halfAngFastGCFrozen')
% puts this folder first on the path, in front of replication/variants/halfAngFastGC,
% whose builder and options routing (CWL_C2_PhaseAware, 20 epochs) are used
% unchanged. The released code and halfAngFastGC are not changed.
layers = callOriginal_halfAngFastGCFrozen('get_pLayer_phaseLSTM', model);   % = halfAngFastGC's builder
k = find(strcmp({layers.Layers.Name}, 'phaseLSTM'));
L = layers.Layers(k);
assert(isscalar(L) && isa(L, 'phaseAwareLSTMHalfAngFastGC'), ...
    'halfAngFastGCFrozen: expected one phaseAwareLSTMHalfAngFastGC layer named ''phaseLSTM''.');
for p = {'W1','W2','U','Q','b1','b2'}
    L = setLearnRateFactor(L, p{1}, 0);
    L = setL2Factor(L, p{1}, 0);
end
layers = replaceLayer(layers, 'phaseLSTM', L);
fprintf('[halfAngFastGCFrozen] phase layer frozen at its init (learn rate and L2 factors 0)\n');
end
