function layers = get_pLayer_phaseLSTM(model)
%GET_PLAYER_PHASELSTM  (replication variant 'lstmPhaseSlot', opt-in; NAMED VERSION lstmPhaseSlot)
% Control for the phase-layer ablation: a plain lstmLayer (the same layer the
% released LSTM projection builds in get_pLayer_LSTM: MATLAB's own,
% default initialisation, same width and OutputMode 'sequence') in the slot
% of the phase layer, named 'phaseLSTM', trained with the phase-aware options
% (CWL_C2_PhaseAware, 20 epochs) through notrigFastGC's options routing. It
% differs from the released LSTM projection row ('lstm', DeepRNN options) only
% in the training options, so it says what the options alone do.
%
% Shadows get_pLayer_phaseLSTM ONLY when runReplication(..., 'variant',
% 'lstmPhaseSlot') puts this folder first on the path, in front of
% replication/variants/notrigFastGC. The released code is not changed.
layers = callOriginal_lstmPhaseSlot('get_pLayer_phaseLSTM', model);   % notrigFastGC's builder
old = layers.Layers(strcmp({layers.Layers.Name}, 'phaseLSTM'));
assert(isscalar(old), 'lstmPhaseSlot: expected one layer named ''phaseLSTM''.');
L = lstmLayer(old.NumHiddenUnits, 'OutputMode', old.OutputMode, 'Name', 'phaseLSTM');
layers = replaceLayer(layers, 'phaseLSTM', L);
fprintf('[lstmPhaseSlot] lstmLayer(%d) in the phase-layer slot\n', old.NumHiddenUnits);
end
