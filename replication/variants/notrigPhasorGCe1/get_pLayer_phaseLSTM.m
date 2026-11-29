function layers = get_pLayer_phaseLSTM(model)
%GET_PLAYER_PHASELSTM  (replication variant 'notrigPhasorGCe1', opt-in)
% Named version notrigPhasorGCe1 (30 Nov 2026): notrigPhasorGC with PhasorEps = 1
% instead of 0.3, i.e. fed-back u = c/sqrt(|c|^2+1). Reason: on CWL fold 1 (H 61)
% eps 0.3 starts near the chaotic edge (pre-cap gradients 1e6-4e8 in the first ~40
% iterations); eps 1 kept them below 1 from init on the synthetic task (93.8%).
% variantInfo puts variants/notrigPhasorGC on the path under this folder, so this
% builds notrigPhasorGC's network (its own get_pLayer_phaseLSTM, and its
% get_trainingOptions is used unchanged) and only changes PhasorEps.
layers = callOriginal_notrigPhasorGCe1('get_pLayer_phaseLSTM', model);
lay = layers.Layers(strcmp({layers.Layers.Name}, 'phaseLSTM'));
assert(isscalar(lay) && isa(lay, 'phaseAwareLSTMNotrigPhasorGC'), ...
    'notrigPhasorGCe1: expected the notrigPhasorGC layer named ''phaseLSTM''.');
lay.PhasorEps = 1;
layers = replaceLayer(layers, 'phaseLSTM', lay);
end
