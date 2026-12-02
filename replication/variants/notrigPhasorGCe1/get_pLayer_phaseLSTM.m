function layers = get_pLayer_phaseLSTM(model)
%GET_PLAYER_PHASELSTM  (replication variant 'notrigPhasorGCe1', opt-in)
% Named version notrigPhasorGCe1 (30 Nov 2026): notrigPhasorGC with PhasorEps = 1
% instead of 0.3, i.e. fed-back u = c/sqrt(|c|^2+1). Reason: on CWL fold 1 (H 61)
% eps 0.3 starts near the chaotic edge (pre-cap gradients 1e6-4e8 in the first ~40
% iterations); eps 1 kept them below 1 from init on the synthetic task (93.8%).
% variantInfo also puts variants/notrigPhasorGC on the path (the layer class and its
% get_trainingOptions, used unchanged). This function builds the network with the
% RELEASED get_pLayer_phaseLSTM (both variant folders off the path for that call; a
% chained callOriginal reorders the path, 30 Nov) and swaps in the layer with eps 1.
here = fileparts(mfilename('fullpath'));
base = fullfile(fileparts(here), 'notrigPhasorGC');
p0 = path;
rmpath(here);
if contains([pathsep p0 pathsep], [pathsep base pathsep]), rmpath(base); end
restore = onCleanup(@() path(p0));
layers = get_pLayer_phaseLSTM(model);
clear restore
old = layers.Layers(strcmp({layers.Layers.Name}, 'phaseLSTM'));
assert(isscalar(old) && isa(old, 'phaseAwareLSTM'), ...
    'notrigPhasorGCe1: expected one phaseAwareLSTM layer named ''phaseLSTM''.');
lay = phaseAwareLSTMNotrigPhasorGC(old.NumHiddenUnits, ...
    'Name', old.Name, 'OutputMode', old.OutputMode, 'PhasorEps', 1);
layers = replaceLayer(layers, 'phaseLSTM', lay);
end
