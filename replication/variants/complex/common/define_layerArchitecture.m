function layers = define_layerArchitecture(model, config)
%DEFINE_LAYERARCHITECTURE  (Complex-LSTM variants) adds layer 'complex-lstm'; everything else is the released function.
%
% The released code has no Complex-LSTM. The version folder next to complex/common on
% the path (replication/variants/complex/<name>) says which one through complexSettings():
%   complexBase      the Nov 2025 layer complexLSTM.m (unchanged) and the builder
%                    get_pLayer_complexLSTM (reconstructed from the HPC paper nets)
%   complexBaseFast  complexBase with the layer swapped for complexLSTMFast (same
%                    maths and init, hand-written forward and backward)
% Training options: the Nov 2025 routing sends 'complex-lstm' to the same options as
% FFNN / LSTM / GRU, which is what the released get_trainingOptions gives, so it is not shadowed.
if ~strcmpi(config.layerName, 'complex-lstm')
    layers = callOriginal_complex('define_layerArchitecture', model, config);
    return
end
assert(startsWith(lower(config.domain), 'target'), 'complex:sourceRun', ...
    'The Complex-LSTM is a projection: it runs only in the target domains.');
s = complexSettings();
layers = get_pLayer_complexLSTM(model);
if s.fast
    if ~isa(layers, 'nnet.cnn.LayerGraph'), layers = layerGraph(layers); end
    old = layers.Layers(strcmp({layers.Layers.Name}, 'phaseLSTM'));
    assert(isscalar(old) && isa(old, 'complexLSTM'), 'complex:fastSwap', ...
        'complexBaseFast: expected one complexLSTM layer named ''phaseLSTM''.');
    layers = replaceLayer(layers, 'phaseLSTM', complexLSTMFast(old.NumHiddenUnits, ...
        'Name', old.Name, 'OutputMode', old.OutputMode));
end
fprintf('[%s] Complex-LSTM projection built for %s\n', s.name, config.domain);
end