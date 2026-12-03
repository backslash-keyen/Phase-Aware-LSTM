function s = complexSettings()
%COMPLEXSETTINGS  complexBaseFast: complexBase with the layer swapped for complexLSTMFast
% (same maths and init as complexLSTM.m, hand-written forward and backward).
s = struct('name', 'complexBaseFast', 'fast', true);
end