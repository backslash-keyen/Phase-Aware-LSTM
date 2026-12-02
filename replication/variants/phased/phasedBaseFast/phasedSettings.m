function s = phasedSettings()
%PHASEDSETTINGS  phasedBaseFast: phasedBase (the Nov 2025 layer and builder) with the
% layer swapped for phasedLSTMFast (same maths and init, hand-written forward and
% backward). Read by replication/variants/phased/common.
s = phasedVersions('phasedBase');
s.name = 'phasedBaseFast';
s.summary = 'phasedBase with the fused layer phasedLSTMFast';
s.fast = true;
end
