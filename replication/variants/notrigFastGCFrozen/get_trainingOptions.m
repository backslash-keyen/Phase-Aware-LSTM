function hyperParameters = get_trainingOptions(config)
%GET_TRAININGOPTIONS  (replication variant 'notrigFastGCFrozen', opt-in)
% Pass-through to notrigFastGC's get_trainingOptions (the CWL_C2_PhaseAware routing,
% 20 epochs), unchanged. It exists only so that this folder stays first on the
% path: notrigFastGC's own callOriginal puts notrigFastGC back on top after each call, which
% would otherwise hide this variant's get_pLayer_phaseLSTM from the next fold.
hyperParameters = callOriginal_notrigFastGCFrozen('get_trainingOptions', config);
end
