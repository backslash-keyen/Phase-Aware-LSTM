function hyperParameters = get_trainingOptions(config)
%GET_TRAININGOPTIONS  (replication variant 'halfAngFastGCFrozen', opt-in)
% Pass-through to halfAngFastGC's get_trainingOptions (the CWL_C2_PhaseAware routing,
% 20 epochs), unchanged. It exists only so that this folder stays first on the
% path: halfAngFastGC's own callOriginal puts halfAngFastGC back on top after each call, which
% would otherwise hide this variant's get_pLayer_phaseLSTM from the next fold.
hyperParameters = callOriginal_halfAngFastGCFrozen('get_trainingOptions', config);
end
