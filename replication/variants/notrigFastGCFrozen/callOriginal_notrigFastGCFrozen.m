function varargout = callOriginal_notrigFastGCFrozen(fname, varargin)
%CALLORIGINAL_NOTRIGFASTGCFROZEN  Call the next version of a shadowed function on the path (the variant this one builds on).
% Temporarily takes this variant folder off the path, calls the original,
% then puts the folder back on top.
d = fileparts(mfilename('fullpath'));
rmpath(d);
restore = onCleanup(@() addpath(d, '-begin'));
[varargout{1:nargout}] = feval(fname, varargin{:});
end
