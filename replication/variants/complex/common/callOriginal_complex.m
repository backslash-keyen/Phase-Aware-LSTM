function varargout = callOriginal_complex(fname, varargin)
%CALLORIGINAL_COMPLEX  Call the repository's own version of a function the Complex-LSTM variants shadow.
% Temporarily takes complex/common off the path, calls the original, then puts it back on top.
d = fileparts(mfilename('fullpath'));
rmpath(d);
restore = onCleanup(@() addpath(d, '-begin'));
[varargout{1:nargout}] = feval(fname, varargin{:});
end