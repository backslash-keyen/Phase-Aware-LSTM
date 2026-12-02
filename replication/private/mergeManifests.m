function outFile = mergeManifests(files, outFile)
%MERGEMANIFESTS  Concatenate the manifest.csv of several run trees into one file.
%
%   outFile = mergeManifests({fileA, fileB, ...}, outFile)
%
% Every column is read as text so trees written by different versions of
% runReplication line up; columns missing from a tree are left empty. Rows
% keep their order (file by file), so for an experiment id that is 'done'
% in more than one tree, collectResults() takes the one from the later file.
% The cvalresults paths in 'resultFile' are absolute, so the merged file can
% live anywhere.

parts = {};
names = {};
for f = 1:numel(files)
    if ~isfile(files{f})
        error('replication:noManifest', 'No manifest at %s.', files{f});
    end
    opts = detectImportOptions(files{f}, 'Delimiter', ',', 'VariableNamingRule', 'preserve');
    opts = setvartype(opts, opts.VariableNames, 'char');
    t = readtable(files{f}, opts);
    t.sourceManifest = repmat(files(f), height(t), 1);
    parts{end+1} = t; %#ok<AGROW>
    names = [names, setdiff(t.Properties.VariableNames, names, 'stable')]; %#ok<AGROW>
end
for i = 1:numel(parts)
    for n = setdiff(names, parts{i}.Properties.VariableNames, 'stable')
        parts{i}.(n{1}) = repmat({''}, height(parts{i}), 1);
    end
    parts{i} = parts{i}(:, names);
end
M = vertcat(parts{:});
d = fileparts(outFile);
if ~isempty(d) && ~exist(d, 'dir'), mkdir(d); end
writetable(M, outFile);
fprintf('[replication] merged %d manifest rows from %d run trees -> %s\n', height(M), numel(files), outFile);
end
