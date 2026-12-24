function runSummary = main_to_run(varargin)
% MAIN_TO_RUN Replicate all simulation designs in the current manuscript.
%
% Full experiment (DGPs 1-4, six drivers per DGP):
%   main_to_run
% Use a different worker count:
%   main_to_run('NumWorkers',24)
% Quick smoke test (not for reporting results):
%   main_to_run('MC',2,'Rperm',19,'NumWorkers',0)
% Rerun selected designs/methods:
%   main_to_run('DGPs',[3 4],'Methods',{'adaptive','enhanced'})
%
% By default each run writes to a new timestamped results directory.
% The older fixed-grid DGP3_local_J23 experiment is not part of the paper.

thisDir = fileparts(mfilename('fullpath'));
addpath(thisDir);
allMethods = {'adaptive','global','KF','WL','tree','enhanced'};
suffixes = {'adaptive_probit_30_075','global','KF_Ltest','WangLi2013', ...
            'shallow_tree','score_enhanced_30_075'};
positiveInteger = @(v) isnumeric(v) && isscalar(v) && isfinite(v) && v>=1 && v==floor(v);
nonnegativeInteger = @(v) isnumeric(v) && isscalar(v) && isfinite(v) && v>=0 && v==floor(v);

p = inputParser;
addParameter(p,'DGPs',1:4,@(v) isnumeric(v) && isvector(v) && ~isempty(v) && all(ismember(v,1:4)));
addParameter(p,'Methods',allMethods,@(v) ischar(v) || isstring(v) || iscellstr(v));
addParameter(p,'MC',1000,positiveInteger);
addParameter(p,'Rperm',299,positiveInteger);
addParameter(p,'NumWorkers',16,nonnegativeInteger);
addParameter(p,'MakePlots',false,@(v) islogical(v) && isscalar(v));
addParameter(p,'OutputDir',fullfile(thisDir,'results',char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'))), ...
    @(v) ischar(v) || (isstring(v) && isscalar(v)));
parse(p,varargin{:});
opt = p.Results;
dgps = unique(opt.DGPs,'stable');
methods = string(opt.Methods);
[valid, methodIndex] = ismember(lower(methods),lower(string(allMethods)));
assert(~isempty(methods) && all(valid(:)), ...
    'Methods must be chosen from adaptive, global, KF, WL, tree, enhanced.');
methodIndex = unique(methodIndex,'stable');

% Check all requested entry points before starting the expensive experiment.
for d = dgps(:)'
    for j = methodIndex(:)'
        driver = sprintf('simulate_DGP%d_%s',d,suffixes{j});
        assert(exist(fullfile(thisDir,[driver '.m']),'file')==2, ...
            'Missing simulation driver: %s.m',driver);
    end
end

if ~isfolder(opt.OutputDir)
    mkdir(opt.OutputDir);
end
oldDir = pwd;
restoreDir = onCleanup(@() cd(oldDir)); %#ok<NASGU>
cd(opt.OutputDir);
outputDir = pwd;
if isfile('run_summary.csv') || ~isempty(dir('DGP*_results.csv')) || ...
        ~isempty(dir('DGP*_summary.xlsx')) || ~isempty(dir('DGP*_replications.mat'))
    error('main_to_run:ExistingResults','Output directory already contains simulation results. Choose a new OutputDir to avoid overwriting results.');
end
fprintf('Simulation outputs: %s\n',outputDir);

% Start at most one pool; the drivers reuse it.
numWorkers = simulation_pool(opt.NumWorkers);
nTasks = numel(dgps)*numel(methodIndex);
runSummary = table('Size',[nTasks 7], ...
    'VariableTypes',{'double','string','string','double','double','double','string'}, ...
    'VariableNames',{'DGP','Method','Status','DesignRows','ReplicationFailures','ElapsedSeconds','Message'});
runSummary.Status(:) = "pending";
row = 0;
for d = dgps(:)'
    for j = methodIndex(:)'
        row = row+1;
        runSummary.DGP(row) = d;
        runSummary.Method(row) = string(allMethods{j});
    end
end
writetable(runSummary,'run_summary.csv');

row = 0;
for d = dgps(:)'
    for j = methodIndex(:)'
        row = row+1;
        driver = sprintf('simulate_DGP%d_%s',d,suffixes{j});
        fprintf('\n[%d/%d] %s\n',row,nTasks,driver);
        timer = tic;
        runSummary.Status(row) = "running";
        writetable(runSummary,'run_summary.csv');
        try
            if j == 5
                results = feval(driver,'MC',opt.MC,'Rperm',opt.Rperm, ...
                    'UseParallel',numWorkers>0,'NumWorkers',max(1,numWorkers), ...
                    'OutputDir',outputDir);
            else
                results = feval(driver,'MC',opt.MC,'Rperm',opt.Rperm, ...
                    'NumWorkers',numWorkers,'MakePlots',opt.MakePlots);
            end
            runSummary.DesignRows(row) = height(results);
            expectedRows = 4 + 12*(d~=1);
            assert(height(results)==expectedRows, ...
                'Expected %d design rows; received %d.',expectedRows,height(results));
            runSummary.ReplicationFailures(row) = 0;
            if ismember('failures',results.Properties.VariableNames)
                failures = results.failures;
                runSummary.ReplicationFailures(row) = sum(failures);
                assert(all(failures<opt.MC),'At least one design has no successful replications.');
            end
            rejectionFields = startsWith(results.Properties.VariableNames,'rejection_');
            rates = results{:,rejectionFields};
            assert(~isempty(rates) && all(isfinite(rates(:))) && all(rates(:)>=0 & rates(:)<=1), ...
                'Missing or invalid rejection frequencies.');
            if runSummary.ReplicationFailures(row)>0
                runSummary.Status(row) = "completed_with_failures";
            else
                runSummary.Status(row) = "completed";
            end
        catch ME
            runSummary.Status(row) = "failed";
            runSummary.Message(row) = string(ME.message);
            fprintf(2,'%s failed:\n%s\n',driver,getReport(ME,'extended','hyperlinks','off'));
        end
        runSummary.ElapsedSeconds(row) = toc(timer);
        writetable(runSummary,'run_summary.csv');
        save('run_summary.mat','runSummary','opt','numWorkers');
    end
end
disp(runSummary);
fprintf('Results and run summary saved in %s\n',outputDir);
if any(runSummary.Status=="failed")
    error('main_to_run:DriverFailure','%d driver(s) failed; see run_summary.csv and the MATLAB log.',sum(runSummary.Status=="failed"));
end
end
