function opt = simulation_run_options(varargin)
% Shared controls for the Monte Carlo drivers; paper defaults are unchanged.
positiveInteger = @(v) isnumeric(v) && isscalar(v) && isfinite(v) && v>=1 && v==floor(v);
nonnegativeInteger = @(v) isnumeric(v) && isscalar(v) && isfinite(v) && v>=0 && v==floor(v);
p = inputParser;
addParameter(p,'MC',1000,positiveInteger);
addParameter(p,'Rperm',299,positiveInteger);
addParameter(p,'NumWorkers',8,nonnegativeInteger);
addParameter(p,'MakePlots',true,@(v) islogical(v) && isscalar(v));
parse(p,varargin{:});
opt = p.Results;
end
