function numWorkers = simulation_pool(requested)
% Reuse the current worker pool; requested=0 executes parfor on the client.
% Do not delete or resize a pool belonging to the current MATLAB session.
numWorkers = 0;
if requested == 0
    return
end
if ~license('test','Distrib_Computing_Toolbox')
    warning('simulation_pool:Serial','Parallel Computing Toolbox unavailable; running serially.');
    return
end
pool = gcp('nocreate');
if isempty(pool)
    cluster = parcluster('local');
    numWorkers = min(requested,cluster.NumWorkers);
    pool = parpool(cluster,numWorkers);
end
numWorkers = min(requested,pool.NumWorkers);
if numWorkers < requested
    warning('simulation_pool:WorkerLimit','Requested %d workers; using %d.',requested,numWorkers);
end
end
