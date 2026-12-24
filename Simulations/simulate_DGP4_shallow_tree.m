function results = simulate_DGP4_shallow_tree(varargin)
% SIMULATE_DGP4_SHALLOW_TREE Standalone locally balanced shallow-tree dCov.
% Cubic-perturbed rotated interaction, delta=0.5.
% Run without arguments or edit the settings below, as in the global scripts.
% Optional pilot: simulate_DGP4_shallow_tree('MC',10,'Rperm',19)
% Internal checks: simulate_DGP4_shallow_tree('selftest')
% Tree and dCov helpers are local; parallel runs use simulation_pool.m.
% MATLAB R2017b+, no Statistics and Machine Learning Toolbox required.
% Parallel Computing Toolbox is needed only when useParallel is true.

%% User settings
MC = 1000;
Rperm = 299;
level = 0.05;
numWorkers = 8;
useParallel = true;
baseSeed = 2026100814;
nList = [2000 5000];
kByN = [100 50;200 100];
parameterList = [0 .5 1 1.5];
trainingFraction = 0.20;
maxDepth = 2;
minLeafFraction = 0.05;
minLeafCount = 10;
outputDir = 'DGP4_shallow_tree_results';
name = 'DGP4';

if nargin==1 && strcmpi(varargin{1},'selftest')
    run_selftest(); results = table(); return;
end

%% Optional name/value overrides
p = inputParser;
addParameter(p,'MC',MC,@(v) isscalar(v) && v>=1 && v==floor(v));
addParameter(p,'Rperm',Rperm,@(v) isscalar(v) && v>=1 && v==floor(v));
addParameter(p,'Level',level,@(v) isscalar(v) && v>0 && v<1);
addParameter(p,'TrainingFraction',trainingFraction,@(v) isscalar(v) && v>0 && v<1);
addParameter(p,'MaxDepth',maxDepth,@(v) isscalar(v) && v>=0 && v==floor(v));
addParameter(p,'MinLeafFraction',minLeafFraction,@(v) isscalar(v) && v>=0 && v<=0.5);
addParameter(p,'MinLeafCount',minLeafCount,@(v) isscalar(v) && v>=1 && v==floor(v));
addParameter(p,'UseParallel',useParallel,@(v) islogical(v) && isscalar(v));
addParameter(p,'NumWorkers',numWorkers,@(v) isempty(v) || (isscalar(v) && v>=1 && v==floor(v)));
addParameter(p,'OutputDir',outputDir,@(v) ischar(v) || isstring(v));
addParameter(p,'NList',nList,@(v) isnumeric(v) && isvector(v) && all(v>=20) && all(v==floor(v)));
addParameter(p,'KByN',kByN,@(v) isnumeric(v) && ismatrix(v) && all(v(:)>=4) && all(v(:)==floor(v(:))));
parse(p,varargin{:}); opt = p.Results;
assert(size(opt.KByN,1)==numel(opt.NList),'KByN must have one row per NList entry.');

if opt.UseParallel
    if isempty(opt.NumWorkers), opt.NumWorkers = numWorkers; end
    opt.NumWorkers = simulation_pool(opt.NumWorkers);
    opt.UseParallel = opt.NumWorkers > 0;
end
if ~exist(opt.OutputDir,'dir'), mkdir(opt.OutputDir); end

%% Monte Carlo experiment
rows = cell(0,1); replications = cell(0,1); row = 0;
for in = 1:numel(opt.NList)
    n = opt.NList(in); m = floor(opt.TrainingFraction*n);
    M1 = floor(0.30*m); M2 = floor(0.25*M1);
    assert(M1> M2 && M2>=1,'Training sample is too small.');
    for ik = 1:size(opt.KByN,2)
        k = opt.KByN(in,ik);
        assert(floor((n-m)/2)>ceil(k/2), ...
            'Each inference group must have more observations than its tail count.');
        for ip = 1:numel(parameterList)
            parameter = parameterList(ip); row = row+1;
            % Same DGP, design ordering and data seed as the global files.
            % The random split is drawn AFTER generating X and Y.
            seeds = baseSeed+100000*row+(1:opt.MC);
            rep = cell(opt.MC,1);
            fprintf('%s: n=%d, k=%d, parameter=%g, MC=%d\n', ...
                name,n,k,parameter,opt.MC);
            if opt.UseParallel
                parfor (r = 1:opt.MC, opt.NumWorkers)
                    rep{r} = one_replication(name,n,k,parameter,seeds(r),opt);
                end
            else
                for r = 1:opt.MC
                    rep{r} = one_replication(name,n,k,parameter,seeds(r),opt);
                end
            end
            rep = vertcat(rep{:}); replications{row,1} = rep;
            rejection = mean([rep.pvalue]<=opt.Level);
            [amin,amax] = alpha_range(name,parameter,k);
            s = struct('dgp',string(name),'n',n,'k',k, ...
                'parameter',parameter,'alpha_min',amin,'alpha_max',amax, ...
                'rejection_rate',rejection,'mcse',sqrt(rejection*(1-rejection)/opt.MC), ...
                'mean_dcov2',mean([rep.dcov2]), ...
                'mean_w_low',mean(arrayfun(@(v) v.thresholds(1),rep)), ...
                'mean_w_high',mean(arrayfun(@(v) v.thresholds(2),rep)), ...
                'mean_median_tie_fraction',mean([rep.median_tie_fraction]), ...
                'median_tie_split_rate',mean([rep.median_tie_split]), ...
                'constant_score_rate',mean([rep.constant_score]), ...
                'mean_num_leaves',mean([rep.num_leaves]), ...
                'training_n',m,'training_tail_n',M1,'training_positive_n',M2, ...
                'min_leaf_size',max(opt.MinLeafCount,ceil(opt.MinLeafFraction*M1)), ...
                'max_depth',opt.MaxDepth,'MC',opt.MC,'permutations',opt.Rperm, ...
                'nominal_level',opt.Level);
            rows{row,1} = s;
            fprintf('  rejection=%.4f, MCSE=%.4f\n',rejection,s.mcse);
        end
    end
end

%% Save
results = struct2table(vertcat(rows{:}));
disp(results);
prefix = fullfile(opt.OutputDir,'DGP4_shallow_tree');
% Excel export follows the global-test scripts: Summary and Settings sheets.
excelFile = [prefix '_summary.xlsx'];
writetable(results,excelFile,'Sheet','Summary');
settings = table(opt.MC,opt.Rperm,opt.Level,opt.NumWorkers,baseSeed, ...
    opt.UseParallel,opt.TrainingFraction,opt.MaxDepth, ...
    opt.MinLeafFraction,opt.MinLeafCount, ...
    'VariableNames',{'MC_replications','permutations','nominal_level', ...
    'requested_parallel_workers','base_seed','use_parallel', ...
    'training_fraction','max_tree_depth','min_leaf_fraction','min_leaf_count'});
writetable(settings,excelFile,'Sheet','Settings');
writetable(results,[prefix '_results.csv']);
save([prefix '_replications.mat'],'results','replications','settings','opt', ...
    'parameterList','baseSeed','-v7.3');
fprintf('Excel results saved to: %s\n',excelFile);
end

function [X,logY] = generate_data(name,n,k,a) %#ok<INUSD>
% Generate only DGP4; draw order matches the corresponding global script.
X = [2*rand(n,1)-1,2*rand(n,1)-1];
U = rand(n,1); U(U==0) = realmin;
delta = .5; x1 = X(:,1); x2 = X(:,2);
g = (x1.*x2+.5*(x2.^2-x1.^2)+(delta/2)*(x1.^3+x2.^3))/(1+delta);
alpha = 2*exp(a*g); logY = -log(U)./alpha;
end

function out = one_replication(name,n,k,a,seed,opt)
rng(seed,'twister');
[X,logY] = generate_data(name,n,k,a);
perm = randperm(n); m = floor(opt.TrainingFraction*n);
tr = perm(1:m)'; infidx = perm(m+1:end)';
M1 = floor(.30*m); M2 = floor(.25*M1);
% Order by outcome and then ORIGINAL index for deterministic outcome ties.
[~,q] = sortrows([-logY(tr),tr],[1 2]); ranked = tr(q);
trainingTail = ranked(1:M1);
D = double(logY(trainingTail)>logY(ranked(M2+1)));
assert(sum(D)==M2,'Tied training outcomes require an explicit rank-label convention.');
minLeaf = max(opt.MinLeafCount,ceil(opt.MinLeafFraction*M1));
tree = fit_node(X(trainingTail,:),D,0,opt.MaxDepth,minLeaf);
scores = score_node(tree,X(infidx,:));
% Exact half split by lexicographic (score, covariates, original index).
[~,q] = sortrows([scores,X(infidx,:),infidx]); rankedInf = infidx(q);
ni = numel(infidx); cut = floor(ni/2); sortedScore = scores(q);
tieSplit = sortedScore(cut)==sortedScore(cut+1);
% Fraction of inference observations in the score block crossing the cut.
if tieSplit, tieFraction = mean(sortedScore==sortedScore(cut));
else, tieFraction = 0; end
groups = {rankedInf(1:cut),rankedInf(cut+1:end)};
counts = [ceil(k/2),floor(k/2)];
selected = zeros(k,1); Z = zeros(k,1); logW = zeros(1,2); pos = 0;
for j = 1:2
    idx = groups{j}; kj = counts(j);
    [~,q] = sortrows([-logY(idx),idx],[1 2]); idx = idx(q);
    logW(j) = logY(idx(kj+1));
    slots = pos+(1:kj); selected(slots) = idx(1:kj);
    % Keep the two LOCAL normalizations: cross-group distances require them.
    Z(slots) = logY(idx(1:kj))-logW(j); pos = pos+kj;
end
assert(numel(unique(selected))==k && all(Z>=0),'Invalid tail selection.');
[pval,stat] = permutation_dcov(X(selected,:),Z,opt.Rperm);
out = struct('seed',seed,'pvalue',pval,'dcov2',stat,'k_dcov2',k*stat, ...
    'thresholds',exp(logW),'log_thresholds',logW, ...
    'training_thresholds',exp(logY(ranked([M1+1 M2+1])))', ...
    'group_sizes',[cut ni-cut],'tail_counts',counts, ...
    'median_tie_fraction',tieFraction,'median_tie_split',tieSplit, ...
    'constant_score',all(scores==scores(1)),'num_leaves',leaf_count(tree));
end

function node = fit_node(X,D,depth,maxDepth,minLeaf)
% Greedy CART with empirical class proportions and weighted Gini impurity.
% Depth zero is the root: maxDepth=2 allows at most four terminal nodes.
node = struct('probability',mean(D),'feature',0,'threshold',NaN, ...
    'left',[],'right',[],'depth',depth,'sample_n',numel(D));
N = numel(D);
if depth>=maxDepth || N<2*minLeaf || all(D==D(1)), return; end
parentCost = N*2*mean(D)*(1-mean(D));
bestCost = parentCost; bestFeature = 0; bestThreshold = NaN;
for j = 1:size(X,2)
    [x,q] = sort(X(:,j)); y = D(q); cs = cumsum(y);
    cuts = (minLeaf:N-minLeaf)';
    cuts = cuts(x(cuts)<x(cuts+1));
    if isempty(cuts), continue; end
    nl = cuts; nr = N-cuts;
    pl = cs(cuts)./nl; pr = (cs(end)-cs(cuts))./nr;
    cost = 2*nl.*pl.*(1-pl)+2*nr.*pr.*(1-pr);
    [c,t] = min(cost); s = cuts(t);
    % Stable tie rule: lower feature index, then lower cut point wins.
    if c<bestCost-1e-12
        bestCost = c; bestFeature = j;
        bestThreshold = x(s)+(x(s+1)-x(s))/2;
    end
end
if bestFeature==0, return; end
left = X(:,bestFeature)<=bestThreshold;
node.feature = bestFeature; node.threshold = bestThreshold;
node.left = fit_node(X(left,:),D(left),depth+1,maxDepth,minLeaf);
node.right = fit_node(X(~left,:),D(~left),depth+1,maxDepth,minLeaf);
end

function score = score_node(node,X)
score = node.probability*ones(size(X,1),1);
if node.feature==0, return; end
left = X(:,node.feature)<=node.threshold;
score(left) = score_node(node.left,X(left,:));
score(~left) = score_node(node.right,X(~left,:));
end

function n = leaf_count(node)
if node.feature==0, n = 1;
else, n = leaf_count(node.left)+leaf_count(node.right); end
end

function [pval,Tobs] = permutation_dcov(X,Z,R)
A = centered_distances(X); B = centered_distances(Z); m = numel(Z);
Tobs = sum(sum(A.*B))/m^2; nge = 0;
for r = 1:R
    q = randperm(m); T = sum(sum(A.*B(q,q)))/m^2;
    nge = nge+(T>=Tobs);
end
pval = (1+nge)/(R+1);
end

function A = centered_distances(X)
if size(X,2)==1
    D = abs(X-X');
else
    s = sum(X.^2,2); D = sqrt(max(0,s+s'-2*(X*X')));
    D(1:size(D,1)+1:end) = 0;
end
A = D-mean(D,2)-mean(D,1)+mean(D(:));
end

function [lo,hi] = alpha_range(name,a,k) %#ok<INUSD>
lo = 2*exp(a*(-121/162)); hi = 2*exp(a);
end

function run_selftest()
% Non-mirror checks of depth restriction, terminal proportions and invariance.
x = (-3:.5:3)'; D = double(abs(x)>1);
tree = fit_node(x,D,0,2,2);
assert(leaf_count(tree)<=4);
assert(max_depth(tree)<=2);
assert(all(score_node(tree,x)==D),'Depth-two tree should recover two tails.');
constant = fit_node(x,ones(size(x)),0,2,2);
assert(constant.feature==0 && all(score_node(constant,x)==1));
difference = centered_distances(x)-centered_distances(x+17);
assert(max(abs(difference(:)))<1e-12);
z = [0;1;2;4]; X = [1 0;2 1;3 0;4 1];
rng(10); [p1,t1] = permutation_dcov(X,z,19);
rng(10); [p2,t2] = permutation_dcov(X,z+5,19);
assert(p1==p2 && abs(t1-t2)<1e-12);
opt = struct('TrainingFraction',.2,'MaxDepth',2, ...
    'MinLeafCount',10,'MinLeafFraction',.05,'Rperm',19);
for name = {'DGP4'}
    r1 = one_replication(name{1},2000,51,0,123,opt);
    r2 = one_replication(name{1},2000,51,0,123,opt);
    assert(isequaln(r1,r2),'Replications must be reproducible.');
    assert(isequal(r1.tail_counts,[26 25]) && sum(r1.group_sizes)==1600);
    assert(all(r1.thresholds>0) && r1.num_leaves<=4);
    assert(r1.pvalue>=1/20 && r1.pvalue<=1);
end
fprintf('DGP4 shallow-tree self-tests passed.\n');
end

function d = max_depth(node)
if node.feature==0, d = node.depth;
else, d = max(max_depth(node.left),max_depth(node.right)); end
end
