function check_simulation_package()
% CHECK_SIMULATION_PACKAGE Fast checks without writing Monte Carlo results.
% Run before main_to_run on the machine hosting MATLAB.

thisDir = fileparts(mfilename('fullpath'));
addpath(thisDir);
suffixes = {'adaptive_probit_30_075','global','KF_Ltest','WangLi2013', ...
            'shallow_tree','score_enhanced_30_075'};
for d = 1:4
    for j = 1:numel(suffixes)
        entry = sprintf('simulate_DGP%d_%s',d,suffixes{j});
        assert(exist(fullfile(thisDir,[entry '.m']),'file')==2,'Missing %s.m',entry);
    end
    feval(sprintf('simulate_DGP%d_shallow_tree',d),'selftest');
end

% With the same data, split, and permutations, the dCov component in the
% combined test should agree with its corresponding original implementation.
n = 2000; k = 100;
cfg = struct('trainFraction',0.2,'M1Fraction',0.30,'M2Fraction',0.25,'Rperm',99);
for d = 1:4
    rng(100+d,'twister');
    X1 = 2*rand(n,1)-1;
    if d>=3
        X2 = 2*rand(n,1)-1;
        X = [X1,X2];
    else
        X = X1;
    end
    U = max(rand(n,1),realmin);
    switch d
        case 1
            Y = exp(X1/2).*(U.^(-1/2)-1);
        case 2
            alpha = 2+2*sqrt(3)*X1/sqrt(k);
            Y = (exp(X1/2)./U).^(1./alpha);
        case 3
            alpha = 2*exp(0.3*X1);
            Y = (exp(X2/2)./U).^(1./alpha);
        case 4
            delta = 0.5;
            g = (X1.*X2+0.5*(X2.^2-X1.^2)+(delta/2)*(X1.^3+X2.^3))/(1+delta);
            alpha = 2*exp(g);
            Y = U.^(-1./alpha);
    end
    rng(200+d,'twister');
    if d==4
        pBaseline = adaptive_balanced_dcov_probit_interaction_test(X,Y,k,cfg);
    else
        pBaseline = adaptive_balanced_dcov_probit_second_order(X,Y,k,cfg);
    end
    rng(200+d,'twister');
    [pCombined,info] = adaptive_score_enhanced_dcov_test(X,Y,k,cfg);
    assert(abs(info.pval_dcov-pBaseline)<1e-12, ...
        'DGP %d: baseline and combined dCov component differ.',d);
    pMin = min(info.pval_dcov,info.pval_score);
    assert(pCombined>=pMin-1e-12 && pCombined<=min(1,2*pMin)+1e-12, ...
        'DGP %d: combined p-value violates min-p bounds.',d);
    fprintf('DGP %d: paired baseline and combined checks passed.\n',d);
end
fprintf('All simulation-package checks passed.\n');
end
