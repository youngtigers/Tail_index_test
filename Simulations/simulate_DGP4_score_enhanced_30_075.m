function results = simulate_DGP4_score_enhanced_30_075(varargin)
% SIMULATE_DGP4_SCORE_ENHANCED_30_075
% DGP 4: power of the adaptive dCov test with the score enhancement of
% Appendix B under cubic-perturbed nonlinear heterogeneity.
%
%   h0(X1,X2) = X1*X2 + 0.5*(X2^2 - X1^2), delta = 0.5,
%   g(X1,X2) = [h0(X1,X2) + (delta/2)*(X1^3 + X2^3)]/(1+delta),
%   alpha_theta(X) = 2*exp(theta*g(X1,X2)), Y = U^(-1/alpha_theta(X)).
%
% The cubic terms are deliberately omitted from the second-order probit
% score. On [-1,1]^2, g is bounded in [-121/162, 1].
%
% Three tests are computed from the same split, tail sample, and permutations:
%   enhanced : combined test of Appendix B (minimum p-value)
%   dcov     : original adaptive two-group dCov test
%   score    : one-sided score correlation alone (diagnostic)
%
% The seeds and the order of random draws match the original driver, so the
% dcov column should reproduce the adaptive dCov entries in Table 5.
    %% User settings
    thisDir = fileparts(mfilename('fullpath'));
    addpath(thisDir);

    opt = simulation_run_options(varargin{:});
    numWorkers = simulation_pool(opt.NumWorkers);
    helperFile = fullfile(thisDir, 'adaptive_score_enhanced_dcov_test.m');
    if exist(helperFile, 'file') ~= 2
        error('adaptive_score_enhanced_dcov_test.m must be in the same folder.');
    end

    baseSeed = 2026100814;

    nList = [2000, 5000];
    kByN  = [100,  50; ...
             200, 100];
    thetaList = [0, 0.5, 1.0, 1.5];
    delta = 0.5;

    MC = opt.MC;
    Rperm = opt.Rperm;
    level  = 0.05;
    outName = 'DGP4_dcov_score_enhanced_30_075';

    cfg = struct( ...
        'trainFraction', 1/5, ...
        'M1Fraction', 0.30, ...
        'M2Fraction', 0.25, ...
        'Rperm', Rperm);

    fprintf('DGP 4: adaptive dCov with score enhancement\n');
    fprintf('Training: 20%% split; M1=30%% of training; M2=7.5%% of training\n');
    fprintf('MC=%d, permutations=%d\n\n', MC, Rperm);

    nDesigns = numel(nList)*size(kByN,2)*numel(thetaList);

    N_col            = zeros(nDesigns,1);
    K_col            = zeros(nDesigns,1);
    Param_col        = zeros(nDesigns,1);
    AlphaMin_col     = zeros(nDesigns,1);
    AlphaMax_col     = zeros(nDesigns,1);
    TrainN_col       = zeros(nDesigns,1);
    InferN_col       = zeros(nDesigns,1);
    M1_col           = zeros(nDesigns,1);
    M2_col           = zeros(nDesigns,1);
    Rate_col         = NaN(nDesigns,3);   % enhanced, dcov, score
    MCSE_col         = NaN(nDesigns,3);
    Diff_col         = NaN(nDesigns,1);   % enhanced minus dcov
    DiffSE_col       = NaN(nDesigns,1);   % paired standard error
    MeanCorr_col     = NaN(nDesigns,1);
    MeanScoreSd_col  = NaN(nDesigns,1);
    MeanMinW_col     = NaN(nDesigns,1);
    MeanMaxW_col     = NaN(nDesigns,1);
    Fail_col         = zeros(nDesigns,1);

    replications = cell(nDesigns,1);
    row = 0;
    tic;

    for in = 1:numel(nList)
        n = nList(in);
        for ik = 1:size(kByN,2)
            k = kByN(in,ik);
            for ip = 1:numel(thetaList)
                theta = thetaList(ip);
                row = row + 1;
                designID = row;

                pvalues    = NaN(MC,3);     % enhanced, dcov, score
                failed     = false(MC,1);
                errText    = cell(MC,1);
                corrRep    = NaN(MC,1);
                w1Rep      = NaN(MC,1);
                w2Rep      = NaN(MC,1);
                betaRep    = NaN(MC,6);
                scoreSdRep = NaN(MC,1);
                localWRep  = NaN(MC,2);

                fprintf('Running n=%d, k=%d, theta=%.2f ...\n', n, k, theta);

                parfor (rep = 1:MC, numWorkers)
                    rng(baseSeed + 100000*designID + rep, 'twister');

                    X1 = 2*rand(n,1) - 1;
                    X2 = 2*rand(n,1) - 1;
                    U = rand(n,1);
                    U(U==0) = realmin;

                    h0 = X1.*X2 + 0.5.*(X2.^2 - X1.^2);
                    g = (h0 + (delta/2).*(X1.^3 + X2.^3))./(1 + delta);
                    alpha = 2.*exp(theta.*g);
                    Y = U.^(-1./alpha);
                    X = [X1,X2];

                    try
                        [pval,info] = adaptive_score_enhanced_dcov_test(X, Y, k, cfg);
                        pvalues(rep,:) = [pval, info.pval_dcov, info.pval_score];
                        corrRep(rep) = info.stat_score;
                        w1Rep(rep) = info.training_w1;
                        w2Rep(rep) = info.training_w2;
                        betaRep(rep,:) = info.probit_beta.';
                        scoreSdRep(rep) = info.score_sd;
                        localWRep(rep,:) = info.local_w.';
                    catch ME
                        failed(rep) = true;
                        errText{rep} = ME.message;
                    end
                end

                used = ~failed & all(isfinite(pvalues),2);
                nUsed = sum(used);
                rejected = (pvalues <= level);

                mTrain = floor(cfg.trainFraction*n);
                M1 = floor(cfg.M1Fraction*mTrain);
                M2 = floor(cfg.M2Fraction*M1);

                N_col(row)      = n;
                K_col(row)      = k;
                Param_col(row)  = theta;
                AlphaMin_col(row) = 2*exp(-121*theta/162);
                AlphaMax_col(row) = 2*exp(theta);
                TrainN_col(row) = mTrain;
                InferN_col(row) = n - mTrain;
                M1_col(row)     = M1;
                M2_col(row)     = M2;
                Fail_col(row)   = MC - nUsed;

                if nUsed > 0
                    rr = mean(rejected(used,:),1);
                    dd = double(rejected(used,1)) - double(rejected(used,2));
                    Rate_col(row,:)      = rr;
                    MCSE_col(row,:)      = sqrt(rr.*(1-rr)/nUsed);
                    Diff_col(row)        = mean(dd);
                    DiffSE_col(row)      = std(dd,1)/sqrt(nUsed);
                    MeanCorr_col(row)    = mean(corrRep(used));
                    MeanScoreSd_col(row) = mean(scoreSdRep(used));
                    MeanMinW_col(row)    = mean(min(localWRep(used,:),[],2));
                    MeanMaxW_col(row)    = mean(max(localWRep(used,:),[],2));
                end
                if any(failed)
                    firstFail = find(failed, 1);
                    warning('%d replications failed. First message: %s', ...
                        sum(failed), errText{firstFail});
                end

                replications{row} = struct( ...
                    'n',n,'k',k,'theta',theta, ...
                    'pvalue_enhanced',pvalues(:,1), ...
                    'pvalue_dcov',pvalues(:,2), ...
                    'pvalue_score',pvalues(:,3), ...
                    'failed',failed,'score_correlation',corrRep, ...
                    'training_w1',w1Rep,'training_w2',w2Rep, ...
                    'probit_beta',betaRep,'score_sd',scoreSdRep, ...
                    'local_w_hat',localWRep);

                fprintf('  enhanced=%.4f, dcov=%.4f, score=%.4f, failures=%d/%d\n', ...
                    Rate_col(row,1), Rate_col(row,2), Rate_col(row,3), Fail_col(row), MC);
            end
        end
    end

    toc;

    results = table( ...
        N_col,K_col,Param_col,AlphaMin_col,AlphaMax_col,TrainN_col,InferN_col,M1_col,M2_col, ...
        Rate_col(:,1),MCSE_col(:,1),Rate_col(:,2),MCSE_col(:,2), ...
        Rate_col(:,3),MCSE_col(:,3),Diff_col,DiffSE_col,Fail_col, ...
        MeanCorr_col,MeanScoreSd_col,MeanMinW_col,MeanMaxW_col, ...
        'VariableNames', { ...
        'n','k','theta','alpha_min','alpha_max','training_n','inference_n','M1','M2', ...
        'rejection_enhanced','mcse_enhanced','rejection_dcov','mcse_dcov', ...
        'rejection_score','mcse_score','diff_enhanced_dcov','mcse_diff', ...
        'failures','mean_score_correlation','mean_score_sd', ...
        'mean_min_local_w_hat','mean_max_local_w_hat'});

    disp(results);
    writetable(results, [outName '_summary.xlsx'], 'Sheet', 'Summary');
    writetable(results, [outName '_results.csv']);

    settings = table( ...
        MC, Rperm, level, numWorkers, baseSeed, ...
        cfg.trainFraction, cfg.M1Fraction, cfg.M2Fraction, ...
        'VariableNames', { ...
        'MC_replications','permutations','nominal_level', ...
        'parallel_workers','base_seed','training_fraction', ...
        'M1_fraction_of_training','M2_fraction_of_M1'});
    writetable(settings, [outName '_summary.xlsx'], 'Sheet', 'Settings');

    save([outName '_replications.mat'], ...
        'replications','results','settings','nList','kByN', ...
        'thetaList', ...
        'MC','Rperm','level','cfg','numWorkers','baseSeed','-v7.3');

    if ~opt.MakePlots, return; end
    figure;
    panel = 0;
    for in = 1:numel(nList)
        for ik = 1:size(kByN,2)
            panel = panel + 1;
            subplot(numel(nList), size(kByN,2), panel);
            rows = (results.n==nList(in)) & (results.k==kByN(in,ik));
            xval = results.theta(rows);
            hold on;
            plot(xval, results.rejection_enhanced(rows), '-o', ...
                'LineWidth', 1.3, 'DisplayName', 'Enhanced');
            plot(xval, results.rejection_dcov(rows), '-s', ...
                'LineWidth', 1.3, 'DisplayName', 'Adaptive dCov');
            plot(xval, results.rejection_score(rows), ':^', ...
                'LineWidth', 1.1, 'DisplayName', 'Score only');
            yline(level, '--', 'HandleVisibility', 'off');
            title(sprintf('n=%d, k=%d', nList(in), kByN(in,ik)));
            xlabel('\theta');
            ylabel('Rejection frequency');
            ylim([0 1]);
            grid on;
            hold off;
            if panel == 1
                legend('Location', 'northwest');
            end
        end
    end
end
