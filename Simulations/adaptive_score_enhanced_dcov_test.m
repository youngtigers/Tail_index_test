function [pval, info] = adaptive_score_enhanced_dcov_test(X, Y, k, cfg)
% ADAPTIVE_SCORE_ENHANCED_DCOV_TEST
% Adaptive two-group dCov test with the score-correlation enhancement of
% Appendix B.
%
% Steps 1-5 (sample split, probit score, median split, local tail selection)
% are the same as in ADAPTIVE_BALANCED_DCOV_PROBIT_SECOND_ORDER. Step 6
% computes two statistics on the pooled tail sample,
%   (a) the original dCov statistic between X and the log exceedances,
%   (b) the correlation between the learned score and the log exceedances
%       (one-sided, large positive values are evidence against H0),
% and calibrates the minimum of their permutation p-values with the same
% set of permutations.
%
% INPUTS
%   X   : n-by-d covariate matrix (a vector is treated as one covariate)
%   Y   : n-by-1 positive outcome vector
%   k   : total number of retained tail observations
%   cfg : structure with fields
%         .trainFraction : training fraction of the full sample
%         .M1Fraction    : M1 as a fraction of the training sample
%         .M2Fraction    : M2 as a fraction of M1
%         .Rperm         : number of random permutations
%
% OUTPUTS
%   pval : combined p-value. Reject H0 when pval <= level.
%   info : structure with, among others,
%         .pval_dcov  : p-value of the original adaptive dCov test
%         .pval_score : one-sided p-value of the score correlation
%         .stat_dcov  : observed squared distance covariance
%         .stat_score : observed score correlation
%
% RANDOM NUMBERS
%   The function calls RANDPERM once for the split and then once per
%   permutation, in the same order as the original function. With the same
%   seed, info.pval_dcov therefore reproduces the original p-value.
%
% Requires the Statistics and Machine Learning Toolbox for FITGLM.

    if isvector(X)
        X = X(:);
    end
    Y = Y(:);
    n = size(X,1);
    d = size(X,2);

    if numel(Y) ~= n
        error('X and Y must have the same number of observations.');
    end
    if any(~isfinite(X(:))) || any(~isfinite(Y)) || any(Y <= 0)
        error('X and Y must be finite, and Y must be positive.');
    end
    if ~(isscalar(k) && k == floor(k) && k >= 2)
        error('k must be an integer of at least 2.');
    end
    if ~all(isfield(cfg, {'trainFraction','M1Fraction','M2Fraction','Rperm'}))
        error('cfg is missing one or more required fields.');
    end

    % --------------------------------------------------------------
    % 1. Random training/inference split
    % --------------------------------------------------------------
    mTrain = floor(cfg.trainFraction*n);
    splitOrder = randperm(n);
    idxTrain = splitOrder(1:mTrain);
    idxInf   = splitOrder((mTrain+1):end);

    Xtr  = X(idxTrain,:);
    Ytr  = Y(idxTrain);
    Xinf = X(idxInf,:);
    Yinf = Y(idxInf);
    nInf = numel(idxInf);

    % --------------------------------------------------------------
    % 2. Two training thresholds
    % --------------------------------------------------------------
    M1 = floor(cfg.M1Fraction*mTrain);
    M2 = floor(cfg.M2Fraction*M1);

    if M1 < 10 || M2 < 1 || M2 >= M1 || M1 >= mTrain
        error('Invalid training-tail counts.');
    end

    [YtrDesc, orderTr] = sort(Ytr, 'descend');
    w1 = YtrDesc(M1+1);
    w2 = YtrDesc(M2+1);

    fitIdx = orderTr(1:M1);
    Xfit = Xtr(fitIdx,:);
    D = double(Ytr(fitIdx) > w2);

    % --------------------------------------------------------------
    % 3. Probit ranking model with generic second-order basis
    % --------------------------------------------------------------
    Qfit = second_order_basis(Xfit);
    Qinf = second_order_basis(Xinf);

    mdl = fitglm(Qfit, D, 'linear', ...
        'Distribution', 'binomial', 'Link', 'probit');

    pScore = predict(mdl, Qinf);
    pScore = pScore(:);

    if any(~isfinite(pScore))
        error('Nonfinite probit scores.');
    end

    % --------------------------------------------------------------
    % 4. Median score split on inference sample
    % --------------------------------------------------------------
    tieMatrix = [pScore, Xinf, (1:nInf)'];
    [~, scoreOrder] = sortrows(tieMatrix, 1:size(tieMatrix,2));

    nLow = floor(nInf/2);
    cellID = 2*ones(nInf,1);
    cellID(scoreOrder(1:nLow)) = 1;

    kCell = balanced_counts(k,2).';
    cellN = [sum(cellID==1); sum(cellID==2)];

    if any(cellN <= kCell)
        error('An inference cell has too few observations.');
    end

    % --------------------------------------------------------------
    % 5. Cellwise tail selection and local log exceedances
    % --------------------------------------------------------------
    Xe = NaN(k,d);
    Ze = NaN(k,1);
    Se = NaN(k,1);              % learned score of each retained observation
    wLocal = NaN(2,1);

    pos = 0;
    for j = 1:2
        idxCell = find(cellID == j);
        Xj = Xinf(idxCell,:);
        Yj = Yinf(idxCell);
        Sj = pScore(idxCell);
        kj = kCell(j);

        [YjDesc, ord] = sort(Yj, 'descend');
        wj = YjDesc(kj+1);
        top = ord(1:kj);

        sel = (pos+1):(pos+kj);
        Xe(sel,:) = Xj(top,:);
        Ze(sel)   = log(Yj(top)./wj);
        Se(sel)   = Sj(top);

        wLocal(j) = wj;
        pos = pos + kj;
    end

    % --------------------------------------------------------------
    % 6. Combined permutation test
    % --------------------------------------------------------------
    [pval, pDcov, pScoreCorr, statDcov, statScore] = ...
        combined_permutation_pvalue(Xe, Se, Ze, cfg.Rperm);

    info = struct();
    info.pval_dcov = pDcov;
    info.pval_score = pScoreCorr;
    info.stat_dcov = statDcov;
    info.stat_score = statScore;
    info.training_w1 = w1;
    info.training_w2 = w2;
    info.probit_beta = mdl.Coefficients.Estimate;
    info.probit_deviance = mdl.Deviance;
    info.score_sd = std(pScore);
    info.local_w = wLocal;
end


function [pComb, pDcov, pScore, statDcov, statScore] = ...
        combined_permutation_pvalue(X, S, Z, Rperm)
% Minimum-p-value combination of dCov and the score correlation.
% X, S, and Z hold the retained covariates, scores, and log exceedances.
% X and S stay fixed, and only Z is permuted.

    S = S(:);
    Z = Z(:);
    m = size(X,1);
    if numel(Z) ~= m || numel(S) ~= m
        error('X, S, and Z must have the same number of rows.');
    end

    A = double_center(pairwise_distance_matrix(X));
    B = double_center(pairwise_distance_matrix(Z));

    s = S - mean(S);
    z = Z - mean(Z);
    scale = norm(s)*norm(z);
    hasVariation = (max(S)-min(S) > 1e-12) && (max(Z)-min(Z) > 1e-12);

    % Entry 1 is the observed arrangement. Entries 2,...,Rperm+1 are the
    % random permutations. Both statistics use the same permutation.
    T1 = zeros(Rperm+1,1);
    T2 = zeros(Rperm+1,1);

    T1(1) = mean(A(:).*B(:));
    if hasVariation
        T2(1) = (s.'*z)/scale;
    end

    for b = 1:Rperm
        perm = randperm(m);
        Bp = B(perm,perm);
        T1(b+1) = mean(A(:).*Bp(:));
        if hasVariation
            T2(b+1) = (s.'*z(perm))/scale;
        end
    end

    statDcov  = T1(1);
    statScore = T2(1);

    % Marginal p-values of every arrangement, stored as integer counts.
    count1 = upper_tail_counts(T1);
    count2 = upper_tail_counts(T2);

    % Second step: rank the observed minimum among all minima. Integer
    % counts make the comparison exact. Ties count against rejection.
    countMin = min(count1, count2);

    pDcov  = count1(1)/(Rperm+1);
    pScore = count2(1)/(Rperm+1);
    pComb  = sum(countMin <= countMin(1))/(Rperm+1);
end


function counts = upper_tail_counts(T)
% counts(b) is the number of arrangements, including b itself, whose
% statistic is at least T(b). Rounding at 12 digits relative to the largest
% value treats arrangements that differ only by rounding error as ties.

    T = T(:);
    scale = max(abs(T));
    if scale > 0
        T = round(T./scale, 12);
    end
    counts = sum(T.' >= T, 2);
end


function Q = second_order_basis(X)
% Linear terms, squares, and all pairwise interactions; no intercept.
% FITGLM supplies the intercept automatically.

    [n,d] = size(X);
    nInt = d*(d-1)/2;
    Q = zeros(n, 2*d + nInt);

    col = 0;
    for j = 1:d
        col = col + 1;
        Q(:,col) = X(:,j);
        col = col + 1;
        Q(:,col) = X(:,j).^2;
    end

    for j = 1:(d-1)
        for ell = (j+1):d
            col = col + 1;
            Q(:,col) = X(:,j).*X(:,ell);
        end
    end
end


function counts = balanced_counts(total, J)
% Split an integer total as evenly as possible across J groups.

    counts = floor(total/J)*ones(1,J);
    r = mod(total,J);
    if r > 0
        counts(1:r) = counts(1:r) + 1;
    end
end


function D = pairwise_distance_matrix(X)
% Euclidean pairwise distance matrix.

    G = sum(X.^2,2);
    D2 = max(G + G.' - 2*(X*X.'), 0);
    D = sqrt(D2);
end


function A = double_center(D)
% Double-center a distance matrix.

    rowMean = mean(D,2);
    colMean = mean(D,1);
    grandMean = mean(D(:));
    A = D - rowMean - colMean + grandMean;
end
