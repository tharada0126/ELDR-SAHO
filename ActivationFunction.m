function H = ActivationFunction(Xs, act, weights, biases)
if strcmp(act,'sigmoid')
    H = 1 ./ (1 + exp(-(Xs * weights' + biases')));
    %H = H';
elseif strcmp(act,'gaussian')
    dists = pdist2(Xs, weights, 'squaredeuclidean');
    H = exp(-biases' .* dists);
elseif strcmp(act,'gaussiank')
    dists = pdist2(Xs, weights, 'squaredeuclidean');
    H = exp(-dists ./ (2 * biases^2));
elseif strcmp(act,'multiquadric')
    dists = pdist2(Xs, weights, 'squaredeuclidean');
    H = sqrt(dists + biases'.^2);
elseif strcmp(act, "mq_gau")
    num_half = length(biases) / 2;
    dists = pdist2(Xs, weights, 'squaredeuclidean');
    H_MQ = sqrt(dists(1:num_half,:) + biases(1:num_half)'.^2);
    H_GAU = exp(-biases((num_half+1):end)' .* dists((num_half+1):end));
    H = [H_MQ; H_GAU];
elseif strcmp(act,'rbf')
    dists = pdist2(Xs, weights, 'squaredeuclidean');
    H = exp(-dists ./ (biases'.^2));
elseif strcmp(act,'cubic')
    dists = pdist2(Xs, weights, 'euclidean');
    H = dists .^ 3;
elseif strcmp(act,'relu')
    X = (Xs * weights' + biases');
    H = X;
    H(X <= 0) = 0;
elseif strcmp(act,'softplus')
    X = (Xs * weights' + biases');
    H = log(1+exp(X));
elseif strcmp(act,'tanh')
    X = (Xs * weights' + biases');
    H = tanh(X);
end
end