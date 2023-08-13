function output = rmse(data,estimate)

%data = [1 2 3 4]; % The actual values that we want to predict.
%estimate = [1 3 1 4]; % The values we actually predicted.

% % Variante 1
% rmse = rms(data - estimate);

% % Variante 2
% err = data - estimate; % First calculate the "error".
% sqErr = err.^2; % Then "square" the "error".
% meanSqErr = mean(sqErr); % Then take the "mean" of the "square-error".
% rootMeanSquareError = sqrt(meanSqErr); % Then take the "root" of the "mean-square-error" to get the root-mean-square-error!
% output = rootMeanSquareError;

output = sqrt(sum((data(:) - estimate(:)).^2 / numel(data)));