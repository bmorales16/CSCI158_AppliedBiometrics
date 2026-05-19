%% Load Data
% Assuming you have two folders: 'training' and 'testing' containing facial images
trainingData = imageDatastore('CS158/celebrityData/Training/','IncludeSubfolders', true, 'LabelSource', 'foldernames');
testingData = imageDatastore('CS158/celebrityData/Testing/','IncludeSubfolders', true, 'LabelSource', 'foldernames');

%% Feature Extraction
% Define a standard image size
standardSize = [240, 240];  % Update to match the original image size or your preference

% Initialize arrays to hold features and labels
trainingFeatures = [];
trainingLabels = categorical();

% Loop through each image in the training dataset
while hasdata(trainingData)
    [img, info] = read(trainingData); % Read an image
    % Optionally resize, if needed, or process images as they are if already 240x240
    img = imresize(img, standardSize); % This line can be adjusted or removed if images are already correctly sized
    features = extractHOGFeatures(img); % Extract HOG features
    trainingFeatures = [trainingFeatures; features]; % Append features
    trainingLabels = [trainingLabels; info.Label];    % Append label
end

% Repeat for testing data
testingFeatures = [];
testingLabels = categorical();

while hasdata(testingData)
    [img, info] = read(testingData); % Read an image
    img = imresize(img, standardSize); % Adjust resizing as necessary
    features = extractHOGFeatures(img); % Extract HOG features
    testingFeatures = [testingFeatures; features]; % Append features
    testingLabels = [testingLabels; info.Label];    % Append label
end

%% Implement Weighted KNN Classifier
function predictedLabel = weightedKNNClassifier(trainingFeatures, trainingLabels, testFeatures, k)
    numTestSamples = size(testFeatures, 1);
    predictedLabel = categorical();  % Initialize as empty categorical array

    for i = 1:numTestSamples
        % Use the weighted KNN function for each test sample
        predictedLabel(i) = weightedKNN(trainingFeatures, trainingLabels, testFeatures(i, :), k);
    end
end

%% Function: Weighted KNN
function label = weightedKNN(data, labels, query, k)
    % Calculate the Euclidean distances from the query to all data points
    numSamples = size(data, 1);
    differences = data - repmat(query, numSamples, 1);
    distances = sqrt(sum(differences .^ 2, 2));

    [~, sortedIndices] = sort(distances);
    kNearestIndices = sortedIndices(1:k);

    % Get labels of the k nearest neighbors
    kNearestLabels = labels(kNearestIndices);
    kNearestDistances = distances(kNearestIndices);

    % Calculate weights
    weights = 1 ./ kNearestDistances;
    weights(isinf(weights)) = max(weights(~isinf(weights))); 

    % Calculate weighted votes
    uniqueLabels = unique(labels);
    weightedVotes = zeros(length(uniqueLabels), 1);

    for i = 1:length(uniqueLabels)
        weightedVotes(i) = sum(weights(kNearestLabels == uniqueLabels(i)));
    end

    [~, maxIndex] = max(weightedVotes);
    label = uniqueLabels(maxIndex);
end

%% Test the Classifier
k = 10;  % Optimal k value might need tuning
predictedLabels = weightedKNNClassifier(trainingFeatures, trainingLabels, testingFeatures, k);

%% Evaluate Performance
% Calculate the accuracy of predictions
correctPredictions = (predictedLabels == testingLabels);
accuracy = sum(correctPredictions) / numel(testingLabels) * 100;

% Display the accuracy
fprintf('Accuracy of the Weighted KNN Classifier: %.2f%%\n', accuracy);

% Compute and display the confusion matrix
confMat = confusionmat(testingLabels, predictedLabels);
disp('Confusion Matrix:');
disp(confMat);
