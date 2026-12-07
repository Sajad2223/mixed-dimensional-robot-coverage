function background = georeference_satellite_background(backgroundFile, referencePanel, tickValues)
%GEOREFERENCE_SATELLITE_BACKGROUND Place a background image in field coordinates.
%
%   background = GEOREFERENCE_SATELLITE_BACKGROUND(backgroundFile, referencePanel)
%   reads a background image drawn pixel for pixel over referencePanel, a
%   deployment panel exported by plot_paper_results, and returns the image
%   with the field coordinates of its first and last pixel centers. The
%   outward axis ticks of the reference panel give the mapping.
%
%   tickValues are the tick values on both axes, in meters (default -400:100:400).

    if nargin < 3 || isempty(tickValues)
        tickValues = -400:100:400;
    end

    [image, ~, alpha] = imread(backgroundFile);
    reference = im2double(imread(referencePanel));
    if ~isequal([size(reference, 1) size(reference, 2)], [size(image, 1) size(image, 2)])
        error('georeference_satellite_background:Size', 'The background must match the reference panel in size.');
    end
    if isempty(alpha)
        alpha = ones(size(image, 1), size(image, 2));
    end

    [xMap, yMap] = axis_pixel_maps(reference, tickValues);
    background.image = image;
    background.alpha = im2double(alpha);
    background.xData = ([1 size(image, 2)] - xMap(2)) / xMap(1);
    background.yData = ([1 size(image, 1)] - yMap(2)) / yMap(1);
end

function [xMap, yMap] = axis_pixel_maps(image, tickValues)
    % Linear maps from meters to pixel columns and rows, fitted to the
    % outward ticks just outside the axes box.
    dark = max(image, [], 3) < 110 / 255;
    darkRows = find(mean(dark, 2) > 0.6);
    darkCols = find(mean(dark, 1) > 0.6);

    xTicks = run_centers(dark(darkRows(end) + 5, :));
    xTicks = xTicks(xTicks >= darkCols(1) & xTicks <= darkCols(end));
    yTicks = run_centers(dark(:, darkCols(1) - 5)');
    yTicks = yTicks(yTicks >= darkRows(1) & yTicks <= darkRows(end));
    if numel(xTicks) ~= numel(tickValues) || numel(yTicks) ~= numel(tickValues)
        error('georeference_satellite_background:Ticks', 'Found %d x ticks and %d y ticks, expected %d.', ...
            numel(xTicks), numel(yTicks), numel(tickValues));
    end
    xMap = polyfit(tickValues, xTicks, 1);
    yMap = polyfit(fliplr(tickValues), yTicks, 1);
end

function centers = run_centers(mask)
    edges = diff([0 mask 0]);
    starts = find(edges == 1);
    stops = find(edges == -1) - 1;
    centers = (starts + stops) / 2;
end
