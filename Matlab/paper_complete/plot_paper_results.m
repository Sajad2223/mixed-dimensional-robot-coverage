function plot_paper_results(results, outputDir, saveEps, satelliteBackground, panels)
%PLOT_PAPER_RESULTS Plot deployment, cost, status, and battery histories.
%
%   PLOT_PAPER_RESULTS(results) accepts the result returned by
%   run_paper_simulation, or a MAT-file containing a variable named result.
%
%   panels selects what to draw, from 'deployment', 'trajectories',
%   'history', 'payload', and 'stateControl' (default: all). 'payload' and
%   'stateControl' also write one legend per robot group (*_ground_legend,
%   *_aerial_legend), shared by that group's panels.

    if nargin < 2
        outputDir = '';
    end
    if nargin < 4
        satelliteBackground = [];
    end
    if nargin < 5 || isempty(panels)
        panels = {'deployment', 'trajectories', 'history', 'payload', 'stateControl'};
    end
    if nargin < 3
        saveEps = [];
    end

    if ischar(results) || isstring(results)
        loaded = load(char(results));
        if isfield(loaded, 'result')
            results = loaded.result;
        else
            error('MAT-file must contain a variable named result.');
        end
    end

    if isfield(results, 'hybrid') || isfield(results, 'mixed')
        fields = fieldnames(results);
        for k = 1:numel(fields)
            plot_paper_results(results.(fields{k}), outputDir, saveEps, satelliteBackground, panels);
        end
        return;
    end

    if isempty(saveEps)
        saveEps = true;
        if isstruct(results) && isfield(results, 'options') && isfield(results.options, 'saveEps')
            saveEps = logical(results.options.saveEps);
        end
    else
        saveEps = logical(saveEps);
    end

    if ~isempty(outputDir) && ~exist(outputDir, 'dir')
        mkdir(outputDir);
    end

    if ismember('deployment', panels)
        plot_deployment(results, 1, 'initial', outputDir, saveEps);
        plot_deployment(results, numel(results.history), 'final', outputDir, saveEps);
    end
    if ismember('trajectories', panels)
        plot_agent_trajectories(results, outputDir, saveEps, satelliteBackground);
    end
    if ismember('history', panels)
        plot_cost_status_battery(results, outputDir, saveEps);
    end
    if ismember('payload', panels)
        plot_payload_history(results, outputDir, saveEps);
    end
    if ismember('stateControl', panels) && should_plot_state_control(results)
        plot_state_control_history(results, outputDir, saveEps);
    end
    if any(ismember({'payload', 'stateControl'}, panels))
        plot_group_legends(results, outputDir, saveEps);
    end
end

function plot_deployment(result, historyIndex, tag, outputDir, saveEps)
    env = result.environment;
    snap = result.history(historyIndex);
    colors = agent_colors(result.agents.N);
    metersPerUnit = meters_per_unit(result);
    nodesMeters = env.nodes * metersPerUnit;
    positionsMeters = snap.positions * metersPerUnit;
    fieldWidth = max(nodesMeters(:, 1)) - min(nodesMeters(:, 1));
    fieldHeight = max(nodesMeters(:, 2)) - min(nodesMeters(:, 2));
    labelOffset = 0.012 * max(max(fieldWidth, fieldHeight), 1);
    displayNodeMask = deployment_visible_node_mask(env);
    assignment = deployment_assignment_for_display(result, historyIndex);

    fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 7.16 4.90]);
    hold on;
    plot_environment(env, metersPerUnit, assignment, colors, displayNodeMask);
    legendHandles = gobjects(1, 0);
    legendLabels = {};
    [legendHandles, legendLabels] = add_legend_item(legendHandles, legendLabels, ...
        plot(nan, nan, '-', 'Color', [0.76 0.76 0.76], 'LineWidth', 0.7), 'graph');
    if has_mixed_region_overlay(env)
        [legendHandles, legendLabels] = add_legend_item(legendHandles, legendLabels, ...
            plot(nan, nan, 's', 'MarkerSize', 6, ...
                 'MarkerFaceColor', [0.84 0.70 0.78], 'MarkerEdgeColor', 'none', ...
                 'LineStyle', 'none'), '2-D regions');
    end
    if has_polygon_boundaries(env)
        [legendHandles, legendLabels] = add_legend_item(legendHandles, legendLabels, ...
            plot(nan, nan, 'k-', 'LineWidth', 1.0), 'region boundary');
    end

    unassigned = assignment == 0 & displayNodeMask;
    if any(unassigned)
        scatter(nodesMeters(unassigned, 1), nodesMeters(unassigned, 2), 10, [0.58 0.58 0.58], 'x', ...
            'HandleVisibility', 'off');
    end

    for i = 1:result.agents.N
        assigned = assignment == i & displayNodeMask;
        if any(assigned)
            scatter(nodesMeters(assigned, 1), nodesMeters(assigned, 2), 12, colors(i, :), ...
                'filled', 'HandleVisibility', 'off');
        end
    end

    if isfield(env, 'serviceDemandIdx') && ~isempty(env.serviceDemandIdx)
        serviced = false(size(env.nodes, 1), 1);
        if isfield(snap, 'servicedNodeMask') && ~isempty(snap.servicedNodeMask)
            serviced = snap.servicedNodeMask;
        end
        servicedDemandMask = serviced(env.serviceDemandIdx);
        servicedDemandMask = servicedDemandMask(:)';
        servicedDemand = env.serviceDemandIdx(servicedDemandMask);
        remainingDemand = env.serviceDemandIdx(~servicedDemandMask);
        servicedDemand = servicedDemand(displayNodeMask(servicedDemand));
        remainingDemand = remainingDemand(displayNodeMask(remainingDemand));
        if ~isempty(servicedDemand)
            hServiced = scatter(nodesMeters(servicedDemand, 1), nodesMeters(servicedDemand, 2), 18, 'k', 'o', 'LineWidth', 0.6);
            [legendHandles, legendLabels] = add_legend_item(legendHandles, legendLabels, hServiced, 'serviced demand');
        end
        if ~isempty(remainingDemand)
            hRemaining = scatter(nodesMeters(remainingDemand, 1), nodesMeters(remainingDemand, 2), 20, 'k', 'x', 'LineWidth', 0.8);
            [legendHandles, legendLabels] = add_legend_item(legendHandles, legendLabels, hRemaining, 'remaining demand');
        end
    elseif isfield(env, 'taskIdx') && ~isempty(env.taskIdx)
        visibleTasks = env.taskIdx(displayNodeMask(env.taskIdx));
        if ~isempty(visibleTasks)
            hTasks = scatter(nodesMeters(visibleTasks, 1), nodesMeters(visibleTasks, 2), 18, 'k', 'o', 'LineWidth', 0.6);
            [legendHandles, legendLabels] = add_legend_item(legendHandles, legendLabels, hTasks, 'service demand');
        end
    end

    chargePos = nodesMeters(result.agents.chargeIdx, :);
    scatter(chargePos(:, 1), chargePos(:, 2), 42, colors, 's', 'LineWidth', 1.0, 'HandleVisibility', 'off');
    [legendHandles, legendLabels] = add_legend_item(legendHandles, legendLabels, ...
        plot(nan, nan, 'ks', 'MarkerSize', 6, 'LineWidth', 1.0), 'charger');
    [legendHandles, legendLabels] = add_vehicle_category_legend_items(result, legendHandles, legendLabels);
    for i = 1:result.agents.N
        marker = 'o';
        if isfield(result.agents, 'isAerial') && result.agents.isAerial(i)
            marker = '^';
        end
        scatter(positionsMeters(i, 1), positionsMeters(i, 2), 54, colors(i, :), marker, ...
            'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 0.6, 'HandleVisibility', 'off');
    end

    for i = 1:result.agents.N
        text(positionsMeters(i, 1) + labelOffset, positionsMeters(i, 2) + labelOffset, agent_tex_label(i), ...
            'FontSize', 8, 'FontName', 'Times New Roman', 'Color', colors(i, :), 'Interpreter', 'tex');
    end

    xlabel('x (m)');
    ylabel('y (m)');
    axis equal;
    axis tight;
    apply_spatial_axis_padding(gca, [nodesMeters(displayNodeMask, :); positionsMeters], 0.035);
    box on;
    style_ieee_axes(gca, 8);
    grid(gca, 'off');
    lgd = legend(legendHandles, legendLabels, 'Location', 'southoutside', 'Orientation', 'horizontal');
    style_ieee_legend(lgd, min(4, numel(legendLabels)), 8);
    setappdata(fig, 'printScaled', true);
    hold off;

    save_if_requested(fig, outputDir, sprintf('%s_%s_deployment.png', env.kind, tag), saveEps);
end

function plot_agent_trajectories(result, outputDir, saveEps, satelliteBackground)
    env = result.environment;
    colors = agent_colors(result.agents.N);
    metersPerUnit = meters_per_unit(result);
    nodesMeters = env.nodes * metersPerUnit;
    fieldWidth = max(nodesMeters(:, 1)) - min(nodesMeters(:, 1));
    fieldHeight = max(nodesMeters(:, 2)) - min(nodesMeters(:, 2));
    labelOffset = 0.012 * max(max(fieldWidth, fieldHeight), 1);
    displayNodeMask = deployment_visible_node_mask(env);
    agentLabels = compact_agent_legend_labels(result);

    onSatellite = ~isempty(satelliteBackground);
    fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 7.16 4.90]);
    hold on;
    if onSatellite
        % Pixel rows run downward, so the first row sits at the larger y.
        image(gca, 'XData', satelliteBackground.xData, 'YData', satelliteBackground.yData, ...
            'CData', satelliteBackground.image, 'AlphaData', satelliteBackground.alpha, ...
            'HandleVisibility', 'off');
        set(gca, 'YDir', 'normal');
    end
    plot_trajectory_environment(env, metersPerUnit, displayNodeMask, onSatellite);

    % Each layer is drawn for every robot before the next, so later paths
    % never cover earlier markers or labels: outlines, paths, arrows,
    % markers, then labels.
    agentCount = result.agents.N;
    trajectories = cell(1, agentCount);
    for i = 1:agentCount
        trajectories{i} = agent_trajectory_path_meters(result, i, metersPerUnit);
    end
    drawn = find(~cellfun(@isempty, trajectories));
    isAerial = false(1, agentCount);
    if isfield(result.agents, 'isAerial')
        isAerial = logical(result.agents.isAerial);
    end

    if onSatellite
        for i = drawn
            draw_trajectory_segments(trajectories{i}, [1 1 1], '-', 2.6);
        end
    end

    trajectoryHandles = gobjects(1, agentCount);
    for i = 1:agentCount
        if ~ismember(i, drawn)
            trajectoryHandles(i) = plot(nan, nan);
            continue;
        end
        trajectoryMeters = trajectories{i};
        markerSpacing = max(1, floor(size(trajectoryMeters, 1) / 10));
        lineStyle = trajectory_line_style(i);
        draw_trajectory_segments(trajectoryMeters, colors(i, :), lineStyle);
        plot(trajectoryMeters(1:markerSpacing:end, 1), trajectoryMeters(1:markerSpacing:end, 2), ...
            '.', 'Color', colors(i, :), 'MarkerSize', 7, 'HandleVisibility', 'off', ...
            'Clipping', 'on');
        trajectoryHandles(i) = plot(nan, nan, ...
            'LineWidth', 1.15, 'Color', colors(i, :), ...
            'LineStyle', lineStyle, 'Marker', '.', 'MarkerSize', 7, ...
            'DisplayName', agentLabels{i});
    end

    for i = drawn
        draw_trajectory_arrows(trajectories{i}, colors(i, :), max(fieldWidth, fieldHeight), onSatellite);
    end

    for i = drawn
        startPoint = trajectories{i}(1, :);
        plot(startPoint(1), startPoint(2), 's', 'Color', colors(i, :), ...
            'MarkerFaceColor', 'w', 'MarkerSize', 5, 'LineWidth', 0.9, ...
            'HandleVisibility', 'off');
    end
    for i = drawn
        finalPoint = trajectories{i}(end, :);
        marker = 'o';
        if isAerial(i)
            marker = '^';
        end
        plot(finalPoint(1), finalPoint(2), marker, 'Color', 'k', ...
            'MarkerFaceColor', colors(i, :), 'MarkerSize', 6, 'LineWidth', 0.7, ...
            'HandleVisibility', 'off');
    end

    % Ground robots are labeled below their chargers and aerial robots above,
    % away from the paths that converge on the central block.
    for i = drawn
        finalPoint = trajectories{i}(end, :);
        if isAerial(i)
            labelPoint = finalPoint + [0, 1.5 * labelOffset];
            verticalAlignment = 'bottom';
        else
            labelPoint = finalPoint - [0, 1.5 * labelOffset];
            verticalAlignment = 'top';
        end
        if onSatellite
            % A white halo keeps the colored label readable over the image.
            for angle = 0:pi/4:7*pi/4
                text(labelPoint(1) + 0.25 * labelOffset * cos(angle), labelPoint(2) + 0.25 * labelOffset * sin(angle), ...
                    agent_tex_label(i), 'FontSize', 8, 'FontName', 'Times New Roman', 'Color', 'w', ...
                    'Interpreter', 'tex', 'HorizontalAlignment', 'center', 'VerticalAlignment', verticalAlignment);
            end
        end
        text(labelPoint(1), labelPoint(2), agent_tex_label(i), ...
            'FontSize', 8, 'FontName', 'Times New Roman', 'Color', colors(i, :), ...
            'Interpreter', 'tex', 'HorizontalAlignment', 'center', 'VerticalAlignment', verticalAlignment);
    end

    xlabel('x (m)');
    ylabel('y (m)');
    axis equal;
    axis tight;
    apply_spatial_axis_padding(gca, nodesMeters(displayNodeMask, :), 0.035);
    box on;
    style_ieee_axes(gca, 8);
    grid(gca, 'off');
    if onSatellite
        % The frame and ticks stay above the background image.
        set(gca, 'Layer', 'top');
    end
    lgd = legend(trajectoryHandles, agentLabels, 'Location', 'southoutside', 'Orientation', 'horizontal');
    style_ieee_legend(lgd, min(result.agents.N, 6), 8);
    setappdata(fig, 'printScaled', true);
    hold off;

    save_if_requested(fig, outputDir, sprintf('%s_agent_trajectories.png', env.kind), saveEps);
end

function assignment = deployment_assignment_for_display(result, historyIndex)
    assignment = result.history(historyIndex).assignment(:);
end

function plot_trajectory_environment(env, metersPerUnit, displayNodeMask, onSatellite)
    if nargin < 4
        onSatellite = false;
    end
    if onSatellite
        % A light wash and a white mesh mark the crop blocks on the image.
        for k = 1:numel(env.polygons)
            polygonMeters = env.polygons{k} * metersPerUnit;
            patch(polygonMeters(:, 1), polygonMeters(:, 2), [1 1 1], 'FaceAlpha', 0.28, ...
                'EdgeColor', 'none', 'HandleVisibility', 'off');
        end
        plot_graph_edges(env, metersPerUnit, displayNodeMask, [1 1 1 0.75]);
    else
        plot_graph_edges(env, metersPerUnit, displayNodeMask);
    end
    plot_region_boundaries(env, metersPerUnit);
end

function trajectoryMeters = agent_trajectory_path_meters(result, agentIdx, metersPerUnit)
    if trajectory_uses_direct_motion(result, agentIdx)
        trajectoryMeters = agent_trajectory_positions_meters(result.history, agentIdx, metersPerUnit);
        trajectoryMeters = trajectoryMeters(all(isfinite(trajectoryMeters), 2), :);
        return;
    end

    nodeTrace = agent_node_trace(result.history, agentIdx);
    nodeTrace = nodeTrace(isfinite(nodeTrace));
    nodeTrace = nodeTrace(:)';
    if isempty(nodeTrace)
        trajectoryMeters = zeros(0, 2);
        return;
    end

    pathNodes = nodeTrace(1);
    for k = 1:(numel(nodeTrace) - 1)
        segmentNodes = shortest_path_node_sequence(result.environment, nodeTrace(k), nodeTrace(k + 1));
        if isempty(segmentNodes)
            segmentNodes = nodeTrace(k:k+1);
        end
        if numel(segmentNodes) > 1
            pathNodes = [pathNodes, segmentNodes(2:end)]; %#ok<AGROW>
        end
    end

    trajectoryMeters = result.environment.nodes(pathNodes, :) * metersPerUnit;
end

function tf = trajectory_uses_direct_motion(result, agentIdx)
    tf = false;
    if isfield(result, 'options') && isfield(result.options, 'enableNMPC') && result.options.enableNMPC
        tf = true;
        return;
    end
    if isfield(result, 'agents') && isfield(result.agents, 'lowLevelControlEnabled') && result.agents.lowLevelControlEnabled
        tf = true;
        return;
    end
    if ~isfield(result.agents, 'isAerial') || numel(result.agents.isAerial) < agentIdx || ~result.agents.isAerial(agentIdx)
        return;
    end

    if isfield(result, 'options') && isfield(result.options, 'aerialUsesGraphMotion')
        tf = ~result.options.aerialUsesGraphMotion;
    elseif isfield(result.agents, 'aerialUsesGraphMotion')
        tf = ~result.agents.aerialUsesGraphMotion;
    end
end

function trajectoryMeters = agent_trajectory_positions_meters(history, agentIdx, metersPerUnit)
    trajectoryMeters = zeros(0, 2);
    for k = 1:numel(history)
        if k == 1 && isfield(history(k), 'positions') && size(history(k).positions, 1) >= agentIdx
            trajectoryMeters(end + 1, :) = history(k).positions(agentIdx, :) * metersPerUnit; %#ok<AGROW>
        end

        hasLowLevelPath = isfield(history(k), 'nmpcTrajectoryMeters') && ...
            numel(history(k).nmpcTrajectoryMeters) >= agentIdx && ...
            ~isempty(history(k).nmpcTrajectoryMeters{agentIdx});
        if hasLowLevelPath
            lowLevelPath = history(k).nmpcTrajectoryMeters{agentIdx};
            trajectoryMeters = [trajectoryMeters; lowLevelPath(:, 1:2)]; %#ok<AGROW>
        elseif k > 1 && isfield(history(k), 'positions') && size(history(k).positions, 1) >= agentIdx
            trajectoryMeters(end + 1, :) = history(k).positions(agentIdx, :) * metersPerUnit; %#ok<AGROW>
        end
    end

    if isempty(trajectoryMeters)
        trajectoryMeters = nan(numel(history), 2);
        return;
    end

    trajectoryMeters = trajectoryMeters(all(isfinite(trajectoryMeters), 2), :);
    if size(trajectoryMeters, 1) > 1
        keep = [true; sqrt(sum(diff(trajectoryMeters, 1, 1).^2, 2)) > 1e-9];
        trajectoryMeters = trajectoryMeters(keep, :);
    end
end

function nodeTrace = agent_node_trace(history, agentIdx)
    nodeTrace = nan(1, numel(history));
    for k = 1:numel(history)
        if isfield(history(k), 'nodeIdx') && numel(history(k).nodeIdx) >= agentIdx
            nodeTrace(k) = history(k).nodeIdx(agentIdx);
        end
    end
end

function pathNodes = shortest_path_node_sequence(env, startIdx, targetIdx)
    pathNodes = [];
    if startIdx == targetIdx
        pathNodes = startIdx;
        return;
    end
    if ~isfield(env, 'distances') || isinf(env.distances(startIdx, targetIdx))
        return;
    end

    current = startIdx;
    pathNodes = current;
    maxHops = size(env.nodes, 1) + 1;
    for hop = 1:maxHops
        if current == targetIdx
            return;
        end

        neighbors = env.neighborIdx{current};
        weights = env.neighborWeight{current};
        if isempty(neighbors)
            pathNodes = [];
            return;
        end

        shortestDistance = env.distances(current, targetIdx);
        targetDistances = env.distances(neighbors, targetIdx)';
        totalDistance = weights + targetDistances;
        onShortestPath = abs(totalDistance - shortestDistance) <= 1e-8;
        if any(onShortestPath)
            candidates = find(onShortestPath);
            [~, local] = min(targetDistances(candidates));
            chosenLocal = candidates(local);
        else
            [~, chosenLocal] = min(totalDistance);
        end

        nextNode = neighbors(chosenLocal);
        if any(pathNodes == nextNode)
            pathNodes = [];
            return;
        end
        current = nextNode;
        pathNodes(end + 1) = current; %#ok<AGROW>
    end

    if pathNodes(end) ~= targetIdx
        pathNodes = [];
    end
end

function draw_trajectory_segments(points, color, lineStyle, lineWidth)
    if nargin < 4
        lineWidth = 1.15;
    end
    for k = 1:(size(points, 1) - 1)
        if norm(points(k + 1, :) - points(k, :)) <= 1e-9
            continue;
        end
        plot(points(k:k+1, 1), points(k:k+1, 2), ...
            'Color', color, 'LineStyle', lineStyle, 'LineWidth', lineWidth, ...
            'HandleVisibility', 'off', 'Clipping', 'on');
    end
end

function draw_trajectory_arrows(points, color, fieldScale, outlined)
    if nargin < 4
        outlined = false;
    end
    if size(points, 1) < 2
        return;
    end

    deltas = diff(points, 1, 1);
    segmentLengths = sqrt(sum(deltas.^2, 2));
    cumulative = [0; cumsum(segmentLengths)];
    totalLength = cumulative(end);
    if totalLength <= 1e-9
        return;
    end

    arrowLength = max(0.0225 * fieldScale, 1.50);
    arrowWidth = 1.20 * arrowLength;
    if totalLength < 0.85 * arrowLength
        return;
    end

    arrowCount = min(2, max(1, floor(totalLength / max(0.60 * fieldScale, eps))));
    arrowDistances = linspace(0.22, 0.84, arrowCount + 2) * totalLength;
    arrowDistances = arrowDistances(2:end-1);

    for a = 1:numel(arrowDistances)
        tipDistance = min(totalLength, arrowDistances(a) + 0.35 * arrowLength);
        tailDistance = max(0, tipDistance - arrowLength);
        tip = point_on_polyline(points, cumulative, tipDistance);
        tail = point_on_polyline(points, cumulative, tailDistance);
        directionVector = tip - tail;
        directionLength = norm(directionVector);
        if directionLength <= 1e-9
            continue;
        end
        direction = directionVector / directionLength;

        normal = [-direction(2), direction(1)];
        base = tip - arrowLength * direction;
        left = base + 0.5 * arrowWidth * normal;
        right = base - 0.5 * arrowWidth * normal;

        edgeColor = 'none';
        if outlined
            edgeColor = [1 1 1];
        end
        patch([tip(1), left(1), right(1)], [tip(2), left(2), right(2)], color, ...
            'EdgeColor', edgeColor, 'LineWidth', 0.6, 'FaceAlpha', 0.95, ...
            'HandleVisibility', 'off', 'Clipping', 'on');
    end
end

function point = point_on_polyline(points, cumulative, distance)
    distance = min(max(distance, 0), cumulative(end));
    segmentIdx = find(cumulative(2:end) >= distance, 1, 'first');
    if isempty(segmentIdx)
        point = points(end, :);
        return;
    end

    segmentLength = cumulative(segmentIdx + 1) - cumulative(segmentIdx);
    if segmentLength <= 1e-12
        point = points(segmentIdx, :);
        return;
    end

    fraction = (distance - cumulative(segmentIdx)) / segmentLength;
    point = points(segmentIdx, :) + fraction * (points(segmentIdx + 1, :) - points(segmentIdx, :));
end

function plot_environment(env, metersPerUnit, assignment, colors, displayNodeMask)
    plot_graph_edges(env, metersPerUnit, displayNodeMask);
    plot_mixed_region_overlay(env, metersPerUnit);
    plot_partition_node_tiles(env, metersPerUnit, assignment, colors);
    plot_graph_edges(env, metersPerUnit, displayNodeMask);
    plot_region_boundaries(env, metersPerUnit);
end

function plot_graph_edges(env, metersPerUnit, displayNodeMask, edgeColor)
    nodesMeters = env.nodes * metersPerUnit;
    if nargin < 3 || isempty(displayNodeMask)
        displayNodeMask = true(size(nodesMeters, 1), 1);
    end
    if nargin < 4
        edgeColor = [0.80 0.80 0.80];
    end
    displayNodeMask = displayNodeMask(:);
    for k = 1:size(env.edges, 1)
        if ~displayNodeMask(env.edges(k, 1)) || ~displayNodeMask(env.edges(k, 2))
            continue;
        end
        p1 = nodesMeters(env.edges(k, 1), :);
        p2 = nodesMeters(env.edges(k, 2), :);
        plot([p1(1), p2(1)], [p1(2), p2(2)], '-', 'Color', edgeColor, ...
            'LineWidth', 0.45, 'HandleVisibility', 'off');
    end
end

function displayNodeMask = deployment_visible_node_mask(env)
    displayNodeMask = true(size(env.nodes, 1), 1);
    if ~isfield(env, 'kind') || ~strcmp(env.kind, 'mixed')
        return;
    end
    if ~isfield(env, 'nodeClass') || numel(env.nodeClass) ~= size(env.nodes, 1)
        return;
    end

    areaMask = env.nodeClass(:) == 1;
    connectorMask = ~areaMask;
    if isfield(env, 'preset') && strcmp(env.preset, 'complex')
        displayNodeMask(connectorMask) = true;
        return;
    end

    middleConnectorMask = visible_middle_connector_mask(env, connectorMask);
    displayNodeMask(connectorMask) = middleConnectorMask(connectorMask);
end

function middleConnectorMask = visible_middle_connector_mask(env, connectorMask)
    nodes = env.nodes;
    middleConnectorMask = false(size(nodes, 1), 1);
    connectorMask = connectorMask(:);
    if ~any(connectorMask)
        return;
    end

    axisTolerance = max(1e-9, 0.08 * characteristic_edge_spacing(env));
    middleConnectorMask(connectorMask) = ...
        abs(nodes(connectorMask, 1)) <= axisTolerance | ...
        abs(nodes(connectorMask, 2)) <= axisTolerance;
end

function spacing = characteristic_edge_spacing(env)
    spacing = 1;
    if ~isfield(env, 'edges') || isempty(env.edges) || ~isfield(env, 'nodes') || isempty(env.nodes)
        return;
    end

    edgeDelta = env.nodes(env.edges(:, 1), :) - env.nodes(env.edges(:, 2), :);
    edgeLengths = sqrt(sum(edgeDelta.^2, 2));
    edgeLengths = edgeLengths(edgeLengths > 1e-9);
    if ~isempty(edgeLengths)
        spacing = median(edgeLengths);
    end
end

function plot_mixed_region_overlay(env, metersPerUnit)
    if ~has_mixed_region_overlay(env)
        return;
    end

    pink = [0.93 0.55 0.64];
    blue = [0.47 0.84 0.93];
    alpha = 0.62;

    for k = 1:numel(env.polygons)
        poly = env.polygons{k};
        if isempty(poly)
            continue;
        end

        polyMeters = poly * metersPerUnit;
        if k == 1 && size(polyMeters, 1) == 4
            patch(polyMeters([1 3 4], 1), polyMeters([1 3 4], 2), pink, ...
                'FaceAlpha', alpha, 'EdgeColor', 'none', 'HandleVisibility', 'off');
            patch(polyMeters([1 2 3], 1), polyMeters([1 2 3], 2), blue, ...
                'FaceAlpha', alpha, 'EdgeColor', 'none', 'HandleVisibility', 'off');
        else
            patch(polyMeters(:, 1), polyMeters(:, 2), mixed_overlay_color(poly), ...
                'FaceAlpha', alpha, 'EdgeColor', 'none', 'HandleVisibility', 'off');
        end
    end
end

function plot_partition_node_tiles(env, metersPerUnit, assignment, colors)
    if nargin < 3 || isempty(assignment) || ~has_polygon_boundaries(env)
        return;
    end

    assignment = assignment(:);
    nodesMeters = env.nodes * metersPerUnit;
    if numel(assignment) ~= size(nodesMeters, 1)
        return;
    end

    tileSide = partition_tile_side(env, metersPerUnit);
    halfSide = 0.5 * tileSide;
    unassignedColor = [0.86 0.86 0.86];
    areaMask = true(size(assignment));
    if isfield(env, 'nodeClass') && numel(env.nodeClass) == numel(assignment)
        areaMask = env.nodeClass(:) == 1;
    end

    for k = 1:numel(env.polygons)
        poly = env.polygons{k};
        if isempty(poly)
            continue;
        end

        [in, on] = inpolygon(env.nodes(:, 1), env.nodes(:, 2), poly(:, 1), poly(:, 2));
        polygonNodeMask = areaMask & (in | on);
        if ~any(polygonNodeMask)
            continue;
        end

        polyMeters = poly * metersPerUnit;
        regionShape = polyshape(polyMeters(:, 1), polyMeters(:, 2), 'Simplify', false);
        draw_nearest_region_fill(nodesMeters, assignment, polygonNodeMask, colors, ...
                                 unassignedColor, regionShape, tileSide);

        unassignedIdx = find(polygonNodeMask & assignment == 0);
        draw_clipped_node_tiles(nodesMeters(unassignedIdx, :), halfSide, unassignedColor, regionShape);

        for i = 1:size(colors, 1)
            idx = find(polygonNodeMask & assignment == i);
            if ~isempty(idx)
                draw_clipped_node_tiles(nodesMeters(idx, :), halfSide, soften_color(colors(i, :), 0.25), regionShape);
            end
        end
    end
end

function draw_nearest_region_fill(nodesMeters, assignment, polygonNodeMask, colors, unassignedColor, regionShape, tileSide)
    sourceIdx = find(polygonNodeMask);
    if isempty(sourceIdx)
        return;
    end

    fillSide = tileSide;
    halfSide = 0.5 * fillSide;
    [xLimits, yLimits] = boundingbox(regionShape);
    xCenters = (xLimits(1) - halfSide):fillSide:(xLimits(2) + halfSide);
    yCenters = (yLimits(1) - halfSide):fillSide:(yLimits(2) + halfSide);

    sourcePoints = nodesMeters(sourceIdx, :);
    sourceAssignment = assignment(sourceIdx);
    for ix = 1:numel(xCenters)
        for iy = 1:numel(yCenters)
            center = [xCenters(ix), yCenters(iy)];
            fillTile = square_tile_polyshape(center, halfSide);
            clippedTile = intersect(fillTile, regionShape);
            if area(clippedTile) <= 1e-8
                continue;
            end

            nearestIdx = nearest_point_index(sourcePoints, center);
            agentIdx = sourceAssignment(nearestIdx);
            if agentIdx > 0 && agentIdx <= size(colors, 1)
                color = soften_color(colors(agentIdx, :), 0.25);
            else
                color = unassignedColor;
            end
            plot(clippedTile, 'FaceColor', color, 'FaceAlpha', 1.0, ...
                 'EdgeColor', 'none', 'HandleVisibility', 'off');
        end
    end
end

function idx = nearest_point_index(points, queryPoint)
    delta = points - queryPoint;
    [~, idx] = min(sum(delta.^2, 2));
end

function draw_clipped_node_tiles(points, halfSide, color, regionShape)
    if isempty(points)
        return;
    end

    for k = 1:size(points, 1)
        tile = square_tile_polyshape(points(k, :), halfSide);
        clippedTile = intersect(tile, regionShape);
        if area(clippedTile) > 1e-8
            plot(clippedTile, 'FaceColor', color, 'FaceAlpha', 1.0, ...
                'EdgeColor', 'none', 'HandleVisibility', 'off');
        end
    end
end

function tile = square_tile_polyshape(point, halfSide)
    x = point(1);
    y = point(2);
    tile = polyshape([x - halfSide, x + halfSide, x + halfSide, x - halfSide], ...
                     [y - halfSide, y - halfSide, y + halfSide, y + halfSide], ...
                     'Simplify', false);
end

function tileSide = partition_tile_side(env, metersPerUnit)
    defaultSide = 0.45 * metersPerUnit;
    if ~isfield(env, 'edges') || isempty(env.edges) || ~isfield(env, 'nodes') || isempty(env.nodes)
        tileSide = defaultSide;
        return;
    end

    edgeDelta = env.nodes(env.edges(:, 1), :) - env.nodes(env.edges(:, 2), :);
    edgeLengths = sort(sqrt(sum(edgeDelta.^2, 2)) * metersPerUnit);
    edgeLengths = edgeLengths(edgeLengths > 1e-9);
    if isempty(edgeLengths)
        tileSide = defaultSide;
    else
        shortEdgeCount = max(1, ceil(0.25 * numel(edgeLengths)));
        localSpacing = median(edgeLengths(1:shortEdgeCount));
        tileSide = 1.18 * localSpacing;
    end
end

function color = soften_color(color, whiteFraction)
    color = (1 - whiteFraction) * color + whiteFraction * [1 1 1];
end

function color = mixed_overlay_color(poly)
    centroid = mean(poly, 1);
    pink = [0.93 0.55 0.64];
    blue = [0.47 0.84 0.93];
    if centroid(1) < 0 || (abs(centroid(1)) < 1e-9 && centroid(2) > 0)
        color = pink;
    else
        color = blue;
    end
end

function plot_region_boundaries(env, metersPerUnit)
    if ~isfield(env, 'polygons')
        return;
    end

    for k = 1:numel(env.polygons)
        poly = env.polygons{k};
        if ~isempty(poly)
            poly = poly * metersPerUnit;
            plot([poly(:, 1); poly(1, 1)], [poly(:, 2); poly(1, 2)], 'k-', ...
                'LineWidth', 1.0, 'HandleVisibility', 'off');
        end
    end
end

function tf = has_mixed_region_overlay(env)
    tf = isfield(env, 'kind') && strcmp(env.kind, 'mixed') && has_polygon_boundaries(env);
end

function tf = has_polygon_boundaries(env)
    tf = false;
    if ~isfield(env, 'polygons')
        return;
    end
    for k = 1:numel(env.polygons)
        if ~isempty(env.polygons{k})
            tf = true;
            return;
        end
    end
end

function plot_cost_status_battery(result, outputDir, saveEps)
    timeSeconds = history_time_seconds(result);
    [timeAxis, timeLabel] = scaled_time_axis(timeSeconds);
    costs = [result.history.cost];
    N = result.agents.N;
    serviceCompletion = service_completion_history(result.history);
    agentLabels = compact_agent_legend_labels(result);
    status = zeros(numel(result.history), N);
    battery = zeros(numel(result.history), N);

    for k = 1:numel(result.history)
        status(k, :) = result.history(k).status;
        battery(k, :) = result.history(k).battery;
    end

    fig = print_size_figure(3.5, 6.35);
    axesList = stacked_axes(fig, 4, 1, 0.58);
    [axCost, axStatus, axService, axBattery] = deal(axesList(1), axesList(2), axesList(3), axesList(4));

    axes(axCost);
    plot(timeAxis, costs, 'LineWidth', 0.8, 'Color', [0.00 0.28 0.60], 'DisplayName', 'aggregate cost H');
    grid on;
    ylabel('H (weighted s^2)');
    style_ieee_axes(axCost);
    apply_tight_y_padding(axCost, costs, 0.04, false, true);

    axes(axStatus);
    hStatus = plot(timeAxis, status, 'LineWidth', 0.6);
    apply_line_colors(hStatus, agent_colors(N));
    apply_agent_line_styles(hStatus, 1:N);
    set_line_display_names(hStatus, agentLabels);
    grid on;
    ylim([-0.2 2.2]);
    set(gca, 'YTick', [0 1 2], 'YTickLabel', {'serve', 'return', 'charge'});
    hold on;
    plot_status_reference_lines(timeAxis);
    hold off;
    ylabel('status');
    style_ieee_axes(axStatus);

    axes(axService);
    plot(timeAxis, serviceCompletion, 'LineWidth', 0.8, 'Color', [0.00 0.45 0.18], 'DisplayName', 'service completion');
    grid on;
    ylim([0 1.05]);
    ylabel('service');
    style_ieee_axes(axService);

    axes(axBattery);
    hBattery = plot(timeAxis, battery, 'LineWidth', 0.65);
    apply_line_colors(hBattery, agent_colors(N));
    apply_agent_line_styles(hBattery, 1:N);
    set_line_display_names(hBattery, agentLabels);
    grid on;
    ylabel('battery (Wh)');
    style_ieee_axes(axBattery);
    apply_tight_y_padding(axBattery, battery(:), 0.04, false, true);
    finish_time_stack(axesList, 4, timeAxis, timeLabel, activity_end_time(result, timeAxis));

    lgd = legend(axBattery, hBattery, agentLabels, 'Orientation', 'horizontal');
    style_ieee_legend(lgd, min(N, 6));
    place_bottom_legend(fig, lgd);

    save_if_requested(fig, outputDir, sprintf('%s_cost_status_battery.png', result.environment.kind), saveEps);
end

function plot_payload_history(result, outputDir, saveEps)
    if ~should_plot_payload_history(result)
        return;
    end

    plot_payload_history_group(result, find(result.agents.isAerial), 'aerial', outputDir, saveEps);
    plot_payload_history_group(result, find(~result.agents.isAerial), 'ground', outputDir, saveEps);
end

function plot_payload_history_group(result, groupIdx, groupName, outputDir, saveEps, figureSize)
    if nargin < 6
        figureSize = [];
    end
    if isempty(groupIdx)
        return;
    end
    hasPayload = any(isfinite(result.payloadMassKgHist(groupIdx, :)), 2);
    groupIdx = groupIdx(hasPayload);
    if isempty(groupIdx)
        return;
    end

    timeSeconds = history_time_seconds(result);
    [timeAxis, timeLabel] = scaled_time_axis(timeSeconds);
    payloadKg = result.payloadMassKgHist(groupIdx, :)';
    cumulativeSprayKg = result.cumulativeSprayMassConsumedKg(groupIdx, :)';
    labels = compact_agent_legend_labels(result);
    labels = labels(groupIdx);
    colors = agent_colors(result.agents.N);
    colors = colors(groupIdx, :);

    % The group's legend sits in the bottom (spray) axes, the last subplot of
    % Figs. 5 and 6, and also identifies the state and control panels above.
    if isempty(figureSize)
        fig = print_size_figure(3.0, 4.80);
    else
        fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 figureSize]);
    end
    axesList = stacked_axes(fig, 2, 1, 0.36);
    [axPayload, axSpray] = deal(axesList(1), axesList(2));

    axes(axPayload);
    hPayload = plot(timeAxis, payloadKg, 'LineWidth', 0.7);
    apply_line_colors(hPayload, colors);
    apply_agent_line_styles(hPayload, groupIdx);
    set_line_display_names(hPayload, labels);
    grid on;
    ylabel('payload (kg)');
    style_ieee_axes(axPayload);
    apply_tight_y_padding(axPayload, payloadKg(:), 0.06, true, true);
    limit_y_ticks(axPayload, 3);

    axes(axSpray);
    hSpray = plot(timeAxis, cumulativeSprayKg, 'LineWidth', 0.7);
    apply_line_colors(hSpray, colors);
    apply_agent_line_styles(hSpray, groupIdx);
    set_line_display_names(hSpray, labels);
    grid on;
    ylabel('spray used (kg)');
    style_ieee_axes(axSpray);
    apply_tight_y_padding(axSpray, cumulativeSprayKg(:), 0.06, true, true);
    limit_y_ticks(axSpray, 3);
    finish_time_stack(axesList, 2, timeAxis, timeLabel, activity_end_time(result, timeAxis));

    % Cumulative spray only rises, so the lower right of this axes is empty.
    lgd = legend(axSpray, hSpray, labels, 'Location', 'southeast');
    style_ieee_legend(lgd, min(2, numel(groupIdx)));

    save_if_requested(fig, outputDir, sprintf('%s_%s_payload_history.png', result.environment.kind, groupName), saveEps);
end

function tf = should_plot_payload_history(result)
    tf = isfield(result, 'agents') && isfield(result.agents, 'isAerial') && ...
        isfield(result, 'payloadMassKgHist') && ~isempty(result.payloadMassKgHist) && ...
        isfield(result, 'cumulativeSprayMassConsumedKg') && ~isempty(result.cumulativeSprayMassConsumedKg) && ...
        any(isfinite(result.payloadMassKgHist(:)));
end

function plot_state_control_history(result, outputDir, saveEps)
    if result_uses_nmpc(result) && has_substep_control_history(result.history)
        modelHistory = model_state_control_history_matrices(result);
        if ~isempty(modelHistory.timeSeconds)
            plot_model_specific_state_control_history(result, modelHistory, outputDir, saveEps);
            return;
        end
    end

    [timeSeconds, xState, yState, uX, uY] = state_control_history_matrices(result);
    if isempty(timeSeconds)
        return;
    end

    [timeAxis, timeLabel] = scaled_time_axis(timeSeconds);
    N = result.agents.N;
    agentLabels = compact_agent_legend_labels(result);
    groupSize = 5;
    for firstAgent = 1:groupSize:N
        lastAgent = min(N, firstAgent + groupSize - 1);
        groupIdx = firstAgent:lastAgent;
        plot_state_history_group(result, timeAxis, timeLabel, xState, yState, groupIdx, agentLabels, outputDir, saveEps);
    end
    for firstAgent = 1:groupSize:N
        lastAgent = min(N, firstAgent + groupSize - 1);
        groupIdx = firstAgent:lastAgent;
        plot_control_history_group(result, timeAxis, timeLabel, uX, uY, groupIdx, agentLabels, outputDir, saveEps);
    end
end

function plot_state_history_group(result, timeAxis, timeLabel, xState, yState, groupIdx, agentLabels, outputDir, saveEps)
    colors = agent_colors(result.agents.N);
    groupLabels = agentLabels(groupIdx);

    fig = print_size_figure(3.0, 4.75);
    axesList = stacked_axes(fig, 2, 1, 0.58);
    [axX, axY] = deal(axesList(1), axesList(2));

    hX = plot(axX, timeAxis, xState(groupIdx, :)', 'LineWidth', 0.7);
    apply_line_colors(hX, colors(groupIdx, :));
    apply_agent_line_styles(hX, groupIdx);
    set_line_display_names(hX, groupLabels);
    ylabel(axX, 'x (m)');
    style_ieee_axes(axX);

    hY = plot(axY, timeAxis, yState(groupIdx, :)', 'LineWidth', 0.7);
    apply_line_colors(hY, colors(groupIdx, :));
    apply_agent_line_styles(hY, groupIdx);
    set_line_display_names(hY, groupLabels);
    ylabel(axY, 'y (m)');
    style_ieee_axes(axY);
    finish_time_stack(axesList, 2, timeAxis, timeLabel);

    lgd = legend(axY, hY, groupLabels, 'Orientation', 'horizontal');
    style_ieee_legend(lgd, numel(groupIdx));
    place_bottom_legend(fig, lgd);

    save_if_requested(fig, outputDir, ...
        sprintf('%s_state_history_agents_%d_%d.png', result.environment.kind, groupIdx(1), groupIdx(end)), saveEps);
end

function plot_control_history_group(result, timeAxis, timeLabel, uX, uY, groupIdx, agentLabels, outputDir, saveEps)
    colors = agent_colors(result.agents.N);
    groupLabels = agentLabels(groupIdx);
    inputMagnitude = abs([uX(groupIdx, :) uY(groupIdx, :)]);
    maxInput = max(inputMagnitude(:));
    if ~isfinite(maxInput) || maxInput <= 0
        maxInput = 1;
    end

    fig = print_size_figure(3.0, 4.75);
    axesList = stacked_axes(fig, 2, 1, 0.58);
    [axUx, axUy] = deal(axesList(1), axesList(2));

    hUx = plot(axUx, timeAxis, uX(groupIdx, :)', 'LineWidth', 0.7);
    apply_line_colors(hUx, colors(groupIdx, :));
    apply_agent_line_styles(hUx, groupIdx);
    set_line_display_names(hUx, groupLabels);
    ylabel(axUx, 'v_x (m/s)');
    set(axUx, 'YLim', [-1.05 1.05] .* maxInput);
    style_ieee_axes(axUx);

    hUy = plot(axUy, timeAxis, uY(groupIdx, :)', 'LineWidth', 0.7);
    apply_line_colors(hUy, colors(groupIdx, :));
    apply_agent_line_styles(hUy, groupIdx);
    set_line_display_names(hUy, groupLabels);
    ylabel(axUy, 'v_y (m/s)');
    set(axUy, 'YLim', [-1.05 1.05] .* maxInput);
    style_ieee_axes(axUy);
    finish_time_stack(axesList, 2, timeAxis, timeLabel);

    lgd = legend(axUy, hUy, groupLabels, 'Orientation', 'horizontal');
    style_ieee_legend(lgd, numel(groupIdx));
    place_bottom_legend(fig, lgd);

    save_if_requested(fig, outputDir, ...
        sprintf('%s_control_input_history_agents_%d_%d.png', result.environment.kind, groupIdx(1), groupIdx(end)), saveEps);
end

function modelHistory = model_state_control_history_matrices(result)
    history = result.history;
    N = result.agents.N;
    metersPerUnit = meters_per_unit(result);
    isAerial = agent_aerial_mask(result, N);
    groundIdx = find(~isAerial);
    aerialIdx = find(isAerial);

    modelHistory = struct();
    modelHistory.timeSeconds = [];
    modelHistory.groundIdx = groundIdx;
    modelHistory.aerialIdx = aerialIdx;
    modelHistory.groundX = [];
    modelHistory.groundY = [];
    modelHistory.groundThetaRad = [];
    modelHistory.groundSpeed = [];
    modelHistory.groundYawRate = [];
    modelHistory.aerialX = [];
    modelHistory.aerialY = [];
    modelHistory.aerialZ = [];
    modelHistory.aerialVx = [];
    modelHistory.aerialVy = [];
    modelHistory.aerialVz = [];
    modelHistory.aerialAx = [];
    modelHistory.aerialAy = [];
    modelHistory.aerialAz = [];

    if isempty(history)
        return;
    end

    initialPositions = history(1).positions .* metersPerUnit;
    modelHistory.timeSeconds = snapshot_time_seconds(result, history(1));
    if ~isempty(groundIdx)
        modelHistory.groundX = initialPositions(groundIdx, 1);
        modelHistory.groundY = initialPositions(groundIdx, 2);
        modelHistory.groundThetaRad = snapshot_agent_values(history(1), 'headingRad', groundIdx, 0);
        modelHistory.groundSpeed = zeros(numel(groundIdx), 1);
        modelHistory.groundYawRate = zeros(numel(groundIdx), 1);
    end
    if ~isempty(aerialIdx)
        modelHistory.aerialX = initialPositions(aerialIdx, 1);
        modelHistory.aerialY = initialPositions(aerialIdx, 2);
        modelHistory.aerialZ = snapshot_agent_values(history(1), 'altitudeMeters', aerialIdx, 0);
        initialVelocity = snapshot_agent_matrix(history(1), 'velocityMetersPerSecond', N, 2, 0);
        modelHistory.aerialVx = initialVelocity(aerialIdx, 1);
        modelHistory.aerialVy = initialVelocity(aerialIdx, 2);
        modelHistory.aerialVz = snapshot_agent_values(history(1), 'verticalVelocityMetersPerSecond', aerialIdx, 0);
        modelHistory.aerialAx = zeros(numel(aerialIdx), 1);
        modelHistory.aerialAy = zeros(numel(aerialIdx), 1);
        modelHistory.aerialAz = zeros(numel(aerialIdx), 1);
    end

    for k = 2:numel(history)
        previousSnap = history(k - 1);
        currentSnap = history(k);
        t0 = snapshot_time_seconds(result, previousSnap);
        t1 = snapshot_time_seconds(result, currentSnap);
        intervalSeconds = max(t1 - t0, eps);
        substeps = history_substep_count(currentSnap);
        substepDt = intervalSeconds ./ max(substeps, 1);
        localTime = t0 + (1:substeps) .* intervalSeconds ./ max(substeps, 1);

        if ~isempty(groundIdx)
            [xBlock, yBlock, thetaBlock, speedBlock, yawRateBlock] = ...
                ground_state_control_block(previousSnap, currentSnap, groundIdx, metersPerUnit, substeps, substepDt);
            modelHistory.groundX = [modelHistory.groundX xBlock]; %#ok<AGROW>
            modelHistory.groundY = [modelHistory.groundY yBlock]; %#ok<AGROW>
            modelHistory.groundThetaRad = [modelHistory.groundThetaRad thetaBlock]; %#ok<AGROW>
            modelHistory.groundSpeed = [modelHistory.groundSpeed speedBlock]; %#ok<AGROW>
            modelHistory.groundYawRate = [modelHistory.groundYawRate yawRateBlock]; %#ok<AGROW>
        end

        if ~isempty(aerialIdx)
            [xBlock, yBlock, zBlock, vxBlock, vyBlock, vzBlock, axBlock, ayBlock, azBlock] = ...
                aerial_state_control_block(previousSnap, currentSnap, aerialIdx, metersPerUnit, substeps, substepDt);
            modelHistory.aerialX = [modelHistory.aerialX xBlock]; %#ok<AGROW>
            modelHistory.aerialY = [modelHistory.aerialY yBlock]; %#ok<AGROW>
            modelHistory.aerialZ = [modelHistory.aerialZ zBlock]; %#ok<AGROW>
            modelHistory.aerialVx = [modelHistory.aerialVx vxBlock]; %#ok<AGROW>
            modelHistory.aerialVy = [modelHistory.aerialVy vyBlock]; %#ok<AGROW>
            modelHistory.aerialVz = [modelHistory.aerialVz vzBlock]; %#ok<AGROW>
            modelHistory.aerialAx = [modelHistory.aerialAx axBlock]; %#ok<AGROW>
            modelHistory.aerialAy = [modelHistory.aerialAy ayBlock]; %#ok<AGROW>
            modelHistory.aerialAz = [modelHistory.aerialAz azBlock]; %#ok<AGROW>
        end

        modelHistory.timeSeconds = [modelHistory.timeSeconds localTime]; %#ok<AGROW>
    end
end

function isAerial = agent_aerial_mask(result, N)
    isAerial = false(1, N);
    if isfield(result, 'agents') && isfield(result.agents, 'isAerial') && ~isempty(result.agents.isAerial)
        isAerial = logical(result.agents.isAerial(:)');
    elseif isfield(result, 'agents') && isfield(result.agents, 'vehicleType') && ~isempty(result.agents.vehicleType)
        vehicleType = result.agents.vehicleType;
        for i = 1:min(N, numel(vehicleType))
            if iscell(vehicleType)
                isAerial(i) = strcmpi(vehicleType{i}, 'aerial');
            else
                isAerial(i) = strcmpi(char(vehicleType(i)), 'aerial');
            end
        end
    end
    if numel(isAerial) < N
        isAerial(end + 1:N) = false;
    else
        isAerial = isAerial(1:N);
    end
end

function [xBlock, yBlock, thetaBlock, speedBlock, yawRateBlock] = ...
        ground_state_control_block(previousSnap, currentSnap, agentIdx, metersPerUnit, substeps, substepDt)
    agentCount = numel(agentIdx);
    xBlock = zeros(agentCount, substeps);
    yBlock = zeros(agentCount, substeps);
    thetaBlock = zeros(agentCount, substeps);
    speedBlock = zeros(agentCount, substeps);
    yawRateBlock = zeros(agentCount, substeps);

    for localIdx = 1:agentCount
        i = agentIdx(localIdx);
        trajectory = substep_trajectory_for_agent(previousSnap, currentSnap, i, metersPerUnit, substeps);
        controls = substep_control_input_for_agent(currentSnap, i, substeps, 2);
        theta = integrate_heading_trace(snapshot_agent_scalar(previousSnap, 'headingRad', i, 0), controls(:, 2), substepDt);

        xBlock(localIdx, :) = trajectory(:, 1)';
        yBlock(localIdx, :) = trajectory(:, 2)';
        thetaBlock(localIdx, :) = theta';
        speedBlock(localIdx, :) = controls(:, 1)';
        yawRateBlock(localIdx, :) = controls(:, 2)';
    end
end

function [xBlock, yBlock, zBlock, vxBlock, vyBlock, vzBlock, axBlock, ayBlock, azBlock] = ...
        aerial_state_control_block(previousSnap, currentSnap, agentIdx, metersPerUnit, substeps, substepDt)
    agentCount = numel(agentIdx);
    xBlock = zeros(agentCount, substeps);
    yBlock = zeros(agentCount, substeps);
    zBlock = zeros(agentCount, substeps);
    vxBlock = zeros(agentCount, substeps);
    vyBlock = zeros(agentCount, substeps);
    vzBlock = zeros(agentCount, substeps);
    axBlock = zeros(agentCount, substeps);
    ayBlock = zeros(agentCount, substeps);
    azBlock = zeros(agentCount, substeps);

    for localIdx = 1:agentCount
        i = agentIdx(localIdx);
        trajectory = substep_trajectory3d_for_agent(previousSnap, currentSnap, i, metersPerUnit, substeps);
        velocity = substep_velocity3d_for_agent(previousSnap, currentSnap, i, metersPerUnit, substeps, substepDt, trajectory);
        acceleration = substep_control_input_for_agent(currentSnap, i, substeps, 3);

        xBlock(localIdx, :) = trajectory(:, 1)';
        yBlock(localIdx, :) = trajectory(:, 2)';
        zBlock(localIdx, :) = trajectory(:, 3)';
        vxBlock(localIdx, :) = velocity(:, 1)';
        vyBlock(localIdx, :) = velocity(:, 2)';
        vzBlock(localIdx, :) = velocity(:, 3)';
        axBlock(localIdx, :) = acceleration(:, 1)';
        ayBlock(localIdx, :) = acceleration(:, 2)';
        azBlock(localIdx, :) = acceleration(:, 3)';
    end
end

function trajectory = substep_trajectory_for_agent(previousSnap, currentSnap, agentIdx, metersPerUnit, substeps)
    previousPositions = previousSnap.positions .* metersPerUnit;
    currentPositions = currentSnap.positions .* metersPerUnit;
    trajectory = snapshot_agent_cell_rows(currentSnap, 'nmpcTrajectoryMeters', agentIdx);
    if isempty(trajectory)
        trajectory = interpolate_endpoint_rows(previousPositions(agentIdx, :), currentPositions(agentIdx, :), substeps);
    else
        trajectory = resample_rows_with_columns(trajectory, substeps, 2);
    end
end

function trajectory = substep_trajectory3d_for_agent(previousSnap, currentSnap, agentIdx, metersPerUnit, substeps)
    previousPositions = previousSnap.positions .* metersPerUnit;
    currentPositions = currentSnap.positions .* metersPerUnit;
    previousAltitude = snapshot_agent_scalar(previousSnap, 'altitudeMeters', agentIdx, 0);
    currentAltitude = snapshot_agent_scalar(currentSnap, 'altitudeMeters', agentIdx, previousAltitude);
    trajectory = snapshot_agent_cell_rows(currentSnap, 'nmpcTrajectoryMeters', agentIdx);
    if isempty(trajectory)
        trajectory = interpolate_endpoint_rows([previousPositions(agentIdx, :), previousAltitude], ...
            [currentPositions(agentIdx, :), currentAltitude], substeps);
    else
        rawColumnCount = size(trajectory, 2);
        trajectory = resample_rows_with_columns(trajectory, substeps, 3);
        if rawColumnCount < 3
            altitudeRows = interpolate_endpoint_rows(previousAltitude, currentAltitude, substeps);
            trajectory(:, 3) = altitudeRows(:, 1);
        end
    end
end

function velocity = substep_velocity3d_for_agent(previousSnap, currentSnap, agentIdx, metersPerUnit, substeps, substepDt, trajectory3D)
    velocity = snapshot_agent_cell_rows(currentSnap, 'nmpcControlMetersPerSecond', agentIdx);
    if isempty(velocity)
        previousPosition = previousSnap.positions(agentIdx, :) .* metersPerUnit;
        previousAltitude = snapshot_agent_scalar(previousSnap, 'altitudeMeters', agentIdx, 0);
        velocity = diff([[previousPosition, previousAltitude]; trajectory3D], 1, 1) ./ max(substepDt, eps);
    else
        velocity = resample_rows_with_columns(velocity, substeps, 3);
    end
end

function velocity = substep_planar_velocity_for_agent(previousSnap, currentSnap, agentIdx, metersPerUnit, substeps, substepDt)
    velocity = snapshot_agent_cell_rows(currentSnap, 'nmpcControlMetersPerSecond', agentIdx);
    if isempty(velocity)
        trajectory = substep_trajectory_for_agent(previousSnap, currentSnap, agentIdx, metersPerUnit, substeps);
        previousPosition = previousSnap.positions(agentIdx, :) .* metersPerUnit;
        velocity = diff([previousPosition; trajectory], 1, 1) ./ max(substepDt, eps);
    else
        velocity = resample_rows_with_columns(velocity, substeps, 2);
    end
end

function controls = substep_control_input_for_agent(snap, agentIdx, substeps, controlDimension)
    controls = snapshot_agent_cell_rows(snap, 'nmpcControlInput', agentIdx);
    controls = resample_rows_with_columns(controls, substeps, controlDimension);
end

function rows = snapshot_agent_cell_rows(snap, fieldName, agentIdx)
    rows = [];
    if isfield(snap, fieldName)
        values = snap.(fieldName);
        if iscell(values) && numel(values) >= agentIdx
            rows = values{agentIdx};
        end
    end
end

function value = snapshot_agent_scalar(snap, fieldName, agentIdx, defaultValue)
    value = defaultValue;
    if isfield(snap, fieldName)
        values = snap.(fieldName);
        if isnumeric(values) && numel(values) >= agentIdx && ~isempty(values(agentIdx))
            value = values(agentIdx);
        end
    end
end

function values = snapshot_agent_values(snap, fieldName, agentIdx, defaultValue)
    values = defaultValue * ones(numel(agentIdx), 1);
    for localIdx = 1:numel(agentIdx)
        values(localIdx) = snapshot_agent_scalar(snap, fieldName, agentIdx(localIdx), defaultValue);
    end
end

function matrix = snapshot_agent_matrix(snap, fieldName, agentCount, columnCount, defaultValue)
    matrix = defaultValue * ones(agentCount, columnCount);
    if isfield(snap, fieldName)
        values = snap.(fieldName);
        if isnumeric(values) && ~isempty(values)
            rows = min(agentCount, size(values, 1));
            cols = min(columnCount, size(values, 2));
            matrix(1:rows, 1:cols) = values(1:rows, 1:cols);
        end
    end
end

function rows = resample_rows_with_columns(rows, rowCount, columnCount)
    if isempty(rows)
        rows = zeros(rowCount, columnCount);
        return;
    end
    rows = double(rows);
    if size(rows, 2) < columnCount
        rows = [rows zeros(size(rows, 1), columnCount - size(rows, 2))];
    elseif size(rows, 2) > columnCount
        rows = rows(:, 1:columnCount);
    end
    rows = resample_rows(rows, rowCount);
end

function theta = integrate_heading_trace(initialTheta, yawRate, sampleTime)
    theta = zeros(numel(yawRate), 1);
    currentTheta = initialTheta;
    for s = 1:numel(yawRate)
        currentTheta = wrap_to_pi_plot(currentTheta + yawRate(s) * sampleTime);
        theta(s) = currentTheta;
    end
end

function [zTrace, vzTrace] = integrate_vertical_trace(initialAltitude, initialVerticalVelocity, verticalAcceleration, sampleTime)
    zTrace = zeros(numel(verticalAcceleration), 1);
    vzTrace = zeros(numel(verticalAcceleration), 1);
    currentAltitude = initialAltitude;
    currentVelocity = initialVerticalVelocity;
    for s = 1:numel(verticalAcceleration)
        acceleration = verticalAcceleration(s);
        currentAltitude = currentAltitude + currentVelocity * sampleTime + 0.5 * acceleration * sampleTime^2;
        currentVelocity = currentVelocity + acceleration * sampleTime;
        zTrace(s) = currentAltitude;
        vzTrace(s) = currentVelocity;
    end
end

function angle = wrap_to_pi_plot(angle)
    angle = mod(angle + pi, 2 * pi) - pi;
end

function plot_model_specific_state_control_history(result, modelHistory, outputDir, saveEps)
    [timeAxis, timeLabel] = scaled_time_axis(modelHistory.timeSeconds);
    agentLabels = compact_agent_legend_labels(result);

    if ~isempty(modelHistory.groundIdx)
        plot_model_component_stack(result, timeAxis, timeLabel, ...
            {modelHistory.groundX, modelHistory.groundY, 180 / pi .* modelHistory.groundThetaRad}, ...
            {'x (m)', 'y (m)', '\theta (deg)'}, ...
            modelHistory.groundIdx, agentLabels, ...
            sprintf('%s_ground_state_history.png', result.environment.kind), outputDir, saveEps);

        plot_model_component_stack(result, timeAxis, timeLabel, ...
            {modelHistory.groundSpeed, modelHistory.groundYawRate}, ...
            {'v (m/s)', '\omega (rad/s)'}, ...
            modelHistory.groundIdx, agentLabels, ...
            sprintf('%s_ground_control_input_history.png', result.environment.kind), outputDir, saveEps);
    end

    if ~isempty(modelHistory.aerialIdx)
        plot_model_component_stack(result, timeAxis, timeLabel, ...
            {modelHistory.aerialX, modelHistory.aerialY, modelHistory.aerialZ, ...
             modelHistory.aerialVx, modelHistory.aerialVy, modelHistory.aerialVz}, ...
            {'x (m)', 'y (m)', 'z (m)', 'v_x (m/s)', 'v_y (m/s)', 'v_z (m/s)'}, ...
            modelHistory.aerialIdx, agentLabels, ...
            sprintf('%s_aerial_state_history.png', result.environment.kind), outputDir, saveEps);

        plot_model_component_stack(result, timeAxis, timeLabel, ...
            {modelHistory.aerialAx, modelHistory.aerialAy, modelHistory.aerialAz}, ...
            {'a_x (m/s^2)', 'a_y (m/s^2)', 'a_z (m/s^2)'}, ...
            modelHistory.aerialIdx, agentLabels, ...
            sprintf('%s_aerial_control_input_history.png', result.environment.kind), outputDir, saveEps);
    end
end

function plot_model_component_stack(result, timeAxis, timeLabel, componentData, componentLabels, agentIdx, agentLabels, fileName, outputDir, saveEps, figureSize)
    % figureSize [width height] in inches overrides the default size.
    if nargin < 11
        figureSize = [];
    end
    if isempty(componentData) || isempty(agentIdx)
        return;
    end

    colors = agent_colors(result.agents.N);
    groupLabels = agentLabels(agentIdx);
    panelCount = numel(componentData);
    % More than three panels go in two columns, filled column by column, so the
    % figure stays within a column height at print-size fonts. The group's
    % legend is drawn once by plot_group_legends.
    columnCount = 1 + (panelCount > 3);
    rowCount = ceil(panelCount / columnCount);
    if isempty(figureSize)
        figureHeight = min(9.2, max(3.5, 1.35 * rowCount + 1.2));
        fig = print_size_figure(3.0, figureHeight);
    else
        fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 figureSize]);
    end
    axesList = stacked_axes(fig, panelCount, columnCount, 0.36);

    for panelIdx = 1:panelCount
        ax = axesList(panelIdx);
        data = componentData{panelIdx};
        h = plot(ax, timeAxis, data', 'LineWidth', 0.7);
        apply_line_colors(h, colors(agentIdx, :));
        apply_agent_line_styles(h, agentIdx);
        set_line_display_names(h, groupLabels);
        ylabel(ax, componentLabels{panelIdx});
        yline(ax, 0, '-', 'Color', [0.70 0.70 0.70], 'LineWidth', 0.35, 'HandleVisibility', 'off');
        style_ieee_axes(ax);
        apply_tight_y_padding(ax, data, 0.055, true, true);
        limit_y_ticks(ax, 3);
    end
    finish_time_stack(axesList, rowCount, timeAxis, timeLabel, activity_end_time(result, timeAxis));

    save_if_requested(fig, outputDir, fileName, saveEps);
end

function tf = should_plot_state_control(result)
    tf = true;
    if isfield(result, 'options') && isfield(result.options, 'makeStateControlPlots') && ...
            ~isempty(result.options.makeStateControlPlots)
        tf = logical(result.options.makeStateControlPlots);
    end
end

function [timeSeconds, xState, yState, uX, uY] = state_control_history_matrices(result)
    history = result.history;
    N = result.agents.N;
    metersPerUnit = meters_per_unit(result);

    if has_substep_control_history(history)
        timeSeconds = snapshot_time_seconds(result, history(1));
        initialPositions = history(1).positions .* metersPerUnit;
        xState = initialPositions(:, 1);
        yState = initialPositions(:, 2);
        uX = zeros(N, 1);
        uY = zeros(N, 1);
        for k = 2:numel(history)
            t0 = snapshot_time_seconds(result, history(k - 1));
            t1 = snapshot_time_seconds(result, history(k));
            substeps = history_substep_count(history(k));
            localTime = t0 + (1:substeps) .* (t1 - t0) ./ max(substeps, 1);
            [xBlock, yBlock, uxBlock, uyBlock] = substep_state_control_block(history(k - 1), history(k), ...
                N, metersPerUnit, substeps, t1 - t0);
            timeSeconds = [timeSeconds localTime]; %#ok<AGROW>
            xState = [xState xBlock]; %#ok<AGROW>
            yState = [yState yBlock]; %#ok<AGROW>
            uX = [uX uxBlock]; %#ok<AGROW>
            uY = [uY uyBlock]; %#ok<AGROW>
        end
        return;
    end

    timeSeconds = history_time_seconds(result);
    sampleCount = numel(history);
    xState = zeros(N, sampleCount);
    yState = zeros(N, sampleCount);
    uX = zeros(N, sampleCount);
    uY = zeros(N, sampleCount);
    useStoredVelocity = result_uses_nmpc(result);
    for k = 1:sampleCount
        positions = history(k).positions .* metersPerUnit;
        xState(:, k) = positions(:, 1);
        yState(:, k) = positions(:, 2);
        if useStoredVelocity && isfield(history, 'velocityMetersPerSecond') && ~isempty(history(k).velocityMetersPerSecond)
            uX(:, k) = history(k).velocityMetersPerSecond(:, 1);
            uY(:, k) = history(k).velocityMetersPerSecond(:, 2);
        elseif k > 1
            dt = max(timeSeconds(k) - timeSeconds(k - 1), eps);
            uX(:, k) = (xState(:, k) - xState(:, k - 1)) ./ dt;
            uY(:, k) = (yState(:, k) - yState(:, k - 1)) ./ dt;
        end
    end
end

function tf = result_uses_nmpc(result)
    tf = false;
    if isfield(result, 'options') && isfield(result.options, 'enableNMPC') && ~isempty(result.options.enableNMPC)
        tf = logical(result.options.enableNMPC);
    elseif isfield(result, 'agents') && isfield(result.agents, 'lowLevelControlEnabled') && ~isempty(result.agents.lowLevelControlEnabled)
        tf = logical(result.agents.lowLevelControlEnabled);
    end
end

function tf = has_substep_control_history(history)
    tf = false;
    if ~isfield(history, 'nmpcControlMetersPerSecond')
        return;
    end
    for k = 1:numel(history)
        if isempty(history(k).nmpcControlMetersPerSecond)
            continue;
        end
        nonempty = cellfun(@(value) ~isempty(value), history(k).nmpcControlMetersPerSecond);
        if any(nonempty)
            tf = true;
            return;
        end
    end
end

function substeps = history_substep_count(snap)
    substeps = 1;
    if isfield(snap, 'nmpcSubsteps') && ~isempty(snap.nmpcSubsteps)
        substeps = max(1, max(snap.nmpcSubsteps(:)));
    elseif isfield(snap, 'nmpcTrajectoryMeters') && ~isempty(snap.nmpcTrajectoryMeters)
        rowCounts = cellfun(@(value) size(value, 1), snap.nmpcTrajectoryMeters);
        substeps = max(1, max(rowCounts));
    end
end

function [xBlock, yBlock, uxBlock, uyBlock] = substep_state_control_block(previousSnap, currentSnap, N, metersPerUnit, substeps, intervalSeconds)
    xBlock = zeros(N, substeps);
    yBlock = zeros(N, substeps);
    uxBlock = zeros(N, substeps);
    uyBlock = zeros(N, substeps);

    previousPositions = previousSnap.positions .* metersPerUnit;
    currentPositions = currentSnap.positions .* metersPerUnit;
    for i = 1:N
        trajectory = [];
        if isfield(currentSnap, 'nmpcTrajectoryMeters') && numel(currentSnap.nmpcTrajectoryMeters) >= i
            trajectory = currentSnap.nmpcTrajectoryMeters{i};
        end
        if isempty(trajectory)
            trajectory = interpolate_endpoint_rows(previousPositions(i, :), currentPositions(i, :), substeps);
        else
            trajectory = resample_rows(trajectory, substeps);
        end

        controls = [];
        if isfield(currentSnap, 'nmpcControlMetersPerSecond') && numel(currentSnap.nmpcControlMetersPerSecond) >= i
            controls = currentSnap.nmpcControlMetersPerSecond{i};
        end
        if isempty(controls)
            averageVelocity = (currentPositions(i, :) - previousPositions(i, :)) ./ max(intervalSeconds, eps);
            controls = repmat(averageVelocity, substeps, 1);
        else
            controls = resample_rows(controls, substeps);
        end

        xBlock(i, :) = trajectory(:, 1)';
        yBlock(i, :) = trajectory(:, 2)';
        uxBlock(i, :) = controls(:, 1)';
        uyBlock(i, :) = controls(:, 2)';
    end
end

function rows = interpolate_endpoint_rows(startPoint, endPoint, rowCount)
    alpha = (1:rowCount)' ./ max(rowCount, 1);
    rows = bsxfun(@plus, startPoint, bsxfun(@times, alpha, endPoint - startPoint));
end

function rows = resample_rows(rows, rowCount)
    rows = double(rows);
    if isempty(rows)
        rows = zeros(rowCount, 2);
        return;
    end
    if size(rows, 1) == rowCount
        return;
    end
    if size(rows, 1) == 1
        rows = repmat(rows, rowCount, 1);
        return;
    end

    source = 1:size(rows, 1);
    query = linspace(1, size(rows, 1), rowCount);
    resampled = zeros(rowCount, size(rows, 2));
    for col = 1:size(rows, 2)
        resampled(:, col) = interp1(source, rows(:, col), query, 'linear', 'extrap')';
    end
    rows = resampled;
end

function format_state_control_heatmap(ax, agentLabels)
    style_ieee_axes(ax);
    grid(ax, 'off');
    set(ax, 'YDir', 'normal', ...
            'YTick', 1:numel(agentLabels), ...
            'YTickLabel', agentLabels, ...
            'TickLabelInterpreter', 'tex');
end

function apply_colormap(ax, cmap)
    try
        colormap(ax, cmap);
    catch
        axes(ax); %#ok<LAXES>
        colormap(cmap);
    end
end

function set_color_limits(ax, limits)
    try
        caxis(ax, limits);
    catch
        axes(ax); %#ok<LAXES>
        caxis(limits);
    end
end

function cmap = sequential_colormap(count)
    if nargin < 1
        count = 128;
    end
    if exist('parula', 'file') || exist('parula', 'builtin')
        cmap = parula(count);
    else
        cmap = jet(count);
    end
end

function cmap = diverging_colormap(count)
    if nargin < 1
        count = 128;
    end
    count = max(3, count);
    half = floor(count / 2);
    blue = [0.13 0.35 0.72];
    white = [0.98 0.98 0.98];
    red = [0.75 0.12 0.18];
    lower = [linspace(blue(1), white(1), half)', ...
             linspace(blue(2), white(2), half)', ...
             linspace(blue(3), white(3), half)'];
    upper = [linspace(white(1), red(1), count - half)', ...
             linspace(white(2), red(2), count - half)', ...
             linspace(white(3), red(3), count - half)'];
    cmap = [lower; upper];
end

function serviceCompletion = service_completion_history(history)
    serviceCompletion = zeros(1, numel(history));
    hasServiceCompletion = isfield(history, 'serviceCompletionFraction');
    for k = 1:numel(history)
        if hasServiceCompletion && ~isempty(history(k).serviceCompletionFraction)
            serviceCompletion(k) = history(k).serviceCompletionFraction;
        else
            serviceCompletion(k) = 1;
        end
    end
end

function [legendHandles, legendLabels] = add_legend_item(legendHandles, legendLabels, handle, label)
    legendHandles = [legendHandles handle]; %#ok<AGROW>
    legendLabels{end + 1} = label; %#ok<AGROW>
end

function [legendHandles, legendLabels] = add_vehicle_category_legend_items(result, legendHandles, legendLabels)
    colors = agent_colors(result.agents.N);
    if isfield(result.agents, 'isAerial')
        groundIdx = find(~result.agents.isAerial, 1, 'first');
        aerialIdx = find(result.agents.isAerial, 1, 'first');
    else
        groundIdx = 1;
        aerialIdx = [];
    end

    if ~isempty(groundIdx)
        [legendHandles, legendLabels] = add_legend_item(legendHandles, legendLabels, ...
            plot(nan, nan, 'o', 'MarkerSize', 6, 'MarkerFaceColor', colors(groundIdx, :), ...
                 'MarkerEdgeColor', 'k', 'LineStyle', 'none'), 'ground vehicle');
    end
    if ~isempty(aerialIdx)
        [legendHandles, legendLabels] = add_legend_item(legendHandles, legendLabels, ...
            plot(nan, nan, '^', 'MarkerSize', 6, 'MarkerFaceColor', colors(aerialIdx, :), ...
                 'MarkerEdgeColor', 'k', 'LineStyle', 'none'), 'aerial vehicle');
    end
end

function labels = agent_legend_labels(result)
    N = result.agents.N;
    labels = cell(1, N);
    for i = 1:N
        labels{i} = agent_label(result, i);
    end
end

function labels = compact_agent_legend_labels(result)
    N = result.agents.N;
    labels = cell(1, N);
    for i = 1:N
        labels{i} = agent_tex_label(i);
    end
end

function label = agent_label(result, agentIdx)
    label = agent_tex_label(agentIdx);
    if isfield(result.agents, 'vehicleType') && numel(result.agents.vehicleType) >= agentIdx
        if iscell(result.agents.vehicleType)
            vehicleType = result.agents.vehicleType{agentIdx};
        else
            vehicleType = result.agents.vehicleType(agentIdx);
        end
        label = sprintf('%s (%s)', agent_tex_label(agentIdx), char(vehicleType));
    end
end

function label = agent_tex_label(agentIdx)
    label = sprintf('r_{%d}', agentIdx);
end

function set_line_display_names(lines, labels)
    for i = 1:min(numel(lines), numel(labels))
        set(lines(i), 'DisplayName', labels{i});
    end
end

function apply_line_colors(lines, colors)
    for i = 1:min(numel(lines), size(colors, 1))
        set(lines(i), 'Color', colors(i, :));
    end
end

function apply_line_styles(lines)
    styles = {'-', '--', ':', '-.', '-', '--', ':', '-.'};
    for i = 1:numel(lines)
        set(lines(i), 'LineStyle', agent_line_style(i));
    end
end

function apply_agent_line_styles(lines, agentIdx)
    for i = 1:min(numel(lines), numel(agentIdx))
        set(lines(i), 'LineStyle', agent_line_style(agentIdx(i)));
    end
end

function style = agent_line_style(agentIdx)
    styles = {'-', '--', ':', '-.', '-', '--', ':', '-.'};
    style = styles{mod(agentIdx-1, numel(styles)) + 1};
end

function style = trajectory_line_style(agentIdx)
    styles = {'-', '--', '-.', '-', '--', '-.', '-', '--'};
    style = styles{mod(agentIdx-1, numel(styles)) + 1};
end

function plot_status_reference_lines(timeSeconds)
    if isempty(timeSeconds)
        return;
    end
    xLimits = [min(timeSeconds), max(timeSeconds)];
    for level = 0:2
        plot(xLimits, [level level], ':', 'Color', [0.55 0.55 0.55], ...
            'LineWidth', 0.45, 'HandleVisibility', 'off');
    end
end

function [timeAxis, timeLabel] = scaled_time_axis(timeSeconds)
    if isempty(timeSeconds)
        timeAxis = timeSeconds;
        timeLabel = 'time (s)';
        return;
    end

    if max(abs(timeSeconds)) >= 300
        timeAxis = timeSeconds ./ 60;
        timeLabel = 'time (min)';
    else
        timeAxis = timeSeconds;
        timeLabel = 'time (s)';
    end
end

function textValue = fixed_decimal(value, precision)
    formatSpec = sprintf('%%.%df', precision);
    textValue = strrep(sprintf(formatSpec, value), ',', '.');
end

function colors = agent_colors(N)
    base = [
        0.0000 0.4470 0.6980  % blue
        0.8350 0.3690 0.0000  % vermillion
        0.9410 0.7060 0.0000  % golden yellow
        0.4700 0.1200 0.7600  % violet
        0.0000 0.6200 0.4510  % green
        0.3370 0.7060 0.9140  % sky blue
        0.8000 0.0000 0.4500  % magenta
        0.5200 0.3200 0.0800  % brown
        0.7000 0.0000 0.0800  % deep red
        0.4660 0.6740 0.1880  % olive green
        0.0000 0.6200 0.7600  % teal
        0.5600 0.3400 0.1400  % brown
    ];
    if N <= size(base, 1)
        colors = base(1:N, :);
    else
        colors = [base; distinguishable_extra_colors(N - size(base, 1))];
    end
end

function colors = distinguishable_extra_colors(count)
    if count <= 0
        colors = zeros(0, 3);
        return;
    end

    hue = mod((0:count-1)' * 0.61803398875 + 0.08, 1);
    saturation = 0.68 + 0.18 * mod((0:count-1)', 2);
    value = 0.70 + 0.18 * mod(floor((0:count-1)' / 2), 2);
    colors = hsv2rgb([hue, saturation, value]);
end

function axesList = stacked_axes(fig, panelCount, columnCount, bottomInches)
    % Time-series panels with small gaps, filled column by column. Margins are
    % fixed in inches so labels fit at print size; bottomInches holds the time
    % axis and any legend under the stack.
    figurePosition = get(fig, 'Position');
    left = 0.50;
    right = 0.08;
    top = 0.16;
    rowGap = 0.12;      % keeps edge tick labels of neighboring panels apart
    rowCount = ceil(panelCount / columnCount);
    plotWidth = (figurePosition(3) - right - columnCount * left) / columnCount;
    plotHeight = (figurePosition(4) - top - bottomInches - (rowCount - 1) * rowGap) / rowCount;
    axesList = gobjects(1, panelCount);
    for panelIdx = 1:panelCount
        column = ceil(panelIdx / rowCount);
        row = panelIdx - (column - 1) * rowCount;
        x = left + (column - 1) * (plotWidth + left);
        y = figurePosition(4) - top - row * plotHeight - (row - 1) * rowGap;
        axesList(panelIdx) = axes(fig, 'Units', 'inches', 'Position', [x y plotWidth plotHeight]);
    end
end

function finish_time_stack(axesList, rowCount, timeAxis, timeLabel, xEnd)
    % Shared time axis: tick labels and the time label only under each column.
    % xEnd, when given, ends the axis there instead of at the last sample.
    if nargin < 5 || isempty(xEnd)
        xEnd = max(timeAxis);
    end
    if numel(axesList) > 1
        linkaxes(axesList, 'x');
    end
    if numel(timeAxis) > 1
        xlim(axesList(end), [min(timeAxis), xEnd]);
    end
    for panelIdx = 1:numel(axesList)
        if mod(panelIdx, rowCount) == 0 || panelIdx == numel(axesList)
            style = paper_figure_style();
            xlabel(axesList(panelIdx), timeLabel, 'FontName', 'Times New Roman', 'FontSize', style.fontSize);
        else
            set(axesList(panelIdx), 'XTickLabel', []);
        end
    end
end

function xEnd = activity_end_time(result, timeAxis)
    % End of the time axis for the history panels (Figs. 4-6): the first
    % multiple of 50 time units at or after the last sample in which a robot
    % moves, changes mode, or changes payload. After that sample the run only
    % holds the parked robots at their chargers (the batteries may still
    % finish charging), so the rest of the stored horizon is left out.
    xEnd = max(timeAxis);
    history = result.history;
    K = numel(history);
    if K < 2
        return;
    end
    lastActive = 1;
    for k = 2:K
        moved = any(abs(history(k).positions(:) - history(k - 1).positions(:)) > 1e-9);
        modeChanged = any(history(k).status(:) ~= history(k - 1).status(:));
        payloadChanged = false;
        if isfield(result, 'payloadMassKgHist') && size(result.payloadMassKgHist, 2) >= k
            payloadChanged = any(abs(result.payloadMassKgHist(:, k) - result.payloadMassKgHist(:, k - 1)) > 1e-9);
        end
        if moved || modeChanged || payloadChanged
            lastActive = k;
        end
    end
    % The state and control panels pass a finer substep time axis, so the
    % active time is read from the high-level samples, in the same units.
    historyAxis = scaled_time_axis(history_time_seconds(result));
    xEnd = min(max(timeAxis), 50 * ceil(historyAxis(lastActive) / 50));
end

function place_bottom_legend(fig, lgd)
    % Centered under the time label, inside the bottom margin of stacked_axes.
    set(lgd, 'Units', 'inches');
    figurePosition = get(fig, 'Position');
    legendPosition = get(lgd, 'Position');
    set(lgd, 'Position', [(figurePosition(3) - legendPosition(3)) / 2, 0.02, ...
        legendPosition(3), legendPosition(4)]);
end

function plot_group_legends(result, outputDir, saveEps)
    % One legend per robot group, shared by that group's state, control, and
    % payload panels, with the same colors and line styles as those panels.
    labels = compact_agent_legend_labels(result);
    colors = agent_colors(result.agents.N);
    isAerial = agent_aerial_mask(result, result.agents.N);
    groups = {find(~isAerial), 'ground'; find(isAerial), 'aerial'};
    for g = 1:size(groups, 1)
        agentIdx = groups{g, 1};
        if isempty(agentIdx)
            continue;
        end
        % The whole 3.0 in strip is exported, the width of the panels it sits
        % under, because a tight crop clips the label subscripts.
        fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 3.0 0.24]);
        ax = axes(fig, 'Visible', 'off');
        hold(ax, 'on');
        h = gobjects(1, numel(agentIdx));
        for k = 1:numel(agentIdx)
            h(k) = plot(ax, NaN, NaN, 'LineWidth', 0.7, 'Color', colors(agentIdx(k), :), ...
                'LineStyle', agent_line_style(agentIdx(k)));
        end
        lgd = legend(ax, h, labels(agentIdx), 'Orientation', 'horizontal');
        style_ieee_legend(lgd, numel(agentIdx));
        set(lgd, 'Units', 'inches');
        legendPosition = get(lgd, 'Position');
        set(lgd, 'Position', [(3.0 - legendPosition(3)) / 2, (0.24 - legendPosition(4)) / 2, ...
            legendPosition(3), legendPosition(4)]);
        save_if_requested(fig, outputDir, sprintf('%s_%s_legend.png', result.environment.kind, groups{g, 2}), ...
            saveEps, 'figure');
    end
end

function limit_y_ticks(ax, maxTicks)
    % Short stacked panels at print size fit about three readable y ticks.
    limits = ylim(ax);
    span = diff(limits);
    if ~(span > 0)
        return;
    end
    for step = 10 .^ floor(log10(span / maxTicks)) .* [1 2 2.5 5 10 20 25 50]
        ticks = ceil(limits(1) / step) * step : step : floor(limits(2) / step) * step;
        if numel(ticks) <= maxTicks
            yticks(ax, ticks);
            return;
        end
    end
end

function fig = print_size_figure(widthInches, designHeightInches)
    % Paper figures are drawn at the width they print at, so font sizes are
    % true point sizes. designHeightInches is the height at the former 7.16 in
    % width; the extra 12% leaves room for the larger text.
    heightInches = 1.12 * designHeightInches * widthInches / 7.16;
    fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 widthInches heightInches]);
end

function style_ieee_axes(ax, fontSize)
    % fontSize defaults to the printed paper size (paper_figure_style). The
    % Fig. 3 panels pass 8 because compose_fig3.py prints them at 0.87 scale.
    if nargin < 2 || isempty(fontSize)
        style = paper_figure_style();
        fontSize = style.fontSize;
    end
    set(ax, 'FontName', 'Times New Roman', ...
            'FontSize', fontSize, ...
            'LineWidth', 0.75, ...
            'TickDir', 'out', ...
            'Box', 'on', ...
            'Layer', 'bottom');
    grid(ax, 'on');
    ax.GridAlpha = 0.16;
    ax.MinorGridAlpha = 0.10;
    set(get(ax, 'Title'), 'FontName', 'Times New Roman', 'FontSize', fontSize, 'FontWeight', 'normal');
    set(get(ax, 'XLabel'), 'FontName', 'Times New Roman', 'FontSize', fontSize);
    set(get(ax, 'YLabel'), 'FontName', 'Times New Roman', 'FontSize', fontSize);
end

function style_ieee_legend(lgd, numColumns, fontSize)
    if isempty(lgd)
        return;
    end
    if nargin < 3
        fontSize = [];
    end
    apply_paper_legend_style(lgd, numColumns, fontSize);
end

function apply_spatial_axis_padding(ax, points, paddingFraction)
    if nargin < 3 || isempty(paddingFraction)
        paddingFraction = 0.035;
    end

    if isempty(points)
        return;
    end

    points = points(all(isfinite(points), 2), :);
    if isempty(points)
        return;
    end

    xMin = min(points(:, 1));
    xMax = max(points(:, 1));
    yMin = min(points(:, 2));
    yMax = max(points(:, 2));
    xSpan = xMax - xMin;
    ySpan = yMax - yMin;
    referenceSpan = max([xSpan, ySpan, 1]);
    if xSpan <= 0
        xSpan = referenceSpan;
    end
    if ySpan <= 0
        ySpan = referenceSpan;
    end

    xPad = paddingFraction * xSpan;
    yPad = paddingFraction * ySpan;
    set(ax, 'XLim', [xMin - xPad, xMax + xPad], ...
            'YLim', [yMin - yPad, yMax + yPad]);
end

function apply_tight_y_padding(ax, data, paddingFraction, expandLower, expandUpper)
    if nargin < 3 || isempty(paddingFraction)
        paddingFraction = 0.05;
    end
    if nargin < 4 || isempty(expandLower)
        expandLower = true;
    end
    if nargin < 5 || isempty(expandUpper)
        expandUpper = true;
    end

    data = data(:);
    data = data(isfinite(data));
    if isempty(data)
        return;
    end

    yLim = get(ax, 'YLim');
    if numel(yLim) ~= 2 || any(~isfinite(yLim)) || yLim(1) >= yLim(2)
        return;
    end

    dataMin = min(data);
    dataMax = max(data);
    ySpan = yLim(2) - yLim(1);
    dataSpan = dataMax - dataMin;
    if dataSpan <= 0
        pad = paddingFraction * max(abs(dataMax), 1);
    else
        pad = paddingFraction * dataSpan;
    end
    pad = max(pad, 0.01 * ySpan);

    gapThreshold = 0.025;
    lowerGap = (dataMin - yLim(1)) / ySpan;
    upperGap = (yLim(2) - dataMax) / ySpan;
    newLim = yLim;
    if expandLower && lowerGap < gapThreshold
        newLim(1) = dataMin - pad;
    end
    if expandUpper && upperGap < gapThreshold
        newLim(2) = dataMax + pad;
    end

    if newLim(1) < newLim(2) && any(newLim ~= yLim)
        set(ax, 'YLim', newLim);
    end
end

function timeSeconds = history_time_seconds(result)
    dt = time_step_seconds(result);
    timeSeconds = zeros(1, numel(result.history));
    hasTime = isfield(result.history, 'timeSeconds');
    for k = 1:numel(result.history)
        if hasTime && ~isempty(result.history(k).timeSeconds)
            timeSeconds(k) = result.history(k).timeSeconds;
        else
            timeSeconds(k) = result.history(k).iteration * dt;
        end
    end
end

function timeSeconds = snapshot_time_seconds(result, snap)
    if isfield(snap, 'timeSeconds') && ~isempty(snap.timeSeconds)
        timeSeconds = snap.timeSeconds;
    else
        timeSeconds = snap.iteration * time_step_seconds(result);
    end
end

function dt = time_step_seconds(result)
    dt = 1;
    if isfield(result, 'options') && isfield(result.options, 'dt') && ~isempty(result.options.dt)
        dt = result.options.dt;
    elseif isfield(result, 'environment') && isfield(result.environment, 'timeStepSeconds') && ~isempty(result.environment.timeStepSeconds)
        dt = result.environment.timeStepSeconds;
    end
end

function scale = meters_per_unit(result)
    scale = 10;
    if isfield(result, 'environment') && isfield(result.environment, 'metersPerUnit') && ~isempty(result.environment.metersPerUnit)
        scale = result.environment.metersPerUnit;
    elseif isfield(result, 'options') && isfield(result.options, 'metersPerUnit') && ~isempty(result.options.metersPerUnit)
        scale = result.options.metersPerUnit;
    end
end

function save_if_requested(fig, outputDir, fileName, saveEps, padding)
    % padding 'figure' exports the whole figure area instead of a tight crop.
    if nargin < 4
        saveEps = true;
    end
    paddingArgs = {};
    if nargin >= 5 && ~isempty(padding)
        paddingArgs = {'Padding', padding};
    end

    % Figures printed at 1:1 get the paper tick length; the Fig. 3 panels
    % (flag printScaled) are scaled in compose_fig3.py and keep MATLAB's.
    if ~isappdata(fig, 'printScaled')
        apply_paper_tick_length(fig);
    end
    if ~isempty(outputDir)
        [~, baseName, ~] = fileparts(fileName);
        pngPath = fullfile(outputDir, [baseName '.png']);
        set(fig, 'PaperPositionMode', 'auto');
        try
            exportgraphics(fig, pngPath, 'Resolution', 300, paddingArgs{:});
        catch
            saveas(fig, pngPath);
        end
        if saveEps
            epsPath = fullfile(outputDir, [baseName '.eps']);
            try
                exportgraphics(fig, epsPath, 'ContentType', 'vector', paddingArgs{:});
            catch
                print(fig, epsPath, '-depsc', '-painters');
            end
        end
    end
end
