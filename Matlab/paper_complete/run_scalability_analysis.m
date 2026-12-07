function analysis = run_scalability_analysis(environmentType, opts)
%RUN_SCALABILITY_ANALYSIS Sweep problem size and constraint settings.
%
%   analysis = RUN_SCALABILITY_ANALYSIS() evaluates only the
%   mixed-dimensional case over the default agent-count, task-count,
%   mesh-size, and reserve-constraint sweep.
%
%   analysis = RUN_SCALABILITY_ANALYSIS(environmentType, opts) accepts
%   environmentType = 'mixed', 'hybrid', or 'both'. The returned analysis
%   struct contains one record per scenario and optional CSV/plot outputs.

    if nargin < 1 || isempty(environmentType)
        environmentType = 'mixed';
    end
    if nargin < 2 || isempty(opts)
        opts = struct();
    end

    opts = scalability_defaults(opts);
    if isfield(opts, 'replotFromFile') && ~isempty(opts.replotFromFile)
        loaded = load(opts.replotFromFile);
        analysis = loaded.analysis;
        plot_scalability_analysis(analysis, opts.outputDir, opts.saveEps);
        return;
    end
    environmentType = lower(char(environmentType));
    if strcmp(environmentType, 'both')
        envList = {'mixed', 'hybrid'};
    else
        envList = {environmentType};
    end

    recordCells = cell(1, 0);
    recordCount = 0;
    for e = 1:numel(envList)
        for n = opts.agentCounts
            for taskCount = opts.taskCounts
                for gridSize = opts.gridSizes
                    for reserveFraction = opts.reserveFractions
                        runOpts = struct();
                        runOpts.numIterations = opts.numIterations;
                        runOpts.gridSize = gridSize;
                        runOpts.lineStep = min(opts.lineStep, gridSize);
                        runOpts.environmentPreset = opts.environmentPreset;
                        runOpts.vehicleTypePattern = opts.vehicleTypePattern;
                        runOpts.groundSpeed = opts.groundSpeed;
                        runOpts.taskCount = taskCount;
                        runOpts.taskWeight = opts.taskWeight;
                        runOpts.groundServiceDwellTime = opts.groundServiceDwellTime;
                        runOpts.aerialServiceDwellTime = opts.aerialServiceDwellTime;
                        runOpts.enablePayloadDepletion = opts.enablePayloadDepletion;
                        runOpts.enableAerialPayloadDepletion = opts.enableAerialPayloadDepletion;
                        runOpts.payloadMassInitialKg = opts.payloadMassInitialKg;
                        runOpts.payloadMassCapacityKg = opts.payloadMassCapacityKg;
                        runOpts.liquidDensityKgPerL = opts.liquidDensityKgPerL;
                        runOpts.applicationRateLPerHa = opts.applicationRateLPerHa;
                        runOpts.demandPatchAreaM2 = opts.demandPatchAreaM2;
                        runOpts.sprayMassPerFullServiceKg = opts.sprayMassPerFullServiceKg;
                        runOpts.maxSprayFlowKgPerS = opts.maxSprayFlowKgPerS;
                        runOpts.payloadEmptyToleranceKg = opts.payloadEmptyToleranceKg;
                        runOpts.refillMode = opts.refillMode;
                        runOpts.refillRateKgPerS = opts.refillRateKgPerS;
                        runOpts.enableGroundPayloadDepletion = opts.enableGroundPayloadDepletion;
                        runOpts.groundPayloadMassInitialKg = opts.groundPayloadMassInitialKg;
                        runOpts.groundPayloadMassCapacityKg = opts.groundPayloadMassCapacityKg;
                        runOpts.groundApplicationRateLPerHa = opts.groundApplicationRateLPerHa;
                        runOpts.groundSprayMassPerFullServiceKg = opts.groundSprayMassPerFullServiceKg;
                        runOpts.groundMaxSprayFlowKgPerS = opts.groundMaxSprayFlowKgPerS;
                        runOpts.groundPayloadEmptyToleranceKg = opts.groundPayloadEmptyToleranceKg;
                        runOpts.groundRefillMode = opts.groundRefillMode;
                        runOpts.groundRefillTarget = opts.groundRefillTarget;
                        runOpts.groundRefillRateKgPerS = opts.groundRefillRateKgPerS;
                        runOpts.reserveFractionGround = reserveFraction;
                        runOpts.reserveFractionAerial = min(0.45, reserveFraction + 0.10);
                        runOpts.randomSeed = opts.randomSeed;
                        runOpts.enableNMPC = opts.enableNMPC;
                        runOpts.nmpcParallel = opts.nmpcParallel;
                        runOpts.nmpcStartParallelPool = opts.nmpcStartParallelPool;
                        runOpts.nmpcWorkerCount = opts.nmpcWorkerCount;
                        runOpts.nmpcSampleTime = opts.nmpcSampleTime;
                        runOpts.nmpcPredictionHorizon = opts.nmpcPredictionHorizon;
                        runOpts.nmpcUseFmincon = opts.nmpcUseFmincon;
                        runOpts.nmpcMaxSolverTimeSeconds = opts.nmpcMaxSolverTimeSeconds;
                        runOpts.nmpcMaxIterations = opts.nmpcMaxIterations;
                        runOpts.nmpcMaxFunctionEvaluations = opts.nmpcMaxFunctionEvaluations;
                        runOpts.nmpcGroundAccelerationLimit = opts.nmpcGroundAccelerationLimit;
                        runOpts.nmpcAerialAccelerationLimit = opts.nmpcAerialAccelerationLimit;
                        runOpts.nmpcTrackingWeight = opts.nmpcTrackingWeight;
                        runOpts.nmpcTerminalWeight = opts.nmpcTerminalWeight;
                        runOpts.nmpcControlWeight = opts.nmpcControlWeight;
                        runOpts.nmpcSmoothnessWeight = opts.nmpcSmoothnessWeight;
                        runOpts.nmpcNodeSyncToleranceMeters = opts.nmpcNodeSyncToleranceMeters;
                        runOpts.nmpcFallbackToProjectedControl = opts.nmpcFallbackToProjectedControl;
                        runOpts.nmpcEnforceGraphCorridor = opts.nmpcEnforceGraphCorridor;
                        runOpts.aerialUsesGraphMotion = opts.aerialUsesGraphMotion;
                        runOpts.groundAllowReverse = opts.groundAllowReverse;
                        runOpts.workConservingFallback = opts.workConservingFallback;
                        runOpts.aerialGroundAltitudeMeters = opts.aerialGroundAltitudeMeters;
                        runOpts.aerialCruiseAltitudeMeters = opts.aerialCruiseAltitudeMeters;
                        runOpts.aerialTakeoffLandingTimeSeconds = opts.aerialTakeoffLandingTimeSeconds;
                        runOpts.saveResults = false;
                        runOpts.makePlots = false;

                        tic;
                        result = run_paper_simulation(envList{e}, n, runOpts);
                        runtime = toc;

                        recordCount = recordCount + 1;
                        recordCells{recordCount} = scalability_record(result, runtime, taskCount, gridSize, reserveFraction); %#ok<AGROW>
                    end
                end
            end
        end
    end

    if isempty(recordCells)
        records = struct([]);
    else
        records = [recordCells{:}];
    end

    analysis.options = opts;
    analysis.records = records;

    if opts.saveResults
        if ~exist(opts.outputDir, 'dir')
            mkdir(opts.outputDir);
        end
        save(fullfile(opts.outputDir, 'scalability_analysis.mat'), 'analysis');
        write_scalability_csv(analysis.records, fullfile(opts.outputDir, 'scalability_analysis.csv'));
        write_scalability_csv_by_environment(analysis.records, opts.outputDir);
    end

    if opts.makePlots
        plot_scalability_analysis(analysis, opts.outputDir, opts.saveEps);
    end
end

function opts = scalability_defaults(opts)
    thisDir = fileparts(mfilename('fullpath'));
    opts.agentCounts = get_scalability_option(opts, 'agentCounts', [3 4 5 6 8 10 12 14 16 20 24 28 32 36 40 45 50]);
    opts.taskCounts = get_scalability_option(opts, 'taskCounts', [80 160 240 320 400 520]);
    opts.gridSizes = get_scalability_option(opts, 'gridSizes', [0.30 0.25]);
    opts.reserveFractions = get_scalability_option(opts, 'reserveFractions', 0.15);
    opts.numIterations = get_scalability_option(opts, 'numIterations', 180);
    opts.lineStep = get_scalability_option(opts, 'lineStep', 0.25);
    opts.vehicleTypePattern = get_scalability_option(opts, 'vehicleTypePattern', {'ground', 'ground', 'ground', 'aerial', 'aerial', 'aerial'});
    opts.groundSpeed = get_scalability_option(opts, 'groundSpeed', 1.0);
    opts.taskWeight = get_scalability_option(opts, 'taskWeight', 5);
    opts.groundServiceDwellTime = get_scalability_option(opts, 'groundServiceDwellTime', 180);
    opts.aerialServiceDwellTime = get_scalability_option(opts, 'aerialServiceDwellTime', 120);
    opts.enablePayloadDepletion = logical(get_scalability_option(opts, 'enablePayloadDepletion', false));
    opts.enableAerialPayloadDepletion = logical(get_scalability_option(opts, 'enableAerialPayloadDepletion', opts.enablePayloadDepletion));
    opts.payloadMassInitialKg = get_scalability_option(opts, 'payloadMassInitialKg', 20.0);
    opts.payloadMassCapacityKg = get_scalability_option(opts, 'payloadMassCapacityKg', 40.0);
    opts.liquidDensityKgPerL = get_scalability_option(opts, 'liquidDensityKgPerL', 1.0);
    opts.applicationRateLPerHa = get_scalability_option(opts, 'applicationRateLPerHa', 30.0);
    opts.demandPatchAreaM2 = get_scalability_option(opts, 'demandPatchAreaM2', []);
    opts.sprayMassPerFullServiceKg = get_scalability_option(opts, 'sprayMassPerFullServiceKg', []);
    opts.maxSprayFlowKgPerS = get_scalability_option(opts, 'maxSprayFlowKgPerS', opts.liquidDensityKgPerL * 16 / 60);
    opts.payloadEmptyToleranceKg = get_scalability_option(opts, 'payloadEmptyToleranceKg', 1e-6);
    opts.refillMode = get_scalability_option(opts, 'refillMode', 'instantAtCharger');
    opts.refillRateKgPerS = get_scalability_option(opts, 'refillRateKgPerS', inf);
    opts.enableGroundPayloadDepletion = logical(get_scalability_option(opts, 'enableGroundPayloadDepletion', false));
    opts.groundPayloadMassInitialKg = get_scalability_option(opts, 'groundPayloadMassInitialKg', 40.0);
    opts.groundPayloadMassCapacityKg = get_scalability_option(opts, 'groundPayloadMassCapacityKg', opts.groundPayloadMassInitialKg);
    opts.groundApplicationRateLPerHa = get_scalability_option(opts, 'groundApplicationRateLPerHa', opts.applicationRateLPerHa);
    opts.groundSprayMassPerFullServiceKg = get_scalability_option(opts, 'groundSprayMassPerFullServiceKg', []);
    opts.groundMaxSprayFlowKgPerS = get_scalability_option(opts, 'groundMaxSprayFlowKgPerS', []);
    opts.groundPayloadEmptyToleranceKg = get_scalability_option(opts, 'groundPayloadEmptyToleranceKg', 1e-6);
    opts.groundRefillMode = get_scalability_option(opts, 'groundRefillMode', 'instantAtCharger');
    opts.groundRefillTarget = get_scalability_option(opts, 'groundRefillTarget', 'initial');
    opts.groundRefillRateKgPerS = get_scalability_option(opts, 'groundRefillRateKgPerS', inf);
    opts.randomSeed = get_scalability_option(opts, 'randomSeed', 1);
    opts.saveEps = get_scalability_option(opts, 'saveEps', true);
    opts.enableNMPC = get_scalability_option(opts, 'enableNMPC', false);
    opts.nmpcParallel = get_scalability_option(opts, 'nmpcParallel', true);
    opts.nmpcStartParallelPool = get_scalability_option(opts, 'nmpcStartParallelPool', true);
    opts.nmpcWorkerCount = get_scalability_option(opts, 'nmpcWorkerCount', []);
    opts.nmpcSampleTime = get_scalability_option(opts, 'nmpcSampleTime', 5);
    opts.nmpcPredictionHorizon = get_scalability_option(opts, 'nmpcPredictionHorizon', 12);
    opts.nmpcUseFmincon = get_scalability_option(opts, 'nmpcUseFmincon', true);
    opts.nmpcMaxSolverTimeSeconds = get_scalability_option(opts, 'nmpcMaxSolverTimeSeconds', 0.25);
    opts.nmpcMaxIterations = get_scalability_option(opts, 'nmpcMaxIterations', 45);
    opts.nmpcMaxFunctionEvaluations = get_scalability_option(opts, 'nmpcMaxFunctionEvaluations', 1200);
    opts.nmpcGroundAccelerationLimit = get_scalability_option(opts, 'nmpcGroundAccelerationLimit', 0.45);
    opts.nmpcAerialAccelerationLimit = get_scalability_option(opts, 'nmpcAerialAccelerationLimit', 2.50);
    opts.nmpcTrackingWeight = get_scalability_option(opts, 'nmpcTrackingWeight', 1.0);
    opts.nmpcTerminalWeight = get_scalability_option(opts, 'nmpcTerminalWeight', 8.0);
    opts.nmpcControlWeight = get_scalability_option(opts, 'nmpcControlWeight', 0.02);
    opts.nmpcSmoothnessWeight = get_scalability_option(opts, 'nmpcSmoothnessWeight', 0.20);
    opts.nmpcNodeSyncToleranceMeters = get_scalability_option(opts, 'nmpcNodeSyncToleranceMeters', []);
    opts.nmpcFallbackToProjectedControl = get_scalability_option(opts, 'nmpcFallbackToProjectedControl', true);
    opts.nmpcEnforceGraphCorridor = get_scalability_option(opts, 'nmpcEnforceGraphCorridor', true);
    opts.aerialUsesGraphMotion = get_scalability_option(opts, 'aerialUsesGraphMotion', true);
    opts.groundAllowReverse = get_scalability_option(opts, 'groundAllowReverse', true);
    opts.workConservingFallback = logical(get_scalability_option(opts, 'workConservingFallback', true));
    opts.aerialGroundAltitudeMeters = get_scalability_option(opts, 'aerialGroundAltitudeMeters', 0.0);
    opts.aerialCruiseAltitudeMeters = get_scalability_option(opts, 'aerialCruiseAltitudeMeters', 4.0);
    opts.aerialTakeoffLandingTimeSeconds = get_scalability_option(opts, 'aerialTakeoffLandingTimeSeconds', 20.0);
    opts.environmentPreset = lower(char(get_scalability_option(opts, 'environmentPreset', 'large')));
    opts.saveResults = get_scalability_option(opts, 'saveResults', true);
    opts.makePlots = get_scalability_option(opts, 'makePlots', true);
    opts.outputDir = get_scalability_option(opts, 'outputDir', fullfile(thisDir, 'results'));
end

function value = get_scalability_option(opts, name, defaultValue)
    if isfield(opts, name) && ~isempty(opts.(name))
        value = opts.(name);
    else
        value = defaultValue;
    end
end

function record = scalability_record(result, runtime, taskCount, gridSize, reserveFraction)
    history = result.history;
    final = history(end);
    costs = [history.cost];
    iterations = [history.iteration];
    nodeCount = size(result.environment.nodes, 1);
    nodesMeters = result.environment.nodes * result.environment.metersPerUnit;
    unassignedHistory = unassigned_node_history(history);
    assignedFractionHistory = 1 - unassignedHistory ./ max(nodeCount, 1);
    remainingServiceHistory = remaining_service_history(history);
    serviceCompletionHistory = service_completion_history(history);
    serviceCompleteIdx = find(remainingServiceHistory == 0, 1, 'first');
    statusHistory = vertcat(history.status);
    batteryHistory = vertcat(history.battery);
    nmpcSolverHistory = nmpc_solver_history(history);
    nmpcParallelHistory = nmpc_parallel_history(history);
    capacity = result.agents.capacity;
    finalPartitionSizes = cellfun(@numel, final.partitions);
    nonzeroPartitions = finalPartitionSizes(finalPartitionSizes > 0);
    initialCost = costs(1);
    [bestCost, bestCostIdx] = min(costs);
    completeIdx = find(unassignedHistory == 0);
    minUnassigned = min(unassignedHistory);
    minUnassignedIdx = find(unassignedHistory == minUnassigned);
    [bestMinUnassignedCost, bestMinUnassignedLocal] = min(costs(minUnassignedIdx));
    bestMinUnassignedIdx = minUnassignedIdx(bestMinUnassignedLocal);

    if isempty(completeIdx)
        bestCompleteCost = NaN;
        bestCompleteCostRatio = NaN;
        bestCompleteIteration = NaN;
    else
        [bestCompleteCost, bestCompleteLocal] = min(costs(completeIdx));
        bestCompleteIdx = completeIdx(bestCompleteLocal);
        bestCompleteCostRatio = bestCompleteCost / max(initialCost, eps);
        bestCompleteIteration = iterations(bestCompleteIdx);
    end

    if isempty(serviceCompleteIdx)
        firstServiceCompleteIteration = NaN;
        firstServiceCompleteMinutes = NaN;
        completedWithinHorizon = false;
    else
        firstServiceCompleteIteration = iterations(serviceCompleteIdx);
        firstServiceCompleteMinutes = firstServiceCompleteIteration * result.environment.timeStepSeconds / 60;
        completedWithinHorizon = true;
    end

    if isempty(nonzeroPartitions)
        imbalance = NaN;
    else
        imbalance = std(nonzeroPartitions) / max(mean(nonzeroPartitions), eps);
    end

    record.environment = result.kind;
    record.environmentPreset = result.environment.preset;
    record.agentCount = result.agents.N;
    record.taskCount = taskCount;
    record.taskWeight = result.options.taskWeight;
    record.groundServiceDwellTime = result.options.groundServiceDwellTime;
    record.aerialServiceDwellTime = result.options.aerialServiceDwellTime;
    record.actualTaskCount = numel(result.environment.taskIdx);
    record.serviceNodeCount = result.environment.serviceNodeCount;
    record.serviceDemandNodeCount = result.environment.serviceDemandNodeCount;
    record.gridSize = gridSize;
    record.gridSizeMeters = gridSize * result.environment.metersPerUnit;
    record.metersPerUnit = result.environment.metersPerUnit;
    record.dtSeconds = result.environment.timeStepSeconds;
    record.simulatedMinutes = (numel(history) - 1) * result.environment.timeStepSeconds / 60;
    record.fieldWidthMeters = max(nodesMeters(:, 1)) - min(nodesMeters(:, 1));
    record.fieldHeightMeters = max(nodesMeters(:, 2)) - min(nodesMeters(:, 2));
    record.reserveFractionGround = reserveFraction;
    record.enableNMPC = double(result.options.enableNMPC);
    record.enablePayloadDepletion = double(result.options.enablePayloadDepletion);
    record.enableAerialPayloadDepletion = double(result.options.enableAerialPayloadDepletion);
    record.enableGroundPayloadDepletion = double(result.options.enableGroundPayloadDepletion);
    record.nmpcSampleTime = result.options.nmpcSampleTime;
    record.nmpcPredictionHorizon = result.options.nmpcPredictionHorizon;
    record.nodeCount = nodeCount;
    record.edgeCount = size(result.environment.edges, 1);
    record.iterations = numel(history) - 1;
    record.runtimeSeconds = runtime;
    record.meanIterationSeconds = runtime / max(record.iterations, 1);
    record.runtimePerIterationMs = 1000 * runtime / max(record.iterations, 1);
    record.runtimePerNodeIterationUs = 1e6 * runtime / max(record.iterations * nodeCount, 1);
    record.runtimePerEdgeIterationUs = 1e6 * runtime / max(record.iterations * record.edgeCount, 1);
    record.meanNMPCSolverTimeSeconds = mean(nmpcSolverHistory(nmpcSolverHistory > 0), 'omitnan');
    record.maxNMPCSolverTimeSeconds = max(nmpcSolverHistory(:));
    record.nmpcParallelUseFraction = mean(nmpcParallelHistory);
    record.initialCost = initialCost;
    record.finalCost = costs(end);
    record.bestCost = bestCost;
    record.costRatio = costs(end) / max(initialCost, eps);
    record.bestCostRatio = bestCost / max(initialCost, eps);
    record.bestCostIteration = iterations(bestCostIdx);
    record.bestCompleteCost = bestCompleteCost;
    record.bestCompleteCostRatio = bestCompleteCostRatio;
    record.bestCompleteIteration = bestCompleteIteration;
    record.bestMinUnassignedCost = bestMinUnassignedCost;
    record.bestMinUnassignedCostRatio = bestMinUnassignedCost / max(initialCost, eps);
    record.bestMinUnassignedIteration = iterations(bestMinUnassignedIdx);
    record.meanActiveAgents = mean(sum(statusHistory == 0, 2));
    record.returnEvents = sum(sum(diff(statusHistory == 1, 1, 1) == 1));
    record.chargeEvents = sum(sum(diff(statusHistory == 2, 1, 1) == 1));
    [payloadRefills, payloadEmptyReturns, totalSprayKg, minPayloadKg, groundSprayKg, minGroundPayloadKg] = payload_scalability_metrics(result);
    record.payloadRefillEvents = payloadRefills;
    record.payloadEmptyReturnEvents = payloadEmptyReturns;
    record.totalSprayMassConsumedKg = totalSprayKg;
    record.minAerialPayloadKg = minPayloadKg;
    record.groundSprayMassConsumedKg = groundSprayKg;
    record.minGroundPayloadKg = minGroundPayloadKg;
    record.returnEventsPerAgent = record.returnEvents / max(record.agentCount, 1);
    record.chargeEventsPerAgent = record.chargeEvents / max(record.agentCount, 1);
    record.statusSwitchIterations = sum(any(diff(statusHistory, 1, 1) ~= 0, 2));
    record.minBatteryFraction = min(min(bsxfun(@rdivide, batteryHistory, capacity)));
    record.finalUnassignedNodes = unassignedHistory(end);
    record.minUnassignedNodes = minUnassigned;
    record.meanUnassignedNodes = mean(unassignedHistory);
    record.maxUnassignedNodes = max(unassignedHistory);
    record.finalAssignedFraction = assignedFractionHistory(end);
    record.minAssignedFraction = min(assignedFractionHistory);
    record.meanAssignedFraction = mean(assignedFractionHistory);
    record.maxAssignedFraction = max(assignedFractionHistory);
    record.finalServicedDemandNodes = final.servicedDemandCount;
    record.finalRemainingServiceNodes = final.remainingServiceNodes;
    record.finalServiceCompletionFraction = final.serviceCompletionFraction;
    record.maxServiceCompletionFraction = max(serviceCompletionHistory);
    record.meanServiceCompletionFraction = mean(serviceCompletionHistory);
    record.firstServiceCompleteIteration = firstServiceCompleteIteration;
    record.firstServiceCompleteMinutes = firstServiceCompleteMinutes;
    record.completedWithinHorizon = double(completedWithinHorizon);
    record.minRemainingServiceNodes = min(remainingServiceHistory);
    record.partitionImbalance = imbalance;
    record.groundCount = sum(~result.agents.isAerial);
    record.aerialCount = sum(result.agents.isAerial);
    record.demandNodesPerAgent = record.serviceDemandNodeCount / max(record.agentCount, 1);
    record.nodesPerAgent = record.nodeCount / max(record.agentCount, 1);
    record.edgesPerAgent = record.edgeCount / max(record.agentCount, 1);
    record.graphElements = record.nodeCount + record.edgeCount;
    record.serviceCompletionDeficit = 1 - record.maxServiceCompletionFraction;
end

function counts = unassigned_node_history(history)
    counts = zeros(1, numel(history));
    hasStoredCounts = isfield(history, 'unassignedCount');
    for k = 1:numel(history)
        if hasStoredCounts && ~isempty(history(k).unassignedCount)
            counts(k) = history(k).unassignedCount;
        else
            counts(k) = sum(history(k).assignment == 0);
        end
    end
end

function counts = remaining_service_history(history)
    counts = zeros(1, numel(history));
    hasRemaining = isfield(history, 'remainingServiceNodes');
    for k = 1:numel(history)
        if hasRemaining && ~isempty(history(k).remainingServiceNodes)
            counts(k) = history(k).remainingServiceNodes;
        else
            counts(k) = 0;
        end
    end
end

function fractions = service_completion_history(history)
    fractions = zeros(1, numel(history));
    hasCompletion = isfield(history, 'serviceCompletionFraction');
    for k = 1:numel(history)
        if hasCompletion && ~isempty(history(k).serviceCompletionFraction)
            fractions(k) = history(k).serviceCompletionFraction;
        else
            fractions(k) = 1;
        end
    end
end

function solverTimes = nmpc_solver_history(history)
    if ~isfield(history, 'nmpcSolverTime') || isempty(history)
        solverTimes = 0;
        return;
    end

    firstNonempty = find(arrayfun(@(s) ~isempty(s.nmpcSolverTime), history), 1, 'first');
    if isempty(firstNonempty)
        solverTimes = 0;
        return;
    end

    agentCount = numel(history(firstNonempty).nmpcSolverTime);
    solverTimes = zeros(numel(history), agentCount);
    for k = 1:numel(history)
        if ~isempty(history(k).nmpcSolverTime)
            row = history(k).nmpcSolverTime(:)';
            solverTimes(k, 1:min(agentCount, numel(row))) = row(1:min(agentCount, numel(row)));
        end
    end
end

function parallelUsed = nmpc_parallel_history(history)
    parallelUsed = false(1, numel(history));
    if ~isfield(history, 'nmpcParallelUsed')
        return;
    end

    for k = 1:numel(history)
        if ~isempty(history(k).nmpcParallelUsed)
            parallelUsed(k) = logical(history(k).nmpcParallelUsed);
        end
    end
end

function [payloadRefills, payloadEmptyReturns, aerialSprayKg, minAerialPayloadKg, groundSprayKg, minGroundPayloadKg] = payload_scalability_metrics(result)
    payloadRefills = 0;
    payloadEmptyReturns = 0;
    aerialSprayKg = 0;
    groundSprayKg = 0;
    minAerialPayloadKg = NaN;
    minGroundPayloadKg = NaN;
    if isfield(result, 'payloadRefillEvents') && ~isempty(result.payloadRefillEvents)
        payloadRefills = sum(result.payloadRefillEvents);
    end
    if isfield(result, 'payloadEmptyReturnEvents') && ~isempty(result.payloadEmptyReturnEvents)
        payloadEmptyReturns = sum(result.payloadEmptyReturnEvents);
    end
    aerialMask = result.agents.isAerial(:);
    groundMask = ~aerialMask;
    if isfield(result, 'cumulativeSprayMassConsumedKg') && ~isempty(result.cumulativeSprayMassConsumedKg)
        finalSpray = result.cumulativeSprayMassConsumedKg(:, end);
        aerialSprayKg = sum(finalSpray(aerialMask), 'omitnan');
        groundSprayKg = sum(finalSpray(groundMask), 'omitnan');
    end
    if isfield(result, 'payloadMassKgHist') && ~isempty(result.payloadMassKgHist) && any(aerialMask)
        aerialPayload = result.payloadMassKgHist(aerialMask, :);
        minAerialPayloadKg = min(aerialPayload(:), [], 'omitnan');
    end
    if isfield(result, 'payloadMassKgHist') && ~isempty(result.payloadMassKgHist) && any(groundMask)
        groundPayload = result.payloadMassKgHist(groundMask, :);
        minGroundPayloadKg = min(groundPayload(:), [], 'omitnan');
    end
end

function write_scalability_csv(records, filePath)
    if isempty(records)
        return;
    end

    fields = fieldnames(records);
    fid = fopen(filePath, 'w');
    if fid < 0
        error('Unable to open %s for writing.', filePath);
    end
    cleanup = onCleanup(@() fclose(fid));

    fprintf(fid, '%s\n', strjoin(fields', ','));
    for i = 1:numel(records)
        values = cell(1, numel(fields));
        for f = 1:numel(fields)
            value = records(i).(fields{f});
            if isnumeric(value)
                values{f} = num2str(value, '%.10g');
            else
                values{f} = char(value);
            end
        end
        fprintf(fid, '%s\n', strjoin(values, ','));
    end
end

function write_scalability_csv_by_environment(records, outputDir)
    if isempty(records) || isempty(outputDir)
        return;
    end

    environments = {records.environment};
    envNames = unique(environments, 'stable');
    for e = 1:numel(envNames)
        envMask = strcmp(environments, envNames{e});
        fileName = sprintf('scalability_analysis_%s.csv', sanitize_file_token(envNames{e}));
        write_scalability_csv(records(envMask), fullfile(outputDir, fileName));
    end
end

function plot_scalability_analysis(analysis, outputDir, saveEps)
    records = analysis.records;
    if isempty(records)
        return;
    end
    if nargin < 2 || isempty(outputDir)
        outputDir = '';
    elseif ~exist(outputDir, 'dir')
        mkdir(outputDir);
    end
    if nargin < 3
        saveEps = true;
    else
        saveEps = logical(saveEps);
    end

    environments = {records.environment};
    envNames = unique(environments, 'stable');
    for e = 1:numel(envNames)
        envMask = strcmp(environments, envNames{e});
        plot_environment_scalability(records(envMask), outputDir, ...
            sprintf('scalability_summary_%s', sanitize_file_token(envNames{e})), saveEps);
    end

    plot_scalability_overview(records, outputDir, 'scalability_summary', saveEps);
end

function plot_scalability_overview(records, outputDir, baseName, saveEps)
    agentCounts = [records.agentCount];
    demandPerAgent = [records.serviceDemandNodeCount] ./ max(agentCounts, 1);
    completion = [records.maxServiceCompletionFraction];
    completionMinutes = [records.firstServiceCompleteMinutes];
    completed = logical([records.completedWithinHorizon]);
    horizonMinutes = [records.simulatedMinutes];
    completionOrHorizon = completionMinutes;
    completionOrHorizon(~completed | isnan(completionOrHorizon)) = horizonMinutes(~completed | isnan(completionOrHorizon));
    chargePerAgent = [records.chargeEvents] ./ max(agentCounts, 1);
    problemScaleK = (([records.nodeCount] + [records.edgeCount]) .* agentCounts) ./ 1000;
    runtimePerIterationMs = 1000 .* [records.runtimeSeconds] ./ max([records.iterations], 1);

    fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 7.16 5.20]);
    tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    nexttile;
    [legendHandles, legendLabels] = plot_scalability_metric(records, demandPerAgent, completion, ...
        true(size(completion)), true(size(completion)));
    xlabel('service demand per vehicle (nodes/vehicle)');
    ylabel('max service completion');
    ylim([0 1.05]);
    title('service throughput', 'Interpreter', 'none');
    style_scalability_axes(gca);
    if numel(legendLabels) > 1
        lgd = legend(legendHandles, legendLabels, 'Location', 'southeast');
        style_scalability_legend(lgd, numel(legendLabels));
    end

    nexttile;
    validTime = isfinite(completionOrHorizon);
    plot_scalability_metric(records, demandPerAgent, completionOrHorizon, validTime, completed);
    xlabel('service demand per vehicle (nodes/vehicle)');
    ylabel('finish time or horizon (min)');
    title('time to finish demand', 'Interpreter', 'none');
    style_scalability_axes(gca);

    nexttile;
    plot_scalability_metric(records, demandPerAgent, chargePerAgent, ...
        true(size(chargePerAgent)), true(size(chargePerAgent)));
    xlabel('service demand per vehicle (nodes/vehicle)');
    ylabel('charge events per vehicle');
    title('energy constraint burden', 'Interpreter', 'none');
    style_scalability_axes(gca);

    nexttile;
    plot_scalability_metric(records, problemScaleK, runtimePerIterationMs, ...
        true(size(runtimePerIterationMs)), true(size(runtimePerIterationMs)));
    xlabel('problem size (10^3 vehicle-graph elements)');
    ylabel('runtime per iteration (ms)');
    title('computational scaling', 'Interpreter', 'none');
    style_scalability_axes(gca);

    save_scalability_figure(fig, outputDir, baseName, saveEps);
end

function plot_environment_scalability(records, outputDir, baseName, saveEps)
    if isempty(records)
        return;
    end

    agentCounts = [records.agentCount];
    demandPerAgent = [records.serviceDemandNodeCount] ./ max(agentCounts, 1);
    completion = [records.maxServiceCompletionFraction];
    completionMinutes = [records.firstServiceCompleteMinutes];
    completed = logical([records.completedWithinHorizon]);
    horizonMinutes = [records.simulatedMinutes];
    completionOrHorizon = completionMinutes;
    completionOrHorizon(~completed | isnan(completionOrHorizon)) = horizonMinutes(~completed | isnan(completionOrHorizon));
    chargePerAgent = [records.chargeEvents] ./ max(agentCounts, 1);
    problemScaleK = (([records.nodeCount] + [records.edgeCount]) .* agentCounts) ./ 1000;
    runtimePerIterationMs = 1000 .* [records.runtimeSeconds] ./ max([records.iterations], 1);
    minBattery = [records.minBatteryFraction];
    costRatio = [records.bestCompleteCostRatio];
    if all(isnan(costRatio))
        costRatio = [records.bestMinUnassignedCostRatio];
        costLabel = 'best feasible H/H_0';
    else
        costLabel = 'best complete H/H_0';
    end

    % Drawn at the 3.5 in column width it prints at, so font sizes are true point sizes.
    fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1 1 3.5 4.85]);
    tiledlayout(3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    nexttile;
    [legendHandles, legendLabels] = plot_scalability_metric_by_agent(records, demandPerAgent, completion, ...
        true(size(completion)), true(size(completion)));
    xlabel('demand/vehicle (nodes)');
    ylabel('completion');
    ylim([0 1.05]);
    title('service throughput', 'Interpreter', 'none');
    style_scalability_axes(gca);

    nexttile;
    validTime = isfinite(completionOrHorizon);
    plot_scalability_metric_by_agent(records, demandPerAgent, completionOrHorizon, validTime, completed);
    xlabel('demand/vehicle (nodes)');
    ylabel('finish time (min)');   % open markers: cases stopped at the horizon
    title('time to finish', 'Interpreter', 'none');
    style_scalability_axes(gca);

    nexttile;
    validCost = isfinite(costRatio);
    plot_scalability_metric_by_agent(records, demandPerAgent, costRatio, validCost, validCost);
    xlabel('demand/vehicle (nodes)');
    ylabel(costLabel);
    title('objective reduction', 'Interpreter', 'none');
    style_scalability_axes(gca);

    nexttile;
    plot_scalability_metric_by_agent(records, demandPerAgent, chargePerAgent, ...
        true(size(chargePerAgent)), true(size(chargePerAgent)));
    xlabel('demand/vehicle (nodes)');
    ylabel('charge events/vehicle');
    title('energy burden', 'Interpreter', 'none');
    style_scalability_axes(gca);

    nexttile;
    plot_scalability_metric_by_agent(records, demandPerAgent, minBattery, ...
        true(size(minBattery)), true(size(minBattery)));
    xlabel('demand/vehicle (nodes)');
    ylabel('min. battery fraction');
    ylim([0 1]);
    title('battery margin', 'Interpreter', 'none');
    style_scalability_axes(gca);

    nexttile;
    plot_scalability_metric_by_agent(records, problemScaleK, runtimePerIterationMs, ...
        true(size(runtimePerIterationMs)), true(size(runtimePerIterationMs)));
    xlabel('10^3 vehicle-graph elements');
    ylabel('runtime/iteration (ms)');
    title('computation', 'Interpreter', 'none');
    style_scalability_axes(gca);

    lgd = legend(legendHandles, legendLabels, 'Orientation', 'horizontal');
    try
        lgd.Layout.Tile = 'south';
    catch
        lgd.Location = 'southoutside';
    end
    style_scalability_legend(lgd, min(numel(legendLabels), 3));

    save_scalability_figure(fig, outputDir, baseName, saveEps);
end

function [legendHandles, legendLabels] = plot_scalability_metric(records, xValues, yValues, validMask, filledMask)
    if nargin < 4 || isempty(validMask)
        validMask = true(size(xValues));
    end
    if nargin < 5 || isempty(filledMask)
        filledMask = true(size(xValues));
    end
    validMask = validMask & isfinite(xValues) & isfinite(yValues);
    environments = {records.environment};
    envNames = unique(environments, 'stable');
    colors = [0.0000 0.4470 0.7410; 0.8500 0.3250 0.0980; 0.4660 0.6740 0.1880];
    markers = {'o', 's', '^'};
    legendHandles = gobjects(1, 0);
    legendLabels = {};
    hold on;
    for e = 1:numel(envNames)
        envMask = strcmp(environments, envNames{e}) & validMask;
        if ~any(envMask)
            continue;
        end
        color = colors(mod(e-1, size(colors, 1)) + 1, :);
        marker = markers{mod(e-1, numel(markers)) + 1};
        filledEnvMask = envMask & filledMask;
        openEnvMask = envMask & ~filledMask;
        if any(filledEnvMask)
            h = scatter(xValues(filledEnvMask), yValues(filledEnvMask), 20, color, marker, ...
                'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 0.25);
        else
            h = scatter(xValues(openEnvMask), yValues(openEnvMask), 20, color, marker, ...
                'MarkerFaceColor', 'none', 'MarkerEdgeColor', color, 'LineWidth', 0.65);
        end
        set_marker_alpha(h, 0.34, 0.62);
        legendHandles(end + 1) = h; %#ok<AGROW>
        legendLabels{end + 1} = envNames{e}; %#ok<AGROW>
        if any(openEnvMask)
            hOpen = scatter(xValues(openEnvMask), yValues(openEnvMask), 24, color, marker, ...
                'MarkerFaceColor', 'none', 'MarkerEdgeColor', color, ...
                'LineWidth', 0.65, 'HandleVisibility', 'off');
            set_marker_alpha(hOpen, 0.0, 0.55);
        end
        [trendX, trendY] = binned_median_trend(xValues(envMask), yValues(envMask), 7);
        if numel(trendX) >= 2
            plot(trendX, trendY, '-', 'Color', color, 'LineWidth', 1.20, 'HandleVisibility', 'off');
        end
    end
    hold off;
end

function [legendHandles, legendLabels] = plot_scalability_metric_by_agent(records, xValues, yValues, validMask, filledMask)
    if nargin < 4 || isempty(validMask)
        validMask = true(size(xValues));
    end
    if nargin < 5 || isempty(filledMask)
        filledMask = true(size(xValues));
    end

    agentCounts = [records.agentCount];
    uniqueAgents = unique(agentCounts, 'stable');
    colors = scalability_agent_colors(numel(uniqueAgents));
    markers = {'o', 's', '^', 'd', 'v', '>', '<', 'p', 'h'};
    validMask = validMask & isfinite(xValues) & isfinite(yValues);
    legendHandles = gobjects(1, 0);
    legendLabels = {};
    hold on;
    for a = 1:numel(uniqueAgents)
        agentMask = agentCounts == uniqueAgents(a) & validMask;
        if ~any(agentMask)
            continue;
        end
        color = colors(a, :);
        marker = markers{mod(a - 1, numel(markers)) + 1};
        filledAgentMask = agentMask & filledMask;
        openAgentMask = agentMask & ~filledMask;
        if any(filledAgentMask)
            h = scatter(xValues(filledAgentMask), yValues(filledAgentMask), 8, color, marker, ...
                'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 0.2);
        else
            h = scatter(xValues(openAgentMask), yValues(openAgentMask), 9, color, marker, ...
                'MarkerFaceColor', 'none', 'MarkerEdgeColor', color, 'LineWidth', 0.45);
        end
        set_marker_alpha(h, 0.42, 0.70);
        legendHandles(end + 1) = h; %#ok<AGROW>
        legendLabels{end + 1} = scalability_agent_label(records, uniqueAgents(a)); %#ok<AGROW>
        if any(openAgentMask)
            hOpen = scatter(xValues(openAgentMask), yValues(openAgentMask), 10, color, marker, ...
                'MarkerFaceColor', 'none', 'MarkerEdgeColor', color, ...
                'LineWidth', 0.45, 'HandleVisibility', 'off');
            set_marker_alpha(hOpen, 0.0, 0.62);
        end
        [trendX, trendY] = binned_median_trend(xValues(agentMask), yValues(agentMask), 6);
        if numel(trendX) >= 2
            plot(trendX, trendY, '-', 'Color', color, 'LineWidth', 0.7, 'HandleVisibility', 'off');
        end
    end
    hold off;
end

function label = scalability_agent_label(records, agentCount)
    agentCounts = [records.agentCount];
    agentMask = agentCounts == agentCount;
    if ~any(agentMask) || ~isfield(records, 'groundCount') || ~isfield(records, 'aerialCount')
        label = sprintf('N=%d', agentCount);
        return;
    end

    groundCounts = unique([records(agentMask).groundCount]);
    aerialCounts = unique([records(agentMask).aerialCount]);
    if isscalar(groundCounts) && isscalar(aerialCounts)
        label = sprintf('N=%d: %dG/%dA', agentCount, groundCounts, aerialCounts);
    else
        label = sprintf('N=%d: mixed G/A', agentCount);
    end
end

function colors = scalability_agent_colors(count)
    if count <= 0
        colors = zeros(0, 3);
        return;
    end
    base = [
        0.0000 0.4470 0.6980
        0.8350 0.3690 0.0000
        0.9410 0.7060 0.0000
        0.4700 0.1200 0.7600
        0.0000 0.6200 0.4510
        0.3370 0.7060 0.9140
        0.8000 0.0000 0.4500
        0.5200 0.3200 0.0800
        0.7000 0.0000 0.0800
        0.4660 0.6740 0.1880
    ];
    if count <= size(base, 1)
        colors = base(1:count, :);
    else
        colors = lines(count);
    end
end

function set_marker_alpha(h, faceAlpha, edgeAlpha)
    try
        h.MarkerFaceAlpha = faceAlpha;
        h.MarkerEdgeAlpha = edgeAlpha;
    catch
    end
end

function [trendX, trendY] = binned_median_trend(xValues, yValues, maxBins)
    valid = isfinite(xValues) & isfinite(yValues);
    xValues = xValues(valid);
    yValues = yValues(valid);
    if numel(xValues) < 2
        trendX = xValues;
        trendY = yValues;
        return;
    end

    [xValues, order] = sort(xValues);
    yValues = yValues(order);
    uniqueX = unique(xValues);
    if numel(uniqueX) <= maxBins
        trendX = uniqueX;
        trendY = zeros(size(uniqueX));
        for i = 1:numel(uniqueX)
            trendY(i) = median(yValues(xValues == uniqueX(i)), 'omitnan');
        end
        return;
    end

    binCount = min(maxBins, numel(xValues));
    edges = unique(round(linspace(1, numel(xValues) + 1, binCount + 1)));
    trendX = zeros(1, numel(edges) - 1);
    trendY = zeros(1, numel(edges) - 1);
    for b = 1:(numel(edges) - 1)
        idx = edges(b):(edges(b + 1) - 1);
        trendX(b) = median(xValues(idx), 'omitnan');
        trendY(b) = median(yValues(idx), 'omitnan');
    end
end

function save_scalability_figure(fig, outputDir, baseName, saveEps)
    if nargin < 4
        saveEps = true;
    end

    if isempty(outputDir)
        return;
    end

    if ~exist(outputDir, 'dir')
        mkdir(outputDir);
    end

    apply_paper_tick_length(fig);
    pngPath = fullfile(outputDir, [baseName '.png']);
    set(fig, 'PaperPositionMode', 'auto');
    try
        exportgraphics(fig, pngPath, 'Resolution', 300);
    catch
        saveas(fig, pngPath);
    end
    if saveEps
        epsPath = fullfile(outputDir, [baseName '.eps']);
        try
            exportgraphics(fig, epsPath, 'ContentType', 'vector');
        catch
            print(fig, epsPath, '-depsc', '-painters');
        end
    end
end

function token = sanitize_file_token(textValue)
    token = lower(regexprep(char(textValue), '[^a-zA-Z0-9]+', '_'));
    token = regexprep(token, '^_+|_+$', '');
    if isempty(token)
        token = 'unknown';
    end
end

function style_scalability_axes(ax)
    style = paper_figure_style();
    set(ax, 'FontName', 'Times New Roman', ...
            'FontSize', style.fontSize, ...
            'LineWidth', 0.75, ...
            'TickDir', 'out', ...
            'Box', 'on', ...
            'Layer', 'bottom');
    grid(ax, 'on');
    ax.GridAlpha = 0.16;
    set(get(ax, 'Title'), 'FontName', 'Times New Roman', 'FontSize', style.fontSize, 'FontWeight', 'normal');
    set(get(ax, 'XLabel'), 'FontName', 'Times New Roman', 'FontSize', style.fontSize);
    set(get(ax, 'YLabel'), 'FontName', 'Times New Roman', 'FontSize', style.fontSize);
end

function style_scalability_legend(lgd, numColumns)
    if isempty(lgd)
        return;
    end
    apply_paper_legend_style(lgd, numColumns);
end
