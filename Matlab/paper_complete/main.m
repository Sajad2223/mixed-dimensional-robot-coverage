%% Mixed-Dimensional/Hybrid MAS Paper Driver
% Run this file section-by-section from the MATLAB editor.
% Each section initializes paths/options by itself, so you can run any
% section directly without first running Section 0.

%% 0. Setup
close all;
clear;
clc;

[baseOpts, vehicleMix6, outputDir] = setup_paper_driver();

%% 1. Default Large Runs: Mixed and Hybrid, Six Vehicles
[baseOpts, vehicleMix6, outputDir] = setup_paper_driver(); %#ok<ASGLU>

opts = prepare_section_options(baseOpts, outputDir, '01_default_large_both');
opts.environmentPreset = 'large';

results = run_paper_simulation('both', 6, opts);
summary = summarize_results(results);

%% 2. Mixed-Dimensional Large Run With Service Dwell
[baseOpts, vehicleMix6, outputDir] = setup_paper_driver(); %#ok<ASGLU>

opts = prepare_section_options(baseOpts, outputDir, '02_mixed_large_service_dwell');
opts.environmentPreset = 'large';
opts.vehicleTypePattern = vehicleMix6;
opts.numIterations = 180;    % 180 one-minute steps
opts.taskCount = 220;
opts.taskWeight = 5;
opts.groundServiceDwellTime = 180;   % seconds spent servicing each node
opts.aerialServiceDwellTime = 120;   % seconds spent servicing each node

results = run_paper_simulation('mixed', 6, opts);
summary = summarize_results(results);

%% 3. Hybrid Large Run With Service Dwell
[baseOpts, vehicleMix6, outputDir] = setup_paper_driver(); %#ok<ASGLU>

opts = prepare_section_options(baseOpts, outputDir, '03_hybrid_large_service_dwell');
opts.environmentPreset = 'large';
opts.vehicleTypePattern = vehicleMix6;
opts.numIterations = 180;    % 180 one-minute steps
opts.taskCount = 220;
opts.taskWeight = 5;
opts.groundServiceDwellTime = 180;   % seconds spent servicing each node
opts.aerialServiceDwellTime = 120;   % seconds spent servicing each node

results = run_paper_simulation('hybrid', 6, opts);
summary = summarize_results(results);

%% 4. Complex Mixed-Dimensional Run With Parallel Per-Agent NMPC

[baseOpts, vehicleMix6, outputDir] = setup_paper_driver(); %#ok<ASGLU>

opts = prepare_section_options(baseOpts, outputDir, '04_complex_mixed_nmpc_10_vehicle');
opts.environmentPreset = 'complex';
opts.vehicleTypePattern = vehicleMix6;
opts.numIterations = 300;    % 300 one-minute steps
opts.taskCount = 360;
opts.taskWeight = 6;
opts.groundServiceDwellTime = 180;   % seconds spent servicing each node
opts.aerialServiceDwellTime = 120;   % seconds spent servicing each node
opts.enableNMPC = true;              % independent low-level controller per vehicle
opts.nmpcParallel = true;            % use parfor when Parallel Computing Toolbox is available
opts.nmpcStartParallelPool = true;   % start a pool once, then reuse it
opts.nmpcSampleTime = 0.05;             % low-level NMPC update period, seconds
opts.nmpcPredictionHorizon = 120;     % 12 x 5 s horizon matches one high-level step
opts.nmpcMaxSolverTimeSeconds = 0.25;
opts.nmpcUseFmincon = true;          % fallback projection is used if fmincon is unavailable
opts.nmpcEnforceGraphCorridor = true; % keep controller substeps on admissible graph/region corridors

results = run_paper_simulation('mixed', 10, opts);
summary = summarize_results(results);

%% 5. Complex Mixed-Dimensional Run With Parallel Per-Agent NMPC (4 Ground, 2 Aerial)

[baseOpts, vehicleMix6, outputDir] = setup_paper_driver(); %#ok<ASGLU>

vehicleMix4Ground2Aerial = {'ground', 'ground', 'ground', 'ground', 'aerial', 'aerial'};

opts = prepare_section_options(baseOpts, outputDir, '05_fallback_nmpc_4_ground_2_aerial');
opts.saveEps = true;
opts.environmentPreset = 'complex';
opts.vehicleTypePattern = vehicleMix4Ground2Aerial;
opts.numIterations = 300;    % 300 one-minute steps; all robots are parked from 294 min
opts.taskCount = 360;
opts.taskWeight = 6;
opts.groundSpeed = 1.0;               % Husky A200 nominal top speed, m/s
opts.groundServiceDwellTime = 90;   % seconds spent servicing each node
opts.aerialServiceDwellTime = 60;    % one high-level step per 156.25 m^2 spray patch
opts.enableNMPC = true;              % independent low-level controller per vehicle
opts.nmpcParallel = true;            % use parfor when Parallel Computing Toolbox is available
opts.nmpcStartParallelPool = true;   % start a pool once, then reuse it
opts.nmpcSampleTime = 5;             % low-level NMPC update period, seconds
opts.nmpcPredictionHorizon = 12;     % 12 x 5 s horizon matches one high-level step
opts.nmpcMaxSolverTimeSeconds = 0.25;
opts.nmpcUseFmincon = true;          % fallback projection is used if fmincon is unavailable
opts.nmpcEnforceGraphCorridor = true; % keep controller substeps on admissible graph/region corridors
opts.aerialUsesGraphMotion = true;   % keep T50 paths on the same validated graph corridors
opts.groundAllowReverse = false;     % Husky tracks paths with forward speed and yaw-rate steering
opts.nmpcControlWeight = 0.08;       % suppress high-frequency input chatter
opts.nmpcSmoothnessWeight = 0.75;    % prefer smoother NMPC traces when fmincon is active
opts.aerialGroundAltitudeMeters = 0.0;
opts.aerialCruiseAltitudeMeters = 4.0;
opts.aerialTakeoffLandingTimeSeconds = 20.0;
opts.enablePayloadDepletion = true;  % use live aerial spray payload mass in service and power
opts.payloadMassInitialKg = 10.0;    % nominal T50 payload used by the previous fixed-mass model
opts.payloadMassCapacityKg = 40.0;   % physical T50 spray-payload upper bound
opts.liquidDensityKgPerL = 1.0;
opts.applicationRateLPerHa = 100.0;  % high-volume spray, 1.56 kg per 12.5 m square patch
opts.refillMode = 'instantAtCharger';
opts.enableGroundPayloadDepletion = true; % use live Husky spray payload for service feasibility/refill
opts.groundPayloadMassInitialKg = 40.0;   % nominal ground tank load for this scenario
opts.groundPayloadMassCapacityKg = 40.0;  % refill target stays at the initial load by default
opts.groundApplicationRateLPerHa = opts.applicationRateLPerHa;
opts.groundSprayMassPerFullServiceKg = [];
opts.groundMaxSprayFlowKgPerS = [];
opts.groundRefillMode = 'instantAtCharger';
opts.groundRefillTarget = 'initial';
% Charger/start seeds are in environment coordinates before metersPerUnit
% scaling. For the complex preset, metersPerUnit = 50, so these span the
% central service rectangle cleanly without overlapping vehicle markers.
opts.initialChargerPositions = [
    -1.85 -1.35
    -0.65 -1.35
     0.65 -1.35
     1.85 -1.35
    -0.95  0.95
     0.95  0.95
];

results = run_paper_simulation('mixed', 6, opts);
summary = summarize_results(results);

% Fig. 3(c) uses the trajectory panel over the satellite background, which is
% drawn pixel for pixel over the initial-deployment panel. The *_matched file
% has the lighter tone of panels (a) and (b); diagrams/match_satellite_tone.py
% writes it from satellite_background.png.
satelliteFile = fullfile(fileparts(outputDir), 'figures', 'source', 'satellite_background_matched.png');
if exist(satelliteFile, 'file')
    satellite = georeference_satellite_background(satelliteFile, ...
        fullfile(opts.outputDir, 'mixed_initial_deployment.png'));
    plot_paper_results(results, fullfile(opts.outputDir, 'satellite'), opts.saveEps, satellite);
end

%% 6. Paper-Sized Reproduction
[baseOpts, vehicleMix6, outputDir] = setup_paper_driver(); %#ok<ASGLU>

opts = prepare_section_options(baseOpts, outputDir, '06_paper_sized_reproduction');
opts.environmentPreset = 'paper';
opts.numIterations = 60;     % 60 one-minute steps
opts.taskCount = 0;

results = run_paper_simulation('both', 6, opts);
summary = summarize_results(results);

%% 7. Plot an Existing Result Struct or MAT File
% Use this section after any simulation section. If no result is in memory,
% it loads the latest mixed-dimensional MAT file from the results folder.
[baseOpts, vehicleMix6, outputDir] = setup_paper_driver(); %#ok<ASGLU>

plotOutputDir = outputDir;
if ~exist('results', 'var') || isempty(results)
    [results, plotOutputDir] = load_latest_saved_result(outputDir, 'mixed_Main_Data.mat');
elseif isfield(results, 'options') && isfield(results.options, 'outputDir') && ~isempty(results.options.outputDir)
    plotOutputDir = results.options.outputDir;
elseif isstruct(results) && isfield(results, 'mixed') && isfield(results.mixed, 'options') && ...
        isfield(results.mixed.options, 'outputDir') && ~isempty(results.mixed.options.outputDir)
    plotOutputDir = results.mixed.options.outputDir;
end

plot_paper_results(results, plotOutputDir, baseOpts.saveEps);

%% 8. Service Completion Checks
% Works for a single result or for a struct containing results.mixed/results.hybrid.
[baseOpts, vehicleMix6, outputDir] = setup_paper_driver(); %#ok<ASGLU>

if ~exist('results', 'var') || isempty(results)
    results = load_latest_saved_result(outputDir, 'mixed_Main_Data.mat');
end

resultForCheck = pick_result(results, 'mixed');
serviceSummary = summarize_single_result(resultForCheck, false);

servicedNodes = serviceSummary.servicedDemandNodes;
remainingNodes = serviceSummary.remainingServiceNodes;
serviceDemandNodes = serviceSummary.serviceDemandNodes;
serviceCompletionPercent = serviceSummary.serviceCompletionPercent;

fprintf('\nService check for %s:\n', serviceSummary.kind);
fprintf('  demand nodes:      %.0f\n', serviceDemandNodes);
fprintf('  serviced nodes:    %.0f\n', servicedNodes);
fprintf('  remaining nodes:   %.0f\n', remainingNodes);
fprintf('  completion:        %.2f%%\n', serviceCompletionPercent);
if isnan(serviceSummary.firstCompleteTimeSeconds)
    fprintf('  all nodes serviced: no\n');
else
    [timeValue, timeUnit] = display_time_value(serviceSummary.firstCompleteTimeSeconds);
    fprintf('  all nodes serviced: yes, at t = %.1f %s\n', timeValue, timeUnit);
end

%% 9. Scalability Analysis
% This section runs many simulations. It is restricted to the
% mixed-dimensional scenario so the scalability records match the paper
% scope. Adjust lists to control runtime.
[baseOpts, vehicleMix6, outputDir] = setup_paper_driver(); %#ok<ASGLU>

scaleOpts = struct();
scaleOpts.agentCounts = [3 6 9 11 14 16 24 32 40 45 50];
scaleOpts.vehicleTypePattern = {'ground', 'ground', 'ground', 'ground', 'aerial', 'aerial'};
% Positive task counts are used here because taskCount = 0 means full-area
% service demand rather than no service demand.
scaleOpts.taskCounts = [80 160 240 320 400 520];
scaleOpts.gridSizes = [0.30 0.25];
scaleOpts.reserveFractions = 0.15;
scaleOpts.environmentPreset = 'complex';
% A long horizon is required for the largest low-fleet cases.  The service
% dwell times below match the 4-ground/2-aerial NMPC Section 5 run.
scaleOpts.numIterations = 1000;
scaleOpts.taskWeight = 6;
scaleOpts.groundSpeed = 1.0;
scaleOpts.groundServiceDwellTime = 90;
scaleOpts.aerialServiceDwellTime = 60;
scaleOpts.aerialUsesGraphMotion = true;
scaleOpts.groundAllowReverse = false;
scaleOpts.nmpcControlWeight = 0.08;
scaleOpts.nmpcSmoothnessWeight = 0.75;
scaleOpts.aerialGroundAltitudeMeters = 0.0;
scaleOpts.aerialCruiseAltitudeMeters = 4.0;
scaleOpts.aerialTakeoffLandingTimeSeconds = 20.0;
scaleOpts.enablePayloadDepletion = true;
scaleOpts.payloadMassInitialKg = 10.0;
scaleOpts.payloadMassCapacityKg = 40.0;
scaleOpts.liquidDensityKgPerL = 1.0;
scaleOpts.applicationRateLPerHa = 100.0;
scaleOpts.refillMode = 'instantAtCharger';
scaleOpts.enableGroundPayloadDepletion = true;
scaleOpts.groundPayloadMassInitialKg = 40.0;
scaleOpts.groundPayloadMassCapacityKg = 40.0;
scaleOpts.groundApplicationRateLPerHa = scaleOpts.applicationRateLPerHa;
scaleOpts.groundSprayMassPerFullServiceKg = [];
scaleOpts.groundMaxSprayFlowKgPerS = [];
scaleOpts.groundRefillMode = 'instantAtCharger';
scaleOpts.groundRefillTarget = 'initial';
% The scalability sweep measures the high-level mixed graph/planning loop.
% NMPC is evaluated in the main mixed simulation; disabling it here prevents
% the timing plots from being dominated by nonlinear solver time.
scaleOpts.enableNMPC = false;
scaleOpts.outputDir = prepare_section_output_dir(outputDir, '09_fallback_scalability_analysis_mixed');
scaleOpts.makePlots = true;
scaleOpts.saveResults = true;
scaleOpts.saveEps = true;

analysis = run_scalability_analysis('mixed', scaleOpts);

%% 10. Baseline Comparison
% Compares the proposed supervisor with existing methods on 30 paired demand
% layouts. Seed 1 is the detailed-run instance. Only the decision layer
% differs between methods, and each scenario runs on the same simulator.
[baseOpts, vehicleMix6, outputDir] = setup_paper_driver(); %#ok<ASGLU>

compareOpts = struct();
compareOpts.outputDir = prepare_section_output_dir(outputDir, '10_baseline_comparison');
compareOpts.seeds = 1:30;
compareOpts.includeMPC = true;

study = run_baseline_comparison(compareOpts);
plot_baseline_comparison(study, compareOpts.outputDir, fullfile(fileparts(outputDir), 'figures'));

%% Local Helper Functions
function [baseOpts, vehicleMix6, outputDir] = setup_paper_driver()
    defaultCodeDir = '/Users/sajadahmadi/Documents/My_Mixed_dimensional/Matlab/paper_complete';
    simulationFile = which('run_paper_simulation');
    if ~isempty(simulationFile)
        paperCodeDir = fileparts(simulationFile);
    else
        paperCodeDir = defaultCodeDir;
    end
    addpath(paperCodeDir);

    outputDir = fullfile(paperCodeDir, 'results');
    if ~exist(outputDir, 'dir')
        mkdir(outputDir);
    end

    baseOpts = struct();
    baseOpts.outputDir = outputDir;
    baseOpts.makePlots = true;
    baseOpts.makeStateControlPlots = true;
    baseOpts.saveResults = true;
    baseOpts.saveEps = false;      % set false to save PNG figures only, without EPS copies
    baseOpts.randomSeed = 1;
    baseOpts.dt = 60;             % seconds per simulation step
    baseOpts.groundServiceDwellTime = 180;
    baseOpts.aerialServiceDwellTime = 120;
    baseOpts.prorateServiceDwell = true;
    baseOpts.enableNMPC = false;
    baseOpts.nmpcParallel = true;
    baseOpts.nmpcStartParallelPool = true;
    baseOpts.nmpcSampleTime = 5;
    baseOpts.nmpcPredictionHorizon = 12;
    baseOpts.nmpcMaxSolverTimeSeconds = 0.25;
    baseOpts.groundDynamicsModel = 'huskySkidSteer';
    baseOpts.aerialDynamicsModel = 'djiT50DoubleIntegrator';
    baseOpts.aerialPowerModel = 'djiT50';
    baseOpts.groundSpeed = 1.0;
    baseOpts.groundWheelTrackMeters = 0.555;
    baseOpts.groundMaxYawRate = 0.60;
    baseOpts.groundMaxYawAcceleration = 1.60;
    baseOpts.groundAllowReverse = true;
    baseOpts.aerialGroundAltitudeMeters = 0.0;
    baseOpts.aerialCruiseAltitudeMeters = 4.0;
    baseOpts.aerialTakeoffLandingTimeSeconds = 20.0;
    baseOpts.aerialMaxVerticalSpeed = 3.0;
    baseOpts.nmpcAerialVerticalAccelerationLimit = 1.80;
    baseOpts.aerialMassWithoutPayloadKg = 52.0;
    baseOpts.aerialPayloadKg = 20.0;
    baseOpts.enablePayloadDepletion = false;
    baseOpts.payloadMassInitialKg = baseOpts.aerialPayloadKg;
    baseOpts.payloadMassCapacityKg = 40.0;
    baseOpts.liquidDensityKgPerL = 1.0;
    baseOpts.applicationRateLPerHa = 30.0;
    baseOpts.demandPatchAreaM2 = [];
    baseOpts.sprayMassPerFullServiceKg = [];
    baseOpts.maxSprayFlowKgPerS = baseOpts.liquidDensityKgPerL * 16 / 60;
    baseOpts.payloadEmptyToleranceKg = 1e-6;
    baseOpts.refillMode = 'instantAtCharger';
    baseOpts.refillRateKgPerS = inf;
    baseOpts.enableGroundPayloadDepletion = false;
    baseOpts.groundPayloadMassInitialKg = 40.0;
    baseOpts.groundPayloadMassCapacityKg = baseOpts.groundPayloadMassInitialKg;
    baseOpts.groundApplicationRateLPerHa = baseOpts.applicationRateLPerHa;
    baseOpts.groundSprayMassPerFullServiceKg = [];
    baseOpts.groundMaxSprayFlowKgPerS = [];
    baseOpts.groundPayloadEmptyToleranceKg = 1e-6;
    baseOpts.groundRefillMode = 'instantAtCharger';
    baseOpts.groundRefillTarget = 'initial';
    baseOpts.groundRefillRateKgPerS = inf;
    baseOpts.aerialReferenceMassKg = 92.0;
    baseOpts.aerialHoverPowerW = 5200.0;
    baseOpts.aerialDragPowerCoefficient = 18.0;
    baseOpts.aerialClimbPowerCoefficient = 320.0;
    % Leave metersPerUnit unset so each preset uses its physical field scale.
    % Default vehicle parameters are metric: m/s, Wh, W, Wh/m, and seconds.

    vehicleMix6 = {'ground', 'ground', 'ground', 'aerial', 'aerial', 'aerial'};
end

function opts = prepare_section_options(baseOpts, outputRoot, sectionName)
    opts = baseOpts;
    opts.outputDir = prepare_section_output_dir(outputRoot, sectionName);
    opts.makePlots = true;
    opts.saveResults = true;
    if isfield(baseOpts, 'saveEps')
        opts.saveEps = baseOpts.saveEps;
    end
end

function sectionDir = prepare_section_output_dir(outputRoot, sectionName)
    sectionDir = fullfile(outputRoot, sectionName);
    if ~exist(sectionDir, 'dir')
        mkdir(sectionDir);
    end
    fprintf('\nSaving this section to:\n  %s\n', sectionDir);
end

function results = load_saved_result(resultFile)
    if ~exist(resultFile, 'file')
        error('main:MissingResultFile', ...
            'Result file not found: %s. Run a simulation section first.', resultFile);
    end

    loaded = load(resultFile);
    if isfield(loaded, 'result')
        results = loaded.result;
    elseif isfield(loaded, 'results')
        results = loaded.results;
    else
        error('main:InvalidResultFile', ...
            'MAT file does not contain a variable named result or results: %s', resultFile);
    end
end

function [results, resultDir] = load_latest_saved_result(outputRoot, fileName)
    matches = dir(fullfile(outputRoot, '**', fileName));
    if isempty(matches)
        error('main:MissingResultFile', ...
            'No saved result named %s was found under: %s. Run a simulation section first.', ...
            fileName, outputRoot);
    end

    [~, newestIdx] = max([matches.datenum]);
    resultFile = fullfile(matches(newestIdx).folder, matches(newestIdx).name);
    results = load_saved_result(resultFile);
    resultDir = matches(newestIdx).folder;
    fprintf('\nLoaded latest saved result:\n  %s\n', resultFile);
end

function summary = summarize_results(results)
    if isfield(results, 'hybrid') || isfield(results, 'mixed')
        names = fieldnames(results);
        summary = struct();
        for i = 1:numel(names)
            summary.(names{i}) = summarize_single_result(results.(names{i}), true);
        end
    else
        summary = summarize_single_result(results, true);
    end
end

function summary = summarize_single_result(result, printSummary)
    if nargin < 2
        printSummary = true;
    end

    final = result.history(end);
    remaining = snapshot_value(final, 'remainingServiceNodes', snapshot_value(final, 'unassignedCount', NaN));
    serviced = snapshot_value(final, 'servicedDemandCount', NaN);
    demand = snapshot_value(final, 'serviceDemandNodeCount', NaN);
    completionFraction = snapshot_value(final, 'serviceCompletionFraction', NaN);
    if isnan(completionFraction) && ~isnan(demand) && demand > 0 && ~isnan(serviced)
        completionFraction = serviced / demand;
    end
    completion = 100 * completionFraction;

    if history_has_field(result.history, 'remainingServiceNodes')
        remainingHistory = [result.history.remainingServiceNodes];
        completeIdx = find(remainingHistory == 0, 1, 'first');
    else
        completeIdx = [];
    end
    if isempty(completeIdx) || ~history_has_field(result.history, 'timeSeconds')
        firstCompleteTime = NaN;
    else
        firstCompleteTime = result.history(completeIdx).timeSeconds;
    end

    summary = struct();
    summary.kind = result_kind(result);
    summary.environmentPreset = result_preset(result);
    summary.vehicles = result_vehicle_count(result);
    summary.nodes = result_node_count(result);
    summary.serviceDemandNodes = demand;
    summary.servicedDemandNodes = serviced;
    summary.remainingServiceNodes = remaining;
    summary.serviceCompletionPercent = completion;
    summary.firstCompleteTimeSeconds = firstCompleteTime;
    summary.finalCost = snapshot_value(final, 'cost', NaN);
    summary.finalPartitionUnassignedNodes = snapshot_value(final, 'unassignedCount', NaN);
    if history_has_field(result.history, 'nmpcSolverTime')
        solverTimes = reshape([result.history.nmpcSolverTime], [], numel(result.history));
        summary.maxNMPCSolverTimeSeconds = max(solverTimes(:));
        summary.meanNMPCSolverTimeSeconds = mean(solverTimes(solverTimes > 0), 'omitnan');
    else
        summary.maxNMPCSolverTimeSeconds = NaN;
        summary.meanNMPCSolverTimeSeconds = NaN;
    end

    if printSummary
        fprintf('\n%s (%s):\n', summary.kind, summary.environmentPreset);
        fprintf('  vehicles:          %.0f\n', summary.vehicles);
        fprintf('  graph nodes:        %.0f\n', summary.nodes);
        fprintf('  service demand:     %.0f nodes\n', demand);
        fprintf('  serviced/remaining: %.0f / %.0f\n', serviced, remaining);
        fprintf('  service completion: %.2f%%\n', completion);
        if isnan(firstCompleteTime)
            fprintf('  first full service: not reached\n');
        else
            [timeValue, timeUnit] = display_time_value(firstCompleteTime);
            fprintf('  first full service: %.1f %s\n', timeValue, timeUnit);
        end
        fprintf('  final cost H:       %.4g\n', summary.finalCost);
        if ~isnan(summary.maxNMPCSolverTimeSeconds) && summary.maxNMPCSolverTimeSeconds > 0
            fprintf('  NMPC solve time:    mean %.4f s, max %.4f s\n', ...
                summary.meanNMPCSolverTimeSeconds, summary.maxNMPCSolverTimeSeconds);
        end
    end
end

function [timeValue, timeUnit] = display_time_value(timeSeconds)
    if abs(timeSeconds) >= 300
        timeValue = timeSeconds / 60;
        timeUnit = 'min';
    else
        timeValue = timeSeconds;
        timeUnit = 's';
    end
end

function result = pick_result(results, preferredKind)
    if isfield(results, preferredKind)
        result = results.(preferredKind);
    elseif isfield(results, 'mixed')
        result = results.mixed;
    elseif isfield(results, 'hybrid')
        result = results.hybrid;
    else
        result = results;
    end
end

function value = snapshot_value(snapshot, fieldName, defaultValue)
    if isfield(snapshot, fieldName) && ~isempty(snapshot.(fieldName))
        value = snapshot.(fieldName);
    else
        value = defaultValue;
    end
end

function tf = history_has_field(history, fieldName)
    tf = ~isempty(history) && isfield(history, fieldName);
end

function kind = result_kind(result)
    if isfield(result, 'kind') && ~isempty(result.kind)
        kind = result.kind;
    else
        kind = 'result';
    end
end

function preset = result_preset(result)
    if isfield(result, 'environment') && isfield(result.environment, 'preset') && ~isempty(result.environment.preset)
        preset = result.environment.preset;
    else
        preset = 'unknown';
    end
end

function n = result_vehicle_count(result)
    if isfield(result, 'agents') && isfield(result.agents, 'N') && ~isempty(result.agents.N)
        n = result.agents.N;
    elseif isfield(result, 'agents') && isfield(result.agents, 'positions') && ~isempty(result.agents.positions)
        n = size(result.agents.positions, 1);
    else
        n = NaN;
    end
end

function n = result_node_count(result)
    if isfield(result, 'environment') && isfield(result.environment, 'nodes') && ~isempty(result.environment.nodes)
        n = size(result.environment.nodes, 1);
    else
        n = NaN;
    end
end
