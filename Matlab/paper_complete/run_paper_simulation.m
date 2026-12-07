function results = run_paper_simulation(environmentType, N, opts)
%RUN_PAPER_SIMULATION Complete paper-style mixed-dimensional/hybrid runs.
%
%   results = RUN_PAPER_SIMULATION() runs both paper-style environments
%   with six agents.
%
%   results = RUN_PAPER_SIMULATION(environmentType, N, opts) supports
%   environmentType = 'both', 'hybrid', or 'mixed'. N defaults to 6.
%
%   The implementation keeps the environment graph fixed and precomputes
%   all geodesic distances once. Each iteration then only performs matrix
%   lookups for partitioning, center search, and return-to-charge checks.
%   Physical parameters are metric: m/s for speed, Wh for battery capacity,
%   W for service/idle power, Wh/m for motion energy, and seconds for time.
%   When NMPC is enabled, ground vehicles use a Husky-style skid-steer
%   kinematic model and aerial vehicles use a DJI T50-style double-integrator
%   model with a power-aware battery calculation.

    if nargin < 1 || isempty(environmentType)
        environmentType = 'both';
    end
    if nargin < 2 || isempty(N)
        N = 6;
    end
    if nargin < 3 || isempty(opts)
        opts = struct();
    end

    validateattributes(N, {'numeric'}, {'scalar', 'integer', 'positive'});
    environmentType = lower(char(environmentType));

    if strcmp(environmentType, 'both')
        results.hybrid = run_single_environment('hybrid', N, opts);
        results.mixed = run_single_environment('mixed', N, opts);
    elseif strcmp(environmentType, 'hybrid') || strcmp(environmentType, 'mixed')
        results = run_single_environment(environmentType, N, opts);
    else
        error('environmentType must be ''both'', ''hybrid'', or ''mixed''.');
    end
end

function result = run_single_environment(kind, N, opts)
    opts = with_default_options(opts);
    if ~isempty(opts.randomSeed)
        rng(opts.randomSeed, 'twister');
    end

    if strcmp(kind, 'hybrid')
        env = build_hybrid_environment(opts);
        speedPattern = get_option(opts, 'hybridSpeedPattern', []);
    else
        env = build_mixed_environment(opts);
        speedPattern = get_option(opts, 'mixedSpeedPattern', []);
    end
    env = apply_service_weights(env, opts);
    env.metersPerUnit = opts.metersPerUnit;
    env.timeStepSeconds = opts.dt;
    env = hide_late_demand(env, opts);

    agents = initialize_agents(env, N, speedPattern, opts);
    agents = update_return_decisions(env, agents);
    [assignment, partitions, centers, costByAgent] = compute_coverage_state(env, agents);
    serviceState = initialize_service_state(env);
    [serviceState, agents] = update_service_progress(env, agents, serviceState);
    agents = update_mission_complete_returns(env, agents, serviceState.servicedMask, opts);
    [assignment, partitions, centers, costByAgent] = compute_coverage_state(env, agents, serviceState);

    history = repmat(empty_snapshot(), 1, opts.numIterations + 1);
    history(1) = make_snapshot(0, env, agents, assignment, partitions, centers, costByAgent, serviceState);

    policy = initialize_supervisor_policy(env, agents, opts);
    decisionSeconds = zeros(1, opts.numIterations);

    for k = 1:opts.numIterations
        [env, agents, policy] = apply_mission_events(k, env, agents, serviceState, policy, opts);
        decisionTimer = tic;
        if strcmp(opts.supervisorPolicy, 'proposed')
            agents = update_return_decisions(env, agents);
            [assignment, ~, targetCenters, ~] = compute_coverage_state(env, agents, serviceState);
            targetCenters = choose_service_targets(env, agents, assignment, targetCenters, serviceState, opts);
        else
            [agents, targetCenters, policy] = baseline_supervisor_step(env, agents, serviceState, policy, opts);
        end
        decisionSeconds(k) = toc(decisionTimer);
        agents = step_agents(env, agents, targetCenters);
        agents = update_return_decisions(env, agents);

        [assignment, partitions, centers, costByAgent] = compute_coverage_state(env, agents, serviceState);
        [serviceState, agents] = update_service_progress(env, agents, serviceState);
        agents = update_mission_complete_returns(env, agents, serviceState.servicedMask, opts);
        [assignment, partitions, centers, costByAgent] = compute_coverage_state(env, agents, serviceState);
        history(k + 1) = make_snapshot(k, env, agents, assignment, partitions, centers, costByAgent, serviceState);

        if opts.stopWhenConverged && k > 3
            recentCost = [history(k-2:k+1).cost];
            if all(abs(diff(recentCost)) < opts.convergenceTolerance)
                history = history(1:k+1);
                break;
            end
        end

        if opts.stopWhenMissionComplete && isempty(env.hiddenDemandIdx) && ...
                all_service_demands_complete(env, serviceState.servicedMask) && ...
                all(agents.nodeIdx(agents.status ~= 3) == agents.chargeIdx(agents.status ~= 3)) && ...
                ~any(agents.status == 1)
            history = history(1:k+1);
            break;
        end
    end

    result.kind = kind;
    result.environment = env;
    result.agents = agents;
    result.units = simulation_units();
    result.options = opts;
    result.history = history;
    result.supervisorPolicy = opts.supervisorPolicy;
    result.decisionSeconds = decisionSeconds(1:numel(history) - 1);
    result.planningSeconds = policy.planningSeconds;
    result = attach_payload_histories(result);

    if opts.saveResults || opts.makePlots
        if ~exist(opts.outputDir, 'dir')
            mkdir(opts.outputDir);
        end
    end

    if opts.saveResults
        resultFile = fullfile(opts.outputDir, [kind '_Main_Data.mat']);
        save(resultFile, 'result');
    end

    if opts.makePlots
        plot_paper_results(result, opts.outputDir, opts.saveEps);
    end
end

function units = simulation_units()
    units.distance = 'm';
    units.time = 's';
    units.speed = 'm/s';
    units.energy = 'Wh';
    units.power = 'W';
    units.moveEnergyRate = 'Wh/m';
    units.cost = 'weighted s^2';
end

function opts = with_default_options(opts)
    thisDir = fileparts(mfilename('fullpath'));
    opts.environmentPreset = lower(char(get_option(opts, 'environmentPreset', 'large')));
    opts.numIterations = get_option(opts, 'numIterations', preset_default(opts.environmentPreset, 'numIterations'));
    opts.dt = get_option(opts, 'dt', 60);
    opts.metersPerUnit = get_option(opts, 'metersPerUnit', preset_default(opts.environmentPreset, 'metersPerUnit'));
    opts.gridSize = get_option(opts, 'gridSize', preset_default(opts.environmentPreset, 'gridSize'));
    opts.lineStep = get_option(opts, 'lineStep', opts.gridSize);
    opts.hybridClusterSpacing = get_option(opts, 'hybridClusterSpacing', preset_default(opts.environmentPreset, 'hybridClusterSpacing'));
    opts.hybridClusterRadius = get_option(opts, 'hybridClusterRadius', preset_default(opts.environmentPreset, 'hybridClusterRadius'));
    opts.randomSeed = get_option(opts, 'randomSeed', 1);
    opts.saveResults = get_option(opts, 'saveResults', true);
    opts.makePlots = get_option(opts, 'makePlots', false);
    opts.makeStateControlPlots = get_option(opts, 'makeStateControlPlots', true);
    opts.saveEps = get_option(opts, 'saveEps', true);
    opts.outputDir = get_option(opts, 'outputDir', fullfile(thisDir, 'results'));
    opts.stopWhenConverged = get_option(opts, 'stopWhenConverged', false);
    opts.stopWhenMissionComplete = logical(get_option(opts, 'stopWhenMissionComplete', false));
    opts.supervisorPolicy = char(get_option(opts, 'supervisorPolicy', 'proposed'));
    opts.disableEnergyScreen = logical(get_option(opts, 'disableEnergyScreen', false));
    opts.disablePayloadScreen = logical(get_option(opts, 'disablePayloadScreen', false));
    opts.speedBlindPartition = logical(get_option(opts, 'speedBlindPartition', false));
    opts.workConservingFallback = logical(get_option(opts, 'workConservingFallback', true));
    opts.bundleDiscountPerMinute = get_option(opts, 'bundleDiscountPerMinute', 0.98);
    opts.vrpIterations = get_option(opts, 'vrpIterations', 400);
    opts.vrpGroundNodeMargin = get_option(opts, 'vrpGroundNodeMargin', 0);
    opts.vrpReplanOnEvent = logical(get_option(opts, 'vrpReplanOnEvent', false));
    opts.vrpVerbose = logical(get_option(opts, 'vrpVerbose', false));
    opts.actualEnergyFactor = get_option(opts, 'actualEnergyFactor', 1);
    opts.robotFailureIdx = get_option(opts, 'robotFailureIdx', []);
    opts.robotFailureTimeSeconds = get_option(opts, 'robotFailureTimeSeconds', inf);
    opts.lateDemandFraction = get_option(opts, 'lateDemandFraction', 0);
    opts.lateDemandTimeSeconds = get_option(opts, 'lateDemandTimeSeconds', inf);
    opts.convergenceTolerance = get_option(opts, 'convergenceTolerance', 1e-8);
    opts.arrivalTolerance = get_option(opts, 'arrivalTolerance', 1e-9);
    opts.returnWhenServiceComplete = get_option(opts, 'returnWhenServiceComplete', true);
    opts.groundSpeed = get_option(opts, 'groundSpeed', 1.00);              % m/s
    opts.aerialSpeed = get_option(opts, 'aerialSpeed', 6.00);              % m/s
    opts.batteryCapacityPattern = get_option(opts, 'batteryCapacityPattern', []);
    opts.chargeTimePattern = get_option(opts, 'chargeTimePattern', []);
    opts.groundBatteryCapacityWh = get_option(opts, 'groundBatteryCapacityWh', 1024);
    opts.aerialBatteryCapacityWh = get_option(opts, 'aerialBatteryCapacityWh', 1567);
    opts.groundChargeTimeSeconds = get_option(opts, 'groundChargeTimeSeconds', 3 * 3600);
    opts.aerialChargeTimeSeconds = get_option(opts, 'aerialChargeTimeSeconds', 12 * 60);
    opts.vehicleTypePattern = get_option(opts, 'vehicleTypePattern', {'ground', 'ground', 'ground', 'aerial', 'aerial', 'aerial'});
    opts.initialChargerNodeIdx = get_option(opts, 'initialChargerNodeIdx', []);
    opts.initialChargerPositions = get_option(opts, 'initialChargerPositions', []);
    opts.initialChargerPositionsMeters = get_option(opts, 'initialChargerPositionsMeters', []);
    opts.aerialUsesGraphMotion = get_option(opts, 'aerialUsesGraphMotion', true);
    opts.reserveFractionGround = get_option(opts, 'reserveFractionGround', 0.15);
    opts.reserveFractionAerial = get_option(opts, 'reserveFractionAerial', 0.25);
    opts.groundMoveEnergyRate = get_option(opts, 'groundMoveEnergyRate', 0.08);   % Wh/m
    opts.aerialMoveEnergyRate = get_option(opts, 'aerialMoveEnergyRate', 0.35);   % Wh/m
    opts.groundServicePower = get_option(opts, 'groundServicePower', 80);         % W
    opts.aerialServicePower = get_option(opts, 'aerialServicePower', 2500);       % W
    opts.groundIdlePower = get_option(opts, 'groundIdlePower', 60);               % W
    opts.aerialIdlePower = get_option(opts, 'aerialIdlePower', 450);              % W
    opts.groundServiceDwellTime = get_option(opts, 'groundServiceDwellTime', 180); % s per demand node
    opts.aerialServiceDwellTime = get_option(opts, 'aerialServiceDwellTime', 120); % s per demand node
    opts.groundChargeEfficiency = get_option(opts, 'groundChargeEfficiency', 0.92);
    opts.aerialChargeEfficiency = get_option(opts, 'aerialChargeEfficiency', 0.88);
    opts.groundChargeTaper = get_option(opts, 'groundChargeTaper', 0.25);
    opts.aerialChargeTaper = get_option(opts, 'aerialChargeTaper', 0.55);
    opts.groundMaxSortieTime = get_option(opts, 'groundMaxSortieTime', 4 * 3600);
    opts.aerialMaxSortieTime = get_option(opts, 'aerialMaxSortieTime', 20 * 60);
    opts.groundCommunicationRadius = get_option(opts, 'groundCommunicationRadius', 250); % m
    opts.aerialCommunicationRadius = get_option(opts, 'aerialCommunicationRadius', 800); % m
    opts.groundServiceRadius = get_option(opts, 'groundServiceRadius', preset_default(opts.environmentPreset, 'groundServiceRadius'));
    opts.aerialServiceRadius = get_option(opts, 'aerialServiceRadius', preset_default(opts.environmentPreset, 'aerialServiceRadius'));
    opts.groundAreaEfficiency = get_option(opts, 'groundAreaEfficiency', 0.9);
    opts.groundConnectorEfficiency = get_option(opts, 'groundConnectorEfficiency', 1.1);
    opts.aerialAreaEfficiency = get_option(opts, 'aerialAreaEfficiency', 1.25);
    opts.aerialConnectorEfficiency = get_option(opts, 'aerialConnectorEfficiency', 0.85);
    opts.taskCount = get_option(opts, 'taskCount', preset_default(opts.environmentPreset, 'taskCount'));
    opts.taskWeight = get_option(opts, 'taskWeight', 5);
    opts.taskNodeMode = lower(char(get_option(opts, 'taskNodeMode', 'service')));
    opts.servicePriority = get_option(opts, 'servicePriority', true);
    opts.areaBaseWeight = get_option(opts, 'areaBaseWeight', 1);
    opts.connectorBaseWeight = get_option(opts, 'connectorBaseWeight', 0.75);
    opts.prorateServiceDwell = get_option(opts, 'prorateServiceDwell', true);
    opts.enableNMPC = get_option(opts, 'enableNMPC', false);
    opts.nmpcParallel = get_option(opts, 'nmpcParallel', true);
    opts.nmpcStartParallelPool = get_option(opts, 'nmpcStartParallelPool', true);
    opts.nmpcWorkerCount = get_option(opts, 'nmpcWorkerCount', []);
    opts.nmpcSampleTime = max(eps, get_option(opts, 'nmpcSampleTime', 5));      % s
    opts.nmpcPredictionHorizon = get_option(opts, 'nmpcPredictionHorizon', max(2, ceil(opts.dt / opts.nmpcSampleTime)));
    opts.nmpcUseFmincon = get_option(opts, 'nmpcUseFmincon', true);
    opts.nmpcMaxSolverTimeSeconds = get_option(opts, 'nmpcMaxSolverTimeSeconds', 0.25);
    opts.nmpcMaxIterations = get_option(opts, 'nmpcMaxIterations', 45);
    opts.nmpcMaxFunctionEvaluations = get_option(opts, 'nmpcMaxFunctionEvaluations', 1200);
    opts.groundDynamicsModel = get_option(opts, 'groundDynamicsModel', 'huskySkidSteer');
    opts.aerialDynamicsModel = get_option(opts, 'aerialDynamicsModel', 'djiT50DoubleIntegrator');
    opts.aerialPowerModel = get_option(opts, 'aerialPowerModel', 'djiT50');
    opts.nmpcGroundAccelerationLimit = get_option(opts, 'nmpcGroundAccelerationLimit', 0.45); % m/s^2
    opts.nmpcAerialAccelerationLimit = get_option(opts, 'nmpcAerialAccelerationLimit', 2.50); % m/s^2
    opts.nmpcAerialVerticalAccelerationLimit = get_option(opts, 'nmpcAerialVerticalAccelerationLimit', 1.80); % m/s^2
    opts.groundWheelTrackMeters = get_option(opts, 'groundWheelTrackMeters', 0.555);
    opts.groundMaxYawRate = get_option(opts, 'groundMaxYawRate', 0.60); % rad/s
    opts.groundMaxYawAcceleration = get_option(opts, 'groundMaxYawAcceleration', 1.60); % rad/s^2
    opts.groundAllowReverse = get_option(opts, 'groundAllowReverse', true);
    opts.aerialGroundAltitudeMeters = get_option(opts, 'aerialGroundAltitudeMeters', 0.0);
    opts.aerialCruiseAltitudeMeters = get_option(opts, 'aerialCruiseAltitudeMeters', 4.0);
    opts.aerialTakeoffLandingTimeSeconds = get_option(opts, 'aerialTakeoffLandingTimeSeconds', 20.0);
    opts.aerialMaxVerticalSpeed = get_option(opts, 'aerialMaxVerticalSpeed', 3.0); % m/s
    opts.aerialMassWithoutPayloadKg = get_option(opts, 'aerialMassWithoutPayloadKg', 52.0);
    opts.aerialPayloadKg = get_option(opts, 'aerialPayloadKg', 20.0);
    opts.enablePayloadDepletion = logical(get_option(opts, 'enablePayloadDepletion', false));
    opts.enableAerialPayloadDepletion = logical(get_option(opts, 'enableAerialPayloadDepletion', opts.enablePayloadDepletion));
    opts.payloadMassInitialKg = get_option(opts, 'payloadMassInitialKg', opts.aerialPayloadKg);
    opts.payloadMassCapacityKg = get_option(opts, 'payloadMassCapacityKg', 40.0);
    opts.liquidDensityKgPerL = get_option(opts, 'liquidDensityKgPerL', 1.0);
    opts.applicationRateLPerHa = get_option(opts, 'applicationRateLPerHa', 30.0);
    defaultPatchAreaM2 = (opts.gridSize * opts.metersPerUnit)^2;
    if ~isfinite(defaultPatchAreaM2) || defaultPatchAreaM2 <= 0
        defaultPatchAreaM2 = 12.5^2;
    end
    opts.demandPatchAreaM2 = get_option(opts, 'demandPatchAreaM2', defaultPatchAreaM2);
    defaultSprayMassKg = opts.liquidDensityKgPerL * opts.applicationRateLPerHa * opts.demandPatchAreaM2 / 10000;
    opts.sprayMassPerFullServiceKg = get_option(opts, 'sprayMassPerFullServiceKg', defaultSprayMassKg);
    opts.maxSprayFlowKgPerS = get_option(opts, 'maxSprayFlowKgPerS', opts.liquidDensityKgPerL * 16 / 60);
    opts.payloadEmptyToleranceKg = get_option(opts, 'payloadEmptyToleranceKg', 1e-6);
    opts.refillMode = char(get_option(opts, 'refillMode', 'instantAtCharger'));
    opts.refillRateKgPerS = get_option(opts, 'refillRateKgPerS', inf);
    opts.enableGroundPayloadDepletion = logical(get_option(opts, 'enableGroundPayloadDepletion', false));
    opts.groundPayloadMassInitialKg = get_option(opts, 'groundPayloadMassInitialKg', 40.0);
    opts.groundPayloadMassCapacityKg = get_option(opts, 'groundPayloadMassCapacityKg', opts.groundPayloadMassInitialKg);
    opts.groundApplicationRateLPerHa = get_option(opts, 'groundApplicationRateLPerHa', opts.applicationRateLPerHa);
    defaultGroundSprayMassKg = opts.liquidDensityKgPerL * opts.groundApplicationRateLPerHa * opts.demandPatchAreaM2 / 10000;
    opts.groundSprayMassPerFullServiceKg = get_option(opts, 'groundSprayMassPerFullServiceKg', defaultGroundSprayMassKg);
    opts.groundMaxSprayFlowKgPerS = get_option(opts, 'groundMaxSprayFlowKgPerS', []);
    opts.groundPayloadEmptyToleranceKg = get_option(opts, 'groundPayloadEmptyToleranceKg', 1e-6);
    opts.groundRefillMode = char(get_option(opts, 'groundRefillMode', 'instantAtCharger'));
    opts.groundRefillTarget = char(get_option(opts, 'groundRefillTarget', 'initial'));
    opts.groundRefillRateKgPerS = get_option(opts, 'groundRefillRateKgPerS', inf);
    opts.aerialReferenceMassKg = get_option(opts, 'aerialReferenceMassKg', 92.0);
    opts.aerialHoverPowerW = get_option(opts, 'aerialHoverPowerW', 5200.0);
    opts.aerialDragPowerCoefficient = get_option(opts, 'aerialDragPowerCoefficient', 18.0); % W/(m/s)^2
    opts.aerialClimbPowerCoefficient = get_option(opts, 'aerialClimbPowerCoefficient', 320.0); % W/(m/s)
    opts.nmpcTrackingWeight = get_option(opts, 'nmpcTrackingWeight', 1.0);
    opts.nmpcTerminalWeight = get_option(opts, 'nmpcTerminalWeight', 8.0);
    opts.nmpcControlWeight = get_option(opts, 'nmpcControlWeight', 0.02);
    opts.nmpcSmoothnessWeight = get_option(opts, 'nmpcSmoothnessWeight', 0.20);
    opts.nmpcNodeSyncToleranceMeters = get_option(opts, 'nmpcNodeSyncToleranceMeters', max(1.0, 0.65 * opts.gridSize * opts.metersPerUnit));
    opts.nmpcFallbackToProjectedControl = get_option(opts, 'nmpcFallbackToProjectedControl', true);
    opts.nmpcEnforceGraphCorridor = get_option(opts, 'nmpcEnforceGraphCorridor', true);
    opts.nmpcGroundCorridorRadiusMeters = get_option(opts, 'nmpcGroundCorridorRadiusMeters', max(1.0, 0.25 * opts.gridSize * opts.metersPerUnit));
    opts.nmpcAerialCorridorRadiusMeters = get_option(opts, 'nmpcAerialCorridorRadiusMeters', max(1.0, 0.35 * opts.gridSize * opts.metersPerUnit));
    opts = validate_payload_depletion_options(opts);
end

function opts = validate_payload_depletion_options(opts)
    if ~opts.enableAerialPayloadDepletion && ~opts.enableGroundPayloadDepletion
        return;
    end

    if opts.liquidDensityKgPerL <= 0 || opts.demandPatchAreaM2 <= 0
        error('liquidDensityKgPerL and demandPatchAreaM2 must be positive when payload depletion is enabled.');
    end

    if opts.enableAerialPayloadDepletion
        validate_payload_mass_pair(opts.payloadMassInitialKg, opts.payloadMassCapacityKg, ...
            opts.payloadEmptyToleranceKg, 'payloadMassInitialKg', 'payloadMassCapacityKg');
        if opts.applicationRateLPerHa <= 0
            error('applicationRateLPerHa must be positive when aerial payload depletion is enabled.');
        end
        if opts.sprayMassPerFullServiceKg <= 0
            error('sprayMassPerFullServiceKg must be positive when aerial payload depletion is enabled.');
        end
        if opts.maxSprayFlowKgPerS <= 0
            error('maxSprayFlowKgPerS must be positive when aerial payload depletion is enabled.');
        end

        requiredFlowKgPerS = opts.sprayMassPerFullServiceKg / max(opts.aerialServiceDwellTime, opts.dt);
        if requiredFlowKgPerS > opts.maxSprayFlowKgPerS + 1e-12
            warning('run_paper_simulation:PayloadFlowLimit', ...
                ['Required aerial spray flow %.4f kg/s exceeds maxSprayFlowKgPerS %.4f kg/s. ', ...
                 'Reduce applicationRateLPerHa/demandPatchAreaM2 or increase aerialServiceDwellTime.'], ...
                requiredFlowKgPerS, opts.maxSprayFlowKgPerS);
        end

        validate_payload_refill_mode(opts.refillMode, opts.refillRateKgPerS, 'refillMode');
    end

    if opts.enableGroundPayloadDepletion
        validate_payload_mass_pair(opts.groundPayloadMassInitialKg, opts.groundPayloadMassCapacityKg, ...
            opts.groundPayloadEmptyToleranceKg, 'groundPayloadMassInitialKg', 'groundPayloadMassCapacityKg');
        if opts.groundApplicationRateLPerHa <= 0
            error('groundApplicationRateLPerHa must be positive when ground payload depletion is enabled.');
        end
        if opts.groundSprayMassPerFullServiceKg <= 0
            error('groundSprayMassPerFullServiceKg must be positive when ground payload depletion is enabled.');
        end
        if ~isempty(opts.groundMaxSprayFlowKgPerS)
            if opts.groundMaxSprayFlowKgPerS <= 0
                error('groundMaxSprayFlowKgPerS must be positive when provided.');
            end
            requiredGroundFlowKgPerS = opts.groundSprayMassPerFullServiceKg / max(opts.groundServiceDwellTime, opts.dt);
            if requiredGroundFlowKgPerS > opts.groundMaxSprayFlowKgPerS + 1e-12
                warning('run_paper_simulation:GroundPayloadFlowLimit', ...
                    ['Required ground spray flow %.4f kg/s exceeds groundMaxSprayFlowKgPerS %.4f kg/s. ', ...
                     'Reduce groundApplicationRateLPerHa/demandPatchAreaM2 or increase groundServiceDwellTime.'], ...
                    requiredGroundFlowKgPerS, opts.groundMaxSprayFlowKgPerS);
            end
        end

        validate_payload_refill_mode(opts.groundRefillMode, opts.groundRefillRateKgPerS, 'groundRefillMode');
        validGroundTargets = {'initial', 'capacity'};
        if ~any(strcmpi(opts.groundRefillTarget, validGroundTargets))
            error('Unsupported groundRefillTarget "%s". Use ''initial'' or ''capacity''.', opts.groundRefillTarget);
        end
    end
end

function validate_payload_mass_pair(initialKg, capacityKg, tolKg, initialName, capacityName)
    if any(initialKg(:) < -tolKg)
        error('%s must be nonnegative when payload depletion is enabled.', initialName);
    end
    if any(capacityKg(:) <= 0)
        error('%s must be positive when payload depletion is enabled.', capacityName);
    end

    initialForCheck = initialKg(:);
    capacityForCheck = capacityKg(:);
    if numel(initialForCheck) == 1 && numel(capacityForCheck) > 1
        initialForCheck = repmat(initialForCheck, size(capacityForCheck));
    elseif numel(capacityForCheck) == 1 && numel(initialForCheck) > 1
        capacityForCheck = repmat(capacityForCheck, size(initialForCheck));
    elseif numel(initialForCheck) ~= numel(capacityForCheck)
        error('%s and %s must be scalars or matching-length vectors.', initialName, capacityName);
    end
    if any(initialForCheck > capacityForCheck + tolKg)
        error('%s cannot exceed %s.', initialName, capacityName);
    end
end

function validate_payload_refill_mode(refillMode, refillRateKgPerS, optionName)
    validRefillModes = {'instantatcharger', 'rateatcharger'};
    if ~any(strcmpi(refillMode, validRefillModes))
        error('Unsupported %s "%s". Use ''instantAtCharger'' or ''rateAtCharger''.', optionName, refillMode);
    end
    if strcmpi(refillMode, 'rateAtCharger') && refillRateKgPerS <= 0
        error('%s uses ''rateAtCharger'', so the corresponding refill rate must be positive.', optionName);
    end
end

function value = preset_default(preset, name)
    switch lower(char(preset))
        case 'paper'
            defaults = struct('numIterations', 60, ...
                              'gridSize', 0.35, ...
                              'lineStep', 0.35, ...
                              'hybridClusterSpacing', 1.0, ...
                              'hybridClusterRadius', 1.0, ...
                              'metersPerUnit', 40, ...
                              'groundServiceRadius', 15, ...
                              'aerialServiceRadius', 30, ...
                              'taskCount', 0);
        case 'large'
            defaults = struct('numIterations', 180, ...
                              'gridSize', 0.25, ...
                              'lineStep', 0.25, ...
                              'hybridClusterSpacing', 0.5, ...
                              'hybridClusterRadius', 1.0, ...
                              'metersPerUnit', 50, ...
                              'groundServiceRadius', 20, ...
                              'aerialServiceRadius', 35, ...
                              'taskCount', 220);
        case 'complex'
            defaults = struct('numIterations', 240, ...
                              'gridSize', 0.25, ...
                              'lineStep', 0.25, ...
                              'hybridClusterSpacing', 0.5, ...
                              'hybridClusterRadius', 1.0, ...
                              'metersPerUnit', 50, ...
                              'groundServiceRadius', 20, ...
                              'aerialServiceRadius', 35, ...
                              'taskCount', 360);
        otherwise
            error('Unknown environmentPreset "%s". Use ''paper'', ''large'', or ''complex''.', preset);
    end

    value = defaults.(name);
end

function value = get_option(opts, name, defaultValue)
    if isfield(opts, name) && ~isempty(opts.(name))
        value = opts.(name);
    else
        value = defaultValue;
    end
end

function env = build_mixed_environment(opts)
    h = opts.gridSize;
    rawNodes = zeros(0, 2);
    rawEdges = zeros(0, 3);
    [polygonData, connectors, seedPositions, polygons] = mixed_environment_definition(opts.environmentPreset);

    for k = 1:size(polygonData, 1)
        [nodes, edges] = polygon_component(polygonData{k, 1}, h, polygonData{k, 2});
        [rawNodes, rawEdges] = append_component(rawNodes, rawEdges, nodes, edges);
    end

    for k = 1:numel(connectors)
        [nodes, edges] = polyline_component(connectors{k}, opts.lineStep);
        [rawNodes, rawEdges] = append_component(rawNodes, rawEdges, nodes, edges);
    end

    env = finalize_environment(rawNodes, rawEdges);
    env.kind = 'mixed';
    env.name = 'mixed-dimensional';
    env.preset = opts.environmentPreset;
    env.seedPositions = seedPositions;
    env.polygons = polygons;
    env.nodeClass = classify_mixed_nodes(env.nodes, env.polygons);
end

function env = build_hybrid_environment(opts)
    rawNodes = zeros(0, 2);
    rawEdges = zeros(0, 3);
    [clusterCenters, connectorPairs, seedPositions] = hybrid_environment_definition(opts.environmentPreset);

    for k = 1:size(clusterCenters, 1)
        [nodes, edges] = grid_cluster_component(clusterCenters(k, :), ...
                                                opts.hybridClusterSpacing, ...
                                                opts.hybridClusterRadius);
        [rawNodes, rawEdges] = append_component(rawNodes, rawEdges, nodes, edges);
    end

    for k = 1:size(connectorPairs, 1)
        p1 = clusterCenters(connectorPairs(k, 1), :);
        p2 = clusterCenters(connectorPairs(k, 2), :);
        [nodes, edges] = polyline_component([p1; p2], opts.lineStep);
        [rawNodes, rawEdges] = append_component(rawNodes, rawEdges, nodes, edges);
    end

    env = finalize_environment(rawNodes, rawEdges);
    env.kind = 'hybrid';
    env.name = 'hybrid';
    env.preset = opts.environmentPreset;
    env.seedPositions = seedPositions;
    env.polygons = {};
    env.nodeClass = 2 * ones(size(env.nodes, 1), 1);
end

function [polygonData, connectors, seedPositions, polygons] = mixed_environment_definition(preset)
    switch preset
        case 'paper'
            centerSquare = [-1 -1; 1 -1; 1 1; -1 1];
            leftTri = [-2 -0.8; -2 0.8; -3 0];
            rightTri = [2 -0.8; 2 0.8; 3 0];
            topTri = [-0.8 2; 0.8 2; 0 3];
            bottomTri = [-0.8 -2; 0.8 -2; 0 -3];
            polygons = {centerSquare, leftTri, rightTri, topTri, bottomTri};
            connectors = {
                [-1 0; -2 0]
                [1 0; 2 0]
                [0 1; 0 2]
                [0 -1; 0 -2]
            };
            polygonData = {
                centerSquare, [-1 0; 1 0; 0 1; 0 -1]
                leftTri, [-2 0]
                rightTri, [2 0]
                topTri, [0 2]
                bottomTri, [0 -2]
            };
            seedPositions = [-0.75 -0.75; 0 -0.75; 0.75 -0.75; -0.75 0; 0 0; 0.75 0];

        case 'large'
            centerRect = [-2 -1.5; 2 -1.5; 2 1.5; -2 1.5];
            westRect = [-6 -1.25; -4 -1.25; -4 1.25; -6 1.25];
            eastRect = [4 -1.25; 6 -1.25; 6 1.25; 4 1.25];
            northTri = [-1.4 4; 1.4 4; 0 6];
            southTri = [-1.4 -4; 1.4 -4; 0 -6];
            polygons = {centerRect, westRect, eastRect, northTri, southTri};
            connectors = {
                [-2 0; -4 0]
                [2 0; 4 0]
                [0 1.5; 0 4]
                [0 -1.5; 0 -4]
                [-1.6 1.2; -4 1.0]
                [1.6 -1.2; 4 -1.0]
            };
            polygonData = {
                centerRect, [-2 0; 2 0; 0 1.5; 0 -1.5; -1.6 1.2; 1.6 -1.2]
                westRect, [-4 0; -4 1.0]
                eastRect, [4 0; 4 -1.0]
                northTri, [0 4]
                southTri, [0 -4]
            };
            seedPositions = [-1.5 -1.2; -0.5 -1.2; 0.5 -1.2; 1.5 -1.2; -1 0; 1 0];

        case 'complex'
            centerRect = [-2.5 -1.7; 2.5 -1.7; 2.5 1.7; -2.5 1.7];
            westRect = [-8 -1.4; -5 -1.4; -5 1.4; -8 1.4];
            eastRect = [5 -1.4; 8 -1.4; 8 1.4; 5 1.4];
            northTri = [-1.8 5; 1.8 5; 0 7.5];
            southTri = [-1.8 -5; 1.8 -5; 0 -7.5];
            nwRect = [-8 4; -5.2 4; -5.2 6.5; -8 6.5];
            neRect = [5.2 4; 8 4; 8 6.5; 5.2 6.5];
            swTri = [-8 -4; -5.2 -4; -6.6 -6.8];
            seTri = [5.2 -4; 8 -4; 6.6 -6.8];
            polygons = {centerRect, westRect, eastRect, northTri, southTri, nwRect, neRect, swTri, seTri};
            connectors = {
                [-2.5 0; -5 0]
                [2.5 0; 5 0]
                [0 1.7; 0 5]
                [0 -1.7; 0 -5]
                [-2.5 1.7; -5.2 4]
                [2.5 1.7; 5.2 4]
                [-2.5 -1.7; -5.2 -4]
                [2.5 -1.7; 5.2 -4]
                [-6.5 1.4; -6.5 4]
                [6.5 1.4; 6.5 4]
                [-6.5 -1.4; -6.6 -4]
                [6.5 -1.4; 6.6 -4]
                [-5.2 6.5; -1.8 5]
                [5.2 6.5; 1.8 5]
                [-5.2 -4; -1.8 -5]
                [5.2 -4; 1.8 -5]
            };
            polygonData = {
                centerRect, [-2.5 0; 2.5 0; 0 1.7; 0 -1.7; -2 1.5; 2 1.5; -2 -1.5; 2 -1.5]
                westRect, [-5 0; -6.5 1.4; -6.5 -1.4]
                eastRect, [5 0; 6.5 1.4; 6.5 -1.4]
                northTri, [0 5]
                southTri, [0 -5]
                nwRect, [-5.2 4.8; -6.5 4]
                neRect, [5.2 4.8; 6.5 4]
                swTri, [-6.6 -4]
                seTri, [6.6 -4]
            };
            seedPositions = [-2 -1.4; -1 -1.4; 0 -1.4; 1 -1.4; 2 -1.4; 0 0];

        otherwise
            error('Unknown environmentPreset "%s". Use ''paper'', ''large'', or ''complex''.', preset);
    end
end

function [clusterCenters, connectorPairs, seedPositions] = hybrid_environment_definition(preset)
    switch preset
        case 'paper'
            clusterCenters = [-4 -4; 4 -4; -4 4; 4 4; 0 0];
            connectorPairs = [1 5; 2 5; 3 5; 4 5];
            seedPositions = [-5 -5; -4 -5; -3 -5; 3 -5; 4 -5; 5 -5];

        case 'large'
            clusterCenters = [-8 -4; 0 -4; 8 -4; -8 4; 0 4; 8 4];
            connectorPairs = [1 2; 2 3; 4 5; 5 6; 1 4; 2 5; 3 6; 1 5; 2 6];
            seedPositions = [-9 -5; -8 -5; -7 -5; -1 -5; 0 -5; 1 -5];

        case 'complex'
            [X, Y] = meshgrid([-9 0 9], [-9 0 9]);
            clusterCenters = [X(:), Y(:)];
            connectorPairs = [
                1 2; 2 3; 4 5; 5 6; 7 8; 8 9
                1 4; 4 7; 2 5; 5 8; 3 6; 6 9
                1 5; 5 9; 3 5; 5 7
            ];
            seedPositions = [-10 -10; -9 -10; -8 -10; -1 -10; 0 -10; 1 -10];

        otherwise
            error('Unknown environmentPreset "%s". Use ''paper'', ''large'', or ''complex''.', preset);
    end
end

function nodeClass = classify_mixed_nodes(nodes, polygons)
    nodeClass = 2 * ones(size(nodes, 1), 1); % 1: continuous area, 2: connector/discrete
    for k = 1:numel(polygons)
        poly = polygons{k};
        [in, on] = inpolygon(nodes(:, 1), nodes(:, 2), poly(:, 1), poly(:, 2));
        nodeClass(in | on) = 1;
    end
end

function env = apply_service_weights(env, opts)
    n = size(env.nodes, 1);
    weights = opts.connectorBaseWeight * ones(n, 1);
    weights(env.nodeClass == 1) = opts.areaBaseWeight;

    taskCandidateIdx = service_task_candidates(env, opts.taskNodeMode);
    taskCount = min(max(0, round(opts.taskCount)), numel(taskCandidateIdx));
    taskIdx = zeros(1, 0);
    if taskCount > 0
        selected = randperm(numel(taskCandidateIdx), taskCount);
        taskIdx = taskCandidateIdx(selected);
        weights(taskIdx) = weights(taskIdx) + opts.taskWeight;
    end

    env.coverageWeights = weights(:);
    env.taskCandidateIdx = taskCandidateIdx(:)';
    env.taskIdx = taskIdx(:)';
    env.serviceNodeCount = numel(taskCandidateIdx);
    if isempty(env.taskIdx)
        env.serviceDemandIdx = env.taskCandidateIdx;
    else
        env.serviceDemandIdx = env.taskIdx;
    end
    env.serviceDemandNodeCount = numel(env.serviceDemandIdx);
end

function taskCandidateIdx = service_task_candidates(env, taskNodeMode)
    switch lower(char(taskNodeMode))
        case {'all', 'any'}
            taskCandidateIdx = 1:size(env.nodes, 1);
        case {'area', 'continuous'}
            taskCandidateIdx = find(env.nodeClass == 1)';
        otherwise
            taskCandidateIdx = find(env.nodeClass == 1)';
            if isempty(taskCandidateIdx)
                taskCandidateIdx = 1:size(env.nodes, 1);
            end
    end
end

function [nodes, edges] = grid_cluster_component(clusterCenter, spacing, radius)
    if nargin < 3 || isempty(radius)
        radius = spacing;
    end

    offsets1d = -radius:spacing:radius;
    if isempty(offsets1d) || abs(offsets1d(end) - radius) > 1e-10
        offsets1d = [offsets1d radius];
    end
    [X, Y] = meshgrid(offsets1d, offsets1d);
    nodes = [X(:), Y(:)] + clusterCenter;
    edges = zeros(0, 3);
    for i = 1:size(nodes, 1)-1
        for j = i+1:size(nodes, 1)
            d = norm(nodes(i, :) - nodes(j, :));
            if d <= spacing * 1.01
                edges(end+1, :) = [i j d]; %#ok<AGROW>
            end
        end
    end
end

function [nodes, edges] = polygon_component(vertices, h, extraPoints)
    if nargin < 3
        extraPoints = zeros(0, 2);
    end

    xmin = min(vertices(:, 1));
    xmax = max(vertices(:, 1));
    ymin = min(vertices(:, 2));
    ymax = max(vertices(:, 2));

    xs = xmin:h:xmax;
    ys = ymin:h:ymax;
    [X, Y] = meshgrid(xs, ys);
    [in, on] = inpolygon(X(:), Y(:), vertices(:, 1), vertices(:, 2));
    nodes = [X(in | on), Y(in | on); vertices; extraPoints];
    nodes = unique_rows_tol(nodes, 1e-10);

    maxEdge = sqrt(2) * h * 1.01;
    edges = zeros(0, 3);
    for i = 1:size(nodes, 1)-1
        delta = nodes(i+1:end, :) - nodes(i, :);
        d = sqrt(sum(delta.^2, 2));
        candidateLocal = find(d > 1e-12 & d <= maxEdge);
        for c = candidateLocal'
            j = i + c;
            midpoint = 0.5 * (nodes(i, :) + nodes(j, :));
            [midIn, midOn] = inpolygon(midpoint(1), midpoint(2), vertices(:, 1), vertices(:, 2));
            if midIn || midOn
                edges(end+1, :) = [i j norm(nodes(i, :) - nodes(j, :))]; %#ok<AGROW>
            end
        end
    end
end

function [nodes, edges] = polyline_component(points, stepSize)
    nodes = zeros(0, 2);
    for k = 1:size(points, 1)-1
        p1 = points(k, :);
        p2 = points(k+1, :);
        segmentLength = norm(p2 - p1);
        n = max(2, ceil(segmentLength / stepSize) + 1);
        t = linspace(0, 1, n)';
        segmentNodes = (1 - t) .* p1 + t .* p2;
        if k > 1
            segmentNodes = segmentNodes(2:end, :);
        end
        nodes = [nodes; segmentNodes]; %#ok<AGROW>
    end

    edges = zeros(max(size(nodes, 1)-1, 0), 3);
    for i = 1:size(nodes, 1)-1
        edges(i, :) = [i i+1 norm(nodes(i, :) - nodes(i+1, :))];
    end
end

function [rawNodes, rawEdges] = append_component(rawNodes, rawEdges, nodes, edges)
    offset = size(rawNodes, 1);
    rawNodes = [rawNodes; nodes];
    if ~isempty(edges)
        rawEdges = [rawEdges; edges(:, 1:2) + offset, edges(:, 3)];
    end
end

function env = finalize_environment(rawNodes, rawEdges)
    [nodes, ~, nodeMap] = unique_rows_tol(rawNodes, 1e-10);
    edgePairs = sort([nodeMap(rawEdges(:, 1)), nodeMap(rawEdges(:, 2))], 2);
    edgeWeights = rawEdges(:, 3);
    valid = edgePairs(:, 1) ~= edgePairs(:, 2) & edgeWeights > 0;
    edgePairs = edgePairs(valid, :);
    edgeWeights = edgeWeights(valid);

    [edgePairs, ~, edgeMap] = unique(edgePairs, 'rows');
    edgeWeights = accumarray(edgeMap, edgeWeights, [], @min);

    n = size(nodes, 1);
    adjacency = sparse([edgePairs(:, 1); edgePairs(:, 2)], ...
                       [edgePairs(:, 2); edgePairs(:, 1)], ...
                       [edgeWeights; edgeWeights], n, n);

    env.nodes = nodes;
    env.edges = [edgePairs edgeWeights];
    env.adjacency = adjacency;
    env.distances = all_pairs_shortest_paths(adjacency);
    env.coverageNodes = 1:n;
    env.neighborIdx = cell(1, n);
    env.neighborWeight = cell(1, n);
    for i = 1:n
        nbr = find(adjacency(i, :) > 0);
        env.neighborIdx{i} = nbr(:)';
        env.neighborWeight{i} = full(adjacency(i, nbr));
        env.neighborWeight{i} = env.neighborWeight{i}(:)';
    end
end

function [uniqueRows, ia, ic] = unique_rows_tol(rows, tol)
    keys = round(rows ./ tol);
    [~, ia, ic] = unique(keys, 'rows');
    uniqueRows = rows(ia, :);
end

function distancesMatrix = all_pairs_shortest_paths(adjacency)
    try
        G = graph(adjacency);
        distancesMatrix = distances(G);
    catch
        n = size(adjacency, 1);
        distancesMatrix = inf(n, n);
        for source = 1:n
            distancesMatrix(source, :) = dijkstra(adjacency, source);
        end
    end
end

function dist = dijkstra(adjacency, source)
    n = size(adjacency, 1);
    dist = inf(1, n);
    visited = false(1, n);
    dist(source) = 0;

    for k = 1:n %#ok<NASGU>
        candidateDist = dist;
        candidateDist(visited) = inf;
        [bestDist, u] = min(candidateDist);
        if isinf(bestDist)
            break;
        end

        visited(u) = true;
        neighbors = find(adjacency(u, :) > 0);
        weights = full(adjacency(u, neighbors));
        alt = bestDist + weights;
        improve = alt < dist(neighbors);
        dist(neighbors(improve)) = alt(improve);
    end
end

function agents = initialize_agents(env, N, speedPattern, opts)
    vehicleType = repeat_cell_pattern(opts.vehicleTypePattern, N);
    isAerial = strcmp(vehicleType, 'aerial');
    chargeIdx = choose_initial_charger_nodes(env, vehicleType, opts);
    if isempty(speedPattern)
        speed = choose_by_type(isAerial, opts.aerialSpeed, opts.groundSpeed);
    else
        speed = repeat_pattern(speedPattern, N);
    end
    if isempty(opts.batteryCapacityPattern)
        capacity = choose_by_type(isAerial, opts.aerialBatteryCapacityWh, opts.groundBatteryCapacityWh);
    else
        capacity = repeat_pattern(opts.batteryCapacityPattern, N);
    end
    if isempty(opts.chargeTimePattern)
        chargeTime = choose_by_type(isAerial, opts.aerialChargeTimeSeconds, opts.groundChargeTimeSeconds);
    else
        chargeTime = repeat_pattern(opts.chargeTimePattern, N);
    end

    agents.N = N;
    agents.nodeIdx = chargeIdx;
    agents.chargeIdx = chargeIdx;
    agents.vehicleType = vehicleType;
    agents.isAerial = isAerial;
    agents.aerialUsesGraphMotion = opts.aerialUsesGraphMotion;
    agents.dynamicsModel = repmat({char(opts.groundDynamicsModel)}, 1, N);
    agents.dynamicsModel(isAerial) = {char(opts.aerialDynamicsModel)};
    agents.aerialPowerModel = char(opts.aerialPowerModel);
    agents.speed = speed;
    agents.capacity = capacity;
    agents.battery = agents.capacity;
    agents.reserveEnergy = capacity .* choose_by_type(isAerial, opts.reserveFractionAerial, opts.reserveFractionGround);
    agents.chargeTime = chargeTime;
    agents.chargeRate = capacity ./ max(chargeTime, eps);
    if isfield(opts, 'chargeRatePattern') && ~isempty(opts.chargeRatePattern)
        agents.chargeRate = repeat_pattern(opts.chargeRatePattern, N);
    end
    agents.moveEnergyRate = choose_by_type(isAerial, opts.aerialMoveEnergyRate, opts.groundMoveEnergyRate);
    agents.servicePower = choose_by_type(isAerial, opts.aerialServicePower, opts.groundServicePower);
    agents.idlePower = choose_by_type(isAerial, opts.aerialIdlePower, opts.groundIdlePower);
    agents.chargeEfficiency = choose_by_type(isAerial, opts.aerialChargeEfficiency, opts.groundChargeEfficiency);
    agents.chargeTaper = choose_by_type(isAerial, opts.aerialChargeTaper, opts.groundChargeTaper);
    agents.maxSortieTime = choose_by_type(isAerial, opts.aerialMaxSortieTime, opts.groundMaxSortieTime);
    agents.communicationRadius = choose_by_type(isAerial, opts.aerialCommunicationRadius, opts.groundCommunicationRadius) ./ env.metersPerUnit;
    agents.serviceRadius = choose_by_type(isAerial, opts.aerialServiceRadius, opts.groundServiceRadius) ./ env.metersPerUnit;
    agents.areaEfficiency = choose_by_type(isAerial, opts.aerialAreaEfficiency, opts.groundAreaEfficiency);
    agents.connectorEfficiency = choose_by_type(isAerial, opts.aerialConnectorEfficiency, opts.groundConnectorEfficiency);
    agents.serviceDwellTime = choose_by_type(isAerial, opts.aerialServiceDwellTime, opts.groundServiceDwellTime);
    agents.activeServiceIdx = zeros(1, N);
    agents.serviceCreditSeconds = zeros(1, N);
    agents.chargeElapsed = zeros(1, N);
    agents.sortieElapsed = zeros(1, N);
    agents.energyUsed = zeros(1, N);
    agents.status = zeros(1, N); % 0 serving, 1 returning, 2 charging
    agents.position = env.nodes(chargeIdx, :);
    agents.velocityMetersPerSecond = zeros(N, 2);
    agents.headingRad = initial_agent_headings(env, chargeIdx, isAerial);
    agents.yawRateRadPerSecond = zeros(1, N);
    agents.altitudeMeters = zeros(1, N);
    if opts.enableNMPC
        agents.altitudeMeters(isAerial) = opts.aerialGroundAltitudeMeters;
    else
        agents.altitudeMeters(isAerial) = opts.aerialCruiseAltitudeMeters;
    end
    agents.verticalVelocityMetersPerSecond = zeros(1, N);
    agents.controllerType = repmat({'graph'}, 1, N);
    if opts.enableNMPC
        agents.controllerType(:) = {'nmpc'};
    end
    agents.lowLevelControlEnabled = opts.enableNMPC;
    agents.disableEnergyScreen = opts.disableEnergyScreen;
    agents.disablePayloadScreen = opts.disablePayloadScreen;
    agents.speedBlindPartition = opts.speedBlindPartition;
    agents.actualEnergyFactor = opts.actualEnergyFactor;
    agents.prorateServiceDwell = opts.prorateServiceDwell;
    agents.nmpcParallel = opts.nmpcParallel;
    agents.nmpcStartParallelPool = opts.nmpcStartParallelPool;
    agents.nmpcWorkerCount = opts.nmpcWorkerCount;
    agents.nmpcSampleTime = opts.nmpcSampleTime;
    agents.nmpcPredictionHorizon = opts.nmpcPredictionHorizon;
    agents.nmpcUseFmincon = opts.nmpcUseFmincon;
    agents.nmpcMaxSolverTimeSeconds = opts.nmpcMaxSolverTimeSeconds;
    agents.nmpcMaxIterations = opts.nmpcMaxIterations;
    agents.nmpcMaxFunctionEvaluations = opts.nmpcMaxFunctionEvaluations;
    agents.nmpcAccelerationLimit = choose_by_type(isAerial, opts.nmpcAerialAccelerationLimit, opts.nmpcGroundAccelerationLimit);
    agents.nmpcAerialVerticalAccelerationLimit = choose_by_type(isAerial, opts.nmpcAerialVerticalAccelerationLimit, opts.nmpcGroundAccelerationLimit);
    agents.groundWheelTrackMeters = opts.groundWheelTrackMeters * ones(1, N);
    agents.groundMaxYawRate = opts.groundMaxYawRate * ones(1, N);
    agents.groundMaxYawAcceleration = opts.groundMaxYawAcceleration * ones(1, N);
    agents.groundAllowReverse = logical(opts.groundAllowReverse);
    agents.aerialGroundAltitudeMeters = opts.aerialGroundAltitudeMeters * ones(1, N);
    agents.aerialCruiseAltitudeMeters = opts.aerialCruiseAltitudeMeters * ones(1, N);
    agents.aerialTakeoffLandingTimeSeconds = opts.aerialTakeoffLandingTimeSeconds * ones(1, N);
    agents.aerialMaxVerticalSpeed = opts.aerialMaxVerticalSpeed * ones(1, N);
    agents.aerialMassWithoutPayloadKg = opts.aerialMassWithoutPayloadKg * ones(1, N);
    agents.aerialPayloadKg = opts.aerialPayloadKg * ones(1, N);
    aerialPayloadInitial = repeat_pattern(opts.payloadMassInitialKg, N);
    aerialPayloadCapacity = repeat_pattern(opts.payloadMassCapacityKg, N);
    groundPayloadInitial = repeat_pattern(opts.groundPayloadMassInitialKg, N);
    groundPayloadCapacity = repeat_pattern(opts.groundPayloadMassCapacityKg, N);
    if opts.enableAerialPayloadDepletion && any(aerialPayloadInitial(isAerial) > aerialPayloadCapacity(isAerial) + opts.payloadEmptyToleranceKg)
        error('payloadMassInitialKg cannot exceed payloadMassCapacityKg for aerial robots.');
    end
    if opts.enableGroundPayloadDepletion && any(groundPayloadInitial(~isAerial) > groundPayloadCapacity(~isAerial) + opts.groundPayloadEmptyToleranceKg)
        error('groundPayloadMassInitialKg cannot exceed groundPayloadMassCapacityKg for ground robots.');
    end
    agents.enablePayloadDepletion = logical(opts.enableAerialPayloadDepletion);
    agents.enableAerialPayloadDepletion = logical(opts.enableAerialPayloadDepletion);
    agents.enableGroundPayloadDepletion = logical(opts.enableGroundPayloadDepletion);
    agents.payloadMassInitialKg = nan(1, N);
    agents.payloadMassInitialKg(isAerial) = aerialPayloadInitial(isAerial);
    if opts.enableGroundPayloadDepletion
        agents.payloadMassInitialKg(~isAerial) = groundPayloadInitial(~isAerial);
    end
    agents.payloadMassCapacityKg = nan(1, N);
    agents.payloadMassCapacityKg(isAerial) = aerialPayloadCapacity(isAerial);
    if opts.enableGroundPayloadDepletion
        agents.payloadMassCapacityKg(~isAerial) = groundPayloadCapacity(~isAerial);
    end
    agents.payloadMassKg = nan(1, N);
    agents.payloadMassKg(isAerial) = aerialPayloadInitial(isAerial);
    if opts.enableGroundPayloadDepletion
        agents.payloadMassKg(~isAerial) = groundPayloadInitial(~isAerial);
    end
    agents.payloadRefillTargetKg = agents.payloadMassInitialKg;
    if opts.enableGroundPayloadDepletion && strcmpi(opts.groundRefillTarget, 'capacity')
        agents.payloadRefillTargetKg(~isAerial) = agents.payloadMassCapacityKg(~isAerial);
    end
    agents.liquidDensityKgPerL = opts.liquidDensityKgPerL;
    agents.applicationRateLPerHa = opts.applicationRateLPerHa;
    agents.groundApplicationRateLPerHa = opts.groundApplicationRateLPerHa;
    agents.demandPatchAreaM2 = opts.demandPatchAreaM2;
    agents.sprayMassPerFullServiceKg = choose_by_type(isAerial, opts.sprayMassPerFullServiceKg, opts.groundSprayMassPerFullServiceKg);
    agents.maxSprayFlowKgPerS = choose_by_type(isAerial, opts.maxSprayFlowKgPerS, nan_if_empty(opts.groundMaxSprayFlowKgPerS));
    agents.payloadEmptyToleranceKg = choose_by_type(isAerial, opts.payloadEmptyToleranceKg, opts.groundPayloadEmptyToleranceKg);
    agents.refillMode = repmat({char(opts.groundRefillMode)}, 1, N);
    agents.refillMode(isAerial) = {char(opts.refillMode)};
    agents.refillRateKgPerS = choose_by_type(isAerial, opts.refillRateKgPerS, opts.groundRefillRateKgPerS);
    agents.groundRefillTarget = char(opts.groundRefillTarget);
    agents.sprayMassConsumedKg = zeros(1, N);
    agents.cumulativeSprayMassConsumedKg = zeros(1, N);
    agents.payloadRefillEvents = zeros(1, N);
    agents.payloadEmptyReturnEvents = zeros(1, N);
    agents.aerialReferenceMassKg = opts.aerialReferenceMassKg * ones(1, N);
    agents.aerialHoverPowerW = opts.aerialHoverPowerW * ones(1, N);
    agents.aerialDragPowerCoefficient = opts.aerialDragPowerCoefficient * ones(1, N);
    agents.aerialClimbPowerCoefficient = opts.aerialClimbPowerCoefficient * ones(1, N);
    agents.nmpcTrackingWeight = opts.nmpcTrackingWeight;
    agents.nmpcTerminalWeight = opts.nmpcTerminalWeight;
    agents.nmpcControlWeight = opts.nmpcControlWeight;
    agents.nmpcSmoothnessWeight = opts.nmpcSmoothnessWeight;
    agents.nmpcNodeSyncToleranceMeters = opts.nmpcNodeSyncToleranceMeters;
    agents.nmpcFallbackToProjectedControl = opts.nmpcFallbackToProjectedControl;
    agents.nmpcEnforceGraphCorridor = logical(opts.nmpcEnforceGraphCorridor);
    agents.nmpcCorridorRadiusMeters = choose_by_type(isAerial, opts.nmpcAerialCorridorRadiusMeters, opts.nmpcGroundCorridorRadiusMeters);
    agents.nmpcSolverTime = zeros(1, N);
    agents.nmpcExitFlag = zeros(1, N);
    agents.nmpcTrackingErrorMeters = zeros(1, N);
    agents.nmpcSubsteps = zeros(1, N);
    agents.nmpcParallelUsed = false;
    agents.nmpcTrajectoryMeters = cell(1, N);
    agents.nmpcControlMetersPerSecond = cell(1, N);
    agents.nmpcControlInput = cell(1, N);
    agents.executedDistanceMeters = zeros(1, N);
    agents.plannedTargetIdx = chargeIdx;
    agents.plannedEndIdx = chargeIdx;
    agents.dt = opts.dt;
    agents.metersPerUnit = env.metersPerUnit;
    agents.speedUnits = 'm/s';
    agents.energyUnits = 'Wh';
    agents.powerUnits = 'W';
    agents.moveEnergyRateUnits = 'Wh/m';
    agents.communicationRadiusUnits = 'm';
    agents.serviceRadiusUnits = 'm';
    agents.arrivalTolerance = opts.arrivalTolerance;
end

function headingRad = initial_agent_headings(env, chargeIdx, isAerial)
    positions = env.nodes(chargeIdx, :);
    headingRad = zeros(1, numel(chargeIdx));
    for i = 1:numel(chargeIdx)
        if isAerial(i)
            continue;
        end
        target = -positions(i, :);
        if norm(target) > 1e-12
            headingRad(i) = atan2(target(2), target(1));
        end
    end
end

function idx = choose_initial_charger_nodes(env, vehicleType, opts)
    if nargin < 3
        opts = struct();
    end

    nodeOverride = get_option(opts, 'initialChargerNodeIdx', []);
    if ~isempty(nodeOverride)
        idx = round(repeat_pattern(nodeOverride, numel(vehicleType)));
        if any(idx < 1) || any(idx > size(env.nodes, 1))
            error('initialChargerNodeIdx contains a node index outside the environment node set.');
        end
        return;
    end

    seedOverride = get_option(opts, 'initialChargerPositions', []);
    seedOverrideMeters = get_option(opts, 'initialChargerPositionsMeters', []);
    if isempty(seedOverride) && ~isempty(seedOverrideMeters)
        seedOverride = seedOverrideMeters ./ env.metersPerUnit;
    end
    if ~isempty(seedOverride)
        if size(seedOverride, 2) ~= 2
            error('initialChargerPositions must be an N-by-2 array of [x y] coordinates.');
        end
        idx = choose_unique_nearest_nodes(env.nodes, seedOverride, numel(vehicleType));
        return;
    end

    isAerial = strcmp(vehicleType, 'aerial');
    if isfield(env, 'kind') && strcmp(env.kind, 'mixed') && isfield(env, 'polygons') && ~isempty(env.polygons)
        seedPositions = mixed_initial_seed_positions(env, isAerial);
    else
        seedPositions = spread_fallback_seed_positions(env, numel(vehicleType));
    end

    idx = choose_unique_nearest_nodes(env.nodes, seedPositions, numel(vehicleType));
end

function seedPositions = mixed_initial_seed_positions(env, isAerial)
    centerPoly = env.polygons{1};
    xMin = min(centerPoly(:, 1));
    xMax = max(centerPoly(:, 1));
    yMin = min(centerPoly(:, 2));
    yMax = max(centerPoly(:, 2));
    width = max(xMax - xMin, eps);
    height = max(yMax - yMin, eps);

    groundCount = sum(~isAerial);
    aerialCount = sum(isAerial);
    groundSeeds = rectangular_seed_layout(groundCount, ...
        [xMin + 0.08 * width, xMax - 0.08 * width], ...
        [yMin + 0.16 * height, yMin + 0.36 * height], 3);
    aerialSeeds = rectangular_seed_layout(aerialCount, ...
        [xMin + 0.20 * width, xMax - 0.20 * width], ...
        [yMin + 0.66 * height, yMin + 0.88 * height], 2);

    seedPositions = zeros(numel(isAerial), 2);
    seedPositions(~isAerial, :) = groundSeeds;
    seedPositions(isAerial, :) = aerialSeeds;
end

function seeds = rectangular_seed_layout(count, xRange, yRange, maxPerRow)
    seeds = zeros(count, 2);
    if count == 0
        return;
    end

    rowCount = max(1, ceil(count / maxPerRow));
    rowCount = min(rowCount, count);
    yValues = linspace(yRange(1), yRange(2), rowCount);
    placed = 0;
    for row = 1:rowCount
        remaining = count - placed;
        rowsLeft = rowCount - row + 1;
        thisRowCount = ceil(remaining / rowsLeft);
        if thisRowCount == 1
            xValues = mean(xRange);
        else
            xValues = linspace(xRange(1), xRange(2), thisRowCount);
        end
        rows = placed + (1:thisRowCount);
        seeds(rows, :) = [xValues(:), repmat(yValues(row), thisRowCount, 1)];
        placed = placed + thisRowCount;
    end
end

function seedPositions = spread_fallback_seed_positions(env, N)
    if isfield(env, 'seedPositions') && size(env.seedPositions, 1) >= N
        seedPositions = env.seedPositions(1:N, :);
        return;
    end

    nodes = env.nodes;
    xMin = min(nodes(:, 1));
    xMax = max(nodes(:, 1));
    yMin = min(nodes(:, 2));
    yMax = max(nodes(:, 2));
    xValues = linspace(xMin, xMax, N + 2)';
    seedPositions = [xValues(2:end-1), repmat(yMin + 0.08 * (yMax - yMin), N, 1)];
end

function idx = choose_unique_nearest_nodes(nodes, seedPositions, N)
    idx = zeros(1, N);
    used = false(size(nodes, 1), 1);
    for i = 1:N
        seed = seedPositions(mod(i-1, size(seedPositions, 1)) + 1, :);
        d = sum((nodes - seed).^2, 2);
        d(used) = inf;
        if all(isinf(d))
            d = sum((nodes - seed).^2, 2);
        end
        [~, idx(i)] = min(d);
        used(idx(i)) = true;
    end
end

function values = repeat_pattern(pattern, N)
    pattern = pattern(:)';
    values = pattern(mod(0:N-1, numel(pattern)) + 1);
end

function values = repeat_cell_pattern(pattern, N)
    if ischar(pattern) || isstring(pattern)
        pattern = cellstr(pattern);
    end
    values = cell(1, N);
    for i = 1:N
        values{i} = lower(char(pattern{mod(i-1, numel(pattern)) + 1}));
        if ~strcmp(values{i}, 'ground') && ~strcmp(values{i}, 'aerial')
            error('Vehicle type must be ''ground'' or ''aerial''.');
        end
    end
end

function values = choose_by_type(isAerial, aerialValue, groundValue)
    values = groundValue * ones(1, numel(isAerial));
    values(isAerial) = aerialValue;
end

function value = nan_if_empty(value)
    if isempty(value)
        value = nan;
    end
end

function meters = distance_units_to_meters(env, distanceUnits)
    meters = distanceUnits .* env.metersPerUnit;
end

function distanceUnits = meters_to_distance_units(agents, meters)
    distanceUnits = meters ./ agents.metersPerUnit;
end

function energyWh = power_energy(powerW, dtSeconds)
    energyWh = powerW .* dtSeconds ./ 3600;
end

function dist = travel_distance(env, agents, agentIdx, sourceIdx, targetIdx)
    if uses_direct_aerial_motion(agents, agentIdx)
        dist = norm(env.nodes(sourceIdx, :) - env.nodes(targetIdx, :));
    else
        dist = env.distances(sourceIdx, targetIdx);
    end
end

function D = travel_distance_to_agents(env, agents, agentIdxList)
    n = size(env.nodes, 1);
    D = inf(n, numel(agentIdxList));
    for k = 1:numel(agentIdxList)
        agentIdx = agentIdxList(k);
        sourceIdx = agents.nodeIdx(agentIdx);
        if uses_direct_aerial_motion(agents, agentIdx)
            D(:, k) = sqrt(sum((env.nodes - env.nodes(sourceIdx, :)).^2, 2));
        else
            D(:, k) = env.distances(:, sourceIdx);
        end
    end
end

function D = travel_distance_between_nodes(env, agents, agentIdx, sourceIdx, targetIdx)
    if uses_direct_aerial_motion(agents, agentIdx)
        sourcePos = env.nodes(sourceIdx(:), :);
        targetPos = env.nodes(targetIdx(:), :);
        D = zeros(size(sourcePos, 1), size(targetPos, 1));
        for r = 1:size(sourcePos, 1)
            D(r, :) = sqrt(sum((targetPos - sourcePos(r, :)).^2, 2))';
        end
    else
        D = env.distances(sourceIdx, targetIdx);
    end
end

function tf = uses_direct_aerial_motion(agents, agentIdx)
    tf = agents.isAerial(agentIdx) && ...
         isfield(agents, 'aerialUsesGraphMotion') && ...
         ~agents.aerialUsesGraphMotion;
end

function efficiency = node_efficiency(env, agents, agentIdxList)
    n = size(env.nodes, 1);
    efficiency = ones(n, numel(agentIdxList));
    for k = 1:numel(agentIdxList)
        agentIdx = agentIdxList(k);
        efficiency(:, k) = node_efficiency_for_agent(env, agents, agentIdx, 1:n)';
    end
end

function efficiency = node_efficiency_for_agent(env, agents, agentIdx, nodeIdx)
    efficiency = agents.connectorEfficiency(agentIdx) * ones(1, numel(nodeIdx));
    isArea = env.nodeClass(nodeIdx) == 1;
    efficiency(isArea) = agents.areaEfficiency(agentIdx);
end

function adjustedDistance = apply_energy_feasibility(env, agents, agentIdxList, D, adjustedDistance, serviceState)
    if nargin < 6
        serviceState = [];
    end
    for k = 1:numel(agentIdxList)
        agentIdx = agentIdxList(k);
        homeD = travel_distance_between_nodes(env, agents, agentIdx, (1:size(env.nodes, 1))', agents.chargeIdx(agentIdx));
        outboundMeters = distance_units_to_meters(env, D(:, k)')';
        returnMeters = distance_units_to_meters(env, homeD(:)')';
        outboundTime = outboundMeters ./ max(agents.speed(agentIdx), eps);
        returnTime = returnMeters ./ max(agents.speed(agentIdx), eps);
        sortieEnergy = estimate_travel_energy(agents, agentIdx, outboundMeters, outboundTime) + ...
            estimate_travel_energy(agents, agentIdx, returnMeters, returnTime) + ...
            estimate_service_energy(agents, agentIdx, agents.dt) + ...
            agents.reserveEnergy(agentIdx);
        infeasible = sortieEnergy > agents.battery(agentIdx) + 1e-9;
        if ~agents.disableEnergyScreen
            adjustedDistance(infeasible, k) = inf;
        end
        if ~agents.disablePayloadScreen
            adjustedDistance = apply_payload_service_feasibility(env, agents, agentIdx, adjustedDistance, k, serviceState);
        end
    end
end

function energy = movement_energy(agents, agentIdx, distance)
    energy = agents.moveEnergyRate(agentIdx) .* distance .* agents.metersPerUnit;
end

function energyWh = estimate_travel_energy(agents, agentIdx, distanceMeters, travelSeconds)
    distanceMeters = max(distanceMeters, 0);
    travelSeconds = max(travelSeconds, eps);
    if is_aerial_power_aware(agents, agentIdx)
        speedMetersPerSecond = distanceMeters ./ travelSeconds;
        powerW = aerial_flight_power(agents, agentIdx, speedMetersPerSecond, zeros(size(speedMetersPerSecond)));
        energyWh = power_energy(powerW, travelSeconds);
    else
        energyWh = agents.moveEnergyRate(agentIdx) .* distanceMeters + ...
            power_energy(agents.idlePower(agentIdx), travelSeconds);
    end
    energyWh(distanceMeters <= 1e-12) = 0;
end

function energyWh = estimate_service_energy(agents, agentIdx, serviceSeconds)
    serviceSeconds = max(serviceSeconds, 0);
    if is_aerial_power_aware(agents, agentIdx)
        energyWh = power_energy(aerial_flight_power(agents, agentIdx, 0, 0) + ...
            agents.servicePower(agentIdx), serviceSeconds);
    else
        energyWh = power_energy(agents.servicePower(agentIdx), serviceSeconds);
    end
end

function energyWh = interval_energy_use(agents, agentIdx, distanceMeters, intervalSeconds, serviceSeconds, nmpcResult)
    intervalSeconds = max(intervalSeconds, 0);
    serviceSeconds = min(max(serviceSeconds, 0), intervalSeconds);
    if is_aerial_power_aware(agents, agentIdx)
        if ~isempty(nmpcResult) && isstruct(nmpcResult) && isfield(nmpcResult, 'speedProfileMetersPerSecond') && ...
                ~isempty(nmpcResult.speedProfileMetersPerSecond)
            speedProfile = nmpcResult.speedProfileMetersPerSecond(:);
            if isfield(nmpcResult, 'verticalSpeedProfileMetersPerSecond') && ...
                    ~isempty(nmpcResult.verticalSpeedProfileMetersPerSecond)
                verticalSpeed = nmpcResult.verticalSpeedProfileMetersPerSecond(:);
            else
                verticalSpeed = zeros(size(speedProfile));
            end
            substepSeconds = intervalSeconds / max(numel(speedProfile), 1);
            energyWh = sum(power_energy(aerial_flight_power(agents, agentIdx, speedProfile, verticalSpeed), substepSeconds));
        else
            travelSeconds = min(intervalSeconds, distanceMeters ./ max(agents.speed(agentIdx), eps));
            hoverSeconds = max(0, intervalSeconds - travelSeconds);
            cruiseEnergy = estimate_travel_energy(agents, agentIdx, distanceMeters, max(travelSeconds, eps));
            hoverEnergy = power_energy(aerial_flight_power(agents, agentIdx, 0, 0), hoverSeconds);
            energyWh = cruiseEnergy + hoverEnergy;
        end
        energyWh = energyWh + power_energy(agents.servicePower(agentIdx), serviceSeconds);
    else
        energyWh = agents.moveEnergyRate(agentIdx) .* max(distanceMeters, 0) + ...
            power_energy(agents.idlePower(agentIdx), max(0, intervalSeconds - serviceSeconds)) + ...
            power_energy(agents.servicePower(agentIdx), serviceSeconds);
    end
    energyWh = energyWh * agents.actualEnergyFactor;
end

function powerW = aerial_flight_power(agents, agentIdx, speedMetersPerSecond, verticalSpeedMetersPerSecond)
    payloadKg = current_aerial_payload_kg(agents, agentIdx);
    massRatio = max(0.1, (agents.aerialMassWithoutPayloadKg(agentIdx) + payloadKg) ./ ...
        max(agents.aerialReferenceMassKg(agentIdx), eps));
    hoverPower = agents.aerialHoverPowerW(agentIdx) .* massRatio.^1.5;
    speedMetersPerSecond = max(speedMetersPerSecond, 0);
    climbRate = max(verticalSpeedMetersPerSecond, 0);
    powerW = hoverPower + agents.aerialDragPowerCoefficient(agentIdx) .* speedMetersPerSecond.^2 + ...
        agents.aerialClimbPowerCoefficient(agentIdx) .* climbRate;
end

function tf = is_aerial_power_aware(agents, agentIdx)
    tf = agents.isAerial(agentIdx) && isfield(agents, 'aerialPowerModel') && ...
        strcmpi(char(agents.aerialPowerModel), 'djiT50');
end

function tf = payload_depletion_enabled_for_agent(agents, agentIdx)
    tf = false;
    if ~isfield(agents, 'isAerial') || numel(agents.isAerial) < agentIdx || ...
            ~isfield(agents, 'payloadMassKg') || numel(agents.payloadMassKg) < agentIdx
        return;
    end
    if agents.isAerial(agentIdx)
        if isfield(agents, 'enableAerialPayloadDepletion')
            tf = logical(agents.enableAerialPayloadDepletion);
        elseif isfield(agents, 'enablePayloadDepletion')
            tf = logical(agents.enablePayloadDepletion);
        end
    elseif isfield(agents, 'enableGroundPayloadDepletion')
        tf = logical(agents.enableGroundPayloadDepletion);
    end
end

function payloadKg = current_aerial_payload_kg(agents, agentIdx)
    payloadKg = agents.aerialPayloadKg(agentIdx);
    if payload_depletion_enabled_for_agent(agents, agentIdx)
        livePayload = agents.payloadMassKg(agentIdx);
        if isfinite(livePayload)
            payloadKg = max(0, livePayload);
        end
    end
end

function tf = payload_empty_away_from_charger(agents, agentIdx)
    tf = false;
    if ~payload_depletion_enabled_for_agent(agents, agentIdx) || agents.nodeIdx(agentIdx) == agents.chargeIdx(agentIdx)
        return;
    end
    tolKg = payload_empty_tolerance(agents, agentIdx);
    if agents.isAerial(agentIdx)
        tf = agents.payloadMassKg(agentIdx) <= tolKg;
    else
        tf = agents.payloadMassKg(agentIdx) + tolKg < agents.sprayMassPerFullServiceKg(agentIdx);
    end
end

function agents = trigger_payload_empty_return(agents, agentIdx)
    if agents.status(agentIdx) ~= 1
        agents.payloadEmptyReturnEvents(agentIdx) = agents.payloadEmptyReturnEvents(agentIdx) + 1;
    end
    agents.status(agentIdx) = 1;
    agents.activeServiceIdx(agentIdx) = 0;
end

function tf = payload_ready_for_service(agents, agentIdx)
    if ~payload_depletion_enabled_for_agent(agents, agentIdx)
        tf = true;
        return;
    end
    targetKg = payload_refill_target_kg(agents, agentIdx);
    tf = agents.payloadMassKg(agentIdx) >= targetKg - payload_empty_tolerance(agents, agentIdx);
end

function targetKg = payload_refill_target_kg(agents, agentIdx)
    targetKg = agents.payloadMassInitialKg(agentIdx);
    if isfield(agents, 'payloadRefillTargetKg') && numel(agents.payloadRefillTargetKg) >= agentIdx && ...
            isfinite(agents.payloadRefillTargetKg(agentIdx))
        targetKg = agents.payloadRefillTargetKg(agentIdx);
    end
    if isfield(agents, 'payloadMassCapacityKg') && numel(agents.payloadMassCapacityKg) >= agentIdx && ...
            isfinite(agents.payloadMassCapacityKg(agentIdx))
        targetKg = min(targetKg, agents.payloadMassCapacityKg(agentIdx));
    end
    targetKg = max(0, targetKg);
end

function agents = refill_payload_at_charger(agents, agentIdx, refillSeconds)
    if ~payload_depletion_enabled_for_agent(agents, agentIdx) || agents.nodeIdx(agentIdx) ~= agents.chargeIdx(agentIdx)
        return;
    end

    oldPayloadKg = agents.payloadMassKg(agentIdx);
    if ~isfinite(oldPayloadKg)
        oldPayloadKg = 0;
    end
    targetKg = payload_refill_target_kg(agents, agentIdx);
    switch lower(payload_refill_mode(agents, agentIdx))
        case 'instantatcharger'
            newPayloadKg = targetKg;
        case 'rateatcharger'
            refillRateKgPerS = payload_refill_rate(agents, agentIdx);
            if isinf(refillRateKgPerS)
                newPayloadKg = targetKg;
            else
                newPayloadKg = min(targetKg, oldPayloadKg + max(0, refillSeconds) * refillRateKgPerS);
            end
        otherwise
            error('Unsupported refillMode "%s".', payload_refill_mode(agents, agentIdx));
    end

    newPayloadKg = min(targetKg, max(0, newPayloadKg));
    if newPayloadKg > oldPayloadKg + payload_empty_tolerance(agents, agentIdx)
        agents.payloadRefillEvents(agentIdx) = agents.payloadRefillEvents(agentIdx) + 1;
    end
    agents.payloadMassKg(agentIdx) = newPayloadKg;
end

function feasible = payload_service_candidate_feasible(agents, agentIdx, progressFraction)
    feasible = true(size(progressFraction));
    if ~payload_depletion_enabled_for_agent(agents, agentIdx)
        return;
    end
    payloadKg = agents.payloadMassKg(agentIdx);
    tolKg = payload_empty_tolerance(agents, agentIdx);
    if payloadKg <= tolKg
        feasible(:) = false;
        return;
    end
    if agents.isAerial(agentIdx)
        feasible(:) = true;
        return;
    end
    sprayMassPerFullServiceKg = agents.sprayMassPerFullServiceKg(agentIdx);
    remainingProgress = max(0, 1 - progressFraction);
    requiredMassKg = remainingProgress .* sprayMassPerFullServiceKg;
    requiredMassKg = min(requiredMassKg, sprayMassPerFullServiceKg);
    feasible = payloadKg + tolKg >= requiredMassKg;
end

function adjustedDistance = apply_payload_service_feasibility(env, agents, agentIdx, adjustedDistance, distanceColumn, serviceState)
    if ~payload_depletion_enabled_for_agent(agents, agentIdx) || ...
            ~isfield(env, 'serviceDemandIdx') || isempty(env.serviceDemandIdx)
        return;
    end

    demandIdx = env.serviceDemandIdx(:);
    progressFraction = zeros(size(env.nodes, 1), 1);
    if ~isempty(serviceState)
        [servicedMask, progressFraction] = unpack_service_state(serviceState, env);
        pending = demandIdx(~servicedMask(demandIdx));
    else
        pending = demandIdx;
    end
    if isempty(pending)
        return;
    end
    feasiblePayload = payload_service_candidate_feasible(agents, agentIdx, progressFraction(pending));
    adjustedDistance(pending(~feasiblePayload), distanceColumn) = inf;
end

function [actualProgress, massConsumedKg, effectiveServiceSeconds] = payload_limited_service_credit( ...
        agents, agentIdx, creditSeconds, dwellTime, currentProgress)
    dwellTime = max(dwellTime, eps);
    sprayMassPerFullServiceKg = agents.sprayMassPerFullServiceKg(agentIdx);
    plannedProgress = creditSeconds / dwellTime;
    remainingProgress = max(0, 1 - currentProgress);
    plannedProgress = min(plannedProgress, remainingProgress);
    plannedProgress = min(max(plannedProgress, 0), 1);
    massNeededKg = plannedProgress * sprayMassPerFullServiceKg;
    availablePayloadKg = max(0, agents.payloadMassKg(agentIdx));

    if availablePayloadKg >= massNeededKg - payload_empty_tolerance(agents, agentIdx)
        actualProgress = plannedProgress;
        massConsumedKg = min(availablePayloadKg, massNeededKg);
        effectiveServiceSeconds = creditSeconds;
    else
        actualProgress = availablePayloadKg / max(sprayMassPerFullServiceKg, eps);
        actualProgress = min(actualProgress, plannedProgress);
        actualProgress = min(max(actualProgress, 0), 1);
        massConsumedKg = min(availablePayloadKg, actualProgress * sprayMassPerFullServiceKg);
        effectiveServiceSeconds = actualProgress * dwellTime;
    end
end

function agents = adjust_service_energy_for_payload_limit(agents, agentIdx, plannedServiceSeconds, effectiveServiceSeconds)
    serviceSecondsRefund = max(0, plannedServiceSeconds - effectiveServiceSeconds);
    if serviceSecondsRefund <= 0
        return;
    end
    refundWh = power_energy(agents.servicePower(agentIdx), serviceSecondsRefund);
    agents.battery(agentIdx) = min(agents.capacity(agentIdx), agents.battery(agentIdx) + refundWh);
    agents.energyUsed(agentIdx) = max(0, agents.energyUsed(agentIdx) - refundWh);
end

function frac = payload_fraction(agents)
    frac = nan(size(agents.payloadMassKg));
    denom = agents.payloadMassInitialKg;
    fallback = agents.payloadMassCapacityKg;
    tolKg = payload_empty_tolerance_vector(agents);
    useFallback = ~isfinite(denom) | denom <= tolKg;
    denom(useFallback) = fallback(useFallback);
    valid = isfinite(agents.payloadMassKg) & isfinite(denom) & denom > tolKg;
    frac(valid) = min(1, max(0, agents.payloadMassKg(valid) ./ denom(valid)));
end

function tolKg = payload_empty_tolerance(agents, agentIdx)
    tolKg = 1e-6;
    if isfield(agents, 'payloadEmptyToleranceKg') && ~isempty(agents.payloadEmptyToleranceKg)
        if isscalar(agents.payloadEmptyToleranceKg)
            tolKg = agents.payloadEmptyToleranceKg;
        elseif numel(agents.payloadEmptyToleranceKg) >= agentIdx
            tolKg = agents.payloadEmptyToleranceKg(agentIdx);
        end
    end
end

function tolKg = payload_empty_tolerance_vector(agents)
    tolKg = 1e-6 * ones(size(agents.payloadMassKg));
    if isfield(agents, 'payloadEmptyToleranceKg') && ~isempty(agents.payloadEmptyToleranceKg)
        if isscalar(agents.payloadEmptyToleranceKg)
            tolKg(:) = agents.payloadEmptyToleranceKg;
        else
            n = min(numel(tolKg), numel(agents.payloadEmptyToleranceKg));
            tolKg(1:n) = agents.payloadEmptyToleranceKg(1:n);
        end
    end
end

function mode = payload_refill_mode(agents, agentIdx)
    mode = 'instantatcharger';
    if isfield(agents, 'refillMode') && ~isempty(agents.refillMode)
        if iscell(agents.refillMode)
            mode = lower(char(agents.refillMode{agentIdx}));
        else
            mode = lower(char(agents.refillMode));
        end
    end
end

function rateKgPerS = payload_refill_rate(agents, agentIdx)
    rateKgPerS = inf;
    if isfield(agents, 'refillRateKgPerS') && ~isempty(agents.refillRateKgPerS)
        if isscalar(agents.refillRateKgPerS)
            rateKgPerS = agents.refillRateKgPerS;
        elseif numel(agents.refillRateKgPerS) >= agentIdx
            rateKgPerS = agents.refillRateKgPerS(agentIdx);
        end
    end
end

function agents = update_return_decisions(env, agents)
    for i = 1:agents.N
        if agents.status(i) == 0 && payload_depletion_enabled_for_agent(agents, i) && ...
                agents.nodeIdx(i) == agents.chargeIdx(i)
            agents = refill_payload_at_charger(agents, i, 0);
            if ~payload_ready_for_service(agents, i)
                agents.status(i) = 2;
                agents.chargeElapsed(i) = 0;
                continue;
            end
        end
        if agents.status(i) == 0
            if payload_empty_away_from_charger(agents, i)
                agents = trigger_payload_empty_return(agents, i);
                continue;
            end
            distHome = travel_distance(env, agents, i, agents.nodeIdx(i), agents.chargeIdx(i));
            distHomeMeters = distance_units_to_meters(env, distHome);
            returnTime = distHomeMeters / max(agents.speed(i), eps);
            requiredEnergy = estimate_travel_energy(agents, i, distHomeMeters, returnTime) + agents.reserveEnergy(i);
            sortieExpired = agents.sortieElapsed(i) >= agents.maxSortieTime(i);
            if agents.battery(i) <= requiredEnergy + 1e-9 || sortieExpired
                agents.status(i) = 1;
            end
        end
    end
end

function agents = update_mission_complete_returns(env, agents, servicedMask, opts)
    if ~opts.returnWhenServiceComplete || ~all_service_demands_complete(env, servicedMask)
        return;
    end

    active = find(agents.status == 0);
    atHome = agents.nodeIdx(active) == agents.chargeIdx(active);
    agents.status(active(atHome)) = 2;
    agents.chargeElapsed(active(atHome)) = 0;
    for idx = active(atHome)
        agents = refill_payload_at_charger(agents, idx, 0);
    end
    agents.status(active(~atHome)) = 1;
end

function tf = all_service_demands_complete(env, servicedMask)
    if ~isfield(env, 'serviceDemandIdx') || isempty(env.serviceDemandIdx)
        tf = false;
        return;
    end
    tf = all(servicedMask(env.serviceDemandIdx));
end

function targetIdx = choose_service_targets(env, agents, assignment, centerIdx, serviceState, opts)
    targetIdx = centerIdx;
    if ~opts.servicePriority || ~isfield(env, 'serviceDemandIdx') || isempty(env.serviceDemandIdx)
        return;
    end

    [servicedMask, progressFraction] = unpack_service_state(serviceState, env);
    pendingMask = servicedMask(env.serviceDemandIdx);
    pending = env.serviceDemandIdx(~pendingMask(:)');
    if isempty(pending)
        return;
    end

    claimed = zeros(1, 0);
    active = find(agents.status == 0);
    for i = active
        serviceIdx = agents.activeServiceIdx(i);
        if serviceIdx > 0 && ~servicedMask(serviceIdx)
            if payload_service_candidate_feasible(agents, i, progressFraction(serviceIdx))
                targetIdx(i) = serviceIdx;
                claimed(end + 1) = serviceIdx; %#ok<AGROW>
                continue;
            end
        end

        candidates = pending(assignment(pending) == i);
        if opts.workConservingFallback && all(ismember(candidates, claimed))
            candidates = pending(sortie_energy_feasible(env, agents, i, pending));
        end
        if isempty(candidates)
            continue;
        end

        if ~isempty(claimed)
            candidates = candidates(~ismember(candidates, claimed));
            if isempty(candidates)
                continue;
            end
        end

        feasiblePayload = payload_service_candidate_feasible(agents, i, progressFraction(candidates));
        candidates = candidates(feasiblePayload);
        if isempty(candidates)
            continue;
        end

        distancesToCandidates = travel_distance_between_nodes(env, agents, i, agents.nodeIdx(i), candidates);
        distancesToCandidates = distancesToCandidates(:)';
        feasible = isfinite(distancesToCandidates);
        if ~any(feasible)
            continue;
        end

        candidates = candidates(feasible);
        distancesToCandidates = distancesToCandidates(feasible);
        serviceWeights = env.coverageWeights(candidates);
        serviceWeights = serviceWeights(:)';
        scores = distancesToCandidates ./ max(serviceWeights, eps);
        [~, bestLocal] = min(scores);
        targetIdx(i) = candidates(bestLocal);
        claimed(end + 1) = targetIdx(i); %#ok<AGROW>
    end
end

function [assignment, partitions, centerIdx, costByAgent] = compute_coverage_state(env, agents, serviceState)
    if nargin < 3
        serviceState = [];
    end
    nNodes = size(env.nodes, 1);
    assignment = zeros(nNodes, 1);
    partitions = cell(1, agents.N);
    centerIdx = nan(1, agents.N);
    costByAgent = zeros(1, agents.N);

    active = find(agents.status == 0);
    if ~isempty(active)
        D = travel_distance_to_agents(env, agents, active);
        efficiency = node_efficiency(env, agents, active);
        if agents.speedBlindPartition
            timeDistance = distance_units_to_meters(env, D);
        else
            timeDistance = bsxfun(@rdivide, distance_units_to_meters(env, D), agents.speed(active)) ./ efficiency;
        end
        timeDistance = apply_energy_feasibility(env, agents, active, D, timeDistance, serviceState);
        [best, localOwner] = min(timeDistance, [], 2);
        finiteRows = isfinite(best);
        activeOwners = active(localOwner(finiteRows));
        assignment(finiteRows) = activeOwners(:);

        for i = active
            nodes = find(assignment == i)';
            partitions{i} = nodes;
            if isempty(nodes)
                centerIdx(i) = agents.nodeIdx(i);
                continue;
            end

            subD = travel_distance_between_nodes(env, agents, i, nodes, nodes);
            nodeEff = node_efficiency_for_agent(env, agents, i, nodes);
            weightedTerms = bsxfun(@rdivide, distance_units_to_meters(env, subD) ./ agents.speed(i), nodeEff).^2;
            nodeWeights = env.coverageWeights(nodes);
            nodeWeights = nodeWeights(:);
            centerCosts = weightedTerms * nodeWeights;
            [~, bestCenterLocal] = min(centerCosts);
            centerIdx(i) = nodes(bestCenterLocal);

            currentD = travel_distance_between_nodes(env, agents, i, agents.nodeIdx(i), nodes);
            currentEff = node_efficiency_for_agent(env, agents, i, nodes);
            currentTerms = ((distance_units_to_meters(env, currentD) ./ agents.speed(i)) ./ currentEff).^2;
            costByAgent(i) = sum(currentTerms(:) .* nodeWeights);
        end
    end

    inactive = find(agents.status == 1);
    for i = inactive
        returnTime = distance_units_to_meters(env, travel_distance(env, agents, i, agents.nodeIdx(i), agents.chargeIdx(i))) / agents.speed(i);
        costByAgent(i) = returnTime.^2;
    end
end

function agents = step_agents(env, agents, centerIdx)
    agents.serviceCreditSeconds = zeros(1, agents.N);
    agents.executedDistanceMeters = zeros(1, agents.N);
    if isfield(agents, 'sprayMassConsumedKg')
        agents.sprayMassConsumedKg = zeros(1, agents.N);
    end
    agents.nmpcSolverTime = zeros(1, agents.N);
    agents.nmpcExitFlag = zeros(1, agents.N);
    agents.nmpcTrackingErrorMeters = zeros(1, agents.N);
    agents.nmpcSubsteps = zeros(1, agents.N);
    agents.nmpcParallelUsed = false;
    agents.nmpcTrajectoryMeters = cell(1, agents.N);
    agents.nmpcControlMetersPerSecond = cell(1, agents.N);
    agents.nmpcControlInput = cell(1, agents.N);

    if isfield(agents, 'lowLevelControlEnabled') && agents.lowLevelControlEnabled
        agents = step_agents_with_nmpc(env, agents, centerIdx);
        return;
    end

    for i = 1:agents.N
        if agents.status(i) == 0
            targetIdx = agents.nodeIdx(i);
            if ~isnan(centerIdx(i))
                targetIdx = centerIdx(i);
            end
            maxDistance = meters_to_distance_units(agents, agents.speed(i) * agents.dt);
            [agents.nodeIdx(i), traveledDistance] = advance_agent(env, agents, i, agents.nodeIdx(i), targetIdx, maxDistance);
            traveledMeters = distance_units_to_meters(env, traveledDistance);
            serviceSeconds = service_credit_seconds(agents, i, traveledMeters);
            agents.serviceCreditSeconds(i) = serviceSeconds;
            energyUse = interval_energy_use(agents, i, traveledMeters, agents.dt, serviceSeconds, []);
            agents.battery(i) = max(0, agents.battery(i) - energyUse);
            agents.energyUsed(i) = agents.energyUsed(i) + energyUse;
            agents.executedDistanceMeters(i) = traveledMeters;
            agents.sortieElapsed(i) = agents.sortieElapsed(i) + agents.dt;
            agents.position(i, :) = env.nodes(agents.nodeIdx(i), :);
            agents.velocityMetersPerSecond(i, :) = [0 0];

        elseif agents.status(i) == 1
            maxDistance = meters_to_distance_units(agents, agents.speed(i) * agents.dt);
            [agents.nodeIdx(i), traveledDistance] = advance_agent(env, agents, i, agents.nodeIdx(i), agents.chargeIdx(i), maxDistance);
            traveledMeters = distance_units_to_meters(env, traveledDistance);
            energyUse = interval_energy_use(agents, i, traveledMeters, agents.dt, 0, []);
            agents.battery(i) = max(0, agents.battery(i) - energyUse);
            agents.energyUsed(i) = agents.energyUsed(i) + energyUse;
            agents.executedDistanceMeters(i) = traveledMeters;
            agents.sortieElapsed(i) = agents.sortieElapsed(i) + agents.dt;
            agents.position(i, :) = env.nodes(agents.nodeIdx(i), :);
            agents.velocityMetersPerSecond(i, :) = [0 0];
            if travel_distance(env, agents, i, agents.nodeIdx(i), agents.chargeIdx(i)) <= agents.arrivalTolerance
                agents.nodeIdx(i) = agents.chargeIdx(i);
                agents.position(i, :) = env.nodes(agents.chargeIdx(i), :);
                agents.status(i) = 2;
                agents.chargeElapsed(i) = 0;
                agents = refill_payload_at_charger(agents, i, 0);
            end

        elseif agents.status(i) == 2
            agents.chargeElapsed(i) = agents.chargeElapsed(i) + agents.dt;
            agents = refill_payload_at_charger(agents, i, agents.dt);
            soc = min(1, agents.battery(i) / agents.capacity(i));
            taper = max(0.1, 1 - agents.chargeTaper(i) * soc);
            chargeAmount = agents.chargeRate(i) * agents.chargeEfficiency(i) * taper * agents.dt;
            agents.battery(i) = min(agents.capacity(i), agents.battery(i) + chargeAmount);
            if agents.battery(i) >= agents.capacity(i) * (1 - 1e-6) && payload_ready_for_service(agents, i)
                agents.status(i) = 0;
                agents.battery(i) = agents.capacity(i);
                agents.chargeElapsed(i) = 0;
                agents.sortieElapsed(i) = 0;
            end
            agents.position(i, :) = env.nodes(agents.nodeIdx(i), :);
            agents.velocityMetersPerSecond(i, :) = [0 0];
        end
    end
end

function serviceSeconds = service_credit_seconds(agents, agentIdx, traveledMeters)
    if isfield(agents, 'prorateServiceDwell') && agents.prorateServiceDwell
        travelSeconds = traveledMeters / max(agents.speed(agentIdx), eps);
        serviceSeconds = max(0, agents.dt - travelSeconds);
    else
        serviceSeconds = agents.dt;
    end
end

function agents = step_agents_with_nmpc(env, agents, centerIdx)
    initiallyCharging = agents.status == 2;
    [commands, activeAgentIdx] = build_nmpc_commands(env, agents, centerIdx);
    if ~isempty(activeAgentIdx)
        [nmpcResults, parallelUsed] = run_nmpc_command_batch(commands, agents);
        agents.nmpcParallelUsed = parallelUsed;
        for jobIdx = 1:numel(activeAgentIdx)
            i = activeAgentIdx(jobIdx);
            nmpcResult = nmpcResults{jobIdx};
            agents.position(i, :) = nmpcResult.finalPositionMeters ./ env.metersPerUnit;
            agents.velocityMetersPerSecond(i, :) = nmpcResult.finalVelocityMetersPerSecond;
            if isfield(nmpcResult, 'finalHeadingRad')
                agents.headingRad(i) = nmpcResult.finalHeadingRad;
            end
            if isfield(nmpcResult, 'finalYawRateRadPerSecond')
                agents.yawRateRadPerSecond(i) = nmpcResult.finalYawRateRadPerSecond;
            end
            if isfield(nmpcResult, 'finalAltitudeMeters')
                agents.altitudeMeters(i) = nmpcResult.finalAltitudeMeters;
            end
            if isfield(nmpcResult, 'finalVerticalVelocityMetersPerSecond')
                agents.verticalVelocityMetersPerSecond(i) = nmpcResult.finalVerticalVelocityMetersPerSecond;
            end
            agents.nodeIdx(i) = synchronize_graph_node_from_controller(env, commands{jobIdx}.pathNodes, ...
                nmpcResult.finalPositionMeters, agents.nmpcNodeSyncToleranceMeters);
            agents.plannedTargetIdx(i) = commands{jobIdx}.targetIdx;
            agents.plannedEndIdx(i) = commands{jobIdx}.plannedEndIdx;
            agents.executedDistanceMeters(i) = nmpcResult.executedDistanceMeters;
            agents.nmpcSolverTime(i) = nmpcResult.solverTimeSeconds;
            agents.nmpcExitFlag(i) = nmpcResult.exitFlag;
            agents.nmpcTrackingErrorMeters(i) = nmpcResult.trackingErrorMeters;
            agents.nmpcSubsteps(i) = nmpcResult.substeps;
            agents.nmpcTrajectoryMeters{i} = nmpcResult.trajectoryMeters;
            agents.nmpcControlMetersPerSecond{i} = nmpcResult.controlMetersPerSecond;
            if isfield(nmpcResult, 'controlInput')
                agents.nmpcControlInput{i} = nmpcResult.controlInput;
            end

            if agents.status(i) == 0
                serviceSeconds = nmpc_service_credit_seconds(agents, i, nmpcResult.arrivalTimeSeconds);
                agents.serviceCreditSeconds(i) = serviceSeconds;
                energyUse = interval_energy_use(agents, i, nmpcResult.executedDistanceMeters, ...
                    agents.dt, serviceSeconds, nmpcResult);
            else
                energyUse = interval_energy_use(agents, i, nmpcResult.executedDistanceMeters, ...
                    agents.dt, 0, nmpcResult);
            end
            agents.battery(i) = max(0, agents.battery(i) - energyUse);
            agents.energyUsed(i) = agents.energyUsed(i) + energyUse;
            agents.sortieElapsed(i) = agents.sortieElapsed(i) + agents.dt;

            if agents.status(i) == 1 && travel_distance(env, agents, i, agents.nodeIdx(i), agents.chargeIdx(i)) <= agents.arrivalTolerance
                agents.nodeIdx(i) = agents.chargeIdx(i);
                agents.position(i, :) = env.nodes(agents.chargeIdx(i), :);
                agents.velocityMetersPerSecond(i, :) = [0 0];
                agents.verticalVelocityMetersPerSecond(i) = 0;
                agents.yawRateRadPerSecond(i) = 0;
                if agents.isAerial(i)
                    agents.altitudeMeters(i) = agents.aerialGroundAltitudeMeters(i);
                end
                agents.status(i) = 2;
                agents.chargeElapsed(i) = 0;
                agents = refill_payload_at_charger(agents, i, 0);
            end
        end
    end

    chargingAgents = find(initiallyCharging);
    for i = chargingAgents
        horizonRows = max(1, agents.nmpcPredictionHorizon);
        agents.position(i, :) = env.nodes(agents.chargeIdx(i), :);
        agents.nodeIdx(i) = agents.chargeIdx(i);
        agents.velocityMetersPerSecond(i, :) = [0 0];
        agents.verticalVelocityMetersPerSecond(i) = 0;
        agents.yawRateRadPerSecond(i) = 0;
        if agents.isAerial(i)
            agents.altitudeMeters(i) = agents.aerialGroundAltitudeMeters(i);
            heldPointMeters = [agents.position(i, :) .* env.metersPerUnit, agents.altitudeMeters(i)];
            agents.nmpcTrajectoryMeters{i} = repmat(heldPointMeters, horizonRows, 1);
            agents.nmpcControlMetersPerSecond{i} = zeros(horizonRows, 3);
        else
            agents.nmpcTrajectoryMeters{i} = repmat(agents.position(i, :) .* env.metersPerUnit, horizonRows, 1);
            agents.nmpcControlMetersPerSecond{i} = zeros(horizonRows, 2);
        end
        agents.nmpcControlInput{i} = zeros(horizonRows, model_control_dimension(agents, i));
        agents.nmpcSubsteps(i) = horizonRows;
        agents.chargeElapsed(i) = agents.chargeElapsed(i) + agents.dt;
        agents = refill_payload_at_charger(agents, i, agents.dt);
        soc = min(1, agents.battery(i) / agents.capacity(i));
        taper = max(0.1, 1 - agents.chargeTaper(i) * soc);
        chargeAmount = agents.chargeRate(i) * agents.chargeEfficiency(i) * taper * agents.dt;
        agents.battery(i) = min(agents.capacity(i), agents.battery(i) + chargeAmount);
        if agents.battery(i) >= agents.capacity(i) * (1 - 1e-6) && payload_ready_for_service(agents, i)
            agents.status(i) = 0;
            agents.battery(i) = agents.capacity(i);
            agents.chargeElapsed(i) = 0;
            agents.sortieElapsed(i) = 0;
        end
    end
end

function serviceSeconds = nmpc_service_credit_seconds(agents, agentIdx, arrivalTimeSeconds)
    if isfield(agents, 'prorateServiceDwell') && agents.prorateServiceDwell
        serviceSeconds = max(0, agents.dt - min(agents.dt, arrivalTimeSeconds));
    else
        serviceSeconds = agents.dt;
    end
    serviceSeconds = min(max(serviceSeconds, 0), agents.dt);
end

function [commands, activeAgentIdx] = build_nmpc_commands(env, agents, centerIdx)
    movingMask = agents.status == 0 | agents.status == 1;
    activeAgentIdx = find(movingMask);
    commands = cell(1, numel(activeAgentIdx));
    for jobIdx = 1:numel(activeAgentIdx)
        i = activeAgentIdx(jobIdx);
        if agents.status(i) == 1
            targetIdx = agents.chargeIdx(i);
        else
            targetIdx = agents.nodeIdx(i);
            if ~isnan(centerIdx(i))
                targetIdx = centerIdx(i);
            end
        end
        maxDistanceUnits = meters_to_distance_units(agents, agents.speed(i) * agents.dt);
        [pathNodes, plannedEndIdx, plannedDistanceUnits] = planned_path_prefix(env, agents, i, agents.nodeIdx(i), targetIdx, maxDistanceUnits);
        if isempty(pathNodes)
            pathNodes = agents.nodeIdx(i);
            plannedEndIdx = agents.nodeIdx(i);
            plannedDistanceUnits = 0;
        end
        pathMeters = env.nodes(pathNodes, :) .* env.metersPerUnit;
        commands{jobIdx} = make_nmpc_command(env, agents, i, targetIdx, plannedEndIdx, ...
            plannedDistanceUnits, pathNodes, pathMeters);
    end
end

function command = make_nmpc_command(env, agents, agentIdx, targetIdx, plannedEndIdx, plannedDistanceUnits, pathNodes, pathMeters)
    command.agentIdx = agentIdx;
    command.targetIdx = targetIdx;
    command.plannedEndIdx = plannedEndIdx;
    command.currentNodeIdx = agents.nodeIdx(agentIdx);
    command.chargeIdx = agents.chargeIdx(agentIdx);
    command.status = agents.status(agentIdx);
    command.targetIsCharger = targetIdx == agents.chargeIdx(agentIdx);
    command.plannedEndIsCharger = plannedEndIdx == agents.chargeIdx(agentIdx);
    command.plannedDistanceMeters = distance_units_to_meters(env, plannedDistanceUnits);
    command.pathNodes = pathNodes;
    command.pathMeters = pathMeters;
    command.initialPositionMeters = agents.position(agentIdx, :) .* env.metersPerUnit;
    command.initialVelocityMetersPerSecond = agents.velocityMetersPerSecond(agentIdx, :);
    command.vehicleType = agents.vehicleType{agentIdx};
    command.dynamicsModel = agents.dynamicsModel{agentIdx};
    command.initialHeadingRad = agents.headingRad(agentIdx);
    command.initialYawRateRadPerSecond = agents.yawRateRadPerSecond(agentIdx);
    command.initialAltitudeMeters = agents.altitudeMeters(agentIdx);
    command.initialVerticalVelocityMetersPerSecond = agents.verticalVelocityMetersPerSecond(agentIdx);
    command.dt = agents.dt;
    command.sampleTime = min(max(agents.nmpcSampleTime, eps), agents.dt);
    command.predictionHorizon = max(2, agents.nmpcPredictionHorizon);
    command.maxSpeed = agents.speed(agentIdx);
    command.maxAcceleration = agents.nmpcAccelerationLimit(agentIdx);
    command.maxVerticalAcceleration = agents.nmpcAerialVerticalAccelerationLimit(agentIdx);
    command.maxYawRate = agents.groundMaxYawRate(agentIdx);
    command.maxYawAcceleration = agents.groundMaxYawAcceleration(agentIdx);
    command.groundWheelTrackMeters = agents.groundWheelTrackMeters(agentIdx);
    command.groundAllowReverse = agents.groundAllowReverse;
    command.groundAltitudeMeters = agents.aerialGroundAltitudeMeters(agentIdx);
    command.cruiseAltitudeMeters = agents.aerialCruiseAltitudeMeters(agentIdx);
    command.takeoffLandingTimeSeconds = agents.aerialTakeoffLandingTimeSeconds(agentIdx);
    command.maxVerticalSpeed = agents.aerialMaxVerticalSpeed(agentIdx);
    command.trackingWeight = agents.nmpcTrackingWeight;
    command.terminalWeight = agents.nmpcTerminalWeight;
    command.controlWeight = agents.nmpcControlWeight;
    command.smoothnessWeight = agents.nmpcSmoothnessWeight;
    command.nodeSyncToleranceMeters = agents.nmpcNodeSyncToleranceMeters;
    command.useFmincon = agents.nmpcUseFmincon;
    command.maxSolverTimeSeconds = agents.nmpcMaxSolverTimeSeconds;
    command.maxIterations = agents.nmpcMaxIterations;
    command.maxFunctionEvaluations = agents.nmpcMaxFunctionEvaluations;
    command.fallbackToProjectedControl = agents.nmpcFallbackToProjectedControl;
    command.enforceGraphCorridor = agents.nmpcEnforceGraphCorridor;
    command.corridorRadiusMeters = agents.nmpcCorridorRadiusMeters(agentIdx);
end

function [pathNodes, plannedEndIdx, traveledDistance] = planned_path_prefix(env, agents, agentIdx, startIdx, targetIdx, maxDistance)
    if uses_direct_aerial_motion(agents, agentIdx)
        [plannedEndIdx, traveledDistance] = advance_aerial(env, startIdx, targetIdx, maxDistance);
        pathNodes = unique_stable_nodes([startIdx plannedEndIdx]);
        return;
    end
    [pathNodes, plannedEndIdx, traveledDistance] = shortest_path_prefix_nodes(env, startIdx, targetIdx, maxDistance);
end

function nodes = unique_stable_nodes(nodes)
    nodes = nodes(:)';
    keep = [true, diff(nodes) ~= 0];
    nodes = nodes(keep);
end

function [pathNodes, endIdx, traveledDistance] = shortest_path_prefix_nodes(env, startIdx, targetIdx, maxDistance)
    pathNodes = startIdx;
    endIdx = startIdx;
    traveledDistance = 0;
    if startIdx == targetIdx || maxDistance <= 0 || isinf(env.distances(startIdx, targetIdx))
        return;
    end

    remaining = maxDistance;
    current = startIdx;
    while current ~= targetIdx && remaining > 1e-12
        neighbors = env.neighborIdx{current};
        weights = env.neighborWeight{current};
        if isempty(neighbors)
            break;
        end
        targetDistances = env.distances(neighbors, targetIdx)';
        totalDistance = weights + targetDistances;
        shortestDistance = env.distances(current, targetIdx);
        onShortestPath = abs(totalDistance - shortestDistance) <= 1e-8;
        if any(onShortestPath)
            candidates = find(onShortestPath);
            [~, local] = min(targetDistances(candidates));
            chosenLocal = candidates(local);
        else
            [~, chosenLocal] = min(totalDistance);
        end

        edgeDistance = weights(chosenLocal);
        if edgeDistance > remaining + 1e-12
            break;
        end
        current = neighbors(chosenLocal);
        traveledDistance = traveledDistance + edgeDistance;
        remaining = remaining - edgeDistance;
        pathNodes(end + 1) = current; %#ok<AGROW>
    end
    endIdx = current;
end

function [results, parallelUsed] = run_nmpc_command_batch(commands, agents)
    jobCount = numel(commands);
    results = cell(1, jobCount);
    parallelUsed = false;
    if jobCount == 0
        return;
    end

    useParallel = agents.nmpcParallel && jobCount > 1 && nmpc_parallel_toolbox_available();
    if useParallel
        if agents.nmpcStartParallelPool
            useParallel = ensure_nmpc_parallel_pool(agents.nmpcWorkerCount);
        else
            useParallel = nmpc_existing_parallel_pool_available();
        end
    end

    if useParallel
        try
            parfor jobIdx = 1:jobCount
                results{jobIdx} = solve_agent_nmpc(commands{jobIdx});
            end
            parallelUsed = true;
            return;
        catch
            parallelUsed = false;
        end
    end

    for jobIdx = 1:jobCount
        results{jobIdx} = solve_agent_nmpc(commands{jobIdx});
    end
end

function tf = nmpc_parallel_toolbox_available()
    tf = false;
    try
        tf = license('test', 'Distrib_Computing_Toolbox') && exist('parpool', 'file') == 2;
    catch
        tf = false;
    end
end

function tf = ensure_nmpc_parallel_pool(workerCount)
    tf = false;
    try
        pool = gcp('nocreate');
        if isempty(pool)
            if isempty(workerCount)
                try
                    parpool('threads');
                catch
                    parpool;
                end
            else
                try
                    parpool('threads', workerCount);
                catch
                    parpool(workerCount);
                end
            end
        end
        tf = true;
    catch
        tf = false;
    end
end

function tf = nmpc_existing_parallel_pool_available()
    tf = false;
    try
        tf = ~isempty(gcp('nocreate'));
    catch
        tf = false;
    end
end

function result = solve_agent_nmpc(command)
    switch normalized_model_name(command.dynamicsModel)
        case 'huskyskidsteer'
            result = solve_husky_skid_steer_nmpc(command);
        case {'djit50doubleintegrator', 'aerialdoubleintegrator'}
            result = solve_aerial_double_integrator_nmpc(command);
        otherwise
            result = solve_single_integrator_nmpc(command);
    end
end

function modelName = normalized_model_name(modelName)
    modelName = lower(regexprep(char(modelName), '[^a-zA-Z0-9]', ''));
end

function result = solve_single_integrator_nmpc(command)
    timerStart = tic;
    substeps = max(1, min(command.predictionHorizon, ceil(command.dt / command.sampleTime)));
    sampleTime = command.dt / substeps;
    reference = sample_path_reference(command.pathMeters, command.initialPositionMeters, command.maxSpeed, sampleTime, substeps);
    if isempty(reference)
        reference = repmat(command.initialPositionMeters, substeps, 1);
    end

    uFeedForward = feedforward_controls(command.initialPositionMeters, reference, sampleTime, command.maxSpeed, ...
        command.maxAcceleration, command.initialVelocityMetersPerSecond);
    uSolution = uFeedForward;
    exitFlag = 0;
    usedFallback = true;

    if command.useFmincon && exist('fmincon', 'file') == 2
        try
            [uSolution, exitFlag] = solve_nmpc_with_fmincon(command, reference, uFeedForward, sampleTime);
            usedFallback = false;
        catch ME
            if ~command.fallbackToProjectedControl
                rethrow(ME);
            end
            uSolution = uFeedForward;
            exitFlag = -2;
            usedFallback = true;
        end
    elseif command.useFmincon
        exitFlag = -1;
    end

    if usedFallback
        uSolution = project_controls(uSolution, command.maxSpeed, command.maxAcceleration, sampleTime, ...
            command.initialVelocityMetersPerSecond);
    end

    trajectory = rollout_single_integrator(command.initialPositionMeters, uSolution, sampleTime);
    if should_enforce_graph_corridor(command)
        [trajectory, uSolution, sampleTime, substeps] = enforce_single_integrator_graph_corridor(command, trajectory);
    end
    executedDistance = polyline_length([command.initialPositionMeters; trajectory]);
    finalError = norm(trajectory(end, :) - reference(end, :));
    arrivalIdx = find(sqrt(sum((trajectory - reference(end, :)).^2, 2)) <= command.nodeSyncToleranceMeters, 1, 'first');
    if isempty(arrivalIdx)
        arrivalTime = command.dt;
    else
        arrivalTime = arrivalIdx * sampleTime;
    end

    result.finalPositionMeters = trajectory(end, :);
    result.finalVelocityMetersPerSecond = uSolution(end, :);
    result.trajectoryMeters = trajectory;
    result.controlMetersPerSecond = uSolution;
    result.executedDistanceMeters = executedDistance;
    result.solverTimeSeconds = toc(timerStart);
    result.exitFlag = exitFlag;
    result.trackingErrorMeters = finalError;
    result.substeps = substeps;
    result.arrivalTimeSeconds = arrivalTime;
    result.speedProfileMetersPerSecond = sqrt(sum(uSolution.^2, 2));
    result.verticalSpeedProfileMetersPerSecond = zeros(size(result.speedProfileMetersPerSecond));
    result.finalHeadingRad = command.initialHeadingRad;
    result.finalYawRateRadPerSecond = 0;
    result.finalAltitudeMeters = command.initialAltitudeMeters;
    result.finalVerticalVelocityMetersPerSecond = command.initialVerticalVelocityMetersPerSecond;
    result.controlInput = uSolution;
end

function result = solve_husky_skid_steer_nmpc(command)
    timerStart = tic;
    substeps = max(1, min(command.predictionHorizon, ceil(command.dt / command.sampleTime)));
    sampleTime = command.dt / substeps;
    reference = sample_path_reference(command.pathMeters, command.initialPositionMeters, command.maxSpeed, sampleTime, substeps);
    if isempty(reference)
        reference = repmat(command.initialPositionMeters, substeps, 1);
    end

    uFeedForward = feedforward_husky_controls(command.initialPositionMeters, command.initialHeadingRad, ...
        reference, sampleTime, command);
    uSolution = uFeedForward;
    exitFlag = 0;
    usedFallback = true;

    if command.useFmincon && exist('fmincon', 'file') == 2
        try
            [uSolution, exitFlag] = solve_husky_skid_steer_with_fmincon(command, reference, uFeedForward, sampleTime);
            usedFallback = false;
        catch ME
            if ~command.fallbackToProjectedControl
                rethrow(ME);
            end
            uSolution = uFeedForward;
            exitFlag = -2;
            usedFallback = true;
        end
    elseif command.useFmincon
        exitFlag = -1;
    end

    if usedFallback
        uSolution = project_husky_controls(uSolution, command, sampleTime);
    end

    [trajectory, headingTrace, velocityTrace] = rollout_husky_skid_steer(command.initialPositionMeters, ...
        command.initialHeadingRad, uSolution, sampleTime);
    if should_enforce_graph_corridor(command)
        [trajectory, headingTrace, velocityTrace, uSolution, sampleTime, substeps] = enforce_husky_graph_corridor(command, trajectory);
    end
    executedDistance = polyline_length([command.initialPositionMeters; trajectory]);
    finalError = norm(trajectory(end, :) - reference(end, :));
    arrivalIdx = find(sqrt(sum((trajectory - reference(end, :)).^2, 2)) <= command.nodeSyncToleranceMeters, 1, 'first');
    if isempty(arrivalIdx)
        arrivalTime = command.dt;
    else
        arrivalTime = arrivalIdx * sampleTime;
    end

    result.finalPositionMeters = trajectory(end, :);
    result.finalVelocityMetersPerSecond = velocityTrace(end, :);
    result.trajectoryMeters = trajectory;
    result.controlMetersPerSecond = velocityTrace;
    result.executedDistanceMeters = executedDistance;
    result.solverTimeSeconds = toc(timerStart);
    result.exitFlag = exitFlag;
    result.trackingErrorMeters = finalError;
    result.substeps = substeps;
    result.arrivalTimeSeconds = arrivalTime;
    result.speedProfileMetersPerSecond = sqrt(sum(velocityTrace.^2, 2));
    result.verticalSpeedProfileMetersPerSecond = zeros(substeps, 1);
    result.finalHeadingRad = headingTrace(end);
    result.finalYawRateRadPerSecond = uSolution(end, 2);
    result.finalAltitudeMeters = command.initialAltitudeMeters;
    result.finalVerticalVelocityMetersPerSecond = command.initialVerticalVelocityMetersPerSecond;
    result.controlInput = uSolution;
end

function [controls, exitFlag] = solve_husky_skid_steer_with_fmincon(command, reference, initialControls, sampleTime)
    substeps = size(reference, 1);
    objective = @(uVec) nmpc_husky_objective(uVec, command.initialPositionMeters, ...
        command.initialHeadingRad, reference, sampleTime, command);
    constraints = @(uVec) nmpc_husky_constraints(uVec, substeps, sampleTime, command);
    options = optimoptions('fmincon', 'Display', 'off', 'Algorithm', 'sqp', ...
        'MaxIterations', command.maxIterations, ...
        'MaxFunctionEvaluations', command.maxFunctionEvaluations, ...
        'OptimalityTolerance', 1e-3, 'StepTolerance', 1e-4);
    try
        options.MaxTime = command.maxSolverTimeSeconds;
    catch
    end
    [uVec, ~, exitFlag] = fmincon(objective, initialControls(:), [], [], [], [], [], [], constraints, options);
    controls = reshape(uVec, substeps, 2);
    controls = project_husky_controls(controls, command, sampleTime);
end

function controls = feedforward_husky_controls(initialPosition, initialHeading, reference, sampleTime, command)
    controls = zeros(size(reference, 1), 2);
    current = initialPosition;
    heading = initialHeading;
    headingVector = [cos(heading), sin(heading)];
    previousControl = [dot(command.initialVelocityMetersPerSecond, headingVector), command.initialYawRateRadPerSecond];
    for k = 1:size(reference, 1)
        delta = reference(k, :) - current;
        distance = norm(delta);
        if distance <= 1e-9
            desiredSpeed = 0;
            desiredYawRate = 0;
        else
            desiredHeading = atan2(delta(2), delta(1));
            headingError = wrap_to_pi_local(desiredHeading - heading);
            desiredSpeedSign = 1;
            if command.groundAllowReverse
                reverseError = wrap_to_pi_local(desiredHeading + pi - heading);
                if abs(reverseError) < abs(headingError)
                    headingError = reverseError;
                    desiredSpeedSign = -1;
                end
            end
            alignmentScale = max(0.15, cos(min(abs(headingError), pi / 2)));
            desiredSpeed = desiredSpeedSign * min(command.maxSpeed, distance / max(sampleTime, eps)) * alignmentScale;
            desiredYawRate = clamp(headingError / max(sampleTime, eps), -command.maxYawRate, command.maxYawRate);
        end
        controls(k, 1) = limit_scalar_rate(desiredSpeed, previousControl(1), command.maxAcceleration, sampleTime);
        controls(k, 2) = limit_scalar_rate(desiredYawRate, previousControl(2), command.maxYawAcceleration, sampleTime);
        controls(k, :) = project_husky_controls(controls(k, :), command, sampleTime, previousControl);
        [current, heading] = husky_step(current, heading, controls(k, :), sampleTime);
        previousControl = controls(k, :);
    end
end

function cost = nmpc_husky_objective(uVec, initialPosition, initialHeading, reference, sampleTime, command)
    controls = reshape(uVec, size(reference, 1), 2);
    [trajectory, ~, ~] = rollout_husky_skid_steer(initialPosition, initialHeading, controls, sampleTime);
    headingVector = [cos(initialHeading), sin(initialHeading)];
    previousControl = [dot(command.initialVelocityMetersPerSecond, headingVector), command.initialYawRateRadPerSecond];
    trackingError = trajectory - reference;
    deltaControls = [controls(1, :) - previousControl; diff(controls, 1, 1)];
    scaledControls = [controls(:, 1), command.groundWheelTrackMeters * controls(:, 2)];
    scaledDelta = [deltaControls(:, 1), command.groundWheelTrackMeters * deltaControls(:, 2)];
    cost = command.trackingWeight * sum(sum(trackingError.^2, 2)) + ...
        command.terminalWeight * sum((trajectory(end, :) - reference(end, :)).^2) + ...
        command.controlWeight * sum(sum(scaledControls.^2, 2)) + ...
        command.smoothnessWeight * sum(sum(scaledDelta.^2, 2));
end

function [c, ceq] = nmpc_husky_constraints(uVec, substeps, sampleTime, command)
    controls = reshape(uVec, substeps, 2);
    headingVector = [cos(command.initialHeadingRad), sin(command.initialHeadingRad)];
    previousControl = [dot(command.initialVelocityMetersPerSecond, headingVector), command.initialYawRateRadPerSecond];
    deltaControls = [controls(1, :) - previousControl; diff(controls, 1, 1)];
    if command.groundAllowReverse
        speedConstraint = abs(controls(:, 1)) - command.maxSpeed;
    else
        speedConstraint = [controls(:, 1) - command.maxSpeed; -controls(:, 1)];
    end
    yawConstraint = abs(controls(:, 2)) - command.maxYawRate;
    accelerationConstraint = abs(deltaControls(:, 1)) - command.maxAcceleration * sampleTime;
    yawAccelerationConstraint = abs(deltaControls(:, 2)) - command.maxYawAcceleration * sampleTime;
    c = [speedConstraint; yawConstraint; accelerationConstraint; yawAccelerationConstraint];
    ceq = [];
end

function controls = project_husky_controls(controls, command, sampleTime, previousControl)
    if nargin < 4
        headingVector = [cos(command.initialHeadingRad), sin(command.initialHeadingRad)];
        previousControl = [dot(command.initialVelocityMetersPerSecond, headingVector), command.initialYawRateRadPerSecond];
    end
    for k = 1:size(controls, 1)
        if command.groundAllowReverse
            controls(k, 1) = clamp(controls(k, 1), -command.maxSpeed, command.maxSpeed);
        else
            controls(k, 1) = clamp(controls(k, 1), 0, command.maxSpeed);
        end
        controls(k, 2) = clamp(controls(k, 2), -command.maxYawRate, command.maxYawRate);
        controls(k, 1) = limit_scalar_rate(controls(k, 1), previousControl(1), command.maxAcceleration, sampleTime);
        controls(k, 2) = limit_scalar_rate(controls(k, 2), previousControl(2), command.maxYawAcceleration, sampleTime);
        previousControl = controls(k, :);
    end
end

function [trajectory, headingTrace, velocityTrace] = rollout_husky_skid_steer(initialPosition, initialHeading, controls, sampleTime)
    trajectory = zeros(size(controls, 1), 2);
    headingTrace = zeros(size(controls, 1), 1);
    velocityTrace = zeros(size(controls, 1), 2);
    current = initialPosition;
    heading = initialHeading;
    for k = 1:size(controls, 1)
        [current, heading, velocity] = husky_step(current, heading, controls(k, :), sampleTime);
        trajectory(k, :) = current;
        headingTrace(k) = heading;
        velocityTrace(k, :) = velocity;
    end
end

function [nextPosition, nextHeading, velocity] = husky_step(position, heading, control, sampleTime)
    v = control(1);
    omega = control(2);
    midpointHeading = heading + 0.5 * omega * sampleTime;
    velocity = v * [cos(midpointHeading), sin(midpointHeading)];
    nextPosition = position + sampleTime * velocity;
    nextHeading = wrap_to_pi_local(heading + omega * sampleTime);
end

function result = solve_aerial_double_integrator_nmpc(command)
    timerStart = tic;
    substeps = max(1, min(command.predictionHorizon, ceil(command.dt / command.sampleTime)));
    sampleTime = command.dt / substeps;
    referenceXY = sample_path_reference(command.pathMeters, command.initialPositionMeters, command.maxSpeed, sampleTime, substeps);
    if isempty(referenceXY)
        referenceXY = repmat(command.initialPositionMeters, substeps, 1);
    end
    referenceZ = aerial_altitude_reference(command, substeps, sampleTime);
    reference = [referenceXY, referenceZ];
    initialPosition3D = [command.initialPositionMeters, command.initialAltitudeMeters];
    initialVelocity3D = [command.initialVelocityMetersPerSecond, command.initialVerticalVelocityMetersPerSecond];

    uFeedForward = feedforward_aerial_acceleration_controls(initialPosition3D, initialVelocity3D, reference, sampleTime, command);
    uSolution = uFeedForward;
    exitFlag = 0;
    usedFallback = true;

    if command.useFmincon && exist('fmincon', 'file') == 2
        try
            [uSolution, exitFlag] = solve_aerial_double_integrator_with_fmincon(command, reference, uFeedForward, sampleTime);
            usedFallback = false;
        catch ME
            if ~command.fallbackToProjectedControl
                rethrow(ME);
            end
            uSolution = uFeedForward;
            exitFlag = -2;
            usedFallback = true;
        end
    elseif command.useFmincon
        exitFlag = -1;
    end

    if usedFallback
        uSolution = project_aerial_controls(uSolution, initialVelocity3D, command, sampleTime);
    end

    [trajectory3D, velocity3D] = rollout_aerial_double_integrator(initialPosition3D, initialVelocity3D, uSolution, sampleTime);
    if should_enforce_graph_corridor(command)
        [trajectory3D, velocity3D, uSolution, sampleTime, substeps] = enforce_aerial_graph_corridor(command, trajectory3D);
    end
    trajectory = trajectory3D(:, 1:2);
    executedDistance = polyline_length([command.initialPositionMeters; trajectory]);
    finalError = norm(trajectory(end, :) - referenceXY(end, :));
    arrivalIdx = find(sqrt(sum((trajectory - referenceXY(end, :)).^2, 2)) <= command.nodeSyncToleranceMeters, 1, 'first');
    if isempty(arrivalIdx)
        arrivalTime = command.dt;
    else
        arrivalTime = arrivalIdx * sampleTime;
    end

    result.finalPositionMeters = trajectory(end, :);
    result.finalVelocityMetersPerSecond = velocity3D(end, 1:2);
    result.trajectoryMeters = trajectory3D;
    result.controlMetersPerSecond = velocity3D;
    result.executedDistanceMeters = executedDistance;
    result.solverTimeSeconds = toc(timerStart);
    result.exitFlag = exitFlag;
    result.trackingErrorMeters = finalError;
    result.substeps = substeps;
    result.arrivalTimeSeconds = arrivalTime;
    result.speedProfileMetersPerSecond = sqrt(sum(velocity3D(:, 1:2).^2, 2));
    result.verticalSpeedProfileMetersPerSecond = velocity3D(:, 3);
    result.finalHeadingRad = command.initialHeadingRad;
    result.finalYawRateRadPerSecond = 0;
    result.finalAltitudeMeters = trajectory3D(end, 3);
    result.finalVerticalVelocityMetersPerSecond = velocity3D(end, 3);
    result.controlInput = uSolution;
end

function [controls, exitFlag] = solve_aerial_double_integrator_with_fmincon(command, reference, initialControls, sampleTime)
    substeps = size(reference, 1);
    initialPosition3D = [command.initialPositionMeters, command.initialAltitudeMeters];
    initialVelocity3D = [command.initialVelocityMetersPerSecond, command.initialVerticalVelocityMetersPerSecond];
    objective = @(uVec) nmpc_aerial_objective(uVec, initialPosition3D, initialVelocity3D, reference, sampleTime, command);
    constraints = @(uVec) nmpc_aerial_constraints(uVec, substeps, initialVelocity3D, sampleTime, command);
    options = optimoptions('fmincon', 'Display', 'off', 'Algorithm', 'sqp', ...
        'MaxIterations', command.maxIterations, ...
        'MaxFunctionEvaluations', command.maxFunctionEvaluations, ...
        'OptimalityTolerance', 1e-3, 'StepTolerance', 1e-4);
    try
        options.MaxTime = command.maxSolverTimeSeconds;
    catch
    end
    [uVec, ~, exitFlag] = fmincon(objective, initialControls(:), [], [], [], [], [], [], constraints, options);
    controls = reshape(uVec, substeps, 3);
    controls = project_aerial_controls(controls, initialVelocity3D, command, sampleTime);
end

function controls = feedforward_aerial_acceleration_controls(initialPosition, initialVelocity, reference, sampleTime, command)
    controls = zeros(size(reference, 1), 3);
    currentPosition = initialPosition;
    currentVelocity = initialVelocity;
    for k = 1:size(reference, 1)
        desiredAcceleration = 2 * (reference(k, :) - currentPosition - currentVelocity * sampleTime) ./ max(sampleTime^2, eps);
        controls(k, :) = project_aerial_controls(desiredAcceleration, currentVelocity, command, sampleTime);
        [currentPosition, currentVelocity] = aerial_step(currentPosition, currentVelocity, controls(k, :), sampleTime);
    end
end

function cost = nmpc_aerial_objective(uVec, initialPosition, initialVelocity, reference, sampleTime, command)
    controls = reshape(uVec, size(reference, 1), 3);
    [trajectory, velocity] = rollout_aerial_double_integrator(initialPosition, initialVelocity, controls, sampleTime);
    trackingError = trajectory - reference;
    deltaControls = [controls(1, :); diff(controls, 1, 1)];
    cost = command.trackingWeight * sum(sum(trackingError.^2, 2)) + ...
        command.terminalWeight * sum((trajectory(end, :) - reference(end, :)).^2) + ...
        command.controlWeight * sum(sum(controls.^2, 2)) + ...
        command.smoothnessWeight * sum(sum(deltaControls.^2, 2)) + ...
        0.05 * sum(sum(velocity(:, 1:2).^2, 2));
end

function [c, ceq] = nmpc_aerial_constraints(uVec, substeps, initialVelocity, sampleTime, command)
    controls = reshape(uVec, substeps, 3);
    [~, velocity] = rollout_aerial_double_integrator([0 0 command.cruiseAltitudeMeters], initialVelocity, controls, sampleTime);
    horizontalSpeedConstraint = sum(velocity(:, 1:2).^2, 2) - command.maxSpeed^2;
    verticalSpeedConstraint = abs(velocity(:, 3)) - command.maxVerticalSpeed;
    horizontalAccelerationConstraint = sum(controls(:, 1:2).^2, 2) - command.maxAcceleration^2;
    verticalAccelerationConstraint = abs(controls(:, 3)) - command.maxVerticalAcceleration;
    c = [horizontalSpeedConstraint; verticalSpeedConstraint; horizontalAccelerationConstraint; verticalAccelerationConstraint];
    ceq = [];
end

function controls = project_aerial_controls(controls, initialVelocity, command, sampleTime)
    velocity = initialVelocity;
    for k = 1:size(controls, 1)
        controls(k, 1:2) = limit_vector_norm(controls(k, 1:2), command.maxAcceleration);
        controls(k, 3) = clamp(controls(k, 3), -command.maxVerticalAcceleration, command.maxVerticalAcceleration);
        candidateVelocity = velocity + controls(k, :) * sampleTime;
        candidateVelocity(1:2) = limit_vector_norm(candidateVelocity(1:2), command.maxSpeed);
        candidateVelocity(3) = clamp(candidateVelocity(3), -command.maxVerticalSpeed, command.maxVerticalSpeed);
        controls(k, :) = (candidateVelocity - velocity) ./ max(sampleTime, eps);
        velocity = candidateVelocity;
    end
end

function [trajectory, velocityTrace] = rollout_aerial_double_integrator(initialPosition, initialVelocity, controls, sampleTime)
    trajectory = zeros(size(controls, 1), 3);
    velocityTrace = zeros(size(controls, 1), 3);
    currentPosition = initialPosition;
    currentVelocity = initialVelocity;
    for k = 1:size(controls, 1)
        [currentPosition, currentVelocity] = aerial_step(currentPosition, currentVelocity, controls(k, :), sampleTime);
        trajectory(k, :) = currentPosition;
        velocityTrace(k, :) = currentVelocity;
    end
end

function [nextPosition, nextVelocity] = aerial_step(position, velocity, acceleration, sampleTime)
    nextPosition = position + velocity * sampleTime + 0.5 * acceleration * sampleTime^2;
    nextVelocity = velocity + acceleration * sampleTime;
end

function tf = should_enforce_graph_corridor(command)
    tf = isfield(command, 'enforceGraphCorridor') && logical(command.enforceGraphCorridor) && ...
         isfield(command, 'pathMeters') && ~isempty(command.pathMeters);
end

function [trajectory, controls, sampleTime, substeps] = enforce_single_integrator_graph_corridor(command, rawTrajectory)
    [trajectory, sampleTime, substeps] = graph_corridor_reference(command, size(rawTrajectory, 1));
    controls = bounded_planar_velocity_trace(command, trajectory, sampleTime);
end

function [trajectory, headingTrace, velocityTrace, controls, sampleTime, substeps] = enforce_husky_graph_corridor(command, rawTrajectory)
    [trajectory, sampleTime, substeps] = graph_corridor_reference(command, size(rawTrajectory, 1));
    velocityTrace = bounded_planar_velocity_trace(command, trajectory, sampleTime);
    [headingTrace, controls] = controls_from_corridor_velocity(command, velocityTrace, sampleTime);
end

function [trajectory3D, velocity3D, controls, sampleTime, substeps] = enforce_aerial_graph_corridor(command, rawTrajectory3D)
    [planarTrajectory, sampleTime, substeps] = graph_corridor_reference(command, size(rawTrajectory3D, 1));
    referenceZ = aerial_altitude_reference(command, substeps, sampleTime);
    trajectory3D = [planarTrajectory, referenceZ];
    initialPosition3D = [command.initialPositionMeters, command.initialAltitudeMeters];
    velocity3D = bounded_aerial_velocity_trace(command, initialPosition3D, trajectory3D, sampleTime);
    controls = controls_from_aerial_velocity_trace(command, velocity3D, sampleTime);
end

function [trajectory, sampleTime, substeps] = graph_corridor_reference(command, requestedRows)
    if nargin < 2 || isempty(requestedRows)
        requestedRows = command.predictionHorizon;
    end
    substeps = max(1, min(max(1, round(requestedRows)), command.predictionHorizon));
    sampleTime = command.dt ./ substeps;
    trajectory = sample_path_reference(command.pathMeters, command.initialPositionMeters, ...
        command.maxSpeed, sampleTime, substeps);

    [pathPoints, cumulative] = command_path_polyline(command);
    if size(pathPoints, 1) >= 2
        reachableLength = command.maxSpeed * command.dt;
        tolerance = max(1e-6, 1e-9 * max(cumulative(end), 1));
        if cumulative(end) <= reachableLength + tolerance
            trajectory(end, :) = pathPoints(end, :);
        end
    end
end

function velocity = bounded_planar_velocity_trace(command, trajectory, sampleTime)
    velocity = diff([command.initialPositionMeters; trajectory], 1, 1) ./ max(sampleTime, eps);
    for k = 1:size(velocity, 1)
        velocity(k, :) = limit_vector_norm(velocity(k, :), command.maxSpeed);
    end
end

function velocity3D = bounded_aerial_velocity_trace(command, initialPosition3D, trajectory3D, sampleTime)
    velocity3D = diff([initialPosition3D; trajectory3D], 1, 1) ./ max(sampleTime, eps);
    for k = 1:size(velocity3D, 1)
        velocity3D(k, 1:2) = limit_vector_norm(velocity3D(k, 1:2), command.maxSpeed);
        velocity3D(k, 3) = clamp(velocity3D(k, 3), -command.maxVerticalSpeed, command.maxVerticalSpeed);
    end
end

function controls = controls_from_aerial_velocity_trace(command, velocity3D, sampleTime)
    controls = zeros(size(velocity3D));
    previousVelocity = [command.initialVelocityMetersPerSecond, command.initialVerticalVelocityMetersPerSecond];
    for k = 1:size(velocity3D, 1)
        desiredAcceleration = (velocity3D(k, :) - previousVelocity) ./ max(sampleTime, eps);
        controls(k, 1:2) = limit_vector_norm(desiredAcceleration(1:2), command.maxAcceleration);
        controls(k, 3) = clamp(desiredAcceleration(3), -command.maxVerticalAcceleration, command.maxVerticalAcceleration);
        previousVelocity = velocity3D(k, :);
    end
end

function altitude = aerial_altitude_reference(command, substeps, sampleTime)
    groundAltitude = command.groundAltitudeMeters;
    cruiseAltitude = command.cruiseAltitudeMeters;
    altitude = cruiseAltitude * ones(substeps, 1);
    startAltitude = command.initialAltitudeMeters;
    transitionSteps = max(1, ceil(command.takeoffLandingTimeSeconds / max(sampleTime, eps)));

    if startAltitude < cruiseAltitude - 1e-6
        n = min(substeps, transitionSteps);
        alpha = smooth_step_profile((1:n)' ./ n);
        altitude(1:n) = startAltitude + (cruiseAltitude - startAltitude) .* alpha;
    else
        altitude(1) = startAltitude;
    end

    if isfield(command, 'plannedEndIsCharger') && command.plannedEndIsCharger
        n = min(substeps, transitionSteps);
        idx = (substeps - n + 1):substeps;
        alpha = smooth_step_profile((1:n)' ./ n);
        altitude(idx) = cruiseAltitude + (groundAltitude - cruiseAltitude) .* alpha;
    end

    altitude = min(max(altitude, min(groundAltitude, cruiseAltitude)), max(groundAltitude, cruiseAltitude));
end

function alpha = smooth_step_profile(alpha)
    alpha = min(max(alpha, 0), 1);
    alpha = alpha.^2 .* (3 - 2 .* alpha);
end

function trajectory = graph_corridor_trajectory(command, rawTrajectory, requestedRows)
    if nargin < 3
        requestedRows = [];
    end
    [pathPoints, cumulative] = command_path_polyline(command);
    if size(pathPoints, 1) < 2
        rowCount = size(rawTrajectory, 1);
        if ~isempty(requestedRows)
            rowCount = requestedRows;
        end
        trajectory = repmat(command.initialPositionMeters, max(1, rowCount), 1);
        return;
    end

    along = project_points_to_path_progress(rawTrajectory, pathPoints, cumulative, command);
    trajectory = path_progress_to_vertex_preserving_points(pathPoints, cumulative, along);
    if ~isempty(requestedRows) && requestedRows > 0 && size(trajectory, 1) ~= requestedRows
        trajectory = resample_path_points(trajectory, requestedRows);
        along = project_points_to_path_progress(trajectory, pathPoints, cumulative, command);
        trajectory = path_progress_to_points(pathPoints, cumulative, along);
    end
end

function [pathPoints, cumulative] = command_path_polyline(command)
    pathPoints = [command.initialPositionMeters; command.pathMeters];
    keep = [true; sqrt(sum(diff(pathPoints, 1, 1).^2, 2)) > 1e-9];
    pathPoints = pathPoints(keep, :);
    if size(pathPoints, 1) < 2
        cumulative = 0;
        return;
    end
    segmentLengths = sqrt(sum(diff(pathPoints, 1, 1).^2, 2));
    cumulative = [0; cumsum(segmentLengths)];
end

function along = project_points_to_path_progress(points, pathPoints, cumulative, command)
    n = size(points, 1);
    along = zeros(n, 1);
    previous = 0;
    maxStep = max(1e-9, command.maxSpeed .* command.dt ./ max(n, 1));
    for k = 1:n
        rawProgress = nearest_path_progress(points(k, :), pathPoints, cumulative);
        lower = previous;
        upper = min(cumulative(end), previous + maxStep);
        along(k) = min(max(rawProgress, lower), upper);
        previous = along(k);
    end
end

function s = nearest_path_progress(point, pathPoints, cumulative)
    bestDistance = inf;
    s = 0;
    for idx = 1:(size(pathPoints, 1) - 1)
        a = pathPoints(idx, :);
        b = pathPoints(idx + 1, :);
        ab = b - a;
        segmentLengthSquared = sum(ab.^2);
        if segmentLengthSquared <= 1e-12
            tau = 0;
            candidate = a;
        else
            tau = min(max(dot(point - a, ab) / segmentLengthSquared, 0), 1);
            candidate = a + tau * ab;
        end
        d = norm(point - candidate);
        if d < bestDistance
            bestDistance = d;
            s = cumulative(idx) + tau * (cumulative(idx + 1) - cumulative(idx));
        end
    end
end

function trajectory = path_progress_to_vertex_preserving_points(pathPoints, cumulative, along)
    trajectory = zeros(0, 2);
    previous = 0;
    for k = 1:numel(along)
        current = along(k);
        vertexIdx = find(cumulative > previous + 1e-9 & cumulative < current - 1e-9);
        for j = vertexIdx(:)'
            trajectory = append_unique_point(trajectory, pathPoints(j, :)); %#ok<AGROW>
        end
        trajectory = append_unique_point(trajectory, point_on_metric_polyline(pathPoints, cumulative, current)); %#ok<AGROW>
        previous = current;
    end
    if isempty(trajectory)
        trajectory = repmat(pathPoints(1, :), max(1, numel(along)), 1);
    end
end

function trajectory = path_progress_to_points(pathPoints, cumulative, along)
    trajectory = zeros(numel(along), 2);
    for k = 1:numel(along)
        trajectory(k, :) = point_on_metric_polyline(pathPoints, cumulative, along(k));
    end
end

function points = append_unique_point(points, point)
    if isempty(points) || norm(points(end, :) - point) > 1e-9
        points(end + 1, :) = point;
    end
end

function resampled = resample_path_points(points, rowCount)
    if size(points, 1) <= 1
        resampled = repmat(points(1, :), rowCount, 1);
        return;
    end
    segmentLengths = sqrt(sum(diff(points, 1, 1).^2, 2));
    cumulative = [0; cumsum(segmentLengths)];
    totalLength = cumulative(end);
    if totalLength <= 1e-9
        resampled = repmat(points(end, :), rowCount, 1);
        return;
    end
    distances = linspace(totalLength / rowCount, totalLength, rowCount)';
    resampled = zeros(rowCount, 2);
    for k = 1:rowCount
        resampled(k, :) = point_on_metric_polyline(points, cumulative, distances(k));
    end
end

function [headingTrace, controls] = controls_from_corridor_velocity(command, velocityTrace, sampleTime)
    substeps = size(velocityTrace, 1);
    headingTrace = zeros(substeps, 1);
    controls = zeros(substeps, 2);
    previousHeading = command.initialHeadingRad;
    previousControl = [norm(command.initialVelocityMetersPerSecond), ...
        command.initialYawRateRadPerSecond];
    for k = 1:substeps
        planarVelocity = velocityTrace(k, :);
        speed = norm(planarVelocity);
        if speed <= 1e-9
            desiredHeading = previousHeading;
            signedSpeed = 0;
        else
            desiredHeading = atan2(planarVelocity(2), planarVelocity(1));
            signedSpeed = speed;
        end
        yawRate = wrap_to_pi_local(desiredHeading - previousHeading) ./ max(sampleTime, eps);
        controls(k, 1) = limit_scalar_rate(clamp(signedSpeed, 0, command.maxSpeed), ...
            previousControl(1), command.maxAcceleration, sampleTime);
        controls(k, 2) = limit_scalar_rate(clamp(yawRate, -command.maxYawRate, command.maxYawRate), ...
            previousControl(2), command.maxYawAcceleration, sampleTime);
        headingTrace(k) = wrap_to_pi_local(previousHeading + controls(k, 2) * sampleTime);
        previousHeading = headingTrace(k);
        previousControl = controls(k, :);
    end
end

function reference = sample_path_reference(pathMeters, initialPositionMeters, maxSpeed, sampleTime, substeps)
    pathMeters = [initialPositionMeters; pathMeters];
    keep = [true; sqrt(sum(diff(pathMeters, 1, 1).^2, 2)) > 1e-9];
    pathMeters = pathMeters(keep, :);
    if size(pathMeters, 1) == 1
        reference = repmat(pathMeters(1, :), substeps, 1);
        return;
    end

    segmentLengths = sqrt(sum(diff(pathMeters, 1, 1).^2, 2));
    cumulative = [0; cumsum(segmentLengths)];
    totalLength = cumulative(end);
    reference = zeros(substeps, 2);
    for s = 1:substeps
        distance = min(totalLength, maxSpeed * sampleTime * s);
        reference(s, :) = point_on_metric_polyline(pathMeters, cumulative, distance);
    end
end

function point = point_on_metric_polyline(points, cumulative, distance)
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

function controls = feedforward_controls(initialPosition, reference, sampleTime, maxSpeed, maxAcceleration, previousVelocity)
    controls = zeros(size(reference));
    current = initialPosition;
    previous = previousVelocity;
    for k = 1:size(reference, 1)
        desired = (reference(k, :) - current) ./ max(sampleTime, eps);
        controls(k, :) = saturate_velocity(desired, maxSpeed);
        controls(k, :) = limit_acceleration(controls(k, :), previous, maxAcceleration, sampleTime);
        current = current + sampleTime * controls(k, :);
        previous = controls(k, :);
    end
end

function [controls, exitFlag] = solve_nmpc_with_fmincon(command, reference, initialControls, sampleTime)
    substeps = size(reference, 1);
    objective = @(uVec) nmpc_objective(uVec, command.initialPositionMeters, reference, sampleTime, command);
    constraints = @(uVec) nmpc_constraints(uVec, substeps, command.maxSpeed, command.maxAcceleration, ...
        sampleTime, command.initialVelocityMetersPerSecond);
    options = optimoptions('fmincon', 'Display', 'off', 'Algorithm', 'sqp', ...
        'MaxIterations', command.maxIterations, ...
        'MaxFunctionEvaluations', command.maxFunctionEvaluations, ...
        'OptimalityTolerance', 1e-3, 'StepTolerance', 1e-4);
    try
        options.MaxTime = command.maxSolverTimeSeconds;
    catch
    end
    [uVec, ~, exitFlag] = fmincon(objective, initialControls(:), [], [], [], [], [], [], constraints, options);
    controls = reshape(uVec, substeps, 2);
    controls = project_controls(controls, command.maxSpeed, command.maxAcceleration, sampleTime, ...
        command.initialVelocityMetersPerSecond);
end

function cost = nmpc_objective(uVec, initialPosition, reference, sampleTime, command)
    controls = reshape(uVec, size(reference, 1), 2);
    trajectory = rollout_single_integrator(initialPosition, controls, sampleTime);
    trackingError = trajectory - reference;
    deltaControls = [controls(1, :) - command.initialVelocityMetersPerSecond; diff(controls, 1, 1)];
    cost = command.trackingWeight * sum(sum(trackingError.^2, 2)) + ...
        command.terminalWeight * sum((trajectory(end, :) - reference(end, :)).^2) + ...
        command.controlWeight * sum(sum(controls.^2, 2)) + ...
        command.smoothnessWeight * sum(sum(deltaControls.^2, 2));
end

function [c, ceq] = nmpc_constraints(uVec, substeps, maxSpeed, maxAcceleration, sampleTime, previousVelocity)
    controls = reshape(uVec, substeps, 2);
    speedConstraint = sum(controls.^2, 2) - maxSpeed^2;
    deltaControls = [controls(1, :) - previousVelocity; diff(controls, 1, 1)];
    accelerationConstraint = sum(deltaControls.^2, 2) - (maxAcceleration * sampleTime)^2;
    c = [speedConstraint; accelerationConstraint];
    ceq = [];
end

function trajectory = rollout_single_integrator(initialPosition, controls, sampleTime)
    trajectory = zeros(size(controls));
    current = initialPosition;
    for k = 1:size(controls, 1)
        current = current + sampleTime * controls(k, :);
        trajectory(k, :) = current;
    end
end

function controls = project_controls(controls, maxSpeed, maxAcceleration, sampleTime, previousVelocity)
    previous = previousVelocity;
    for k = 1:size(controls, 1)
        controls(k, :) = saturate_velocity(controls(k, :), maxSpeed);
        controls(k, :) = limit_acceleration(controls(k, :), previous, maxAcceleration, sampleTime);
        controls(k, :) = saturate_velocity(controls(k, :), maxSpeed);
        previous = controls(k, :);
    end
end

function velocity = saturate_velocity(velocity, maxSpeed)
    speed = norm(velocity);
    if speed > maxSpeed && speed > eps
        velocity = velocity * (maxSpeed / speed);
    end
end

function velocity = limit_acceleration(velocity, previousVelocity, maxAcceleration, sampleTime)
    delta = velocity - previousVelocity;
    maxDelta = maxAcceleration * sampleTime;
    deltaNorm = norm(delta);
    if deltaNorm > maxDelta && deltaNorm > eps
        velocity = previousVelocity + delta * (maxDelta / deltaNorm);
    end
end

function value = limit_scalar_rate(value, previousValue, maxRate, sampleTime)
    maxDelta = maxRate * sampleTime;
    value = previousValue + clamp(value - previousValue, -maxDelta, maxDelta);
end

function vector = limit_vector_norm(vector, maxNorm)
    vectorNorm = norm(vector);
    if vectorNorm > maxNorm && vectorNorm > eps
        vector = vector * (maxNorm / vectorNorm);
    end
end

function value = clamp(value, lowerBound, upperBound)
    value = min(max(value, lowerBound), upperBound);
end

function angle = wrap_to_pi_local(angle)
    angle = mod(angle + pi, 2 * pi) - pi;
end

function dimension = model_control_dimension(agents, agentIdx)
    switch normalized_model_name(agents.dynamicsModel{agentIdx})
        case {'djit50doubleintegrator', 'aerialdoubleintegrator'}
            dimension = 3;
        otherwise
            dimension = 2;
    end
end

function distance = polyline_length(points)
    if size(points, 1) < 2
        distance = 0;
    else
        distance = sum(sqrt(sum(diff(points, 1, 1).^2, 2)));
    end
end

function nodeIdx = synchronize_graph_node_from_controller(env, pathNodes, finalPositionMeters, toleranceMeters)
    if isempty(pathNodes)
        nodeIdx = 1;
        return;
    end
    pathNodes = pathNodes(:)';
    pathMeters = env.nodes(pathNodes, :) .* env.metersPerUnit;
    distances = sqrt(sum((pathMeters - finalPositionMeters).^2, 2));
    withinTolerance = find(distances <= toleranceMeters);
    if ~isempty(withinTolerance)
        nodeIdx = pathNodes(max(withinTolerance));
    else
        [~, closestLocal] = min(distances);
        nodeIdx = pathNodes(closestLocal);
    end
end

function serviceState = initialize_service_state(env)
    serviceState.servicedMask = false(size(env.nodes, 1), 1);
    serviceState.progressFraction = zeros(size(env.nodes, 1), 1);
end

function [serviceState, agents] = update_service_progress(env, agents, serviceState)
    if ~isfield(env, 'serviceDemandIdx') || isempty(env.serviceDemandIdx)
        return;
    end

    active = find(agents.status == 0);
    pendingMask = serviceState.servicedMask(env.serviceDemandIdx);
    pending = env.serviceDemandIdx(~pendingMask(:)');
    if isempty(active) || isempty(pending)
        return;
    end

    for i = active
        if isfield(agents, 'serviceCreditSeconds')
            creditSeconds = agents.serviceCreditSeconds(i);
        else
            creditSeconds = agents.dt;
        end
        if creditSeconds <= 1e-9
            continue;
        end

        serviceIdx = agents.activeServiceIdx(i);
        if serviceIdx > 0 && serviceState.servicedMask(serviceIdx)
            agents.activeServiceIdx(i) = 0;
            serviceIdx = 0;
        end

        if agents.isAerial(i)
            if isfield(agents, 'position') && size(agents.position, 1) >= i
                referencePosition = agents.position(i, :);
            else
                referencePosition = env.nodes(agents.nodeIdx(i), :);
            end
            delta = env.nodes(pending, :) - referencePosition;
            distancesToDemand = sqrt(sum(delta.^2, 2));
        else
            distancesToDemand = env.distances(agents.nodeIdx(i), pending)';
        end

        reachable = pending(distancesToDemand <= agents.serviceRadius(i) + 1e-12);
        if isempty(reachable)
            continue;
        end

        if serviceIdx > 0 && any(reachable == serviceIdx)
            nodeToService = serviceIdx;
        else
            reachableDistances = distancesToDemand(ismember(pending, reachable));
            [~, nearestLocal] = min(reachableDistances);
            nodeToService = reachable(nearestLocal);
        end

        if ~payload_service_candidate_feasible(agents, i, serviceState.progressFraction(nodeToService))
            agents.activeServiceIdx(i) = 0;
            if payload_empty_away_from_charger(agents, i)
                agents = trigger_payload_empty_return(agents, i);
            end
            continue;
        end

        agents.activeServiceIdx(i) = nodeToService;
        dwellTime = max(agents.serviceDwellTime(i), agents.dt);
        if payload_depletion_enabled_for_agent(agents, i)
            [actualProgress, massConsumed, effectiveServiceSeconds] = payload_limited_service_credit( ...
                agents, i, creditSeconds, dwellTime, serviceState.progressFraction(nodeToService));
            serviceState.progressFraction(nodeToService) = min(1, ...
                serviceState.progressFraction(nodeToService) + actualProgress);
            agents.payloadMassKg(i) = max(0, agents.payloadMassKg(i) - massConsumed);
            agents.sprayMassConsumedKg(i) = agents.sprayMassConsumedKg(i) + massConsumed;
            agents.cumulativeSprayMassConsumedKg(i) = agents.cumulativeSprayMassConsumedKg(i) + massConsumed;
            agents = adjust_service_energy_for_payload_limit(agents, i, creditSeconds, effectiveServiceSeconds);
            agents.serviceCreditSeconds(i) = effectiveServiceSeconds;
            if payload_empty_away_from_charger(agents, i)
                agents = trigger_payload_empty_return(agents, i);
            end
        else
            serviceState.progressFraction(nodeToService) = min(1, ...
                serviceState.progressFraction(nodeToService) + creditSeconds / dwellTime);
        end

        if serviceState.progressFraction(nodeToService) >= 1 - 1e-12
            serviceState.servicedMask(nodeToService) = true;
            agents.activeServiceIdx(agents.activeServiceIdx == nodeToService) = 0;
        end

        pending = pending(~serviceState.servicedMask(pending));
        if isempty(pending)
            break;
        end
    end
end

function [newIdx, traveledDistance] = advance_agent(env, agents, agentIdx, startIdx, targetIdx, maxDistance)
    if uses_direct_aerial_motion(agents, agentIdx)
        [newIdx, traveledDistance] = advance_aerial(env, startIdx, targetIdx, maxDistance);
    else
        [newIdx, traveledDistance] = advance_on_shortest_path(env, startIdx, targetIdx, maxDistance);
    end
end

function [newIdx, traveledDistance] = advance_aerial(env, startIdx, targetIdx, maxDistance)
    newIdx = startIdx;
    traveledDistance = 0;
    if startIdx == targetIdx || maxDistance <= 0
        return;
    end

    startPos = env.nodes(startIdx, :);
    targetPos = env.nodes(targetIdx, :);
    directDistance = norm(targetPos - startPos);
    if directDistance <= maxDistance
        newIdx = targetIdx;
        traveledDistance = directDistance;
        return;
    end

    candidateDistances = sqrt(sum((env.nodes - startPos).^2, 2));
    reachable = find(candidateDistances <= maxDistance + 1e-12);
    if isempty(reachable)
        return;
    end

    targetDistances = sqrt(sum((env.nodes(reachable, :) - targetPos).^2, 2));
    [~, bestLocal] = min(targetDistances);
    newIdx = reachable(bestLocal);
    traveledDistance = candidateDistances(newIdx);
end

function [newIdx, traveledDistance] = advance_on_shortest_path(env, startIdx, targetIdx, maxDistance)
    newIdx = startIdx;
    traveledDistance = 0;
    if startIdx == targetIdx || maxDistance <= 0
        return;
    end
    if isinf(env.distances(startIdx, targetIdx))
        return;
    end

    remaining = maxDistance;
    current = startIdx;
    while current ~= targetIdx && remaining > 1e-12
        neighbors = env.neighborIdx{current};
        weights = env.neighborWeight{current};
        if isempty(neighbors)
            break;
        end

        targetDistances = env.distances(neighbors, targetIdx)';
        totalDistance = weights + targetDistances;
        shortestDistance = env.distances(current, targetIdx);
        onShortestPath = abs(totalDistance - shortestDistance) <= 1e-8;
        if any(onShortestPath)
            candidates = find(onShortestPath);
            [~, local] = min(env.distances(neighbors(candidates), targetIdx));
            chosenLocal = candidates(local);
        else
            [~, chosenLocal] = min(totalDistance);
        end

        edgeDistance = weights(chosenLocal);
        if edgeDistance > remaining + 1e-12
            break;
        end

        current = neighbors(chosenLocal);
        traveledDistance = traveledDistance + edgeDistance;
        remaining = remaining - edgeDistance;
    end
    newIdx = current;
end

function snap = empty_snapshot()
    snap.iteration = [];
    snap.timeSeconds = [];
    snap.nodeIdx = [];
    snap.positions = [];
    snap.status = [];
    snap.battery = [];
    snap.assignment = [];
    snap.partitions = {};
    snap.centerIdx = [];
    snap.centers = [];
    snap.costByAgent = [];
    snap.cost = [];
    snap.unassignedCount = [];
    snap.assignedFraction = [];
    snap.servicedNodeMask = [];
    snap.servicedNodeCount = [];
    snap.serviceProgressFraction = [];
    snap.partialServiceCount = [];
    snap.serviceDemandNodeCount = [];
    snap.servicedDemandCount = [];
    snap.remainingServiceNodes = [];
    snap.serviceCompletionFraction = [];
    snap.serviceProgressCompletionFraction = [];
    snap.activeServiceIdx = [];
    snap.activeAgents = [];
    snap.vehicleType = {};
    snap.communicationAdjacency = [];
    snap.energyUsed = [];
    snap.serviceCreditSeconds = [];
    snap.payloadMassKg = [];
    snap.payloadFrac = [];
    snap.sprayMassConsumedKg = [];
    snap.cumulativeSprayMassConsumedKg = [];
    snap.payloadRefillEvents = [];
    snap.payloadEmptyReturnEvents = [];
    snap.velocityMetersPerSecond = [];
    snap.headingRad = [];
    snap.yawRateRadPerSecond = [];
    snap.altitudeMeters = [];
    snap.verticalVelocityMetersPerSecond = [];
    snap.nmpcSolverTime = [];
    snap.nmpcExitFlag = [];
    snap.nmpcTrackingErrorMeters = [];
    snap.nmpcSubsteps = [];
    snap.nmpcParallelUsed = [];
    snap.nmpcTrajectoryMeters = {};
    snap.nmpcControlMetersPerSecond = {};
    snap.nmpcControlInput = {};
    snap.executedDistanceMeters = [];
end

function snap = make_snapshot(iteration, env, agents, assignment, partitions, centerIdx, costByAgent, serviceState)
    snap.iteration = iteration;
    snap.timeSeconds = iteration * agents.dt;
    snap.nodeIdx = agents.nodeIdx;
    if isfield(agents, 'position') && size(agents.position, 1) == agents.N
        snap.positions = agents.position;
    else
        snap.positions = env.nodes(agents.nodeIdx, :);
    end
    snap.status = agents.status;
    snap.battery = agents.battery;
    snap.assignment = assignment;
    snap.partitions = partitions;
    snap.centerIdx = centerIdx;
    validCenters = centerIdx(~isnan(centerIdx));
    centers = nan(agents.N, 2);
    if ~isempty(validCenters)
        validAgents = find(~isnan(centerIdx));
        centers(validAgents, :) = env.nodes(validCenters, :);
    end
    snap.centers = centers;
    snap.costByAgent = costByAgent;
    snap.cost = sum(costByAgent);
    snap.unassignedCount = sum(assignment == 0);
    snap.assignedFraction = 1 - snap.unassignedCount / max(numel(assignment), 1);

    [servicedMask, progressFraction] = unpack_service_state(serviceState, env);
    snap.servicedNodeMask = servicedMask(:);
    snap.servicedNodeCount = sum(servicedMask);
    snap.serviceProgressFraction = progressFraction(:);
    snap.serviceDemandNodeCount = numel(env.serviceDemandIdx);
    snap.servicedDemandCount = sum(servicedMask(env.serviceDemandIdx));
    snap.remainingServiceNodes = snap.serviceDemandNodeCount - snap.servicedDemandCount;
    snap.serviceCompletionFraction = snap.servicedDemandCount / max(snap.serviceDemandNodeCount, 1);
    if snap.serviceDemandNodeCount > 0
        demandProgress = progressFraction(env.serviceDemandIdx);
        demandServiced = servicedMask(env.serviceDemandIdx);
        snap.partialServiceCount = sum(demandProgress > 0 & ~demandServiced);
        snap.serviceProgressCompletionFraction = sum(demandProgress) / snap.serviceDemandNodeCount;
    else
        snap.partialServiceCount = 0;
        snap.serviceProgressCompletionFraction = 1;
    end
    if isfield(agents, 'activeServiceIdx')
        snap.activeServiceIdx = agents.activeServiceIdx;
    else
        snap.activeServiceIdx = zeros(1, agents.N);
    end
    snap.activeAgents = find(agents.status == 0);
    snap.vehicleType = agents.vehicleType;
    snap.communicationAdjacency = compute_communication_graph(env, agents);
    snap.energyUsed = agents.energyUsed;
    if isfield(agents, 'serviceCreditSeconds')
        snap.serviceCreditSeconds = agents.serviceCreditSeconds;
    else
        snap.serviceCreditSeconds = agents.dt * ones(1, agents.N);
    end
    if isfield(agents, 'payloadMassKg')
        snap.payloadMassKg = agents.payloadMassKg;
        snap.payloadFrac = payload_fraction(agents);
        snap.sprayMassConsumedKg = agents.sprayMassConsumedKg;
        snap.cumulativeSprayMassConsumedKg = agents.cumulativeSprayMassConsumedKg;
        snap.payloadRefillEvents = agents.payloadRefillEvents;
        snap.payloadEmptyReturnEvents = agents.payloadEmptyReturnEvents;
    else
        snap.payloadMassKg = nan(1, agents.N);
        snap.payloadFrac = nan(1, agents.N);
        snap.sprayMassConsumedKg = zeros(1, agents.N);
        snap.cumulativeSprayMassConsumedKg = zeros(1, agents.N);
        snap.payloadRefillEvents = zeros(1, agents.N);
        snap.payloadEmptyReturnEvents = zeros(1, agents.N);
    end
    if isfield(agents, 'velocityMetersPerSecond')
        snap.velocityMetersPerSecond = agents.velocityMetersPerSecond;
    else
        snap.velocityMetersPerSecond = zeros(agents.N, 2);
    end
    if isfield(agents, 'headingRad')
        snap.headingRad = agents.headingRad;
        snap.yawRateRadPerSecond = agents.yawRateRadPerSecond;
    else
        snap.headingRad = zeros(1, agents.N);
        snap.yawRateRadPerSecond = zeros(1, agents.N);
    end
    if isfield(agents, 'altitudeMeters')
        snap.altitudeMeters = agents.altitudeMeters;
        snap.verticalVelocityMetersPerSecond = agents.verticalVelocityMetersPerSecond;
    else
        snap.altitudeMeters = zeros(1, agents.N);
        snap.verticalVelocityMetersPerSecond = zeros(1, agents.N);
    end
    if isfield(agents, 'nmpcSolverTime')
        snap.nmpcSolverTime = agents.nmpcSolverTime;
        snap.nmpcExitFlag = agents.nmpcExitFlag;
        snap.nmpcTrackingErrorMeters = agents.nmpcTrackingErrorMeters;
        snap.nmpcSubsteps = agents.nmpcSubsteps;
        snap.nmpcParallelUsed = agents.nmpcParallelUsed;
        if isfield(agents, 'nmpcTrajectoryMeters')
            snap.nmpcTrajectoryMeters = agents.nmpcTrajectoryMeters;
        else
            snap.nmpcTrajectoryMeters = cell(1, agents.N);
        end
        if isfield(agents, 'nmpcControlMetersPerSecond')
            snap.nmpcControlMetersPerSecond = agents.nmpcControlMetersPerSecond;
        else
            snap.nmpcControlMetersPerSecond = cell(1, agents.N);
        end
        if isfield(agents, 'nmpcControlInput')
            snap.nmpcControlInput = agents.nmpcControlInput;
        else
            snap.nmpcControlInput = cell(1, agents.N);
        end
    else
        snap.nmpcSolverTime = zeros(1, agents.N);
        snap.nmpcExitFlag = zeros(1, agents.N);
        snap.nmpcTrackingErrorMeters = zeros(1, agents.N);
        snap.nmpcSubsteps = zeros(1, agents.N);
        snap.nmpcParallelUsed = false;
        snap.nmpcTrajectoryMeters = cell(1, agents.N);
        snap.nmpcControlMetersPerSecond = cell(1, agents.N);
        snap.nmpcControlInput = cell(1, agents.N);
    end
    if isfield(agents, 'executedDistanceMeters')
        snap.executedDistanceMeters = agents.executedDistanceMeters;
    else
        snap.executedDistanceMeters = zeros(1, agents.N);
    end
end

function result = attach_payload_histories(result)
    if ~isfield(result, 'history') || isempty(result.history) || ...
            ~isfield(result.history, 'payloadMassKg')
        return;
    end

    agentCount = result.agents.N;
    result.payloadMassKgHist = history_row_matrix(result.history, 'payloadMassKg', agentCount, nan);
    result.payloadFracHist = history_row_matrix(result.history, 'payloadFrac', agentCount, nan);
    result.sprayMassConsumedKgHist = history_row_matrix(result.history, 'sprayMassConsumedKg', agentCount, 0);
    result.cumulativeSprayMassConsumedKg = history_row_matrix(result.history, 'cumulativeSprayMassConsumedKg', agentCount, 0);
    if isfield(result.history, 'payloadRefillEvents') && ~isempty(result.history(end).payloadRefillEvents)
        result.payloadRefillEvents = result.history(end).payloadRefillEvents;
    else
        result.payloadRefillEvents = zeros(1, agentCount);
    end
    if isfield(result.history, 'payloadEmptyReturnEvents') && ~isempty(result.history(end).payloadEmptyReturnEvents)
        result.payloadEmptyReturnEvents = result.history(end).payloadEmptyReturnEvents;
    else
        result.payloadEmptyReturnEvents = zeros(1, agentCount);
    end
end

function matrix = history_row_matrix(history, fieldName, rowCount, fillValue)
    matrix = fillValue * ones(rowCount, numel(history));
    for k = 1:numel(history)
        if isfield(history(k), fieldName) && ~isempty(history(k).(fieldName))
            values = history(k).(fieldName)(:);
            n = min(rowCount, numel(values));
            matrix(1:n, k) = values(1:n);
        end
    end
end

function [servicedMask, progressFraction] = unpack_service_state(serviceState, env)
    nodeCount = size(env.nodes, 1);
    if isstruct(serviceState)
        if isfield(serviceState, 'servicedMask') && ~isempty(serviceState.servicedMask)
            servicedMask = logical(serviceState.servicedMask(:));
        else
            servicedMask = false(nodeCount, 1);
        end
        if isfield(serviceState, 'progressFraction') && ~isempty(serviceState.progressFraction)
            progressFraction = double(serviceState.progressFraction(:));
        else
            progressFraction = double(servicedMask);
        end
    else
        servicedMask = logical(serviceState(:));
        progressFraction = double(servicedMask);
    end

    servicedMask = fit_column_length(servicedMask, nodeCount, false);
    progressFraction = fit_column_length(progressFraction, nodeCount, 0);
    progressFraction = min(1, max(0, progressFraction));
    progressFraction(servicedMask) = 1;
end

function values = fit_column_length(values, targetLength, fillValue)
    values = values(:);
    if numel(values) < targetLength
        values(end + 1:targetLength, 1) = fillValue;
    elseif numel(values) > targetLength
        values = values(1:targetLength);
    end
end

function adjacency = compute_communication_graph(env, agents)
    N = agents.N;
    adjacency = false(N, N);
    if isfield(agents, 'position') && size(agents.position, 1) == N
        positions = agents.position;
    else
        positions = env.nodes(agents.nodeIdx, :);
    end
    for i = 1:N-1
        for j = i+1:N
            distance = norm(positions(i, :) - positions(j, :));
            communicationRange = min(agents.communicationRadius(i), agents.communicationRadius(j));
            if distance <= communicationRange
                adjacency(i, j) = true;
                adjacency(j, i) = true;
            end
        end
    end
end

function feasible = sortie_energy_feasible(env, agents, agentIdx, nodeIdx)
    outbound = travel_distance_between_nodes(env, agents, agentIdx, agents.nodeIdx(agentIdx), nodeIdx);
    home = travel_distance_between_nodes(env, agents, agentIdx, nodeIdx, agents.chargeIdx(agentIdx));
    outboundMeters = distance_units_to_meters(env, outbound(:)');
    returnMeters = distance_units_to_meters(env, home(:)');
    sortieEnergy = estimate_travel_energy(agents, agentIdx, outboundMeters, outboundMeters ./ max(agents.speed(agentIdx), eps)) + ...
        estimate_travel_energy(agents, agentIdx, returnMeters, returnMeters ./ max(agents.speed(agentIdx), eps)) + ...
        estimate_service_energy(agents, agentIdx, agents.dt) + ...
        agents.reserveEnergy(agentIdx);
    feasible = sortieEnergy <= agents.battery(agentIdx) + 1e-9;
end

function env = hide_late_demand(env, opts)
    env.hiddenDemandIdx = zeros(1, 0);
    if opts.lateDemandFraction <= 0
        return;
    end
    hiddenCount = round(opts.lateDemandFraction * numel(env.serviceDemandIdx));
    selected = randperm(numel(env.serviceDemandIdx), hiddenCount);
    env.hiddenDemandIdx = env.serviceDemandIdx(selected);
    env.serviceDemandIdx(selected) = [];
    env.serviceDemandNodeCount = numel(env.serviceDemandIdx);
end

function [env, agents, policy] = apply_mission_events(k, env, agents, serviceState, policy, opts)
    timeSeconds = (k - 1) * opts.dt;
    eventFired = false;
    if ~isempty(opts.robotFailureIdx) && abs(timeSeconds - opts.robotFailureTimeSeconds) < opts.dt / 2
        agents.status(opts.robotFailureIdx) = 3;
        agents.activeServiceIdx(opts.robotFailureIdx) = 0;
        eventFired = true;
    end
    if ~isempty(env.hiddenDemandIdx) && timeSeconds >= opts.lateDemandTimeSeconds
        env.serviceDemandIdx = sort([env.serviceDemandIdx env.hiddenDemandIdx]);
        env.serviceDemandNodeCount = numel(env.serviceDemandIdx);
        env.hiddenDemandIdx = zeros(1, 0);
        eventFired = true;
    end
    if eventFired && strcmp(policy.name, 'offlineVRP') && opts.vrpReplanOnEvent
        servicedMask = unpack_service_state(serviceState, env);
        demand = env.serviceDemandIdx(:)';
        planTimer = tic;
        policy.plan = offline_vrp_plan(env, agents, opts, demand(~servicedMask(demand)));
        policy.planningSeconds = policy.planningSeconds + toc(planTimer);
        policy.sortie(:) = 1;
    end
end

function policy = initialize_supervisor_policy(env, agents, opts)
    policy = struct();
    policy.name = opts.supervisorPolicy;
    policy.planningSeconds = 0;
    policy.target = zeros(1, agents.N);
    switch policy.name
        case {'proposed', 'nearestGreedy', 'hungarian'}
        case 'bundleAuction'
            policy.path = repmat({zeros(1, 0)}, 1, agents.N);
            policy.wasActive = false(1, agents.N);
            policy.discountPerMinute = opts.bundleDiscountPerMinute;
        case 'offlineVRP'
            planTimer = tic;
            policy.plan = offline_vrp_plan(env, agents, opts, env.serviceDemandIdx(:)');
            policy.planningSeconds = toc(planTimer);
            policy.sortie = ones(1, agents.N);
        case 'blockSweep'
            policy = initialize_block_sweep(env, agents, policy, opts);
        otherwise
            error('Unknown supervisorPolicy "%s".', policy.name);
    end
end

function [agents, targetIdx, policy] = baseline_supervisor_step(env, agents, serviceState, policy, opts) %#ok<INUSD>
    % Every baseline shares the return rule, the motion layer, service
    % crediting, and the energy, payload, and charging updates of the proposed
    % supervisor. Only the choice of service target differs.
    agents = update_return_decisions(env, agents);
    [servicedMask, progressFraction] = unpack_service_state(serviceState, env);
    demand = env.serviceDemandIdx(:)';
    pending = demand(~servicedMask(demand));
    active = find(agents.status == 0);

    policy.target(agents.status ~= 0) = 0;
    held = policy.target > 0;
    policy.target(held) = policy.target(held) .* ~servicedMask(policy.target(held))';
    if ~ismember(policy.name, {'bundleAuction', 'offlineVRP'})
        for i = active
            serviceIdx = agents.activeServiceIdx(i);
            if serviceIdx > 0 && ~servicedMask(serviceIdx) && ...
                    payload_service_candidate_feasible(agents, i, progressFraction(serviceIdx))
                policy.target(i) = serviceIdx;
            end
        end
    end

    switch policy.name
        case 'nearestGreedy'
            policy = nearest_greedy_assignment(env, agents, active, pending, progressFraction, policy);
        case 'hungarian'
            policy = hungarian_assignment(env, agents, active, pending, progressFraction, policy);
        case 'bundleAuction'
            [agents, policy] = bundle_auction_step(env, agents, active, pending, servicedMask, progressFraction, policy);
        case 'offlineVRP'
            [agents, policy] = offline_plan_step(agents, active, servicedMask, policy);
        case 'blockSweep'
            policy = block_sweep_assignment(env, agents, active, pending, progressFraction, policy);
    end

    active = find(agents.status == 0);
    targetIdx = nan(1, agents.N);
    targetIdx(active) = agents.nodeIdx(active);
    assigned = active(policy.target(active) > 0);
    targetIdx(assigned) = policy.target(assigned);
end

function seconds = baseline_service_seconds(agents, agentIdx)
    % One node is credited per sample and arrival uses part of a sample, so a
    % node occupies one sample more than its dwell fills exactly.
    dwell = max(agents.serviceDwellTime(agentIdx), agents.dt);
    seconds = (floor(dwell / agents.dt) + 1) * agents.dt;
end

function energyWh = baseline_task_energy(agents, agentIdx, serviceSeconds)
    % Planning estimate, so it excludes any realized-energy mismatch.
    dwell = max(agents.serviceDwellTime(agentIdx), agents.dt);
    energyWh = interval_energy_use(agents, agentIdx, 0, serviceSeconds, dwell, []) / agents.actualEnergyFactor;
end

function policy = nearest_greedy_assignment(env, agents, active, pending, progressFraction, policy)
    claimed = policy.target(policy.target > 0);
    for i = active(policy.target(active) == 0)
        candidates = pending(~ismember(pending, claimed));
        candidates = candidates(payload_service_candidate_feasible(agents, i, progressFraction(candidates)));
        if isempty(candidates)
            continue;
        end
        distances = travel_distance_between_nodes(env, agents, i, agents.nodeIdx(i), candidates);
        [~, bestLocal] = min(distances(:));
        policy.target(i) = candidates(bestLocal);
        claimed(end + 1) = candidates(bestLocal); %#ok<AGROW>
    end
end

function policy = hungarian_assignment(env, agents, active, pending, progressFraction, policy)
    free = active(policy.target(active) == 0);
    candidates = pending(~ismember(pending, policy.target(policy.target > 0)));
    if isempty(free) || isempty(candidates)
        return;
    end
    forbidden = 1e9;
    cost = forbidden * ones(numel(free), numel(candidates));
    for row = 1:numel(free)
        i = free(row);
        distances = travel_distance_between_nodes(env, agents, i, agents.nodeIdx(i), candidates);
        arrival = distance_units_to_meters(env, distances(:)') ./ max(agents.speed(i), eps);
        feasible = payload_service_candidate_feasible(agents, i, progressFraction(candidates));
        cost(row, feasible) = arrival(feasible) + agents.serviceDwellTime(i);
    end
    pairs = matchpairs(cost, forbidden / 2);
    policy.target(free(pairs(:, 1))) = candidates(pairs(:, 2));
end

function [agents, policy] = bundle_auction_step(env, agents, active, pending, servicedMask, progressFraction, policy)
    policy.path(agents.status ~= 0) = {zeros(1, 0)};
    for i = active
        path = policy.path{i};
        policy.path{i} = path(~servicedMask(path)');
    end
    idle = active(policy.target(active) == 0 & cellfun(@isempty, policy.path(active)));
    newlyActive = active(~policy.wasActive(active));
    policy.wasActive = agents.status == 0;
    if ~isempty(pending) && (~isempty(idle) || ~isempty(newlyActive))
        policy = bundle_auction_replan(env, agents, active, pending, progressFraction, policy);
    end
    for i = active
        if policy.target(i) == 0 && ~isempty(policy.path{i})
            policy.target(i) = policy.path{i}(1);
            policy.path{i}(1) = [];
        elseif policy.target(i) == 0 && ~isempty(pending) && agents.nodeIdx(i) ~= agents.chargeIdx(i)
            agents.status(i) = 1;
            agents.activeServiceIdx(i) = 0;
        end
    end
end

function policy = bundle_auction_replan(env, agents, active, pending, progressFraction, policy)
    % Sequential greedy allocation, the fixed point of consensus-based bundle
    % auctions with a time-discounted score, with payload, energy, and sortie
    % limits checked for each bundle.
    executing = policy.target(active);
    tasks = pending(~ismember(pending, executing(executing > 0)));
    metersD = distance_units_to_meters(env, env.distances);
    bidders = cell(1, numel(active));
    for r = 1:numel(active)
        bidders{r} = bundle_bidder_state(agents, active(r), policy.target(active(r)), progressFraction, metersD);
        policy.path{active(r)} = zeros(1, 0);
    end

    gain = -inf(numel(tasks), numel(active));
    position = ones(numel(tasks), numel(active));
    for r = 1:numel(active)
        [gain(:, r), position(:, r)] = bundle_insertion_values(bidders{r}, tasks, metersD, policy.discountPerMinute);
    end

    open = true(numel(tasks), 1);
    while any(open)
        [bestGain, bestIdx] = max(gain(:));
        if ~isfinite(bestGain) || bestGain <= 0
            break;
        end
        [taskRow, r] = ind2sub(size(gain), bestIdx);
        bidders{r} = bundle_insert(bidders{r}, tasks(taskRow), position(taskRow, r), metersD);
        open(taskRow) = false;
        gain(taskRow, :) = -inf;
        [gain(open, r), position(open, r)] = bundle_insertion_values(bidders{r}, tasks(open), metersD, policy.discountPerMinute);
    end

    for r = 1:numel(active)
        policy.path{active(r)} = bidders{r}.path;
    end
end

function bidder = bundle_bidder_state(agents, agentIdx, executing, progressFraction, metersD)
    bidder.home = agents.chargeIdx(agentIdx);
    bidder.speed = agents.speed(agentIdx);
    bidder.serviceSeconds = baseline_service_seconds(agents, agentIdx);
    bidder.energyPerMeter = estimate_travel_energy(agents, agentIdx, 100, 100 / agents.speed(agentIdx)) / 100;
    bidder.energyPerTask = baseline_task_energy(agents, agentIdx, bidder.serviceSeconds);
    bidder.origin = agents.nodeIdx(agentIdx);
    bidder.originSeconds = 0;
    payloadKg = agents.payloadMassKg(agentIdx);
    massPerNodeKg = agents.sprayMassPerFullServiceKg(agentIdx);
    budgetWh = agents.battery(agentIdx) - agents.reserveEnergy(agentIdx);
    if executing > 0
        remaining = max(0, 1 - progressFraction(executing));
        travelMeters = metersD(bidder.origin, executing);
        bidder.origin = executing;
        bidder.originSeconds = travelMeters / bidder.speed + remaining * bidder.serviceSeconds;
        budgetWh = budgetWh - bidder.energyPerMeter * travelMeters - remaining * bidder.energyPerTask;
        payloadKg = payloadKg - remaining * massPerNodeKg;
    end
    bidder.maxCount = floor(max(payloadKg, 0) / massPerNodeKg + 1e-9);
    bidder.energyBudget = budgetWh;
    bidder.timeBudget = agents.maxSortieTime(agentIdx) - agents.sortieElapsed(agentIdx) - bidder.originSeconds;
    bidder.path = zeros(1, 0);
    bidder.finish = zeros(1, 0);
    bidder.routeMeters = metersD(bidder.origin, bidder.home);
end

function [gain, position] = bundle_insertion_values(bidder, tasks, metersD, discountPerMinute)
    gain = -inf(numel(tasks), 1);
    position = ones(numel(tasks), 1);
    count = numel(bidder.path);
    if count >= bidder.maxCount || isempty(tasks)
        return;
    end
    base = discountPerMinute ^ (1 / 60);
    sequence = [bidder.origin bidder.path];
    finish = [bidder.originSeconds bidder.finish];
    for n = 1:count + 1
        previous = sequence(n);
        if n <= count
            following = sequence(n + 1);
        else
            following = bidder.home;
        end
        toTask = metersD(previous, tasks);
        extraMeters = toTask + metersD(following, tasks) - metersD(previous, following);
        routeMeters = bidder.routeMeters + extraMeters;
        energy = bidder.energyPerMeter * routeMeters + (count + 1) * bidder.energyPerTask;
        elapsed = routeMeters / bidder.speed + (count + 1) * bidder.serviceSeconds;
        value = base .^ (finish(n) + toTask / bidder.speed + bidder.serviceSeconds);
        if n <= count
            delay = extraMeters / bidder.speed + bidder.serviceSeconds;
            value = value - (1 - base .^ delay) * sum(base .^ finish(n + 1:end));
        end
        value(energy > bidder.energyBudget | elapsed > bidder.timeBudget) = -inf;
        improved = value(:) > gain;
        gain(improved) = value(improved);
        position(improved) = n;
    end
end

function bidder = bundle_insert(bidder, task, n, metersD)
    sequence = [bidder.origin bidder.path];
    if n <= numel(bidder.path)
        following = sequence(n + 1);
    else
        following = bidder.home;
    end
    bidder.routeMeters = bidder.routeMeters + metersD(sequence(n), task) + metersD(task, following) - metersD(sequence(n), following);
    bidder.path = [bidder.path(1:n - 1) task bidder.path(n:end)];
    sequence = [bidder.origin bidder.path];
    legs = metersD(sub2ind(size(metersD), sequence(1:end - 1), sequence(2:end)));
    bidder.finish = bidder.originSeconds + cumsum(legs / bidder.speed + bidder.serviceSeconds);
end

function [agents, policy] = offline_plan_step(agents, active, servicedMask, policy)
    for i = active
        if policy.target(i) > 0
            continue;
        end
        while policy.sortie(i) <= numel(policy.plan{i})
            remaining = policy.plan{i}{policy.sortie(i)};
            remaining = remaining(~servicedMask(remaining)');
            if ~isempty(remaining)
                policy.target(i) = remaining(1);
                break;
            end
            policy.sortie(i) = policy.sortie(i) + 1;
            if agents.nodeIdx(i) ~= agents.chargeIdx(i)
                agents.status(i) = 1;
                agents.activeServiceIdx(i) = 0;
                break;
            end
        end
    end
end

function plan = offline_vrp_plan(env, agents, opts, nodes)
    % Heterogeneous multi-trip routing for the whole demand set, known in
    % advance: min-max completion under payload, energy, and sortie limits,
    % improved by adaptive large-neighborhood search.
    metersD = distance_units_to_meters(env, env.distances);
    fleet = vrp_fleet_model(agents, opts, metersD);
    routes = repmat({cell(1, 0)}, 1, agents.N);
    stats = cell(1, agents.N);
    for i = 1:agents.N
        stats{i} = vrp_robot_stats(routes{i}, fleet(i), metersD);
    end

    homeDistance = min(metersD(fleet_home_nodes(fleet), nodes), [], 1);
    [~, farthestFirst] = sort(homeDistance, 'descend');
    [routes, stats] = vrp_insert_nodes(routes, stats, nodes(farthestFirst), fleet, metersD);
    bestRoutes = routes;
    bestScore = vrp_score(stats);
    currentScore = bestScore;
    for iteration = 1:opts.vrpIterations
        [candidateRoutes, removed] = vrp_remove_nodes(routes, stats, nodes, metersD);
        candidateStats = stats;
        for i = 1:agents.N
            candidateStats{i} = vrp_robot_stats(candidateRoutes{i}, fleet(i), metersD);
        end
        [candidateRoutes, candidateStats] = vrp_insert_nodes(candidateRoutes, candidateStats, ...
            removed(randperm(numel(removed))), fleet, metersD);
        candidateScore = vrp_score(candidateStats);
        if candidateScore <= currentScore * 1.003
            routes = candidateRoutes;
            stats = candidateStats;
            currentScore = candidateScore;
            if candidateScore < bestScore
                bestScore = candidateScore;
                bestRoutes = candidateRoutes;
            end
        end
    end

    plan = bestRoutes;
    for i = 1:agents.N
        for j = 1:numel(plan{i})
            origin = fleet(i).home;
            if j == 1
                origin = fleet(i).origin;
            end
            plan{i}{j} = vrp_two_opt(plan{i}{j}, origin, fleet(i).home, metersD);
        end
    end
    if opts.vrpVerbose
        predicted = zeros(1, agents.N);
        sortieCount = zeros(1, agents.N);
        for i = 1:agents.N
            stat = vrp_robot_stats(plan{i}, fleet(i), metersD);
            predicted(i) = stat.completion / 60;
            sortieCount(i) = numel(plan{i});
        end
        fprintf('VRP predicted completion (min) %s, sorties %s, makespan %.1f\n', ...
            mat2str(round(predicted, 1)), mat2str(sortieCount), max(predicted));
    end
end

function fleet = vrp_fleet_model(agents, opts, metersD)
    for i = agents.N:-1:1
        fleet(i).home = agents.chargeIdx(i);
        fleet(i).speed = agents.speed(i);
        fleet(i).serviceSeconds = baseline_service_seconds(agents, i);
        fleet(i).energyPerMeter = estimate_travel_energy(agents, i, 100, 100 / agents.speed(i)) / 100;
        fleet(i).energyPerTask = baseline_task_energy(agents, i, fleet(i).serviceSeconds);
        fleet(i).energyBudget = agents.capacity(i) - agents.reserveEnergy(i);
        fleet(i).timeBudget = agents.maxSortieTime(i);
        margin = 0;
        if ~agents.isAerial(i)
            % Ground robots spend spray on nearby nodes while in transit.
            margin = opts.vrpGroundNodeMargin;
        end
        massPerNodeKg = agents.sprayMassPerFullServiceKg(i);
        fleet(i).maxCount = floor(payload_refill_target_kg(agents, i) / massPerNodeKg + 1e-9) - margin;
        fleet(i).capacity = agents.capacity(i);
        fleet(i).chargeWhPerSecond = agents.chargeRate(i) * agents.chargeEfficiency(i);
        fleet(i).chargeTaper = agents.chargeTaper(i);
        fleet(i).dt = agents.dt;

        % The first sortie starts from the robot's current state.
        fleet(i).origin = fleet(i).home;
        fleet(i).firstCount = fleet(i).maxCount;
        fleet(i).firstEnergyBudget = fleet(i).energyBudget;
        fleet(i).firstTimeBudget = fleet(i).timeBudget;
        fleet(i).firstSpentWh = 0;
        fleet(i).startSeconds = 0;
        node = agents.nodeIdx(i);
        spentWh = agents.capacity(i) - agents.battery(i);
        readyCount = floor(agents.payloadMassKg(i) / massPerNodeKg + 1e-9) - margin;
        if agents.status(i) == 3
            fleet(i).maxCount = 0;
            fleet(i).firstCount = 0;
        elseif agents.status(i) == 0 && node ~= fleet(i).home && readyCount >= 1
            fleet(i).origin = node;
            fleet(i).firstCount = min(readyCount, fleet(i).maxCount);
            fleet(i).firstEnergyBudget = agents.battery(i) - agents.reserveEnergy(i);
            fleet(i).firstTimeBudget = agents.maxSortieTime(i) - agents.sortieElapsed(i);
            fleet(i).firstSpentWh = spentWh;
        elseif node ~= fleet(i).home || agents.status(i) == 2
            returnMeters = metersD(node, fleet(i).home);
            returnWh = fleet(i).energyPerMeter * returnMeters;
            fleet(i).startSeconds = returnMeters / fleet(i).speed + vrp_charge_seconds(fleet(i), spentWh + returnWh);
        end
    end
end

function homes = fleet_home_nodes(fleet)
    homes = unique([fleet.home]);
end

function seconds = vrp_charge_seconds(robot, energyWh)
    % Closed-form recharge under the tapered rate of the charge update.
    remainingSoc = 1 - min(energyWh, robot.capacity) / robot.capacity;
    seconds = robot.capacity / (robot.chargeWhPerSecond * robot.chargeTaper) * ...
        log((1 - robot.chargeTaper * remainingSoc) / (1 - robot.chargeTaper));
    seconds = robot.dt * ceil(seconds / robot.dt);
end

function stat = vrp_robot_stats(route, robot, metersD)
    sortieCount = numel(route);
    stat.length = zeros(1, sortieCount);
    stat.count = zeros(1, sortieCount);
    stat.chargeSeconds = zeros(1, sortieCount);
    stat.legs = cell(1, sortieCount);
    stat.completion = robot.startSeconds;
    for j = 1:sortieCount
        origin = robot.home;
        spentWh = 0;
        if j == 1
            origin = robot.origin;
            spentWh = robot.firstSpentWh;
        end
        sequence = [origin route{j} robot.home];
        legs = metersD(sub2ind(size(metersD), sequence(1:end - 1), sequence(2:end)));
        stat.legs{j} = legs;
        stat.length(j) = sum(legs);
        stat.count(j) = numel(route{j});
        energy = robot.energyPerMeter * stat.length(j) + stat.count(j) * robot.energyPerTask;
        stat.chargeSeconds(j) = vrp_charge_seconds(robot, energy + spentWh);
        stat.completion = stat.completion + stat.length(j) / robot.speed + stat.count(j) * robot.serviceSeconds;
        if j < sortieCount
            stat.completion = stat.completion + stat.chargeSeconds(j);
        else
            stat.completion = stat.completion - legs(end) / robot.speed;
        end
    end
end

function score = vrp_score(stats)
    completion = cellfun(@(stat) stat.completion, stats);
    score = max(completion) + 1e-3 * sum(completion);
end

function [routes, stats] = vrp_insert_nodes(routes, stats, nodes, fleet, metersD)
    robotCount = numel(fleet);
    completion = cellfun(@(stat) stat.completion, stats);
    for node = nodes
        bestScore = inf;
        bestRobot = 0;
        bestSortie = 0;
        bestPosition = 0;
        for i = 1:robotCount
            [newCompletion, sortie, position] = vrp_best_insertion(routes{i}, stats{i}, fleet(i), node, metersD);
            if ~isfinite(newCompletion)
                continue;
            end
            others = completion([1:i - 1, i + 1:robotCount]);
            score = max([others newCompletion]) + 1e-3 * (sum(others) + newCompletion);
            if score < bestScore
                bestScore = score;
                bestRobot = i;
                bestSortie = sortie;
                bestPosition = position;
            end
        end
        if bestRobot == 0
            error('offlineVRP:NoFeasibleInsertion', 'Node %d cannot be inserted in any sortie.', node);
        end
        route = routes{bestRobot};
        if bestSortie > numel(route)
            route{bestSortie} = node;
        else
            sequence = route{bestSortie};
            route{bestSortie} = [sequence(1:bestPosition - 1) node sequence(bestPosition:end)];
        end
        routes{bestRobot} = route;
        stats{bestRobot} = vrp_robot_stats(route, fleet(bestRobot), metersD);
        completion(bestRobot) = stats{bestRobot}.completion;
    end
end

function [bestCompletion, bestSortie, bestPosition] = vrp_best_insertion(route, stat, robot, node, metersD)
    sortieCount = numel(route);
    bestCompletion = inf;
    bestSortie = 0;
    bestPosition = 0;
    if robot.maxCount < 1
        return;
    end
    for j = 1:sortieCount
        count = stat.count(j);
        limit = robot.maxCount;
        energyBudget = robot.energyBudget;
        timeBudget = robot.timeBudget;
        origin = robot.home;
        spentWh = 0;
        if j == 1
            limit = robot.firstCount;
            energyBudget = robot.firstEnergyBudget;
            timeBudget = robot.firstTimeBudget;
            origin = robot.origin;
            spentWh = robot.firstSpentWh;
        end
        if count >= limit
            continue;
        end
        sequence = route{j};
        fromNode = metersD([origin sequence], node)';
        toNode = metersD(node, [sequence robot.home]);
        [extraMeters, position] = min(fromNode + toNode - stat.legs{j});
        newLength = stat.length(j) + extraMeters;
        newEnergy = robot.energyPerMeter * newLength + (count + 1) * robot.energyPerTask;
        newSeconds = newLength / robot.speed + (count + 1) * robot.serviceSeconds;
        if newEnergy > energyBudget || newSeconds > timeBudget
            continue;
        end
        newCompletion = stat.completion + extraMeters / robot.speed + robot.serviceSeconds;
        if j < sortieCount
            newCompletion = newCompletion + vrp_charge_seconds(robot, newEnergy + spentWh) - stat.chargeSeconds(j);
        end
        if newCompletion < bestCompletion
            bestCompletion = newCompletion;
            bestSortie = j;
            bestPosition = position;
        end
    end

    if sortieCount == 0 && robot.firstCount >= 1
        newCompletion = stat.completion + metersD(robot.origin, node) / robot.speed + robot.serviceSeconds;
        routeMeters = metersD(robot.origin, node) + metersD(node, robot.home);
        if robot.energyPerMeter * routeMeters + robot.energyPerTask > robot.firstEnergyBudget
            newCompletion = inf;
        end
    else
        newCompletion = stat.completion + metersD(robot.home, node) / robot.speed + robot.serviceSeconds;
        if sortieCount > 0
            newCompletion = newCompletion + stat.legs{end}(end) / robot.speed + stat.chargeSeconds(end);
        end
    end
    if newCompletion < bestCompletion
        bestCompletion = newCompletion;
        bestSortie = sortieCount + 1;
        bestPosition = 1;
    end
end

function [routes, removed] = vrp_remove_nodes(routes, stats, nodes, metersD)
    removalCount = min(randi([8 30]), numel(nodes));
    switch randi(3)
        case 1
            removed = nodes(randperm(numel(nodes), removalCount));
        case 2
            seed = nodes(randi(numel(nodes)));
            [~, order] = sort(metersD(seed, nodes));
            removed = nodes(order(1:removalCount));
        otherwise
            [~, critical] = max(cellfun(@(stat) stat.completion, stats));
            criticalNodes = [routes{critical}{:}];
            removed = criticalNodes(randperm(numel(criticalNodes), min(removalCount, numel(criticalNodes))));
    end
    for i = 1:numel(routes)
        route = routes{i};
        for j = 1:numel(route)
            route{j} = route{j}(~ismember(route{j}, removed));
        end
        routes{i} = route(~cellfun(@isempty, route));
    end
end

function sequence = vrp_two_opt(sequence, origin, home, metersD)
    tour = [origin sequence home];
    improved = true;
    while improved
        improved = false;
        for a = 1:numel(tour) - 3
            for b = a + 2:numel(tour) - 1
                change = metersD(tour(a), tour(b)) + metersD(tour(a + 1), tour(b + 1)) - ...
                    metersD(tour(a), tour(a + 1)) - metersD(tour(b), tour(b + 1));
                if change < -1e-9
                    tour(a + 1:b) = tour(b:-1:a + 1);
                    improved = true;
                end
            end
        end
    end
    sequence = tour(2:end - 1);
end

function policy = initialize_block_sweep(env, agents, policy, opts)
    demand = sort([env.serviceDemandIdx(:)' env.hiddenDemandIdx]);
    points = env.nodes(demand, :);
    blockCount = numel(env.polygons);
    policy.queue = cell(1, blockCount);
    policy.block = zeros(1, agents.N);
    policy.direction = ones(1, agents.N);
    for b = 1:blockCount
        polygon = env.polygons{b};
        inside = inpolygon(points(:, 1), points(:, 2), polygon(:, 1), polygon(:, 2));
        policy.queue{b} = boustrophedon_order(demand(inside), points(inside, :), opts.gridSize);
    end
end

function ordered = boustrophedon_order(nodes, points, spacing)
    rows = round(points(:, 2) / spacing);
    rowValues = unique(rows)';
    ordered = zeros(1, 0);
    for r = 1:numel(rowValues)
        inRow = find(rows == rowValues(r));
        [~, order] = sort(points(inRow, 1));
        if mod(r, 2) == 0
            order = flipud(order);
        end
        ordered = [ordered nodes(inRow(order))]; %#ok<AGROW>
    end
end

function policy = block_sweep_assignment(env, agents, active, pending, progressFraction, policy)
    % Blocks are worked one at a time along boustrophedon rows. A block is
    % shared only when every open block already has a robot, and the helper
    % sweeps from the far end.
    pendingMask = false(size(env.nodes, 1), 1);
    pendingMask(pending) = true;
    pendingCount = cellfun(@(queue) sum(pendingMask(queue)), policy.queue);
    policy.block(agents.status ~= 0) = 0;
    claimed = policy.target(policy.target > 0);
    for i = active(policy.target(active) == 0)
        if policy.block(i) == 0 || pendingCount(policy.block(i)) == 0
            policy.block(i) = 0;
            workers = accumarray(policy.block(policy.block > 0)', 1, [numel(policy.queue) 1])';
            open = find(pendingCount > 0);
            if isempty(open)
                continue;
            end
            unstaffed = open(workers(open) == 0);
            if ~isempty(unstaffed)
                entryNodes = cellfun(@(queue) queue(find(pendingMask(queue), 1)), policy.queue(unstaffed));
                distances = travel_distance_between_nodes(env, agents, i, agents.nodeIdx(i), entryNodes);
                [~, bestLocal] = min(distances(:));
                policy.block(i) = unstaffed(bestLocal);
                policy.direction(i) = 1;
            else
                [~, bestLocal] = max(pendingCount(open) ./ workers(open));
                policy.block(i) = open(bestLocal);
                policy.direction(i) = -1;
            end
        end

        queue = policy.queue{policy.block(i)};
        if policy.direction(i) < 0
            queue = fliplr(queue);
        end
        queue = queue(pendingMask(queue)' & ~ismember(queue, claimed));
        queue = queue(payload_service_candidate_feasible(agents, i, progressFraction(queue)));
        if ~isempty(queue)
            policy.target(i) = queue(1);
            claimed(end + 1) = queue(1); %#ok<AGROW>
        end
    end
end
