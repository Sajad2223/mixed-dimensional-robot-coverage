function study = run_baseline_comparison(opts)
%RUN_BASELINE_COMPARISON Compare the proposed supervisor with existing methods.
%
%   study = RUN_BASELINE_COMPARISON() runs every method on the same paired
%   demand layouts, in the same simulator, and writes run records, summaries,
%   LaTeX tables, and the comparison figure to results/10_baseline_comparison.
%
%   Only the decision layer differs between methods. The graph, motion layer,
%   service crediting, return rule, battery, payload, and charging updates are
%   the ones in run_paper_simulation. Seed 1 is the instance of the detailed
%   run, so its proposed-supervisor row reproduces the paper.
%
%   Options:
%     seeds             evaluation layouts (default 1:30)
%     includeMPC        also run the nominal case with MPC in the loop
%     reuseStudyFile    rebuild outputs from the runs stored in a saved study
%     outputDir         results folder
%     workers           parallel workers; 0 runs serially

    if nargin < 1 || isempty(opts)
        opts = struct();
    end
    opts = comparison_defaults(opts);
    if ~exist(opts.outputDir, 'dir')
        mkdir(opts.outputDir);
    end

    methods = comparison_methods();
    scenarios = comparison_scenarios(opts);
    pool = [];
    if isempty(opts.reuseStudyFile)
        pool = start_comparison_pool(opts.workers);
    end

    study = struct();
    study.options = opts;
    study.methods = methods;
    study.scenarios = scenarios;
    if ~isempty(opts.reuseStudyFile)
        % Each run is independent and deterministic, so the stored runs of the
        % current methods equal a fresh simulation of them.
        stored = load(opts.reuseStudyFile);
        ids = string({methods.id});
        study.runs = stored.study.runs(ismember(stored.study.runs.methodId, ids), :);
        study.bounds = stored.study.bounds;
        study.nominalCurves = stored.study.nominalCurves(ismember(string({stored.study.nominalCurves.methodId}), ids));
        study.reusedFrom = opts.reuseStudyFile;
    else
        runList = build_run_list(methods, scenarios, opts);
        fprintf('%d runs across %d scenarios and %d seeds\n', numel(runList), numel(scenarios), numel(opts.seeds));
        records = cell(numel(runList), 1);
        studyTimer = tic;
        if isempty(pool)
            for r = 1:numel(runList)
                records{r} = execute_run(runList(r));
            end
        else
            parfor r = 1:numel(runList)
                records{r} = execute_run(runList(r));
            end
        end
        fprintf('Runs finished in %.1f min\n', toc(studyTimer) / 60);
        study.runs = struct2table(vertcat(records{:}));
        study.bounds = completion_bound_table(scenarios, opts);
        study.nominalCurves = nominal_completion_curves(methods, opts);
    end
    study.summary = summarize_runs(study.runs, methods, scenarios);
    study.pairedTests = paired_tests(study.runs, methods, scenarios, opts.referenceMethod);

    writetable(study.runs, fullfile(opts.outputDir, 'baseline_runs.csv'));
    writetable(study.summary, fullfile(opts.outputDir, 'baseline_summary.csv'));
    writetable(study.pairedTests, fullfile(opts.outputDir, 'baseline_paired_tests.csv'));
    writetable(study.bounds, fullfile(opts.outputDir, 'completion_lower_bounds.csv'));
    save(fullfile(opts.outputDir, 'baseline_comparison.mat'), 'study');

    plot_baseline_comparison(study, opts.outputDir);
end

function opts = comparison_defaults(opts)
    thisDir = fileparts(mfilename('fullpath'));
    opts.seeds = get_field(opts, 'seeds', 1:30);
    opts.includeMPC = get_field(opts, 'includeMPC', true);
    opts.outputDir = get_field(opts, 'outputDir', fullfile(thisDir, 'results', '10_baseline_comparison'));
    opts.workers = get_field(opts, 'workers', 10);
    opts.maxIterations = get_field(opts, 'maxIterations', 1500);
    opts.referenceMethod = get_field(opts, 'referenceMethod', 'proposed');
    opts.reuseStudyFile = get_field(opts, 'reuseStudyFile', '');
end

function value = get_field(opts, name, defaultValue)
    if isfield(opts, name) && ~isempty(opts.(name))
        value = opts.(name);
    else
        value = defaultValue;
    end
end

function methods = comparison_methods()
    unitEfficiency = struct('groundAreaEfficiency', 1, 'groundConnectorEfficiency', 1, ...
        'aerialAreaEfficiency', 1, 'aerialConnectorEfficiency', 1);
    voronoi = unitEfficiency;
    voronoi.speedBlindPartition = true;
    voronoi.disableEnergyScreen = true;
    voronoi.disablePayloadScreen = true;
    voronoi.workConservingFallback = false;

    methods = [ ...
        method_entry('proposed',   'Proposed',                  'core',     struct()), ...
        method_entry('voronoi',    'Energy-blind Voronoi',      'baseline', voronoi), ...
        method_entry('block',      'Block sweep',               'baseline', struct('supervisorPolicy', 'blockSweep')), ...
        method_entry('noEnergy',   'No energy screen',          'ablation', struct('disableEnergyScreen', true)), ...
        method_entry('noPayload',  'No payload screen',         'ablation', struct('disablePayloadScreen', true)), ...
        method_entry('noEta',      'No efficiency factors',     'ablation', unitEfficiency)];
end

function method = method_entry(id, label, group, overrides)
    method = struct('id', id, 'label', label, 'group', group, 'overrides', overrides);
end

function scenarios = comparison_scenarios(opts)
    scenarios = [ ...
        scenario_entry('nominal', 'Nominal, 360 nodes', 'nominal', false, struct()), ...
        scenario_entry('light', '160 nodes', 'workload', false, struct('taskCount', 160)), ...
        scenario_entry('heavy', '520 nodes', 'workload', false, struct('taskCount', 520)), ...
        scenario_entry('fleet3g3a', '3 ground, 3 aerial', 'workload', false, ...
            struct('vehicleTypePattern', {{'ground', 'ground', 'ground', 'aerial', 'aerial', 'aerial'}})), ...
        scenario_entry('ratedPayload', 'Aerial payload 40 kg', 'workload', false, struct('payloadMassInitialKg', 40)), ...
        scenario_entry('robotLoss', 'Aerial robot lost at 60 min', 'disturbance', false, ...
            struct('robotFailureIdx', 5, 'robotFailureTimeSeconds', 3600)), ...
        scenario_entry('lateDemand', '25% of demand at 60 min', 'disturbance', false, ...
            struct('lateDemandFraction', 0.25, 'lateDemandTimeSeconds', 3600)), ...
        scenario_entry('energyMismatch', 'Energy 20% above model', 'disturbance', false, ...
            struct('actualEnergyFactor', 1.2))];
    if opts.includeMPC
        scenarios = [scenario_entry('nominalMPC', 'Nominal, MPC in loop', 'nominal', true, struct()), scenarios];
    end
end

function scenario = scenario_entry(id, label, group, useMPC, overrides)
    scenario = struct('id', id, 'label', label, 'group', group, 'useMPC', useMPC, 'overrides', overrides);
end

function runOpts = detailed_run_options()
    % Parameters of the detailed run in main.m, Section 5. The simulator
    % defaults supply the remaining values of the parameter tables.
    runOpts = struct();
    runOpts.environmentPreset = 'complex';
    runOpts.vehicleTypePattern = {'ground', 'ground', 'ground', 'ground', 'aerial', 'aerial'};
    runOpts.taskCount = 360;
    runOpts.taskWeight = 6;
    runOpts.dt = 60;
    runOpts.groundSpeed = 1.0;
    runOpts.groundServiceDwellTime = 90;
    runOpts.aerialServiceDwellTime = 60;
    runOpts.prorateServiceDwell = true;
    runOpts.aerialUsesGraphMotion = true;
    runOpts.groundAllowReverse = false;
    runOpts.enablePayloadDepletion = true;
    runOpts.payloadMassInitialKg = 10.0;
    runOpts.payloadMassCapacityKg = 40.0;
    runOpts.liquidDensityKgPerL = 1.0;
    runOpts.applicationRateLPerHa = 100.0;
    runOpts.refillMode = 'instantAtCharger';
    runOpts.enableGroundPayloadDepletion = true;
    runOpts.groundPayloadMassInitialKg = 40.0;
    runOpts.groundPayloadMassCapacityKg = 40.0;
    runOpts.groundApplicationRateLPerHa = 100.0;
    runOpts.groundRefillMode = 'instantAtCharger';
    runOpts.groundRefillTarget = 'initial';
    runOpts.aerialMassWithoutPayloadKg = 52.0;
    runOpts.aerialReferenceMassKg = 92.0;
    runOpts.aerialHoverPowerW = 5200.0;
    runOpts.aerialDragPowerCoefficient = 18.0;
    runOpts.aerialClimbPowerCoefficient = 320.0;
    runOpts.aerialGroundAltitudeMeters = 0.0;
    runOpts.aerialCruiseAltitudeMeters = 4.0;
    runOpts.aerialTakeoffLandingTimeSeconds = 20.0;
    runOpts.nmpcSampleTime = 5;
    runOpts.nmpcPredictionHorizon = 12;
    runOpts.nmpcMaxSolverTimeSeconds = 0.25;
    runOpts.nmpcUseFmincon = true;
    runOpts.nmpcEnforceGraphCorridor = true;
    runOpts.nmpcControlWeight = 0.08;
    runOpts.nmpcSmoothnessWeight = 0.75;
    runOpts.initialChargerPositions = [ ...
        -1.85 -1.35
        -0.65 -1.35
         0.65 -1.35
         1.85 -1.35
        -0.95  0.95
         0.95  0.95];
    runOpts.saveResults = false;
    runOpts.makePlots = false;
    runOpts.saveEps = false;
    runOpts.nmpcParallel = false;
    runOpts.nmpcStartParallelPool = false;
    runOpts.stopWhenMissionComplete = true;
end

function runOpts = merge_options(runOpts, overrides)
    names = fieldnames(overrides);
    for n = 1:numel(names)
        runOpts.(names{n}) = overrides.(names{n});
    end
end

function runOpts = configured_run(method, scenario, seed, opts)
    runOpts = detailed_run_options();
    runOpts = merge_options(runOpts, scenario.overrides);
    runOpts = merge_options(runOpts, method.overrides);
    runOpts.randomSeed = seed;
    runOpts.numIterations = opts.maxIterations;
    runOpts.enableNMPC = scenario.useMPC;
end

function runList = build_run_list(methods, scenarios, opts)
    template = struct('methodId', '', 'methodLabel', '', 'scenarioId', '', 'seed', 0, 'runOpts', struct());
    runList = repmat(template, 0, 1);
    for s = 1:numel(scenarios)
        for m = 1:numel(methods)
            % The rated-payload mission is where the energy limit binds.
            ablationScenario = strcmp(scenarios(s).group, 'nominal') || strcmp(scenarios(s).id, 'ratedPayload');
            if strcmp(methods(m).group, 'ablation') && ~ablationScenario
                continue;
            end
            for seed = opts.seeds
                run = template;
                run.methodId = methods(m).id;
                run.methodLabel = methods(m).label;
                run.scenarioId = scenarios(s).id;
                run.seed = seed;
                run.runOpts = configured_run(methods(m), scenarios(s), seed, opts);
                runList(end + 1, 1) = run; %#ok<AGROW>
            end
        end
    end
end

function pool = start_comparison_pool(workers)
    pool = [];
    if workers <= 0 || ~license('test', 'Distrib_Computing_Toolbox')
        return;
    end
    pool = gcp('nocreate');
    if isempty(pool)
        pool = parpool('Processes', workers);
    end
end

function record = execute_run(run)
    timer = tic;
    result = run_paper_simulation('mixed', numel(run.runOpts.vehicleTypePattern), run.runOpts);
    record = mission_metrics(result);
    record.methodId = string(run.methodId);
    record.methodLabel = string(run.methodLabel);
    record.scenarioId = string(run.scenarioId);
    record.seed = run.seed;
    record.wallSeconds = toc(timer);
end

function metrics = mission_metrics(result)
    history = result.history;
    agents = result.agents;
    robotCount = agents.N;
    timeMin = [history.timeSeconds] / 60;
    remaining = [history.remainingServiceNodes];
    served = [history.servicedDemandCount];
    demandCount = numel(result.environment.serviceDemandIdx);

    lastUnfinished = find(remaining > 0, 1, 'last');
    if isempty(lastUnfinished)
        completionIdx = 1;
    elseif lastUnfinished == numel(timeMin)
        completionIdx = NaN;
    else
        completionIdx = lastUnfinished + 1;
    end

    metrics = struct();
    metrics.completed = ~isnan(completionIdx);
    metrics.servedFraction = served(end) / max(demandCount, 1);
    if isnan(completionIdx)
        metrics.completionMin = NaN;
        metrics.homeMin = NaN;
        windowEnd = numel(timeMin);
    else
        metrics.completionMin = timeMin(completionIdx);
        metrics.homeMin = timeMin(end);
        windowEnd = completionIdx;
    end
    metrics.t50Min = first_time_at_fraction(timeMin, served, 0.50 * demandCount);
    metrics.t90Min = first_time_at_fraction(timeMin, served, 0.90 * demandCount);

    status = reshape([history.status], robotCount, [])';
    battery = reshape([history.battery], robotCount, [])';
    nodes = reshape([history.nodeIdx], robotCount, [])';
    spray = reshape([history.sprayMassConsumedKg], robotCount, [])';
    moved = reshape([history.executedDistanceMeters], robotCount, [])';
    charger = repmat(agents.chargeIdx, size(nodes, 1), 1);
    reserve = repmat(agents.reserveEnergy, size(nodes, 1), 1);
    ground = ~agents.isAerial;

    window = 2:windowEnd;
    parked = status(window, :) == 0 & spray(window, :) <= 1e-9 & moved(window, :) == 0;
    delivering = status(window, :) == 0 & spray(window, :) > 1e-9;
    metrics.parkedGroundRobotMin = sum(sum(parked(:, ground)));
    metrics.parkedAerialRobotMin = sum(sum(parked(:, ~ground)));
    metrics.deliveringShare = mean(delivering(:));
    metrics.chargingRobotMin = sum(sum(status(window, :) == 2));

    metrics.energyKWh = sum(agents.energyUsed) / 1000;
    metrics.groundEnergyKWh = sum(agents.energyUsed(ground)) / 1000;
    metrics.aerialEnergyKWh = sum(agents.energyUsed(~ground)) / 1000;
    metrics.distanceKm = sum(moved(:)) / 1000;
    metrics.returnEvents = sum(sum(diff(status, 1, 1) ~= 0 & status(2:end, :) == 1));
    metrics.payloadEmptyReturns = sum(agents.payloadEmptyReturnEvents);
    metrics.minGroundBatteryFraction = min(min(battery(:, ground), [], 1) ./ agents.capacity(ground));
    metrics.minAerialBatteryFraction = min(min(battery(:, ~ground), [], 1) ./ agents.capacity(~ground));
    metrics.belowReserveInService = sum(sum(status == 0 & battery < reserve & nodes ~= charger));
    metrics.emptyBatterySamples = sum(sum(battery <= 0 & nodes ~= charger));
    metrics.decisionMeanMs = 1000 * mean(result.decisionSeconds);
    metrics.decisionMaxMs = 1000 * max(result.decisionSeconds);
    metrics.planningSeconds = result.planningSeconds;
end

function value = first_time_at_fraction(timeMin, served, threshold)
    idx = find(served >= threshold, 1, 'first');
    if isempty(idx)
        value = NaN;
    else
        value = timeMin(idx);
    end
end

function bounds = completion_bound_table(scenarios, opts)
    rows = cell(0, 3);
    method = struct('overrides', struct());
    for s = 1:numel(scenarios)
        if strcmp(scenarios(s).group, 'disturbance') || scenarios(s).useMPC
            continue;
        end
        for seed = opts.seeds
            runOpts = configured_run(method, scenarios(s), seed, opts);
            runOpts.numIterations = 1;
            result = run_paper_simulation('mixed', numel(runOpts.vehicleTypePattern), runOpts);
            rows(end + 1, :) = {string(scenarios(s).id), seed, completion_lower_bound(result)}; %#ok<AGROW>
        end
    end
    bounds = cell2table(rows, 'VariableNames', {'scenarioId', 'seed', 'lowerBoundMin'});
end

function boundMin = completion_lower_bound(result)
    % Linear relaxation of makespan on unrelated machines. The share x_iv of
    % node v given to robot i costs its sampled dwell, its share of the sortie
    % travel needed to come within reach, and the recharge of the energy spent.
    % Each robot credits one node per sample, so a dwell longer than a sample
    % takes whole samples. The payload limits the progress per sortie, and the
    % concave recharge time is bounded below by its chord over the largest
    % sortie energy. The last sortie needs no recharge or return, so that saving
    % is credited back. Sortie limits and motion within a sortie are relaxed,
    % which keeps the value below any feasible completion time.
    env = result.environment;
    agents = result.agents;
    demand = env.serviceDemandIdx(:);
    demandCount = numel(demand);
    robotCount = agents.N;
    cost = zeros(demandCount, robotCount);
    credit = zeros(1, robotCount);
    for i = 1:robotCount
        dwell = ceil(max(agents.serviceDwellTime(i), agents.dt) / agents.dt) * agents.dt;
        sortieProgress = agents.payloadRefillTargetKg(i) / agents.sprayMassPerFullServiceKg(i);
        charger = agents.chargeIdx(i);
        reachUnits = agents.serviceRadius(i);
        if agents.isAerial(i)
            separation = sqrt(sum((env.nodes(demand, :) - env.nodes(charger, :)).^2, 2));
            hoverPower = agents.aerialHoverPowerW(i) * ...
                (agents.aerialMassWithoutPayloadKg(i) / agents.aerialReferenceMassKg(i))^1.5;
            energyPerMeter = (hoverPower + agents.aerialDragPowerCoefficient(i) * agents.speed(i)^2) / agents.speed(i) / 3600;
            serviceWh = (hoverPower + agents.servicePower(i)) * dwell / 3600;
        else
            separation = env.distances(charger, demand)';
            energyPerMeter = agents.moveEnergyRate(i) + agents.idlePower(i) / agents.speed(i) / 3600;
            serviceWh = agents.idlePower(i) * dwell / 3600;
        end
        oneWayMeters = max(separation(:) - reachUnits, 0) * env.metersPerUnit;
        travelPerProgress = 2 * oneWayMeters / sortieProgress;
        energyPerProgress = serviceWh + energyPerMeter * travelPerProgress;
        largestSortieWh = min(agents.capacity(i), sortieProgress * max(energyPerProgress));
        rechargeSeconds = charge_seconds_per_wh(agents, i, largestSortieWh) * energyPerProgress;
        travelSeconds = travelPerProgress / agents.speed(i);
        cost(:, i) = dwell + travelSeconds + rechargeSeconds;
        credit(i) = sortieProgress * max(rechargeSeconds + travelSeconds / 2);
    end

    variableCount = demandCount * robotCount + 1;
    objective = zeros(variableCount, 1);
    objective(end) = 1;
    machineRows = zeros(0, 3);
    for i = 1:robotCount
        columns = (i - 1) * demandCount + (1:demandCount);
        machineRows = [machineRows; [repmat(i, demandCount, 1), columns(:), cost(:, i)]]; %#ok<AGROW>
    end
    A = sparse(machineRows(:, 1), machineRows(:, 2), machineRows(:, 3), robotCount, variableCount);
    A(:, end) = -1;
    b = credit(:);
    rowIdx = repmat((1:demandCount)', robotCount, 1);
    colIdx = (1:demandCount * robotCount)';
    Aeq = sparse(rowIdx, colIdx, 1, demandCount, variableCount);
    beq = ones(demandCount, 1);
    lower = zeros(variableCount, 1);
    options = optimoptions('linprog', 'Display', 'none');
    [~, boundSeconds, exitFlag] = linprog(objective, A, b, Aeq, beq, lower, [], options);
    if exitFlag ~= 1
        error('run_baseline_comparison:BoundFailed', 'Lower-bound LP exit flag %d.', exitFlag);
    end
    boundMin = boundSeconds / 60;
end

function secondsPerWh = charge_seconds_per_wh(agents, agentIdx, energyWh)
    % Sampled recharge of energyWh that ends at full charge, without its last
    % partial sample. Recharge is slowest near full, so the chord from zero to
    % this energy lies below the recharge time of every smaller sortie.
    capacity = agents.capacity(agentIdx);
    level = capacity - energyWh;
    samples = 0;
    while level < capacity
        taper = max(0.1, 1 - agents.chargeTaper(agentIdx) * level / capacity);
        level = level + agents.chargeRate(agentIdx) * agents.chargeEfficiency(agentIdx) * taper * agents.dt;
        samples = samples + 1;
    end
    secondsPerWh = max(samples - 1, 0) * agents.dt / energyWh;
end

function summary = summarize_runs(runs, methods, scenarios)
    rows = cell(0, 1);
    for s = 1:numel(scenarios)
        for m = 1:numel(methods)
            mask = runs.scenarioId == string(scenarios(s).id) & runs.methodId == string(methods(m).id);
            if ~any(mask)
                continue;
            end
            subset = runs(mask, :);
            entry = struct();
            entry.scenarioId = string(scenarios(s).id);
            entry.methodId = string(methods(m).id);
            entry.methodLabel = string(methods(m).label);
            entry.runs = height(subset);
            entry.completedRuns = sum(subset.completed);
            entry.completionMedian = median(subset.completionMin, 'omitnan');
            entry.completionQ1 = quantile(subset.completionMin, 0.25);
            entry.completionQ3 = quantile(subset.completionMin, 0.75);
            entry.completionMean = mean(subset.completionMin, 'omitnan');
            entry.completionStd = std(subset.completionMin, 'omitnan');
            entry.energyMedian = median(subset.energyKWh, 'omitnan');
            entry.distanceMedian = median(subset.distanceKm, 'omitnan');
            entry.returnsMedian = median(subset.returnEvents, 'omitnan');
            entry.parkedGroundMedian = median(subset.parkedGroundRobotMin, 'omitnan');
            entry.deliveringMedian = median(subset.deliveringShare, 'omitnan');
            entry.minAerialBattery = min(subset.minAerialBatteryFraction);
            entry.minGroundBattery = min(subset.minGroundBatteryFraction);
            entry.belowReserveTotal = sum(subset.belowReserveInService);
            entry.emptyBatteryTotal = sum(subset.emptyBatterySamples);
            entry.decisionMeanMs = mean(subset.decisionMeanMs);
            entry.decisionMaxMs = max(subset.decisionMaxMs);
            entry.planningSecondsMedian = median(subset.planningSeconds);
            rows{end + 1, 1} = entry; %#ok<AGROW>
        end
    end
    summary = struct2table(vertcat(rows{:}));
end

function tests = paired_tests(runs, methods, scenarios, referenceMethod)
    rows = cell(0, 1);
    for s = 1:numel(scenarios)
        reference = runs(runs.scenarioId == string(scenarios(s).id) & runs.methodId == string(referenceMethod), :);
        reference = sortrows(reference, 'seed');
        scenarioRows = cell(0, 1);
        for m = 1:numel(methods)
            if strcmp(methods(m).id, referenceMethod)
                continue;
            end
            other = runs(runs.scenarioId == string(scenarios(s).id) & runs.methodId == string(methods(m).id), :);
            if isempty(other)
                continue;
            end
            other = sortrows(other, 'seed');
            valid = ~isnan(other.completionMin) & ~isnan(reference.completionMin);
            relative = 100 * (other.completionMin(valid) - reference.completionMin(valid)) ./ reference.completionMin(valid);
            entry = struct();
            entry.scenarioId = string(scenarios(s).id);
            entry.methodId = string(methods(m).id);
            entry.pairs = sum(valid);
            entry.medianPercentChange = median(relative);
            entry.methodFasterPairs = sum(relative < 0);
            entry.ties = sum(relative == 0);
            entry.referenceFasterPairs = sum(relative > 0);
            entry.pValue = NaN;
            if sum(valid) > 0 && any(relative ~= 0)
                entry.pValue = signrank(other.completionMin(valid), reference.completionMin(valid));
            end
            scenarioRows{end + 1, 1} = entry; %#ok<AGROW>
        end
        entries = vertcat(scenarioRows{:});
        adjusted = holm_adjust([entries.pValue]);
        for e = 1:numel(entries)
            entries(e).holmPValue = adjusted(e);
        end
        rows{end + 1, 1} = entries; %#ok<AGROW>
    end
    tests = struct2table(vertcat(rows{:}));
end

function adjusted = holm_adjust(pValues)
    adjusted = nan(size(pValues));
    finite = find(~isnan(pValues));
    [sorted, order] = sort(pValues(finite));
    running = 0;
    for rank = 1:numel(sorted)
        running = max(running, min(1, (numel(sorted) - rank + 1) * sorted(rank)));
        adjusted(finite(order(rank))) = running;
    end
end

function curves = nominal_completion_curves(methods, opts)
    % Service-completion histories on the instance of the detailed run.
    scenario = scenario_entry('nominalMPC', '', 'nominal', opts.includeMPC, struct());
    curves = struct('methodId', {}, 'label', {}, 'timeMin', {}, 'completion', {}, ...
        'decisionMeanMs', {}, 'decisionMaxMs', {}, 'planningSeconds', {});
    for m = 1:numel(methods)
        if strcmp(methods(m).group, 'ablation')
            continue;
        end
        % Decision times are taken here, from a serial run on an idle machine.
        runOpts = configured_run(methods(m), scenario, 1, opts);
        result = run_paper_simulation('mixed', 6, runOpts);
        curves(end + 1).methodId = methods(m).id; %#ok<AGROW>
        curves(end).label = methods(m).label;
        curves(end).timeMin = [result.history.timeSeconds] / 60;
        curves(end).completion = [result.history.serviceCompletionFraction];
        curves(end).decisionMeanMs = 1000 * mean(result.decisionSeconds);
        curves(end).decisionMaxMs = 1000 * max(result.decisionSeconds);
        curves(end).planningSeconds = result.planningSeconds;
    end
end
