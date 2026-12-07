function results = run_completed_paper_code(environmentType, N, opts)
%RUN_COMPLETED_PAPER_CODE Convenience wrapper for paper_complete code.
%
%   results = RUN_COMPLETED_PAPER_CODE() runs both completed simulations
%   with the default six agents.

    thisDir = fileparts(mfilename('fullpath'));
    addpath(fullfile(thisDir, 'paper_complete'));

    if nargin < 1
        environmentType = 'both';
    end
    if nargin < 2
        N = 6;
    end
    if nargin < 3
        opts = struct();
    end

    results = run_paper_simulation(environmentType, N, opts);
end
