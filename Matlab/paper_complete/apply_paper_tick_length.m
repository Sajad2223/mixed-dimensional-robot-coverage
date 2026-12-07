function apply_paper_tick_length(fig, tickPoints)
%APPLY_PAPER_TICK_LENGTH Give every axes in fig the same printed tick length.
%
%   MATLAB sets TickLength as a fraction of the longest axes side, so axes of
%   different sizes get different tick marks. This converts tickPoints (pt) to
%   that fraction for each axes. Call it just before export, once the layout
%   is final.

    if nargin < 2 || isempty(tickPoints)
        style = paper_figure_style();
        tickPoints = style.tickPoints;
    end
    axesList = findall(fig, 'Type', 'axes');
    for k = 1:numel(axesList)
        ax = axesList(k);
        oldUnits = get(ax, 'Units');
        set(ax, 'Units', 'inches');
        position = get(ax, 'Position');
        set(ax, 'Units', oldUnits);
        longest = max(position(3:4));
        if longest > 0
            fraction = (tickPoints / 72) / longest;
            set(ax, 'TickLength', [fraction, 2.5 * fraction]);
        end
    end
end
