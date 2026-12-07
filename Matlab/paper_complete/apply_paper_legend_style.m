function apply_paper_legend_style(lgd, numColumns, fontSize)
%APPLY_PAPER_LEGEND_STYLE The paper's single legend style.
%
%   Times New Roman at the paper text size, white fill, thin black frame,
%   entries filled row by row (r1 r2 / r3 r4), and one line-sample length.
%   Placement is left to the caller: inside an empty corner for one stack of
%   axes (Figs. 5 and 6), below the panels when shared by many (Figs. 4, 7).

    if isempty(lgd)
        return;
    end
    style = paper_figure_style();
    if nargin < 3 || isempty(fontSize)
        fontSize = style.fontSize;
    end
    set(lgd, 'FontName', 'Times New Roman', ...
             'FontSize', fontSize, ...
             'Interpreter', 'tex', ...
             'Box', 'on', ...
             'Color', 'w', ...
             'EdgeColor', 'k', ...
             'LineWidth', style.legendEdgeWidth, ...
             'Orientation', 'horizontal');
    lgd.NumColumns = max(1, numColumns);
    lgd.ItemTokenSize = [style.legendTokenPoints, 8];
end
