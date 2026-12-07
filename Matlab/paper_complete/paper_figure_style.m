function style = paper_figure_style()
%PAPER_FIGURE_STYLE Printed text and tick sizes shared by the paper's data plots.
%
%   The reference is Fig. 3: its panels are drawn with 8 pt text and printed at
%   0.87 scale, so its tick labels read about 7 pt and its tick marks about
%   2.3 pt. The other plots are included at 1:1 (\figboxnat in main.tex), so
%   they are drawn directly at these sizes.

    style.fontSize = 7;       % tick labels, axis labels, titles, legends (pt)
    style.tickPoints = 2.3;   % printed tick-mark length (pt)

    % One legend style for every plot (apply_paper_legend_style): white box
    % with a thin black frame, entries in reading order, and line samples of
    % one length. compose_fig3.py uses the same values for the Fig. 3 key.
    style.legendEdgeWidth = 0.5;     % frame line width (pt)
    style.legendTokenPoints = 18;    % line-sample length (pt)
end
