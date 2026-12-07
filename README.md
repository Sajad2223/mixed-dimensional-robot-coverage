# Mixed-Dimensional Robot Coverage

Research implementations for robot teams working across connected regions, paths and hybrid environments. The current MATLAB study models different vehicle speeds, battery use, finite charging and task demand; Python implementations preserve complementary experiments.

## Getting started

MATLAB for the main study. The Python variants have their own requirements.txt and pyproject.toml files; use a separate virtual environment for each variant.

Run from the repository root:

```sh
cd Matlab/paper_complete
matlab -batch "opts = struct('environmentPreset','paper'); results = run_paper_simulation('both',6,opts);"
```

## Project structure

`Matlab/paper_complete/` is the current MATLAB study. The nested `MixDimensionHybridSpace-main/MixDimensionHybridSpace-main/python_v2/` folder contains the selected Python implementation and tests. Original paths are preserved to avoid breaking imports.

## Configuration

Use `environmentPreset` and the options in the MATLAB study to select the environment and resources. The Python implementations have separate dependency files. Recorded maps and private datasets are supplied locally.
