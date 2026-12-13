# Local release preparation

This layout follows the simple research-repository organization used by
[PathAgent](https://github.com/G14nTDo4/PathAgent): assets, data preparation,
processing, models, inference, and evaluation.

The CAPE package keeps its original `lung_wsi_agent_v2` import name so that
saved configurations and existing Python imports remain usable. Public
entry points and documentation use CAPE. No PathAgent source or license was
copied, and the inference algorithms were not replaced.

Changes include public path/endpoint defaults, dependency groups, standalone
close-VQA evaluation, and correct inheritance of YAML options in `ask`.
Old experiment configurations and working files are retained locally under
`.local_archive/`; that directory is excluded from Git and release bundles.

Before making a public repository, the authors still need to choose a code
license and supply the final paper/authors/citation details. The method
illustration supplied by the project contains embedded histology thumbnails;
confirm its publication rights. No data or checkpoint redistribution rights
are inferred from the directory layout. The old Git history retains old file
versions, so a public release should use a reviewed snapshot or reviewed
history rather than uploading the existing `.git` folder.
