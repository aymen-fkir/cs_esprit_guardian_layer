# Research topics

This lists the research topics in the order of the live pipeline, so you can see where each stage was researched. The folders are not numbered; the numbers here are the pipeline order.

| # | Topic | Notebook | Results | Question |
|---|---|---|---|---|
| 1 | datasets | [datasets.ipynb](datasets/datasets.ipynb) | | Which data do the models train and test on, and how are faults injected? |
| 2 | cleaning | [cleaning.ipynb](cleaning/cleaning.ipynb) | [results.md](cleaning/results.md) | Does cleaning noise from each series before the features help? Its experiments train the short- and long-window models (steps 5 and 6) to score each filter. |
| 3 | decoupling | [decoupling.ipynb](decoupling/decoupling.ipynb) | [results.md](decoupling/results.md) | Which frequency decoupling method generalizes across sensor types? |
| 4 | general_model | [general_model.ipynb](general_model/general_model.ipynb), [baseline_training.ipynb](general_model/baseline_training.ipynb) | [results.md](general_model/results.md) | Which model family fits all sensor types? `baseline_training.ipynb` is the frozen reference model and is never run. |
| 5 | short_window | [short_window.ipynb](short_window/short_window.ipynb) | [results.md](short_window/results.md) | Can a model catch anomalies inside one 20 s window? |
| 6 | long_window | [long_window.ipynb](long_window/long_window.ipynb) | [results.md](long_window/results.md) | Can a model catch drift and stuck values that build up over 24 h? |
| 7 | optimization | [optimization.ipynb](optimization/optimization.ipynb) | [results.md](optimization/results.md) | Which changes (threshold, type column, fusion, scaling) improve the model? |
| 8 | evaluation | [evaluation.ipynb](evaluation/evaluation.ipynb) | [results.md](evaluation/results.md) | Does the baseline model work on the project's own sensors, and how long does a window take? |

Not a pipeline stage: [recheck.ipynb](cleaning/recheck.ipynb) re-checks earlier results after cleaning was added (#128).

The code behind the notebooks is in [shared/](shared/). Settings changed in memory in a notebook do not reach the worker processes, which read `config/research.yaml`. To change a setting, edit that file.

Free RAM is read from the host, so inside a container or a job with a memory limit, set `parallel.workers` in `config/research.yaml`.
