# MLPractice guide

See the [README](README.md) for setup and a first project.

## Optional legacy Prediction Desk

In a second terminal run `./run_deployment.sh`, or:

```bash
streamlit run serve_model.py --server.address 127.0.0.1 --server.port 8502
```

The main workflow uses project persistence and CSV predictions. The separate legacy Prediction Desk at http://localhost:8502 can still open existing compatible model ZIPs through **Launch uploaded model**. Its single-row form uses the model's feature names, numeric types, and categorical reference values. It also accepts CSV/XLSX batches and records predictions with unique prediction IDs.

## Projects

The app opens at Dataset selection. **On the web, refreshing or closing the page clears your work**, and earlier work cannot be loaded back. After the first model is trained, **Export results** in the sidebar downloads a record of the session (see [Exported results](#exported-results)). Embedding coordinates, experiment scores, final test predictions and batch predictions can also be downloaded as CSV files. To start over, choose another dataset or refresh the page.

When the app runs on your computer with local storage (see below), projects are kept on disk. A project takes the name of its dataset. A project contains its imported dataset, split/evaluation plan, missing-value rules, graph drafts, generated sklearn pipelines, fitted previews, EDA results, model searches, and final model. Meaningful actions save new workflow snapshots automatically; **Save workflow now** creates a manual snapshot. A green ✓ confirms the save and an amber ↻ indicates changes since the last manual save. Sidebar times use EST (UTC−05:00) year-round. Switching screens saves edited settings as drafts. Apply a pipeline or create a study explicitly to use those changes. Final-test consent resets when you leave that screen.

For persistent single-user storage, launch with `./run_local.sh` or set `ML_LAB_PROJECTS_DIR` to a private directory. The launcher defaults to `projects/` beside `app.py`, excluded from Git. Direct Streamlit launches default to temporary storage. Dataset selection then lists **Saved local projects**, with each project's full folder path.

```text
projects/
  <project-id>/
    project.json                         # name, timestamps, latest workflow, test locks
    datasets/<content-hash>.parquet       # original and derived tables; identical tables reused
    workflows/<timestamp>_<id>/
      snapshot.json                      # object inventory and versions
      state.json                         # workflow definitions and references
      objects/*.skops                    # generated pipelines and fitted estimators
```

In local storage mode, expand **Saved local projects** in Dataset selection and use **Saved workflow** to select a prior snapshot. Reopening a study whose final test was already revealed restores its committed final workflow rather than reopening model selection. Each new study is tracked separately. **Delete selected project** permanently removes its folder, including datasets, workflow snapshots, models, and activity log. There is no Trash or restore step.

Datasets are stored as Parquet; definitions and metadata use JSON; estimators use checked skops serialization. Project loading checks the sklearn version and supported estimator types. Keep the `ml_lab` package and matching requirements with saved projects. Copy an entire project directory, including `datasets/`, when backing it up.

## Modeling workflow

1. **Dataset selection:** choose the built-in e-retailer dataset from Lecture 3, upload CSV/XLSX, or keep the current dataset. The question mark next to the built-in dataset shows its columns and source. Other files in `data/` can be uploaded manually.
2. **Split & evaluation:** choose the target/task, validation-set evaluation or cross-validation, and random or sequential splitting. Reserve an untouched final test in both modes. Random splits can optionally keep entity groups separate.
3. **Explore:** summary statistics, single-variable distributions, target-colored pairs, class-separation suggestions, and PCA/t-SNE/UMAP embeddings. All views use training rows only.
4. **Preprocessing:** set a type, missing-value rule and processing steps for each predictor. Apply the pipeline before training.
5. **Train & compare:** Baseline lists all benchmarks for the task, checked by default. Inspect Baseline to compare their scores. Its best result enters the leaderboard. Other models have their own tuning and search controls. Give each experiment its own label; a label that is already used is not accepted. Below the leaderboard, **Compare experiments** shows one row per model, with training and validation scores for each experiment. Choose which experiments and which performance measure to show (by default all experiments and MAE, or balanced accuracy for classification). The leaderboard leaves out the hyperparameter settings; **Model inspection** and the exported Candidates sheet have them.
6. **Model inspection** lets you select a trained experiment, examine its errors, rank features by estimated mean absolute SHAP value and plot partial dependence. Validation studies use validation rows. For cross-validation, the fold scores measure held-out performance and the plots describe the candidate fitted on all development rows.
7. **Final test:** commit one model, refit it on all development rows, and evaluate once on the reserved test. This freezes the study. Compare the original training and validation scores (or the cross-validation mean) with the refitted model and a reference baseline on the test set. For non-baseline models, the app recalculates SHAP importance and partial dependence on the scored test rows using the refitted model. SHAP uses development rows as its reference. Changing the displayed feature or class leaves the frozen model and scores unchanged.
8. **Predict:** enter a single observation, load a raw row for editing, or upload a batch for CSV predictions.

The sidebar shows completed screens and the next available step. **Use dataset & configure evaluation** reveals Split & evaluation. **Create study** reveals Explore. Use **Continue to preprocessing** to complete exploration, then apply or generate a pipeline to unlock training. Training unlocks Model inspection. Reviewing a model unlocks Final test. Final evaluation unlocks Predict, the last screen. A loaded project opens at the first unfinished step.

Workflow navigation shows ✓ for completed steps and ↻ for a draft or a completed step that needs review after an upstream change. Undoing a draft restores prior checkmarks. Applying a change leaves affected steps marked until you complete them again. Progress is stored with each workflow.

Selecting a changed dataset saves the prior workflow, clears the active study and its downstream objects, and restarts progress after Dataset selection. Resplitting also resets downstream progress. Changing missing-value rules preserves valid partition membership but invalidates exploration and subsequent progress. Pipeline edits invalidate subsequent completion without deleting earlier experiment records.

## Build a pipeline by feature

Predictors start checked. Uncheck a name to exclude that input. The target is checked and locked as the outcome, and is excluded from predictors. Hover over **Histogram** for a training-only distribution. Missing counts appear separately for training, validation and test rows. Cross-validation uses folds of the training set instead of a separate validation set.

The score beside **Histogram** uses complete training pairs before imputation. Hover for the sample size and encoding. Pearson’s r shows signed correlation for numbers, dates and binary values, including a two-class target. A dash appears for nominal categories, multiclass outcomes and columns without enough variation. Applied custom formulas show scores after processing.

- **Exclude column** removes the whole input from the model and prediction template. **Exclude row** skips rows missing the selected input in each split and in new batches, without moving observations between splits. Exclusions are checked before imputation, including undefined custom formulas. Compare models on equivalent samples. Batch drift still describes the whole uploaded file.
- **Date** accepts dates such as `2024-12-31`. Invalid values count as missing. Year, month, day of week (Monday = 1) and day of month each start **Ignored**. **Numerical** produces one calendar number. **Binary** produces 0/1 digits starting at the least significant bit, using 14, 4, 3 and 5 bits respectively. For example, month 5 produces 1, 0, 1, 0. A fully ignored date is omitted from the model and template.
- For numbers, fill gaps with a median, mean, most frequent value or zero, or leave them missing. Select transformations and scalers in the order you want them applied. For example, choose **Signed log** then **Standard** to compress extremes before standardizing.
- **Binary** converts two distinct nonmissing training values to one 0/1 column. Choose which value becomes 1. The other becomes 0. Formulas use these numbers, and future uploads must use the original labels. Unexpected labels raise an error.
- For categories, keep gaps, fill with the most frequent value or use a missing label. One-hot encoding is the default. Ordinal encoding assigns numeric codes in sorted order.
- Under **Custom features**, increase the count, name each new column and enter a formula. A formula uses the filled numeric inputs in their original units, before transformations and scaling. It can also use earlier formulas before their transformations. Undefined results become missing, so each formula has its own missing-value rule.

For example, with the simulated shipment data, enter `\frac{[weight_kg]}{[pallets]}` for weight per pallet. Use brackets for names containing spaces. Supported syntax includes `+`, `-`, `*`, `/`, `^`, parentheses, `\times`, `\cdot`, `\frac{a}{b}`, `\sqrt{x}`, `log` (natural), `ln`, `log1p`, `exp`, `abs`, `sin` and `cos`. Only numeric inputs and arithmetic are allowed.

**Apply pipeline** checks the settings and previews transformed training rows. Models learn missing-value replacements, encodings and scales separately in every training fold. Prediction files need only the selected raw predictors. The fitted pipeline recreates the custom features.

### Lagged features

This section appears only for a **Sequential** row split. Choose the time column first in **Sort columns** and use increasing order for chronological splits.

Choose a date or numeric period under **Temporal feature** and select one or more identifiers under **Match observations by**. For example, select SKU and store if the same SKU appears at multiple stores. Leave the matching list empty only when there is one row per period. Each combination of time and IDs must be complete and unique after row exclusions. Duplicate combinations block application.

Check a source such as `price` and set **Periods back** to 2 to add both `price_lag_1` and `price_lag_2`. Any depth includes every lag from 1 through that depth. **Exclude row** is the default for missing lag values. A row with any missing required lag is excluded from fitting or scoring, but its source values still supply history for later rows. Choose another missing-value rule to retain early rows. Uncheck its main feature box to omit its current value from the model. The temporal and ID fields can also be used solely for matching. Keep these fields and the lag source in prediction uploads. Targets cannot serve as lag sources.

**Apply pipeline** shows a chronological training preview, matched periods and match counts. Periods are distinct sorted times from the available history and current batch. If February exists for other products but SKU A has no February row, SKU A’s March one-period lag is missing. A calendar month absent from the entire history does not add a period. Leading rows without earlier periods also have missing lags. The preview shows values before applying the selected missing-value rule.

Each fit stores time, IDs and source values from its fitting rows. During prediction, a submitted row with the same time and IDs replaces its history entry for that batch. Separate batches do not update saved history.

For forecasting, select **Sequential** in Split & evaluation and order by time first. The lag operation itself preserves partition membership and restores input row order. Avoid random splits for evaluating future periods.

## Older projects

Preprocessing opens directly in the feature editor. If a project used Quick settings or Graph builder, its applied pipeline remains active until you apply a replacement. Earlier experiments retain their original configurations.

## Evaluation and hyperparameter tuning

**Sequential order** lets you pick one or more sort columns in priority order. Use the arrows to reorder them and choose increasing (default) or decreasing separately for each column. For example, sort by date first and then by SKU within each date. Use four-digit years in dates, preferably YYYY-MM-DD. Missing values sort last and exact ties keep their original order. Leave the list empty to keep uploaded order. Splits are row-based, so equal dates can span partitions.

**Validation set:** defaults to 60% training, 20% validation, and 20% final test. Every candidate is fitted only on training rows and scored on the fixed validation partition. The selected candidate is refitted on training plus validation only when committing to the final test.

**Cross-validation** reserves 20% for final testing by default. Sequential splitting takes the final test from the end of the selected order. Random splitting samples the test rows randomly. Both shuffle the remaining rows into 3, 5 or 10 folds and allow 1–3 repeats. Classification folds are stratified. For time-ordered validation, select **Sequential** and **Validation set**. Shuffled folds can train on later rows than those they score.

Model cards cover baseline, Ridge/logistic regression, decision trees, random forests, gradient boosting, nearest neighbors, support vector machines, and multilayer perceptrons (MLP). Each predictive model exposes 3–5 common hyperparameters; the baseline has one meaningful strategy setting. Newly selected cards expose all their suggested parameters. Grid inputs start with singleton lists containing this app’s actual estimator defaults. Edit `[100]` to `[50, 100, 200]` to try three values. Unselected parameters retain their fixed defaults.

Choose the search method first. **Grid search** evaluates the Cartesian product of explicit JSON value lists. **Randomized search** defaults to suggested numeric intervals or categorical choices. Numeric fields use `[minimum, maximum]` with a labeled sampler: integer (both endpoints included), uniform (continuous), or log-uniform (positive, sampled across orders of magnitude). **Values** samples only listed choices, including `null` for an unlimited depth. A single-value list fixes a parameter. Network layer layouts use nested lists such as `[[50], [100, 50]]`. Switching search methods keeps separate input fields so grid lists are not silently interpreted as intervals.

Random searches are reproducible using the study seed. With no parameters selected, one fixed configuration is evaluated. Limits remain 200 candidates and 1,000 evaluation fits per model search, and 30 completed searches per study. Scaling often helps SVMs, MLPs and nearest neighbors; it remains an explicit pipeline choice. MLP convergence warnings appear with the run so users can adjust scaling or iteration limits. SVM classification uses decision scores for binary ROC AUC and does not report probabilities or log loss.

The objective is MAE for regression (lower is better) and balanced accuracy for classification (higher is better). Results include all candidate scores, the selected values, and fold variability where applicable. Training diagnostics are explicitly labeled in-sample in CV mode. Hyperparameter searches never access the final test. Classification uses the estimator's standard prediction rule; no threshold tuning is performed.

## Inspecting a model

Select an experiment in **6 · Model inspection**. The screen uses the pipeline and fitted model from that run, even if you have changed your pipeline since training. The final test stays sealed. Point at a dot in an error chart to see which row it is: the app shows the columns whose names end in an identifier (`sku`, `id`) or a time word (`week`, `date`), even if the model doesn't use them. If there are none, it shows the row ID.

- For regression, compare predictions with actual outcomes. A positive residual means the model underpredicted. Use the residual histogram to spot large errors and the scatter plots to look for patterns.
- For classification, inspect the confusion matrix. Binary tasks also show ROC and precision–recall curves. Choose a class for the feature explanations. These explain predicted probability when available and the decision score otherwise.
- **SHAP feature importance** appears automatically when you inspect a non-baseline model. It ranks features by their average absolute contribution and updates when you change the class to explain. Permutation SHAP samples up to 24 observations and uses up to 12 training rows as a reference. The bars show magnitude. A high rank alone cannot tell you whether a feature raises or lowers a prediction.
- **Feature to vary** plots partial dependence over up to 200 rows. The model predicts each row at the same chosen feature value, then the plot shows the average. Correlated features can create unrealistic combinations. Interpret these patterns as model behavior, without assuming causation.

Lagged models use prepared inputs for both explanations to preserve time and ID matches. Baselines ignore the input fields, so the screen shows benchmark scores and diagnostics and skips feature explanations.

## Teaching datasets

- `data/eretailer_sales.csv`: weekly e-retailer sales used in Lecture 3 (4,400 rows), available directly in **Dataset selection**. See the [source and reference](data/README.md#e-retailer-sales-lecture-3).
- `data/regression_shipments.csv`: required shipping-cost regression dataset (900 rows).
- `data/classification_shipments.csv`: required late-delivery classification dataset (900 rows from the same simulation).
- `data/teaching_shipments.csv`: combined historical source, seed 2026.
- `data/new_shipments.csv` / `shifted_shipments.csv`: 250-row batch examples.
- `data/data_dictionary.csv`: field availability and meaning.
- `ml_lab/demo.py`: transparent, reproducible generator. This is simulated data, not empirical evidence about actual carriers. The shifted batch is an illustration of changing inputs, not a calibrated drift benchmark.

Predictor defaults follow imported column types and exclude only the chosen target. No domain-specific column names are selected or excluded automatically. Review the pipeline and remove identifiers, other outcomes, and measurements unavailable at prediction time. You may change numeric/categorical roles before training. Training-only EDA and fitted preprocessing prevent procedural leakage; domain judgment remains necessary.

## Custom missing-value markers

In **Explore → Summary statistics → Data quality → Custom missing-value markers**, select **All columns** or an individual column. Enter one marker per line (for example `-999`, `unknown`, and `?`), review matching-cell counts from training rows, and click **Apply missing-value markers**. Global and column-specific rules are additive. Text comparisons are case-sensitive and trim surrounding whitespace. Numeric columns also match equivalent numeric representations.

Rules update statistics, plots, embeddings, and training data. They are saved with model preprocessing and used for future predictions and drift monitoring. Numeric imputers and category imputers still learn their replacement values inside training folds. Clear the marker field and apply to remove rules for that scope. Removing rules restores values from the original imported study; it cannot recover values already parsed as missing during CSV/Excel import.

Changes clear existing experiments, loaded models, batch results, and cached EDA views. Row assignments remain in their original training/validation/test partitions. Rows with newly missing targets are removed without reshuffling; changes are rejected if too few labeled rows or incomplete class coverage remain. Rules cannot change after the final test has been revealed.

## EDA feature pairs and embeddings

Explore has four tabs: **Summary statistics** (descriptive statistics, data quality, and a training-row preview), **Single variables** (histograms, box plots, and category counts), **Pairs of variables** (a plot of any two variables, suggested pairs, and correlations), and **Dimensionality reduction** (PCA, t-SNE, and UMAP).

Under **Explore → Pairs of variables**, choose any two variables, including the target. The plot follows their types:

- **One categorical, one numerical:** a bar plot with the average of the numerical variable in each category. Point at a bar to see the average and the number of rows. Numbers, dates and true/false categories keep their natural order; other categories are sorted from the highest average to the lowest.
- **Two numerical:** a scatter plot. Color shows the target, unless the target is on one of the axes.
- **Two categorical:** a table of colored cells with the percentage of each Y category within each X category.

Text, dates, true/false and 0/1 columns are categorical, and so is the target in classification. For whole-number columns with up to 100 distinct values, such as a product ID, check **Treat as categories** to get one bar per value.

For classification, **Suggest feature pairs** ranks eligible pairs using class-balanced separation between class centers relative to within-class spread, after standardizing the coordinates. Inspect any of the top five pairs. The score is an exploratory heuristic, not validation accuracy, and may miss nonlinear separation. Missing/nonfinite rows are omitted per pair, with row counts shown.

Under **Explore → Dimensionality reduction**, select numeric predictors and one of three methods:

- **PCA:** full or randomized solver, optional whitening, and explained variance on both axes.
- **t-SNE:** perplexity, learning rate (including automatic), iterations, early exaggeration, initialization, and distance metric.
- **UMAP:** neighbors, minimum distance, spread, distance metric, epochs (including automatic), and learning rate.

All methods produce two coordinates. **Color by** sets the color of the points: the target by default, or any other column. Changing it does not move the points or require a new computation. Numbers and long lists of dates use a continuous scale. Categories get one color each, up to 12; beyond that, the 11 most frequent keep their own color and the others are gray. For number codes with up to 12 values, such as a vendor ID, check **Treat as categories**.

 Select standardization, random seed, and maximum plotted rows (default 1,000, capped at 2,000). Larger training partitions use a reproducible random sample without consulting target labels. Empty/constant selected predictors are omitted; missing and nonfinite feature values are filled with sample medians. Preprocessing and embeddings are fitted only on the displayed training sample. The target cannot be an embedding input, and no validation/test rows are used.

Click **Compute embedding** to apply settings. Results persist when switching methods; each new study clears them. Download coordinates with the target and study row IDs. These views do not add transformations to the modeling pipeline. Nonlinear axes have no original units, and apparent clusters or distances can change with settings. Visual separation is not evidence of predictive accuracy on new data.

UMAP requires the `umap-learn` dependency in `requirements.txt`. Its first run can take longer while numerical routines compile. Parameter reference: [UMAP documentation](https://umap-learn.readthedocs.io/en/latest/parameters.html).

## Evaluation and reproducibility

The default seed is 42. Selection metrics are MAE for regression and balanced accuracy for classification. Fold SD is descriptive variability, not a confidence interval. Classification uses the estimator's default prediction rule; there is no threshold optimizer.

When enabled, imputation, clipping thresholds, scaling and categorical encoding are learned only from the fitting rows of each evaluation split. After selecting a model, all fitted steps are retrained on development data (training + validation), with test excluded. Resetting a study does not restore the scientific independence of a test previously examined. Exported split IDs refer to zero-based row positions after missing labels are removed. New studies retain duplicate rows.

Model bundles contain a skops pipeline and JSON metadata, including input schema, software versions, configuration, metrics and a development-data monitoring reference. The loader checks the format, size, sklearn version and supported custom types. Keep the matching environment and `ml_lab` code with the bundle. Load only bundles whose provenance you know; format checks are not an authentication mechanism. Models, category vocabularies and reference statistics can contain information about training data.

With local storage, applied workflows can be resumed after a refresh or restart. The separate Prediction Desk keeps its deployment log in session memory; download that log before closing. If hosted remotely, project storage and processing occur on the server, so use a persistent storage volume for projects. Input limits are 20 MB, 10,000 rows, 60 columns and 2–20 classification classes. XLSX uses the first sheet. Explicit numeric conversion treats invalid/nonfinite inputs as missing; passthrough pipelines do not automatically convert values. Empty targets are removed. No automatic outlier deletion, row joins or arbitrary user Python expressions are supported.

Monitoring flags are simple teaching heuristics: numeric mean shift > 0.5 reference SD, category total variation > 0.2, or missingness increase > 10 percentage points; a constant numeric reference flags any meaningful mean change. They are not statistical significance tests and do not establish concept drift or worse accuracy.

## Batch inference outside Streamlit

```bash
python predict.py --model ml_lab_model.zip --input new_rows.csv --output predictions.csv --monitor monitoring.csv
```

The same pipeline checks and transforms raw columns. Extra columns are ignored by the model and retained in output. Missing required columns produce an error; missing cell values use fitted imputers only if the workflow explicitly includes imputation. The CLI writes the requested outputs without changing the model.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover holdout exclusion, fold-local preprocessing, group separation, all model families for both tasks, export/reload prediction equality, edge inputs, Streamlit workflow/locking, and the deployment interface with delayed outcomes.

Implementation references: [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html), [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), [model persistence](https://scikit-learn.org/stable/model_persistence.html), and [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest).

### Predict one observation or a batch

In **8 · Predict**, open **Single observation**, where you can expand **Browse raw observations** to look at the data. Choose the original row number, starting at 1 after the header, and select **Load observation**. A table shows the values of the row. Change any of them under **Value to use**, and click **Predict observation** to see the prediction, the actual value recorded for that row, and the charts. Point at a dashed line to see the value that it marks. If you change a value later, the results disappear until you predict again. Lagged features use the earlier periods in the dataset, including validation and test rows, as in the final test. The target is excluded. The model handles derived features, imputation, encoding and scaling. Classification shows probabilities when supported.

The charts show the rows that the final model learned from: training and validation, without the test rows and without rows that the pipeline excludes. Numeric and date histograms compare the current value with these rows. The gold line marks the value, clipped to the nearest edge for outliers. The percentage counts known values at or below the input. Category and binary charts highlight the selected category and show its share of the rows. The lower panel shows the average observed target and average frozen-model prediction for the same rows in each bin or category. These are in-sample group averages. Unlike partial dependence, groups can also differ in other features. For classification, select a class to compare its observed share with its mean predicted probability or predicted share.

The target distribution marks the prediction with a dashed line and shows its percentile or class frequency. Changing the inputs hides the previous prediction until those values are scored.

Every chart has its own **Filter**. Choose one or more columns, including columns that the model does not use, and then the values to show. Text and columns with few distinct values use a menu, and other numbers and dates use a range. For example, choose `sku` and 30 to see the prices of one product. The line below the button shows the condition, the number of rows left, and the lowest and highest value of a numeric or date feature. The bars, averages and percentages then describe only these rows. Filters stay when you change the inputs, and they never change the prediction.

**Batch prediction** accepts raw CSV or XLSX files. Download the input template if needed. Monitoring code remains available in `ml_lab/monitoring.py` for future use.

### Project activity log

MLPractice records saved workflow actions in the background. Dataset selection, split setup, applied preprocessing, graph changes, training, final evaluation, and batch predictions are recorded. Unapplied widget edits are not recorded as completed actions. With local storage, read `projects/<project-id>/activity.log`. This UTF-8 file is updated with successful saves and retained when the project is reopened or an older snapshot is selected. Permanently deleting a project also deletes its activity log. Existing projects recover history from their saved snapshot descriptions.

### Fully connected neural networks

Enable **Neural network (MLP)** under Train & compare. Set the number of hidden layers (1–8), units in each layer (1–512), shared hidden-layer activation (ReLU, tanh, sigmoid, or linear), and initial learning rate. These settings are applied directly using Adam optimization for regression or classification. Regularization and iteration limits remain available for tuning. To search alternative architectures, activations, or learning rates, enable **Tune architecture, activation, or learning rate** and select the corresponding parameters. Search candidates override those direct settings only for the parameters explicitly selected. Network controls persist with the project’s training settings.

### Exported results

**Export results** creates `mlpractice-results-<session ID>.xlsx`. The first sheet, Session, has the app name, session ID, the time the session started, the time of the export (both in US Eastern Time) and the dataset. The other sheets appear as work becomes available: overview, partitions, transformations, pipeline settings, training statistics, evaluation, models, hyperparameters, search candidates (every hyperparameter combination tried, with its scores), fold scores, final test, last single prediction, activity and plots.

The session ID is random. It is created when the page opens and stays the same in every export until the page is refreshed or closed. It contains no personal information.

Creating a new study or changing the dataset clears the current experiments, so export them first. Plot images need Chrome or Chromium on the server. Streamlit Community Cloud installs Chromium from `packages.txt`. If the images are unavailable, the Overview sheet says so.
