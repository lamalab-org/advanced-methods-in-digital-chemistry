import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path

    import joblib
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.dummy import DummyRegressor
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.metrics import check_scoring, max_error, mean_absolute_error, mean_squared_error
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    from sklearn.utils import Bunch, check_random_state

    RANDOM_SEED = 4242424242
    np.random.seed(RANDOM_SEED)
    # Run every search without pressing its button: marimo export ... -- --run-all
    RUN_ALL = "run-all" in mo.cli_args()
    return (
        Bunch,
        DummyRegressor,
        GridSearchCV,
        KernelRidge,
        MinMaxScaler,
        Path,
        Pipeline,
        RANDOM_SEED,
        RUN_ALL,
        RandomizedSearchCV,
        StandardScaler,
        VarianceThreshold,
        check_random_state,
        check_scoring,
        json,
        mean_absolute_error,
        mo,
        np,
        pd,
        plt,
        train_test_split,
    )


@app.cell
def _(mo, np, pd, plt):
    def wait_for(missing, message):
        """Pause this cell, and the cells that use its results, until an exercise is complete."""
        mo.stop(missing, mo.callout(mo.md(message), kind="warn"))


    def parity_plot(res_train, res_test, title):
        """Parity plots, error histograms, and errors against the true value."""
        fig, axes = plt.subplots(3, 2, figsize=(10, 10), gridspec_kw={"height_ratios": [3, 1.4, 1.4]})
        for col, (name, res) in enumerate([("Training set", res_train), ("Test set", res_test)]):
            y_true, y_pred = np.asarray(res["y true"], float), np.asarray(res["y pred"], float)
            error = y_true - y_pred
            lim = [min(0, y_pred.min()), max(y_true.max(), y_pred.max()) * 1.05]
            axes[0, col].hexbin(y_true, y_pred, gridsize=40, mincnt=1, bins="log", cmap="viridis")
            axes[0, col].plot(lim, lim, "k--", lw=1)
            axes[0, col].set(xlim=lim, ylim=lim, xlabel="GCMC uptake / mmol g⁻¹",
                             ylabel="Predicted uptake / mmol g⁻¹",
                             title=f"{name}: MAE {np.mean(np.abs(error)):.2f} mmol g⁻¹")
            axes[1, col].hist(error, bins=60, color="#3F7E88")
            axes[1, col].set(xlabel="Error (true − predicted) / mmol g⁻¹", ylabel="Count")
            axes[2, col].scatter(y_true, error, s=3, alpha=0.3, color="#A43830")
            axes[2, col].axhline(0, color="k", lw=0.8)
            axes[2, col].set(xlabel="GCMC uptake / mmol g⁻¹", ylabel="Error / mmol g⁻¹")
        fig.suptitle(title)
        fig.tight_layout()
        plt.close(fig)
        return fig


    def metrics_table(**results):
        """results: name=(train_metrics, test_metrics) -> one comparison table."""
        rows = {}
        for name, (train, test) in results.items():
            rows[name] = {**{f"train {k}": v for k, v in train.items()},
                          **{f"test {k}": v for k, v in test.items()}}
        return pd.DataFrame(rows).T.round(3)

    return metrics_table, parity_plot, wait_for


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # ML for gas adsorption: CO₂ uptake in metal–organic frameworks

    In this exercise we will build a model that can predict the CO₂ uptake of metal–organic
    frameworks (MOFs), crystalline materials consisting of inorganic metal nodes linked by
    organic linkers.

    There are two main **learning goals**:

    1. Understand the typical workflow for machine learning in materials science. We will cover
       exploratory data analysis (EDA) and supervised learning with kernel ridge regression (KRR).
    2. Get familiar with Python packages that are useful for data analysis and visualisation.

    At the end, you will compare the predictions of your model with CO₂ uptakes computed by
    grand-canonical Monte Carlo (GCMC) simulations, using parity plots and error histograms
    for the training set and the test set.

    This exercise requires basic Python. You will be asked to complete code wherever you see
    **`# fillme`**. Until an exercise is complete, the cells that depend on it pause and tell
    you which exercise is missing. The [scikit-learn user guide](https://scikit-learn.org/stable/user_guide.html)
    is a good reference. In a pandas dataframe `df`, select a column by name with `df[columnname]`.

    Adapted from Kevin Jablonka's [MolSim practical](https://github.com/kjappelbaum/ml_molsim)
    (MIT licence), with the same data, descriptors, and exercises.
    """)
    return


@app.cell
def _(Path, json, mo):
    NOTEBOOK_DIR = Path(mo.notebook_location())
    DATA_DIR = NOTEBOOK_DIR.parent / "data" / "mof-molsim"
    ASSETS = NOTEBOOK_DIR / "assets" / "molsim"
    if not (DATA_DIR / "mofs.csv").exists():
        raise FileNotFoundError("Extract the complete course folder, including data/mof-molsim/.")
    provenance = json.loads((DATA_DIR / "provenance.json").read_text())
    mo.image(src=str(ASSETS / "mof_building_principle.png"), width=560)
    return ASSETS, DATA_DIR, NOTEBOOK_DIR, provenance


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Short question.** We declared a global variable to fix the random seed (`RANDOM_SEED`).
    Why did we do this?

    ## 1. Import the data
    """)
    return


@app.cell
def _(DATA_DIR, pd):
    df = pd.read_csv(DATA_DIR / "mofs.csv")
    df.head()
    return (df,)


@app.cell
def _(df):
    df.info()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Short questions.**

    - How many materials are in the dataset?
    - Which datatypes do we deal with?

    Below, we define global variables (hence upper case) for the *names* of our feature and
    target columns. `FEATURES` is a list of column names of our dataframe.
    """)
    return


@app.cell
def _(provenance):
    geometric_descriptors = provenance["feature_groups"]["geometric_descriptors"]
    summed_functionalgroup_descriptors = provenance["feature_groups"]["summed_functionalgroup_descriptors"]
    summed_linker_descriptors = provenance["feature_groups"]["summed_linker_descriptors"]
    summed_metalcenter_descriptors = provenance["feature_groups"]["summed_metalcenter_descriptors"]

    TARGET = "pure_uptake_CO2_298.00_1600000"
    FEATURES = (
        geometric_descriptors
        + summed_functionalgroup_descriptors
        + summed_linker_descriptors
        + summed_metalcenter_descriptors
    )
    print(f"{len(FEATURES)} features; target: {TARGET}")
    return FEATURES, TARGET


@app.cell
def _(ASSETS, mo):
    mo.vstack([
        mo.md(r"""
    As descriptors we use geometric properties such as density and pore volume, and
    [revised autocorrelation functions](https://pubs.acs.org/doi/abs/10.1021/acs.jpca.7b08750) (RACs),
    which were developed for inorganic compounds and
    [adapted for MOFs](https://www.nature.com/articles/s41467-020-17755-8).

    Pore-geometry descriptors (in `geometric_descriptors`) include $D_i$ (the largest included sphere),
    $D_f$ (the largest free sphere), and $D_{if}$ (the largest included sphere along the free path):
    three ways of characterising pore size. Also included are the surface area (SA) and the
    probe-occupiable pore volume (POV). See [Ongari et al.](https://pubs.acs.org/doi/abs/10.1021/acs.langmuir.7b01682)
    for details.
    """),
        mo.image(src=str(ASSETS / "spheres.png"), width=420),
        mo.md(r"""
    RACs (the lists starting with `summed_`) operate on the structure graph. They encode the metal
    centre, the linkers, and the functional groups as differences or products of atomic properties
    that are relevant for inorganic chemistry: electronegativity ($\chi$), connectivity ($T$),
    identity ($I$), covalent radius ($S$), and nuclear charge ($Z$). The number in each descriptor
    name is the coordination shell (bond distance) that was used.
    """),
        mo.image(src=str(ASSETS / "racs.png"), width=640),
        mo.md("""
    The target is the high-pressure CO₂ uptake: the amount of CO₂ (mmol) the MOF loads per gram
    at 298 K and 16 bar, computed with GCMC simulations.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Split the data

    Next, we split our data into a training set and a test set. To prevent *any* information
    from the test set leaking into our model, we split *before* analysing or transforming the
    data. For more details on why this matters, see
    [chapter 7.10.2 of *Elements of Statistical Learning*](https://hastie.su.domains/ElemStatLearn/).

    In this notebook we report the test error after each step so that you can follow your
    progress, as in the original practical. **Choose** settings with cross-validation (section 7),
    not with these test numbers: once test scores guide your choices, the test set no longer
    gives an independent assessment.

    ### 2.1 Split with stratification

    [Stratification](https://en.wikipedia.org/wiki/Stratified_sampling) ensures that the class
    distributions (the ratio of "good" to "bad" materials) are the same in the training and the
    test set.

    **Short question.** Why is this important? What could happen if we did not do this?

    For stratification, we need to define what makes a "good" or a "bad" material. We use
    15 mmol CO₂/g as the threshold and thereby binarise our continuous target.

    **Exercise 2.1.** Create `target_binary`: `1` for a high-performing material (uptake above
    `THRESHOLD`), `0` otherwise.
    """)
    return


@app.cell
def _():
    THRESHOLD = 15  # in units of mmol CO2/g
    # EXERCISE 2.1
    target_binary = None  # fillme: 1 if the uptake is above THRESHOLD, else 0
    return THRESHOLD, target_binary


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <details><summary>Hint</summary>

    Compare the column with the threshold: `df[TARGET] > THRESHOLD` gives `True`/`False`
    for every row; `.astype(int)` turns this into `1`/`0`. A list comprehension or
    [`pd.cut`](https://pandas.pydata.org/docs/reference/api/pandas.cut.html) also work.
    </details>

    **Exercise 2.2.** Choose sizes for the training and the test set, then run the split. What do
    you consider when making this decision? Think about very small and very large datasets, about
    having only one test point, and about having more test points than training points.

    *Practical limit:* kernel ridge regression stores an $n\times n$ kernel matrix for $n$
    training rows, and the cost of fitting grows roughly with $n^3$. On a laptop, use **at most
    about 5,000 training rows** (integers such as `4000` are allowed as sizes). The remaining
    rows simply stay unused.

    **Short questions.** Why do we need to split into a training and a test set? Would we use
    the test set to tune the hyperparameters of our model?
    """)
    return


@app.cell
def _():
    # EXERCISE 2.2
    TRAIN_SIZE = None  # fillme
    TEST_SIZE = None  # fillme
    return TEST_SIZE, TRAIN_SIZE


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <details><summary>Hint</summary>

    Sizes can be integers (numbers of rows) or fractions such as `0.2`. You trade a pessimistic
    bias from little training data against variance from little test data. A typical split
    might be 70/30, but for huge datasets the test set can be smaller, and for small datasets the
    training set may become too small.
    </details>
    """)
    return


@app.cell
def _(
    RANDOM_SEED,
    TEST_SIZE,
    THRESHOLD,
    TRAIN_SIZE,
    df,
    mo,
    target_binary,
    train_test_split,
    wait_for,
):
    wait_for(target_binary is None, "Complete **exercise 2.1** (`target_binary`) first.")
    wait_for(TRAIN_SIZE is None or TEST_SIZE is None, "Complete **exercise 2.2** (`TRAIN_SIZE` and `TEST_SIZE`) first.")
    df_train, df_test = train_test_split(
        df,
        train_size=TRAIN_SIZE,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=target_binary,
    )
    _warning = (
        "\n\n**Warning:** more than 6,000 training rows will make kernel ridge regression slow "
        "and memory-hungry on a laptop. Consider a smaller `TRAIN_SIZE`."
        if len(df_train) > 6000 else ""
    )
    mo.md(
        f"Training set: **{len(df_train):,}** MOFs; test set: **{len(df_test):,}** MOFs. "
        f"Fraction above {THRESHOLD} mmol/g: training {target_binary[df_train.index].mean():.3f}, "
        f"test {target_binary[df_test.index].mean():.3f}." + _warning
    )
    return df_test, df_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Exploratory data analysis (EDA)

    After we have put the test set aside, we can look more closely at the training set.

    ### 3.1 Correlations

    **Exercise 3.** Calculate the Pearson and the Spearman correlation coefficient of every
    feature with the target, **on the training set only**. What is the difference between the
    two coefficients?

    - What are the strongest correlations? Did you expect them?
    - What can be a problem when features are correlated?
    - *Optional:* do they change if you use CH₄ instead of CO₂ uptake as the target
      (`eda_target = "pure_uptake_methane_298.00_6500000"`)? Explain your observation.
    """)
    return


@app.cell
def _(TARGET):
    eda_target = TARGET  # optional: "pure_uptake_methane_298.00_6500000"
    # EXERCISE 3
    pearson = None  # fillme: Pearson correlation of each feature with eda_target (training set)
    spearman = None  # fillme: Spearman correlation of each feature with eda_target (training set)
    return eda_target, pearson, spearman


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <details><summary>Hint</summary>

    `df_train[columns].corr(method="spearman")` returns the full correlation matrix; index it with
    `[eda_target]` to keep the correlations with the target, and `.drop(eda_target)` removes the
    target's correlation with itself.
    </details>
    """)
    return


@app.cell
def _(mo, pd, pearson, spearman, wait_for):
    wait_for(pearson is None or spearman is None, "Complete **exercise 3** (`pearson` and `spearman`) first.")
    _table = pd.DataFrame({"Pearson": pearson, "Spearman": spearman})
    _order = _table["Spearman"].abs().sort_values(ascending=False).index
    mo.vstack([mo.md("Fifteen strongest Spearman correlations with the target (training set):"),
               _table.loc[_order].head(15).round(3)])
    return


@app.cell
def _(FEATURES, mo):
    feature_choice = mo.ui.dropdown(FEATURES, value="density [g/cm^3]", label="Feature to plot against the target")
    feature_choice
    return (feature_choice,)


@app.cell
def _(df_train, eda_target, feature_choice, plt):
    _fig, _ax = plt.subplots(figsize=(6.5, 4.2))
    _points = _ax.scatter(df_train[feature_choice.value], df_train[eda_target],
                          c=df_train["density [g/cm^3]"], s=5, alpha=0.6, cmap="viridis")
    _fig.colorbar(_points, label="Density / g cm⁻³")
    _ax.set(xlabel=feature_choice.value, ylabel=f"{eda_target} / mmol g⁻¹", title="Training set")
    _fig.tight_layout()
    plt.close(_fig)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Baselines

    For machine learning, it is important to have *baselines* with which we compare a model.
    Think of a classifier for a rare disease with 1% positives: a model that always predicts
    "negative" has an amazingly high accuracy. To know whether our model is better than such a
    simple prediction, we make the simple prediction first. A baseline can be a very simple model,
    a heuristic, or the current state of the art. Here we use a heuristic.

    scikit-learn's `DummyRegressor` calculates the mean or the median of the training targets
    when you call `fit(X, y)`, and always predicts that value, whatever the input. We could compute
    the mean directly, but every scikit-learn estimator has the same `fit(X, y)` and
    `predict(X)` methods, so the baseline can be swapped with any other model in a pipeline.

    **Short question.** If you call `.fit(X, y)` on a `DummyRegressor`, does it use `X`? If not,
    why is there still a place for `X`?

    **Exercise 4.1.** Create
    [`DummyRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyRegressor.html)
    instances for the `mean` and the `median` strategies and fit them on the training data.
    """)
    return


@app.cell
def _(DummyRegressor, FEATURES, TARGET, df_train):
    # EXERCISE 4.1
    dummyregressor_mean = DummyRegressor(strategy="mean")
    dummyregressor_median = None  # fillme
    dummyregressor_mean.fit(df_train[FEATURES], df_train[TARGET])
    # fillme: fit dummyregressor_median in the same way
    return dummyregressor_mean, dummyregressor_median


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Exercise 4.2.** Complete `get_regression_metrics(model, X, y_true)`. It should return a
    dictionary with the mean absolute error, the mean squared error, and the maximum error:

    $$\mathrm{MAE}=\frac1n\sum_{i=1}^{n}\lvert y_i-\hat y_i\rvert,\qquad
    \mathrm{MSE}=\frac1n\sum_{i=1}^{n}(y_i-\hat y_i)^2,$$

    where $\hat y_i$ are the predictions and $y_i$ the true values. The `predict` method takes the
    feature matrix $\mathbf X$ as input.
    """)
    return


@app.function
def get_regression_metrics(model, X, y_true):
    """
    Get a dictionary with regression metrics.

    model: scikit-learn model with a predict method
    X: feature matrix
    y_true: ground-truth labels
    """
    # EXERCISE 4.2
    y_predicted = None  # fillme: model.predict(...)
    mae = None  # fillme: mean_absolute_error(...)
    mse = None  # fillme: mean_squared_error(...)
    maximum_error = None  # fillme: max_error(...)

    return {"mae": mae, "mse": mse, "max_error": maximum_error}


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Exercise 4.3.** Calculate the metrics of both baselines on the training and the test set.
    What values do you expect? Do the actual values surprise you? What does this mean for
    reporting metrics?
    """)
    return


@app.cell
def _(
    FEATURES,
    TARGET,
    df_train,
    dummyregressor_mean,
    dummyregressor_median,
    mean_absolute_error,
    np,
    wait_for,
):
    wait_for(dummyregressor_median is None or not hasattr(dummyregressor_median, "constant_"),
             "Complete **exercise 4.1**: create and fit `dummyregressor_median`.")
    _check = get_regression_metrics(dummyregressor_mean, df_train[FEATURES], df_train[TARGET])
    wait_for(any(_value is None for _value in _check.values()), "Complete **exercise 4.2** (`get_regression_metrics`) first.")
    _reference = mean_absolute_error(df_train[TARGET], dummyregressor_mean.predict(df_train[FEATURES]))
    wait_for(not np.isclose(_check["mae"], _reference),
             "`get_regression_metrics` returns an unexpected MAE. Check that you predict with `X` and compare with `y_true`.")

    dummy_regressors = [("mean", dummyregressor_mean), ("median", dummyregressor_median)]
    dummy_regressor_results_test = {}
    dummy_regressor_results_train = {}
    for _name, _regressor in dummy_regressors:
        # EXERCISE 4.3
        dummy_regressor_results_test[_name] = None  # fillme: get_regression_metrics(...) on the test set
        dummy_regressor_results_train[_name] = None  # fillme: get_regression_metrics(...) on the training set
    return (
        dummy_regressor_results_test,
        dummy_regressor_results_train,
        dummy_regressors,
    )


@app.cell
def _(
    dummy_regressor_results_test,
    dummy_regressor_results_train,
    dummy_regressors,
    metrics_table,
    wait_for,
):
    wait_for(any(_v is None for _v in list(dummy_regressor_results_test.values()) + list(dummy_regressor_results_train.values())),
             "Complete **exercise 4.3** first.")
    metrics_table(**{f"Dummy ({_n})": (dummy_regressor_results_train[_n], dummy_regressor_results_test[_n])
                     for _n, _ in dummy_regressors})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Build an actual regression model

    Let's build a simple [kernel ridge regression](https://scikit-learn.org/stable/modules/kernel_ridge.html)
    model with the Gaussian radial basis function (`"rbf"`) kernel and train it on our **raw**
    features.

    **Short questions.**

    - Do you expect this model to perform better than the baselines?
    - What are the shapes of the kernel matrix and of the weights? Check your answer with
      `krr.dual_coef_.shape`.

    **Exercise 5.1.** Fit `krr` on the training set. **Exercise 5.2.** Calculate its metrics on the
    training and the test set. How do they compare with the baselines?
    """)
    return


@app.cell
def _(KernelRidge):
    krr = KernelRidge(kernel="rbf")
    # EXERCISE 5.1
    # fillme: krr.fit(...)
    return (krr,)


@app.cell
def _(krr, wait_for):
    wait_for(not hasattr(krr, "dual_coef_"), "Complete **exercise 5.1**: fit `krr` on the training set.")
    # EXERCISE 5.2
    krr_results_train = None  # fillme: get_regression_metrics(...)
    krr_results_test = None  # fillme: get_regression_metrics(...)
    return krr_results_test, krr_results_train


@app.cell
def _(
    dummy_regressor_results_test,
    dummy_regressor_results_train,
    krr_results_test,
    krr_results_train,
    metrics_table,
    wait_for,
):
    wait_for(krr_results_train is None or krr_results_test is None, "Complete **exercise 5.2** first.")
    metrics_table(**{"Dummy (median)": (dummy_regressor_results_train["median"], dummy_regressor_results_test["median"]),
                     "KRR, raw features": (krr_results_train, krr_results_test)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Evaluate the model performance in detail

    We have trained our first machine-learning model. Before improving it, we look at its
    performance more closely.

    **Exercise 6.** Fill the dictionaries with the true values and the predictions for the training
    and the test set. The cell below then draws parity plots (true against predicted values),
    histograms of the errors, and the errors as a function of the true value.

    - Suppose we want to pre-screen a library of millions of porous materials to find those with
      the most promising uptake. Could you tolerate the errors of this model?
    - How would the parity plot of a baseline look?
    """)
    return


@app.cell
def _(krr, wait_for):
    wait_for(not hasattr(krr, "dual_coef_"), "Complete **exercise 5.1** first.")
    # EXERCISE 6
    res_train = {"y true": None, "y pred": None}  # fillme using the dataframe and the model prediction
    res_test = {"y true": None, "y pred": None}  # fillme using the dataframe and the model prediction
    return res_test, res_train


@app.cell
def _(parity_plot, res_test, res_train, wait_for):
    wait_for(any(_v is None for _v in list(res_train.values()) + list(res_test.values())), "Complete **exercise 6** first.")
    parity_plot(res_train, res_test, "KRR on raw features")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Improve the model

    Our training set still has issues you might have noticed:

    - The feature values are not scaled: different features are measured in different units.
    - Some features are almost constant. They contain little information and only increase the
      dimensionality of the problem.
    - Some feature distributions are skewed, which matters more for some models than for others.

    **Short question.** Why might the scaling of the features matter for a kernel model with a
    Gaussian kernel?

    ### 7.1 Standard scaling and a first pipeline

    As we now go beyond a single model, we build a
    [`Pipeline`](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html):
    an object that chains transformations and an estimator. It applies the same operations to
    every dataset, and the scaler learns its means and standard deviations from the training data
    only.

    **Exercise 7.1.** Build a pipeline that first applies standard scaling and then fits a KRR
    model with the `"rbf"` kernel. Call it `pipe_w_scaling` and fit it on the training set.
    """)
    return


@app.cell
def _(Pipeline, StandardScaler):
    # EXERCISE 7.1
    pipe_w_scaling = Pipeline(
        [
            ("scaling", StandardScaler()),
            ("krr", None),  # fillme
        ]
    )
    # fillme: fit pipe_w_scaling on the training set
    return (pipe_w_scaling,)


@app.cell
def _(
    FEATURES,
    TARGET,
    df_test,
    df_train,
    dummy_regressor_results_test,
    dummy_regressor_results_train,
    krr_results_test,
    krr_results_train,
    metrics_table,
    mo,
    parity_plot,
    pipe_w_scaling,
    wait_for,
):
    wait_for(pipe_w_scaling.steps[-1][1] is None or not hasattr(pipe_w_scaling.steps[-1][1], "dual_coef_"),
             "Complete **exercise 7.1**: add the KRR step and fit `pipe_w_scaling`.")
    scaled_results_train = get_regression_metrics(pipe_w_scaling, df_train[FEATURES], df_train[TARGET])
    scaled_results_test = get_regression_metrics(pipe_w_scaling, df_test[FEATURES], df_test[TARGET])
    mo.vstack([
        metrics_table(**{"Dummy (median)": (dummy_regressor_results_train["median"], dummy_regressor_results_test["median"]),
                         "KRR, raw features": (krr_results_train, krr_results_test),
                         "KRR, scaled features": (scaled_results_train, scaled_results_test)}),
        parity_plot({"y true": df_train[TARGET], "y pred": pipe_w_scaling.predict(df_train[FEATURES])},
                    {"y true": df_test[TARGET], "y pred": pipe_w_scaling.predict(df_test[FEATURES])},
                    "KRR after standard scaling (default hyperparameters)"),
    ])
    return scaled_results_test, scaled_results_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 7.2 Hyperparameter optimisation

    So far we have not optimised the **hyperparameters**: parameters that we fix before training
    instead of learning them from the data. To choose them, we evaluate models trained with
    different hyperparameters on data not used for their fitting. With **$k$-fold
    cross-validation**, the training set is split into $k$ folds; each fold is used once for
    validation while the model is trained on the others, and the $k$ scores are averaged. The most
    common approach is to define a grid of values and search it for the best cross-validated score.

    **Exercise 7.2.**

    - Which parameters could you optimise? Your KRR model has **two**. You can also switch
      pipeline steps off by setting them to `None`.
    - Define a reasonable grid for each parameter (use `np.logspace` for logarithmic grids).
    - Choose the number of folds, then press the button to run the search. Tune until you cannot
      improve the cross-validated error any more.
    - Why do we not use the test set for this?
    - *Optional:* try `RandomizedSearchCV` with a fraction of the evaluations of the grid search.

    The double underscore selects a parameter of a pipeline step: `"krr__alpha"` is the `alpha`
    of the step named `krr`. `print(sorted(pipe_w_scaling.get_params()))` lists all names.
    Every grid point is fitted once per fold: 2 scalers × 4 × 4 values × 5 folds = 160 fits.
    Start coarse and refine.
    """)
    return


@app.cell
def _(MinMaxScaler, StandardScaler):
    # EXERCISE 7.2
    param_grid = {
        "scaling": [MinMaxScaler(), StandardScaler()],
        "krr__alpha": None,  # fillme
        "krr__fillme": None,  # fillme: the second KRR hyperparameter
    }
    N_FOLDS = None  # fillme
    return N_FOLDS, param_grid


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <details><summary>Hints</summary>

    - The two KRR hyperparameters are the regularisation strength `alpha` and the width of the
      Gaussian, `gamma`.
    - For `alpha`, values between 1 and 1e-4 can be reasonable. For `gamma`, a useful starting
      scale is 1 / (number of features) ≈ 0.006 for standardised features; min–max-scaled features
      span a smaller range and need larger values. Search a few orders of magnitude.
    - If the best value lies at the edge of your grid, extend the grid in that direction.
    - After the search, `grid_krr.best_params_` holds the best parameters and
      `grid_krr.best_estimator_` the model refitted on the whole training set.
    </details>
    """)
    return


@app.cell
def _(mo):
    run_grid_search = mo.ui.run_button(label="Run the grid search")
    run_grid_search
    return (run_grid_search,)


@app.cell
def _(
    FEATURES,
    GridSearchCV,
    N_FOLDS,
    RUN_ALL,
    TARGET,
    df_train,
    mo,
    np,
    param_grid,
    pipe_w_scaling,
    run_grid_search,
    wait_for,
):
    wait_for(pipe_w_scaling.steps[-1][1] is None, "Complete **exercise 7.1** first: the grid search tunes `pipe_w_scaling`.")
    wait_for(N_FOLDS is None or any(_v is None for _v in param_grid.values()), "Complete **exercise 7.2**: fill in the grid and `N_FOLDS`.")
    _unknown = [_k for _k in param_grid if _k not in pipe_w_scaling.get_params()]
    wait_for(bool(_unknown), f"Unknown parameter name(s) {_unknown}. List valid names with `print(sorted(pipe_w_scaling.get_params()))`.")
    _n_fits = int(np.prod([len(_v) for _v in param_grid.values()])) * N_FOLDS
    mo.stop(not (run_grid_search.value or RUN_ALL),
            mo.md(f"Press **Run the grid search** above ({_n_fits} fits)."))
    grid_krr = GridSearchCV(pipe_w_scaling, param_grid=param_grid, cv=N_FOLDS,
                            scoring="neg_mean_absolute_error", n_jobs=2, refit=True)
    grid_krr.fit(df_train[FEATURES], df_train[TARGET])
    return (grid_krr,)


@app.cell
def _(
    FEATURES,
    TARGET,
    df_test,
    df_train,
    dummy_regressor_results_test,
    dummy_regressor_results_train,
    grid_krr,
    metrics_table,
    mo,
    parity_plot,
    pd,
    scaled_results_test,
    scaled_results_train,
):
    _cv = pd.DataFrame(grid_krr.cv_results_)
    _cv = _cv.assign(scaling=_cv["param_scaling"].astype(str), cv_MAE=-_cv["mean_test_score"],
                     cv_MAE_sd=_cv["std_test_score"])
    _cols = ["scaling"] + [_c for _c in _cv if _c.startswith("param_krr")] + ["cv_MAE", "cv_MAE_sd"]
    grid_results_train = get_regression_metrics(grid_krr.best_estimator_, df_train[FEATURES], df_train[TARGET])
    grid_results_test = get_regression_metrics(grid_krr.best_estimator_, df_test[FEATURES], df_test[TARGET])
    mo.vstack([
        mo.md(f"Best parameters: `{grid_krr.best_params_}`; cross-validated MAE "
              f"**{-grid_krr.best_score_:.3f} mmol/g**. Ten best settings:"),
        _cv.sort_values("cv_MAE")[_cols].head(10).round(4),
        metrics_table(**{"Dummy (median)": (dummy_regressor_results_train["median"], dummy_regressor_results_test["median"]),
                         "KRR, scaled, defaults": (scaled_results_train, scaled_results_test),
                         "KRR, grid search": (grid_results_train, grid_results_test)}),
        parity_plot({"y true": df_train[TARGET], "y pred": grid_krr.best_estimator_.predict(df_train[FEATURES])},
                    {"y true": df_test[TARGET], "y pred": grid_krr.best_estimator_.predict(df_test[FEATURES])},
                    "KRR with cross-validated hyperparameters"),
    ])
    return grid_results_test, grid_results_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Feature engineering (if time allows)

    Finally, we remove features with low variance by setting a variance threshold.

    **Short questions.** What is the reasoning behind this? When might it go wrong, and why?

    **Exercise 8.**

    - Build `pipe_variance_threshold`: a variance threshold, then scaling, then KRR.
    - Define a parameter grid that includes the threshold, and use random search
      (`RandomizedSearchCV`) with `N_ITER` evaluations.
    - Compare the metrics with section 7.
    - *Optional:* replace the variance threshold by a model-based
      [feature selection](https://scikit-learn.org/stable/modules/feature_selection.html).
    """)
    return


@app.cell
def _(MinMaxScaler, Pipeline, StandardScaler, VarianceThreshold):
    # EXERCISE 8
    pipe_variance_threshold = Pipeline(
        [
            ("variance_threshold", VarianceThreshold()),  # fillme: choose the threshold argument
            # fillme: the remaining pipeline steps
        ]
    )
    param_grid_variance_threshold = {
        "scaling": [None, StandardScaler(), MinMaxScaler()],
        "krr__alpha": None,  # fillme
        "krr__gamma": None,  # fillme
        "variance_threshold__threshold": None,  # fillme
    }
    N_ITER = None  # fillme: number of evaluations
    return N_ITER, param_grid_variance_threshold, pipe_variance_threshold


@app.cell
def _(mo):
    run_random_search = mo.ui.run_button(label="Run the random search")
    run_random_search
    return (run_random_search,)


@app.cell
def _(
    FEATURES,
    N_FOLDS,
    N_ITER,
    RANDOM_SEED,
    RUN_ALL,
    RandomizedSearchCV,
    TARGET,
    df_test,
    df_train,
    grid_results_test,
    grid_results_train,
    metrics_table,
    mo,
    param_grid_variance_threshold,
    pipe_variance_threshold,
    run_random_search,
    wait_for,
):
    wait_for(len(pipe_variance_threshold.steps) < 3, "Complete **exercise 8**: the pipeline needs a variance threshold, a scaling step, and a KRR step.")
    wait_for(N_ITER is None or any(_v is None for _v in param_grid_variance_threshold.values()), "Complete **exercise 8**: fill in the grid and `N_ITER`.")
    mo.stop(not (run_random_search.value or RUN_ALL), mo.md(f"Press **Run the random search** above ({N_ITER} settings × {N_FOLDS} folds)."))
    random_variance_threshold = RandomizedSearchCV(
        pipe_variance_threshold, param_distributions=param_grid_variance_threshold, n_iter=N_ITER,
        cv=N_FOLDS, scoring="neg_mean_absolute_error", n_jobs=2, random_state=RANDOM_SEED,
    )
    random_variance_threshold.fit(df_train[FEATURES], df_train[TARGET])
    _kept = random_variance_threshold.best_estimator_.named_steps["variance_threshold"].get_support().sum()
    mo.vstack([
        mo.md(f"Best parameters: `{random_variance_threshold.best_params_}`; cross-validated MAE "
              f"**{-random_variance_threshold.best_score_:.3f} mmol/g**; features kept: **{_kept} of {len(FEATURES)}**."),
        metrics_table(**{"KRR, grid search": (grid_results_train, grid_results_test),
                         "Variance threshold + random search": (
                             get_regression_metrics(random_variance_threshold.best_estimator_, df_train[FEATURES], df_train[TARGET]),
                             get_regression_metrics(random_variance_threshold.best_estimator_, df_test[FEATURES], df_test[TARGET]))}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Save the model (if time allows)

    After spending time optimising the model, we do not want to lose it.

    **Exercise 9.** Use [joblib](https://scikit-learn.org/stable/model_persistence.html) to save
    your best model to `MODEL_FILE`, and make sure that you can load it again.
    """)
    return


@app.cell
def _(NOTEBOOK_DIR):
    MODEL_FILE = NOTEBOOK_DIR / "my-mof-krr-model.joblib"
    # EXERCISE 9
    # fillme: joblib.dump(...)
    model_loaded = None  # fillme: joblib.load(...)
    return MODEL_FILE, model_loaded


@app.cell
def _(FEATURES, MODEL_FILE, df_test, grid_krr, mo, model_loaded, np, wait_for):
    wait_for(model_loaded is None, "Complete **exercise 9** first.")
    _same = np.allclose(model_loaded.predict(df_test[FEATURES][:20]), grid_krr.best_estimator_.predict(df_test[FEATURES][:20]))
    mo.md(f"Saved to `{MODEL_FILE.name}`. The loaded model gives the same predictions: **{_same}**.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Influence of regularisation

    **Exercise 10.** What happens if you set $\alpha$ to a very small or to a very large value?
    Explain what the parameter means, using the equation from the lecture:

    $$\boldsymbol\alpha_{\text{dual}}=(K+\alpha I)^{-1}\mathbf y,\qquad
    \hat y(\mathbf x)=\sum_i \alpha_{\text{dual},i}\,k(\mathbf x,\mathbf x_i).$$

    Set `fixed_alpha`. The cell below re-optimises `gamma` with `alpha` fixed and compares the
    training and test errors. Try `1e-8`, then `1e3`.
    """)
    return


@app.cell
def _():
    # EXERCISE 10
    fixed_alpha = None  # fillme
    return (fixed_alpha,)


@app.cell
def _(
    FEATURES,
    GridSearchCV,
    KernelRidge,
    MinMaxScaler,
    N_FOLDS,
    Pipeline,
    TARGET,
    df_test,
    df_train,
    fixed_alpha,
    grid_results_test,
    grid_results_train,
    metrics_table,
    np,
    wait_for,
):
    wait_for(fixed_alpha is None, "Complete **exercise 10**: choose `fixed_alpha`.")
    wait_for(N_FOLDS is None, "Complete **exercise 7.2** first.")
    _search = GridSearchCV(
        Pipeline([("scaling", MinMaxScaler()), ("krr", KernelRidge(kernel="rbf", alpha=fixed_alpha))]),
        {"krr__gamma": np.logspace(-3, 0, 4)}, cv=N_FOLDS, scoring="neg_mean_absolute_error", n_jobs=2,
    ).fit(df_train[FEATURES], df_train[TARGET])
    metrics_table(**{
        f"alpha = {fixed_alpha:g}, gamma = {_search.best_params_['krr__gamma']:g}": (
            get_regression_metrics(_search.best_estimator_, df_train[FEATURES], df_train[TARGET]),
            get_regression_metrics(_search.best_estimator_, df_test[FEATURES], df_test[TARGET])),
        "KRR, grid search": (grid_results_train, grid_results_test),
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11. Interpret the model

    Now that our model performs decently, we would like to know which features are mainly
    responsible: how does the model arrive at its predictions? One method is
    [permutation feature importance](https://christophm.github.io/interpretable-ml-book/feature-importance.html):
    shuffle one feature column, keep the fitted model, and measure how much the error increases.

    **Short question.** We use descriptors of the pore geometry (density, pore diameters, surface
    areas) and of the chemistry (the RACs). Would you expect their relative importance to differ
    between gas adsorption at high and at low pressure?

    **Exercise 11.1.** Complete `calculate_permutation_scores` (adapted from scikit-learn). It
    returns the model's score when the column `col_idx` is shuffled.
    """)
    return


@app.cell
def _(check_random_state, np):
    def calculate_permutation_scores(estimator, X, y, col_idx, random_state, n_repeats, scorer):
        """Calculate the score when column `col_idx` is permuted (based on the scikit-learn implementation).

        estimator: fitted scikit-learn estimator
        X: pd.DataFrame or np.ndarray
        y: pd.Series or np.ndarray
        col_idx: int
        random_state: int
        n_repeats: int
        scorer: function that takes the model, X and y_true as arguments
        """
        random_state = check_random_state(random_state)

        X_permuted = X.copy()
        scores = np.zeros(n_repeats)
        # get the row indices
        shuffling_idx = np.arange(X.shape[0])
        for n_round in range(n_repeats):
            # EXERCISE 11.1a: shuffle the row indices
            pass  # fillme: random_state.shuffle(...)

            # dataframes: .iloc selects [rows, column]
            if hasattr(X_permuted, "iloc"):
                col = X_permuted.iloc[shuffling_idx, col_idx]
                col.index = X_permuted.index
                X_permuted.iloc[:, col_idx] = col
            # numpy arrays: indexing is [rows, column]
            else:
                # EXERCISE 11.1b: replace the column by its shuffled version
                X_permuted[:, col_idx] = X_permuted[:, col_idx]  # fillme: use shuffling_idx

            scores[n_round] = scorer(estimator, X_permuted, y)

        return scores

    return (calculate_permutation_scores,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Nothing to change in the next function: it calls `calculate_permutation_scores` for every
    column and subtracts the scores from the score on the unshuffled data.
    """)
    return


@app.cell
def _(
    Bunch,
    calculate_permutation_scores,
    check_random_state,
    check_scoring,
    np,
):
    def permutation_importance(estimator, X, y, scoring="neg_mean_absolute_error", n_repeats=5, random_state=None):
        """Permutation importance of every column of X for a fitted estimator."""
        random_state = check_random_state(random_state)
        random_seed = random_state.randint(np.iinfo(np.int32).max + 1)
        scorer = check_scoring(estimator, scoring=scoring)
        baseline_score = scorer(estimator, X, y)
        scores = [calculate_permutation_scores(estimator, X, y, col_idx, random_seed, n_repeats, scorer)
                  for col_idx in range(X.shape[1])]
        importances = baseline_score - np.array(scores)
        return Bunch(importances_mean=np.mean(importances, axis=1),
                     importances_std=np.std(importances, axis=1),
                     importances=importances)

    return (permutation_importance,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Exercise 11.2.** Use your function to find the five most important features of your best
    model. Which are they? Did you expect this result? To keep this fast, we use 500 test
    materials and three shuffles per feature (164 features: about half a minute).
    """)
    return


@app.cell
def _(mo):
    run_importance = mo.ui.run_button(label="Calculate permutation importance")
    run_importance
    return (run_importance,)


@app.cell
def _(
    FEATURES,
    RANDOM_SEED,
    RUN_ALL,
    TARGET,
    df_test,
    grid_krr,
    mo,
    np,
    permutation_importance,
    run_importance,
    wait_for,
):
    mo.stop(not (run_importance.value or RUN_ALL), mo.md("Press **Calculate permutation importance** above."))
    _X = df_test[FEATURES].sample(500, random_state=RANDOM_SEED)
    permutation_results = permutation_importance(grid_krr.best_estimator_, _X, df_test.loc[_X.index, TARGET],
                                                 n_repeats=3, random_state=RANDOM_SEED)
    wait_for(np.allclose(permutation_results.importances_mean, 0),
             "All importances are zero: the columns were not shuffled. Check **exercise 11.1a**.")
    return (permutation_results,)


@app.cell
def _():
    # EXERCISE 11.2: names of the five features with the largest mean importance
    top_five = None  # fillme
    return (top_five,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <details><summary>Hint</summary>

    `np.argsort(a)[-n:]` gives the indices of the `n` largest values of `a`;
    `np.array(FEATURES)[indices]` turns them into names.
    </details>
    """)
    return


@app.cell
def _(FEATURES, mo, np, permutation_results, plt, top_five, wait_for):
    wait_for(top_five is None, "Complete **exercise 11.2** first.")
    _order = np.argsort(permutation_results.importances_mean)[::-1][:20]
    _fig, _ax = plt.subplots(figsize=(8, 5))
    _ax.barh(np.array(FEATURES)[_order][::-1], permutation_results.importances_mean[_order][::-1],
             xerr=permutation_results.importances_std[_order][::-1], color="#3F7E88")
    _ax.set(xlabel="Increase in MAE when shuffled / mmol g⁻¹", title="Twenty most important features")
    _fig.tight_layout()
    plt.close(_fig)
    mo.vstack([mo.md("Your five most important features: " + ", ".join(f"`{_f}`" for _f in top_five)), _fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Permutation importance is not a silver bullet. Shuffling one of two correlated features
    creates combinations that never occur in real materials, and the importance is shared between
    correlated features. It describes the model and these data; it is not an experiment that
    changes a material.

    ## 12. Report your best model

    The original MolSim course ended with a Kaggle competition. Instead, add to the shared class
    document:

    1. your best setting and how you chose it (cross-validated MAE, number of folds),
    2. its test MAE, compared with the median baseline,
    3. one attempt to improve the model (for example a different model from scikit-learn,
       compared by cross-validation), and why you expected it to help.

    We do not compare models by how "fancy" they are, but by whether the attempt is reasonable
    and evaluated properly. Finally: which materials and conditions does your test error describe,
    and what would you need before claiming useful CO₂ capture in an experiment?
    """)
    return


if __name__ == "__main__":
    app.run()
