import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    return FunctionTransformer, KFold, PolynomialFeatures, Ridge, StandardScaler, make_pipeline, mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # How should we choose a model?

    A curve can pass close to the values we measured and still make poor
    predictions at values we did not supply. We will first make that happen,
    then ask how to choose between fits and how much an error estimate tells us.
    Keep track of what changes in each experiment: the fitted model, the
    observations used to evaluate it, or the population those observations describe.

    Allow **10 minutes** to compare fits, **10 minutes** to trace validation
    and write a short cross-validation loop, and **8 minutes** to examine a
    frozen model's test error. The expandable
    calculations are there if you want to follow a detail; they are not extra
    tasks to finish. Leave with an explanation of one comparison.

    We will fit a **Lennard–Jones potential**.
    Two particles have a separation $r$ and an interaction energy $U$.
    Put $s=r/\sigma$ and express energy in units of $\epsilon$:

    $$u(s)=U(r)/\epsilon=4(s^{-12}-s^{-6}).$$

    Here $\sigma$ is the separation where the energy is zero, and $\epsilon$
    is the depth of the well. We compute energies for $1\leq s\leq1.8$ and add
    artificial noise. The equation itself is deterministic. We fit polynomials
    to these noisy values; we are not fitting $\sigma$ or $\epsilon$.
    Knowing the reference curve lets us examine errors we could not identify
    from an ordinary dataset alone. These are generated teaching data. The selected model is not given a final test score; section 3 uses a separate frozen example to study evaluation.
    """)
    return


@app.cell
def _(FunctionTransformer, PolynomialFeatures, Ridge, StandardScaler, make_pipeline):
    def reference_energy(s):
        return 4 * (s**-12 - s**-6)

    def new_model(degree, penalty, n_train):
        # Ridge uses a sum of squared errors. alpha=n_train*penalty gives
        # mean squared error + penalty*sum(w_j**2). The intercept is unpenalised.
        # Every call creates a new scaler and model; both fit on training only.
        return make_pipeline(
            # Fixed coordinate choice for the stated interval, not estimated
            # from data: s in [1, 1.8] becomes z in [-1, 1].
            FunctionTransformer(lambda s: (s - 1.4) / 0.4),
            PolynomialFeatures(degree=degree, include_bias=False),
            StandardScaler(),
            Ridge(alpha=n_train * penalty, solver="svd"),
        )

    return reference_energy, new_model


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Does a smaller training error help us predict?

    Start with **18 noisy energy observations**. The first curve is fitted to
    these points. Before revealing any new observations, compare degrees 1,
    5, and 15 at zero penalty. Which would you choose, and what evidence is missing?

    Now reveal the validation observations. They were excluded from fitting.
    Compare the fitted curve with the dashed training-mean baseline: what did using separation add?
    Revisit the same three degrees. Did the smallest training error identify
    the smallest validation error? Keep degree 15 fixed and increase the penalty.
    Explain what you gave up and what you gained. A penalty is not automatically
    helpful; make it very strong and inspect the result.

    These validation scores may inform our choice, so they are development
    evidence. They are not a final test of the chosen procedure.
    """)
    return


@app.cell
def _(mo):
    degree_control = mo.ui.slider(1, 15, value=5, step=1, show_value=True, label="Degree")
    penalty_control = mo.ui.slider(
        steps=[0.0, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        value=0.0, show_value=True, label="Penalty strength lambda",
    )
    mo.vstack([degree_control, penalty_control])
    return degree_control, penalty_control


@app.cell
def _(reference_energy, np):
    noise_sd = 0.06
    repeated_x = np.linspace(1.0, 1.8, 18)
    grid = np.linspace(1.0, 1.8, 151)
    repeated_y = reference_energy(repeated_x)[None, :] + np.random.default_rng(2026).normal(
        0, noise_sd, size=(80, len(repeated_x))
    )
    return grid, noise_sd, repeated_x, repeated_y


@app.cell
def _(degree_control, grid, reference_energy, new_model, noise_sd, np,
      penalty_control, repeated_x, repeated_y):
    predictions = []
    training_errors = []
    for _responses in repeated_y:
        _model = new_model(degree_control.value, penalty_control.value, len(repeated_x))
        _model.fit(repeated_x[:, None], _responses)
        predictions.append(_model.predict(grid[:, None]))
        training_errors.append(np.mean((_model.predict(repeated_x[:, None]) - _responses)**2))
    predictions = np.asarray(predictions)
    average_prediction = predictions.mean(axis=0)
    bias_squared = np.mean((average_prediction - reference_energy(grid))**2)
    prediction_variance = np.mean(predictions.var(axis=0, ddof=0))
    expected_error_estimate = bias_squared + prediction_variance + noise_sd**2
    return (average_prediction, bias_squared, expected_error_estimate,
            prediction_variance, predictions, training_errors)


@app.cell
def _(mo):
    reveal_validation = mo.ui.checkbox(value=False, label="Reveal observations excluded from fitting")
    reveal_validation
    return (reveal_validation,)


@app.cell
def _(degree_control, penalty_control, repeated_x, repeated_y, new_model,
      reference_energy, noise_sd, np, plt, mo, reveal_validation):
    _fit = new_model(degree_control.value, penalty_control.value, len(repeated_x))
    _fit.fit(repeated_x[:, None], repeated_y[0])
    comparison_validation_x = np.linspace(1.015, 1.785, 24)
    comparison_validation_y = reference_energy(comparison_validation_x) + np.random.default_rng(2027).normal(0, noise_sd, 24)
    _train_predictions = _fit.predict(repeated_x[:, None])
    _validation_predictions = _fit.predict(comparison_validation_x[:, None])
    comparison_training_mse = float(np.mean((_train_predictions-repeated_y[0])**2))
    comparison_validation_mse = float(np.mean((_validation_predictions-comparison_validation_y)**2))
    _baseline_mean = float(np.mean(repeated_y[0]))
    _baseline_validation_mse = float(np.mean((_baseline_mean-comparison_validation_y)**2))
    _grid = np.linspace(1., 1.8, 151)
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True, sharey=True)
    for _ax in _axes:
        _ax.plot(_grid, _fit.predict(_grid[:, None]), color="#842c43", lw=2, label="Fitted curve")
        _ax.axhline(_baseline_mean, color="#186d74", ls="--", lw=1.6, label="Training-mean baseline")
        _ax.set(xlabel="Separation s", ylim=(-1.3, .5))
    _axes[0].legend(fontsize=8, loc="lower right")
    _axes[0].scatter(repeated_x, repeated_y[0], color="#17252f", s=20)
    _axes[0].set(ylabel="Energy u", title=f"Fitting observations: MSE {comparison_training_mse:.5f}")
    if reveal_validation.value:
        _axes[1].scatter(comparison_validation_x, comparison_validation_y, color="#186d74", s=20)
        _axes[1].set_title(f"Excluded from fitting: MSE {comparison_validation_mse:.5f}")
    else:
        _axes[1].set_title("Same curve. How will it predict new observations?")
        _axes[1].text(.5, .15, "Predict first; then reveal the points above.",
                      transform=_axes[1].transAxes, ha="center", fontsize=9)
    _fig.tight_layout(); plt.close(_fig)
    _rows = []
    for _i in range(3):
        _gap = _train_predictions[_i]-repeated_y[0, _i]
        _rows.append(f"| {_train_predictions[_i]:.4f} | {repeated_y[0, _i]:.4f} | {_gap:.4f} | {_gap**2:.5f} |")
    _calculation = mo.md(r"""
    At a fixed input, compare the height of the predicted curve with the dot.
    Here we use prediction minus observation as the residual:

    $$e_i=f(s_i)-u_i,\qquad \widehat R_{\mathrm{train}}(f)=\frac1n\sum_{i=1}^{n} e_i^2.$$

    Squaring prevents positive and negative gaps from cancelling and gives
    larger gaps more weight. Averaging uses one contribution per observed row.
    Below are the first three contributions. The displayed training MSE uses
    **all 18**, not just these three. Values in the table are rounded.

    | Prediction | Observation | Gap | Squared gap |
    |---:|---:|---:|---:|
    """ + "\n".join(_rows))
    _baseline_message = (
        f"On the same validation observations: **training-mean baseline MSE {_baseline_validation_mse:.5f}**, "
        f"fitted curve MSE {comparison_validation_mse:.5f}. The baseline ignores separation and uses only training targets. "
        "Does the extra modelling improve on it? A useful linear or physical model can be a stronger reference."
        if reveal_validation.value else
        "The dashed line predicts the training mean at every separation. Before revealing validation, "
        "predict whether using separation will improve on this baseline."
    )
    mo.vstack([_fig, mo.md(_baseline_message), mo.md("Complete one sentence: **The lower training error was misleading because …**"),
               mo.accordion({"Optional: follow the residual calculation": _calculation})])
    return comparison_training_mse, comparison_validation_mse, comparison_validation_x, comparison_validation_y


@app.cell
def _(average_prediction, bias_squared, degree_control, expected_error_estimate,
      grid, reference_energy, mo, noise_sd, np, penalty_control, plt,
      prediction_variance, predictions, training_errors):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4))
    for _index, _prediction in enumerate(predictions[:12]):
        _axes[0].plot(grid, _prediction, color="#842c43", alpha=0.2,
                      label="Individual fits (12 shown)" if _index == 0 else None)
    _axes[0].plot(grid, average_prediction, color="#842c43", lw=2, label="Mean of 80 fits")
    _axes[0].plot(grid, reference_energy(grid), color="#17252f", ls="--", label="Lennard–Jones reference")
    _axes[0].set(xlabel=r"Separation $r/\sigma$", ylabel=r"Energy $U/\epsilon$",
                 title=f"Degree {degree_control.value}; lambda={penalty_control.value:g}")
    _axes[0].legend(fontsize=8)
    _axes[1].bar(["Squared bias", "Variance", "Noise"],
                 [bias_squared, prediction_variance, noise_sd**2],
                 color=["#842c43", "#186d74", "#89979f"])
    _axes[1].set(ylabel=r"Squared error in $U/\epsilon$", title="Average over the plotted input grid")
    _fig.tight_layout()
    plt.close(_fig)
    _repeated_detail = mo.vstack([mo.md(r"""
    We generated **80 training datasets**, each containing 18 values at the same
    separations with fresh Gaussian noise of SD 0.06. Here we refit for every
    dataset. The earlier comparison kept one fitted curve fixed and changed
    the observations used to judge it. These are different experiments.

    Bias concerns the mean prediction relative to the reference; variance
    concerns the spread between refitted predictions. We combine powers of
    $z=(s-1.4)/0.4$, then standardise each feature inside fitting. The penalty
    refers to coefficients in that representation.
    """), _fig, mo.md(f"""
    | Quantity | Value |
    |---|---:|
    | Average training MSE | {np.mean(training_errors):.6f} |
    | Estimated squared bias | {bias_squared:.6f} |
    | Estimated prediction variance | {prediction_variance:.6f} |
    | Known conditional noise variance | {noise_sd**2:.6f} |
    | Sum of the three error terms | {expected_error_estimate:.6f} |

    The first two error terms use 80 fits, so they are Monte Carlo estimates.
    Their sum plus the known noise variance estimates expected squared error
    for a fresh response, averaged uniformly over this input grid, for this
    fixed design of training separations. It is **not an observed test MSE**
    and is not necessarily comparable to a training error averaged at other
    separations. These are errors relative to our chosen potential with added
    noise. They do not establish accuracy for a real substance, for forces,
    or outside the fitted interval.
    """)])
    mo.accordion({"Optional: refit on new training data — bias and variance": _repeated_detail})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Choose settings when we have only one dataset

    Now use **60 new, independent development observations** with separations
    $r/\sigma$ sampled uniformly between 1 and 1.8. This is a separate dataset from
    the repeated-measurement exercise. The generating function will not be used
    to score candidates. The observations must provide our comparison.

    Each row in the diagram below is a new fit. Purple marks its validation
    observations; grey marks its training observations. Follow one column:
    when may that observation's target enter fitting? Each candidate gets the
    same five splits. Changing the assignment is still development work; do
    not search for a split that makes a preferred model win.

    After tracing one fold, read the table, then write the same
    calculation yourself in the exercise below it.
    """)
    return


@app.cell
def _(reference_energy, noise_sd, np):
    _rng = np.random.default_rng(107)
    development_x = _rng.uniform(1.0, 1.8, 60)
    development_y = reference_energy(development_x) + _rng.normal(0, noise_sd, 60)
    return development_x, development_y


@app.cell
def _(mo):
    fold_seed_control = mo.ui.slider(0, 9, value=0, step=1,
                                    show_value=True, label="Fold assignment seed")
    fold_seed_control
    return (fold_seed_control,)


@app.cell
def _(KFold, development_x, fold_seed_control, np, plt):
    folds = list(KFold(n_splits=5, shuffle=True,
                      random_state=fold_seed_control.value).split(development_x))
    _membership = np.zeros((5, len(development_x)))
    for _row, (_train, _validation) in enumerate(folds):
        _membership[_row, _validation] = 1
    from matplotlib.colors import ListedColormap

    _fig, _ax = plt.subplots(figsize=(10, 2.5))
    _ax.imshow(_membership, cmap=ListedColormap(["#d4dce0", "#842c43"]),
               aspect="auto", interpolation="nearest", vmin=0, vmax=1)
    _ax.set(xlabel="Observation index (the same columns in every row)", ylabel="Fit",
            yticks=range(5), yticklabels=range(1, 6),
            title="Grey: train. Purple: validate. Each observation is validated once.")
    _fig.tight_layout()
    plt.close(_fig)
    _fig
    return (folds,)


@app.cell
def _(development_x, development_y, folds, new_model, np):
    cv_results = []
    for _degree in (1, 5, 15):
        for _penalty in (0.0, 0.001, 0.01, 0.1):
            _errors = []
            for _train, _validation in folds:
                _candidate = new_model(_degree, _penalty, len(_train))
                _candidate.fit(development_x[_train, None], development_y[_train])
                _predicted = _candidate.predict(development_x[_validation, None])
                _errors.append(float(np.mean((_predicted - development_y[_validation])**2)))
            cv_results.append({"Degree": _degree, "Lambda": _penalty,
                               **{f"Fold {i+1}": error for i, error in enumerate(_errors)},
                               "Mean MSE": float(np.mean(_errors))})
    cv_results.sort(key=lambda row: row["Mean MSE"])
    chosen = cv_results[0]
    return chosen, cv_results


@app.cell
def _(development_y, folds, np):
    baseline_cv_errors = [float(np.mean((development_y[_v] - np.mean(development_y[_t]))**2))
                          for _t, _v in folds]
    return (baseline_cv_errors,)


@app.cell
def _(chosen, cv_results, baseline_cv_errors, mo, np):
    mo.vstack([mo.ui.table(cv_results, selection=None), mo.md(f"""
    The smallest mean validation MSE is **{chosen['Mean MSE']:.6f}**, for degree
    **{chosen['Degree']}** and lambda **{chosen['Lambda']:g}**. We used these scores
    to select the setting. They are not an untouched final evaluation of it.
    Each fold contains 12 validation rows and 48 training rows. Their equal
    sizes justify taking the unweighted mean of the five MSEs.

    A constant baseline predicts the **training-fold mean energy** for every
    validation observation. On these same folds its mean MSE is
    **{np.mean(baseline_cv_errors):.6f}**. This tells us whether the more elaborate
    fit improves on a simple prediction under the same evaluation.

    The folds share training data. The spread of their five scores is not
    automatically a confidence interval. Changing the seed reorganises the
    same 60 measurements; it does not provide 60 new ones.
    """)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Your turn: write the cross-validation loop (about 6 minutes)

    The table above was computed for you. Now write the same calculation
    yourself. Complete `cross_validation_mse` in the next cell. For each fold,
    fit **only on that fold's training rows**, predict its validation rows,
    and record their mean squared error. Return the mean of the five errors.

    The check below compares your function with the table. Once it agrees,
    it uses **your** function to draw a validation curve for degrees 1 to 12.
    """)
    return


@app.cell
def _(development_x, development_y, folds, new_model, np):
    def cross_validation_mse(degree, penalty):
        fold_errors = []
        for train, validation in folds:
            model = new_model(degree, penalty, len(train))
            # 1. Fit the model on the training rows of this fold only:
            #    development_x[train, None] and development_y[train]
            # 2. Predict the validation rows: development_x[validation, None]
            # 3. Append the mean squared error on the validation rows to fold_errors
            ...
        return None  # replace with the mean of fold_errors

    return (cross_validation_mse,)


@app.cell
def _(cross_validation_mse, development_x, development_y, folds, mo, new_model, np, plt):
    def _reference(degree, penalty, leak=False):
        _errors = []
        for _t, _v in folds:
            _rows = slice(None) if leak else _t
            _m = new_model(degree, penalty, len(_t)).fit(development_x[_rows, None], development_y[_rows])
            _errors.append(np.mean((_m.predict(development_x[_v, None]) - development_y[_v])**2))
        return float(np.mean(_errors))

    _solution = mo.accordion({"Show one solution (try first)": mo.md("\n".join([
        "```python",
        "def cross_validation_mse(degree, penalty):",
        "    fold_errors = []",
        "    for train, validation in folds:",
        "        model = new_model(degree, penalty, len(train))",
        "        model.fit(development_x[train, None], development_y[train])",
        "        predicted = model.predict(development_x[validation, None])",
        "        fold_errors.append(np.mean((predicted - development_y[validation])**2))",
        "    return np.mean(fold_errors)",
        "```"]))})
    _cases = [(1, 0.0), (5, 0.0), (15, 0.0), (5, 0.001)]
    _first = cross_validation_mse(5, 0.0)
    if _first is None:
        _out = mo.callout(mo.md("**Not done yet.** Complete the three steps in the cell above and replace `return None`."), kind="neutral")
    else:
        try:
            _yours = [float(np.squeeze(cross_validation_mse(_d, _p))) for _d, _p in _cases]
        except (TypeError, ValueError):
            _yours = None
        if _yours is None:
            _out = mo.callout(mo.md("Your function should return **one number**: the mean of the five fold errors."), kind="warn")
        elif all(np.isclose(_y, _reference(_d, _p), rtol=1e-6) for _y, (_d, _p) in zip(_yours, _cases)):
            _degrees = list(range(1, 13))
            _fig, _ax = plt.subplots(figsize=(7, 3.4))
            for _p, _col in [(0.0, "#842c43"), (0.001, "#186d74")]:
                _ax.plot(_degrees, [cross_validation_mse(_d, _p) for _d in _degrees], "o-", color=_col, label=f"lambda = {_p:g}")
            _ax.set(yscale="log", xlabel="Polynomial degree", ylabel="Mean validation MSE", title="Your cross-validation curve")
            _ax.legend(fontsize=8); _fig.tight_layout(); plt.close(_fig)
            _out = mo.vstack([mo.callout(mo.md("**Correct:** your function reproduces the table."), kind="success"), _fig,
                              mo.md("Which degree would you choose? Is the lowest point clearly better than its neighbours, "
                                    "given how much the five fold errors vary? Why is this still development evidence, "
                                    "and why would choosing by test scores be different?")])
        elif np.isclose(_yours[2], _reference(15, 0.0, leak=True), rtol=1e-6):
            _out = mo.callout(mo.md("**Not yet.** Your degree-15 score is suspiciously low: the model seems to be fitted on **all** rows, "
                                    "including the validation rows it is then scored on. Fit with `[train]` only."), kind="warn")
        else:
            _out = mo.callout(mo.md(f"**Not yet.** For degree 5 without a penalty you return {_yours[1]:.6f}; the table gives "
                                    f"{_reference(5, 0.0):.6f}. Check that you predict the **validation** rows and compare "
                                    "with `development_y[validation]`, then average over the five folds."), kind="warn")
    mo.vstack([_out, _solution])
    return


@app.cell
def _(chosen, development_x, development_y, new_model):
    selected_model = new_model(chosen["Degree"], chosen["Lambda"], len(development_x))
    selected_model.fit(development_x[:, None], development_y)
    return (selected_model,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Freeze a model; change only its evaluation

    A test error is **an average computed from a finite sample**, not the
    population error itself:

    $$\widehat R_S(f)=\frac{1}{m}\sum_{i=1}^{m}(f(s_i)-u_i)^2,
    \qquad R_P(f)=\mathbb E_{(s,u)\sim P}[(f(s)-u)^2].$$

    Here $S$ is the observed sample, $m$ its size, and $P$ the population we
    want to describe. The next experiment uses a **separate, fixed degree-5
    example model**. It does not evaluate the candidate selected above, and
    none of these scores will select its settings.

    Predict first: does a larger independent test sample improve the model,
    or the precision of the estimate? Change the sample size, then the seed.
    Finally try the short-distance population. Does this ask the same question?
    """)
    return


@app.cell
def _(new_model, repeated_x, repeated_y):
    frozen_example = new_model(5, 0, len(repeated_x)).fit(repeated_x[:, None], repeated_y[0])
    return (frozen_example,)


@app.cell
def _(mo):
    evaluation_size = mo.ui.slider(steps=[20, 200], value=20, show_value=True, label="Independent test rows")
    evaluation_seed = mo.ui.slider(0, 9, value=0, step=1, show_value=True, label="New test-sample seed")
    evaluation_shift = mo.ui.checkbox(value=False, label="Evaluate short distances instead (0.90 to 1.00)")
    mo.vstack([evaluation_size, evaluation_seed, evaluation_shift])
    return evaluation_size, evaluation_seed, evaluation_shift


@app.cell
def _(evaluation_size, evaluation_seed, evaluation_shift, frozen_example, reference_energy, noise_sd, np):
    evaluation_bounds = (.9, 1.) if evaluation_shift.value else (1., 1.8)
    _lo, _hi = evaluation_bounds
    _rng = np.random.default_rng(1400 + evaluation_size.value)
    _sx = _rng.uniform(_lo, _hi, (1000, evaluation_size.value))
    _sy = reference_energy(_sx) + _rng.normal(0, noise_sd, _sx.shape)
    _predicted = frozen_example.predict(_sx.reshape(-1, 1)).reshape(_sx.shape)
    simulated_test_scores = np.mean((_predicted-_sy)**2, axis=1)
    # The simulation has a known generating function. Quadrature evaluates the
    # expected squared prediction discrepancy; independent response noise adds
    # its known variance. This is not a test score used to select a model.
    _nodes, _weights = np.polynomial.legendre.leggauss(256)
    _gx = (_hi+_lo)/2 + (_hi-_lo)/2*_nodes
    reference_population_error = float(np.dot(_weights, (frozen_example.predict(_gx[:, None])-reference_energy(_gx))**2)/2 + noise_sd**2)
    _fresh = np.random.default_rng(6000 + evaluation_seed.value)
    evaluation_inputs = _fresh.uniform(_lo, _hi, evaluation_size.value)
    _targets = reference_energy(evaluation_inputs) + _fresh.normal(0, noise_sd, evaluation_size.value)
    evaluation_residuals = frozen_example.predict(evaluation_inputs[:, None]) - _targets
    empirical_test_error = float(np.mean(evaluation_residuals**2))
    return evaluation_bounds, simulated_test_scores, reference_population_error, evaluation_inputs, evaluation_residuals, empirical_test_error


@app.cell
def _(evaluation_bounds, evaluation_size, empirical_test_error, evaluation_inputs,
      evaluation_residuals, simulated_test_scores, reference_population_error, mo, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.6))
    _axes[0].scatter(evaluation_inputs, evaluation_residuals, s=12, color="#842c43")
    _axes[0].axhline(0, color="#52616b", lw=.8)
    _axes[0].set(xlabel="Separation s", ylabel="Prediction minus observation", title="This independent test sample")
    _axes[1].hist(simulated_test_scores, bins=32, color="#186d74", alpha=.8)
    _axes[1].axvline(reference_population_error, color="#842c43", ls="--", label="Population average (known generator)")
    _axes[1].axvline(empirical_test_error, color="#17252f", label="This sample's average")
    _axes[1].set(xlabel="Empirical test MSE", ylabel="Number of samples", title="1,000 simulated independent test samples")
    _axes[1].legend(fontsize=7)
    _fig.tight_layout(); plt.close(_fig)
    mo.vstack([_fig, mo.md(rf"""
    This sample: $m={evaluation_size.value}$ and $\widehat R_S(f)={empirical_test_error:.5f}$.
    Population average for separations uniform on {evaluation_bounds}: approximately
    $R_P(f)={reference_population_error:.5f}$.

    The histogram varies the **test sample**, holding the fitted model and
    population fixed. Its spread is not the bias–variance experiment above,
    where we changed the training data and refitted. More independent test
    rows usually give a more precise estimate; they do not improve the predictor.
    An individual larger sample need not be closer to the population average.

    We can calculate the reference expectation only because this is a simulation
    with a known generator. The histogram is not a confidence interval inferred
    from one real test set. Re-running a real test until a favourable score appears
    would turn it into selection data. Changing the population changes which
    average we are estimating. A precise score in the old range does not establish
    performance at short distances.
    """)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. What evidence is still missing?

    We refitted the chosen procedure on all 60 development observations. We
    have **not evaluated this refit on a final test set**. That would require
    independent reserved observations relevant to the intended use, or an outer
    evaluation that repeats the whole selection procedure inside each training
    portion. Its result would still be an empirical error estimate.

    Explain why the scaler is created inside every fit. Then imagine that the
    rows are repeated measurements of ten molecules. Would random folds answer
    a question about an eleventh molecule? Which observations should remain
    together? Name the information you would need before implementing that split.

    If you use an assistant, ask it to trace one fold's inputs to the scaler,
    model, and score. Check the indexing yourself. A function named
    `cross_validate` would not establish that the split answers our chemical question.

    Before leaving, diagnose one claim:

    - “I scaled all the rows before splitting. Scaling does not use the target,
      so it cannot leak information.”
    - “I tried ten seeds and reported the best test result.”
    - “I used the test score to decide how many neural-network layers to use,
      but no test rows went into fitting. The test is therefore independent.”
    - “98 of my 100 reactions failed. Predicting failure for every reaction
      gave 98% accuracy, so the model is useful for finding successes.”

    Name the problem and a concrete repair. Use the accompanying
    **Before trusting a score** handout for the fuller project checklist.

    Architecture, descriptors, training duration, and model family are choices
    too. If the test result guides them, information reaches the model through
    us. Use validation for these choices. Once a test has influenced development,
    its score no longer supplies an untouched assessment; a frozen procedure
    needs independent evaluation. Renaming the data does not restore independence.

    Now transfer the argument to chemistry. A colleague wants to predict
    **computed CO₂ uptake at 298 K and 16 bar for a new family of porous
    materials**. Propose the available inputs, what must be held out, and a
    simple baseline under the same split and metric. What would a low error
    establish, and what would remain untested experimentally? A random row
    split is not automatically a test of a new family; first define what a
    family means for this intended use.

    **Leave with:** one justified choice, one limitation of its evaluation,
    and one check you would use in your project. See the course notes for
    [the reasoning and suggested references](https://lamalab-org.github.io/advanced-methods-in-digital-chemistry/lectures/model-selection.html).
    """)
    return


if __name__ == "__main__":
    app.run()
