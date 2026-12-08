import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    return mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # What happens outside the sampled region?

    We fit a kernel model to **18 noiseless Lennard–Jones values** between
    $s=r/\sigma=0.95$ and $2.0$. Energy is $u=U/\epsilon=4(s^{-12}-s^{-6})$.
    These are generated teaching data. The absence of measurement noise lets
    us isolate what happens when inputs are missing from the training set.

    First predict what will happen. Then move the query. Which observations
    are similar to that query? Change the length scale, add one observation
    at $s=0.90$, and compare with a basis that already contains the powers
    $s^{-12}$ and $s^{-6}$. Explain which change supplied new evidence and
    which supplied a different assumption.
    """)
    return


@app.cell
def _(mo):
    query = mo.ui.slider(.20, 2.2, step=.01, value=.40, show_value=True, label="Query separation s")
    length = mo.ui.slider(.05, .50, step=.01, value=.16, show_value=True, label="Kernel length scale ℓ")
    log_delta = mo.ui.slider(-8, -1, step=1, value=-6, show_value=True, label="log₁₀ of regularisation strength δ")
    extra = mo.ui.checkbox(value=False, label="Add a noiseless observation at s = 0.90")
    physical = mo.ui.checkbox(value=False, label="Show the fitted physical basis")
    mo.vstack([query, length, log_delta, extra, physical])
    return query, length, log_delta, extra, physical


@app.cell
def _(np):
    def energy(s):
        s = np.asarray(s, dtype=float)
        return 4 * (s**-12 - s**-6)

    def kernel(a, b, scale):
        return np.exp(-.5 * ((np.asarray(a)[:, None] - np.asarray(b)[None, :]) / scale)**2)

    return energy, kernel


@app.cell
def _(energy, extra, kernel, length, log_delta, np):
    train_s = np.linspace(.95, 2., 18)
    if extra.value:
        train_s = np.sort(np.append(train_s, .90))
    train_u = energy(train_s)
    gram = kernel(train_s, train_s, length.value)
    delta = 10.**log_delta.value
    alpha = np.linalg.solve(gram + delta*np.eye(len(train_s)), train_u)
    physical_weights = np.linalg.lstsq(np.column_stack([train_s**-12, train_s**-6]), train_u, rcond=None)[0]
    return train_s, train_u, gram, delta, alpha, physical_weights


@app.cell
def _(alpha, energy, kernel, length, np, physical_weights, query, train_s):
    grid = np.linspace(.20, 2.2, 501)
    prediction = kernel(grid, train_s, length.value) @ alpha
    similarities = kernel([query.value], train_s, length.value)[0]
    contributions = similarities * alpha
    query_prediction = float(contributions.sum())
    physical_prediction = np.column_stack([grid**-12, grid**-6]) @ physical_weights
    reference_at_query = float(energy(query.value))
    return grid, prediction, similarities, contributions, query_prediction, physical_prediction, reference_at_query


@app.cell(hide_code=True)
def _(contributions, energy, grid, mo, np, physical, physical_prediction, plt,
      prediction, query, query_prediction, reference_at_query, similarities, train_s, train_u):
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.5))
    _axes[0].plot(grid, energy(grid), '--', color='#17252f', label='LJ reference')
    _axes[0].plot(grid, prediction, color='#842c43', label='RBF kernel fit')
    _axes[0].scatter(train_s, train_u, color='#17252f', s=22, label='Training observations')
    if physical.value:
        _axes[0].plot(grid, physical_prediction, color='#186d74', alpha=.7, label='Fitted physical basis')
    _axes[0].axvline(query.value, color='#52616b', ls=':')
    _axes[0].set(xlim=(.2,2.2), ylim=(-2,35), xlabel=r'Separation $s=r/\sigma$', ylabel=r'Energy $u=U/\epsilon$')
    _axes[0].legend(fontsize=8, loc='upper right')
    _axes[1].stem(train_s, similarities, linefmt='#186d74', markerfmt='o', basefmt=' ')
    _axes[1].set(xlim=(.2,2.2),ylim=(0,1.05),xlabel='Training input sᵢ',ylabel='Similarity k(query, sᵢ)')
    _axes[1].axvline(query.value,color='#52616b',ls=':')
    _fig.tight_layout()
    plt.close(_fig)
    mo.vstack([_fig, mo.md(rf"""
    At **s = {query.value:.2f}**, the RBF prediction is **{query_prediction:.4f}**.
    The known reference is **{reference_at_query:.4f}** in reduced energy units.
    The plot keeps a fixed vertical range of −2 to 35; values outside it remain
    in the calculation. The oracle reference is available because this is a
    generated example, not because the fitted model knows the potential.

    The prediction adds signed contributions $\alpha_i k(s,s_i)$.
    Their sum is **{np.sum(contributions):.4f}**. The kernel values alone are
    not prediction weights normalised to sum to one.
    """)])
    return


@app.cell(hide_code=True)
def _(delta, mo, physical_weights):
    mo.md(rf"""
    ## What did we assume?

    This model has a zero baseline, a Gaussian kernel with the displayed length
    scale, and matrix regularisation strength $\delta={delta:g}$:

    $$(K+\delta I)\alpha=\mathbf{{u}},\qquad
    \hat u(s)=\sum_i\alpha_i k(s,s_i).$$

    With mean squared error plus $\lambda$ times the squared feature-space norm,
    $\delta=n\lambda$. Moving only the query keeps the fit unchanged. Changing
    the length scale, penalty, or observations refits the coefficients.

    The physical basis fits $w_1s^{{-12}}+w_2s^{{-6}}$. Here the coefficients are
    **{physical_weights[0]:.6f}** and **{physical_weights[1]:.6f}**. We supplied
    exactly the function family that generated these noiseless values. Its
    success illustrates the value of a correct assumption, not its validity
    for every molecular interaction.

    There is no uncertainty band: kernel ridge regression supplies a point
    estimate. A Gaussian-process interpretation would require explicit prior
    and noise assumptions. There is also no model-selection or final-test
    score here. Inspecting the oracle is for understanding the example.

    **Explain:** Which evidence would you collect before using this predictor
    in a molecular simulation that might enter the short-distance region?
    """)
    return


if __name__ == "__main__":
    app.run()
