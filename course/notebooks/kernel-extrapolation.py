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
def _(mo):
    mo.md(r"""
    ## Your turn: predict from the nearest neighbours (about 5 minutes)

    Before kernels, we predicted with **k nearest neighbours**: take the $k$
    training separations closest to the query and average their energies,
    $\hat u(s)=\frac1k\sum_{i\in N_k(s)}u_i$. Complete `knn_predict` in the next
    cell. The check below tests it and then draws your model next to the
    kernel fit. Predict first: what will it do outside the training data?
    """)
    return


@app.cell
def _(np):
    def knn_predict(query, train_s, train_u, k=3):
        distances = np.abs(train_s - query)
        # 1. Find the indices of the k smallest distances (hint: np.argsort)
        # 2. Return the mean of train_u at those indices
        return None

    return (knn_predict,)


@app.cell
def _(mo):
    neighbours = mo.ui.slider(1, 10, value=3, step=1, show_value=True, label="Number of neighbours k")
    neighbours
    return (neighbours,)


@app.cell
def _(energy, grid, knn_predict, mo, neighbours, np, plt, prediction, query, train_s, train_u):
    def _reference(q, k):
        return float(np.mean(train_u[np.argsort(np.abs(train_s - q))[:k]]))

    _solution = mo.accordion({"Show one solution (try first)": mo.md("\n".join([
        "```python",
        "def knn_predict(query, train_s, train_u, k=3):",
        "    distances = np.abs(train_s - query)",
        "    nearest = np.argsort(distances)[:k]",
        "    return np.mean(train_u[nearest])",
        "```"]))})
    _tests = [(0.40, 3), (1.23, 3), (1.50, 1), (2.10, 4)]
    if knn_predict(1.5, train_s, train_u, 3) is None:
        _out = mo.callout(mo.md("**Not done yet.** Complete the two steps in the cell above and replace `return None`."), kind="neutral")
    else:
        try:
            _yours = [float(np.squeeze(knn_predict(_q, train_s, train_u, _k))) for _q, _k in _tests]
        except (TypeError, ValueError):
            _yours = None
        if _yours is None:
            _out = mo.callout(mo.md("Your function should return **one number**: the mean energy of the k nearest observations."), kind="warn")
        elif not all(np.isclose(_y, _reference(_q, _k)) for _y, (_q, _k) in zip(_yours, _tests)):
            _near = np.sort(train_s[np.argsort(np.abs(train_s - 1.23))[:3]])
            _out = mo.callout(mo.md(f"**Not yet.** At s = 1.23 with k = 3 you return {_yours[1]:.4f}. The three nearest training "
                                    f"separations are {', '.join(f'{v:.3f}' for v in _near)}: average **their energies**, "
                                    "not the distances or the separations."), kind="warn")
        else:
            _k = neighbours.value
            _knn = [knn_predict(_s, train_s, train_u, _k) for _s in grid]
            _fig, _ax = plt.subplots(figsize=(8, 3.8))
            _ax.plot(grid, energy(grid), '--', color='#17252f', label='LJ reference')
            _ax.plot(grid, prediction, color='#842c43', label='RBF kernel fit')
            _ax.plot(grid, _knn, color='#186d74', lw=2, label=f'Your kNN, k = {_k}')
            _ax.scatter(train_s, train_u, color='#17252f', s=18, zorder=3)
            _ax.axvline(query.value, color='#52616b', ls=':')
            _ax.set(xlim=(.2, 2.2), ylim=(-2, 35), xlabel=r'Separation $s=r/\sigma$', ylabel=r'Energy $u=U/\epsilon$')
            _ax.legend(fontsize=8, loc='upper right'); _fig.tight_layout(); plt.close(_fig)
            _out = mo.vstack([mo.callout(mo.md("**Correct:** your function passes the checks."), kind="success"), _fig, mo.md(
                f"At the query **s = {query.value:.2f}**: your kNN predicts **{knn_predict(query.value, train_s, train_u, _k):.3f}**, "
                f"the kernel **{float(np.interp(query.value, grid, prediction)):.3f}**, the reference **{float(energy(query.value)):.3f}**.\n\n"
                "Why does the kNN curve move in steps? What does it predict everywhere to the left of the data, "
                "and what does the kernel predict there? Both are assumptions about unobserved separations: name each one.")])
    mo.vstack([_out, _solution])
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
