HBR with ZINB likelihood
========================

.. container:: notebook-download

   :download:`Download Jupyter notebook <notebooks/15_HBR_ZINB.ipynb>`

This tutorial shows you how you can use HBR to model zero inflated
negative binomial (ZINB) distributed data. ZINB data might come from
questionnaires, for example in measures of substance use, where many
participants report no use while others report varying levels of use.

Generate simulated data
-----------------------

.. code:: ipython3

    import numpy as np
    import pandas as pd
    import pymc as pm
    
    rng = np.random.default_rng(42)
    
    n = 2000  # Small sample size to run notebook fast
    
    # Age varies in months from 108 to 132 (roughly 9 to 11 years old)
    age_months = rng.integers(108, 133, size=n)
    sex = np.where(rng.binomial(1, 0.52, size=n) == 1, "F", "M")
    site = np.array([f"site{i}" for i in rng.integers(0, 21, size=n)])
    
    # Standardise age and site so the coefficients below are on a comparable scale
    age_z = (age_months - age_months.mean()) / age_months.std()
    site_id = np.array([int(s[4:]) for s in site])
    site_z = (site_id - site_id.mean()) / site_id.std()

A ZINB draw has two steps: first decide whether the subject can draw
from a negative binomial (probability ``psi``), then, if so, draw a
count from a negative binomial with mean ``mu`` and shape ``alpha``. The
subjects that can’t draw from a negative binomial (``1-psi1``) are the
ones that get only zeros (zero inflation)

Let’s simulate ``mu``, ``psi`` and ``alpha``:

.. code:: ipython3

    # NB mean (mu): linear in age, sex and site on the log scale.
    eta_mu = 1.2 + 0.35 * age_z + 0.25 * (sex == "F") + 0.08 * site_z
    mu = np.clip(np.exp(eta_mu), 0.1, 16.0)  # exp() makes the mean positive
    
    # NB mixing weight (psi) on the logit scale.
    eta_psi = 1.0 - 0.2 * age_z - 0.1 * (sex == "F") - 0.10 * (site_id == 0)
    # inverse logit -> probability
    psi = np.clip(
        1 / (1 + np.exp(-eta_psi)), 0.70, 0.98
    )  # structural zeros are (1 - psi), so here roughly 2-30% of the sample.
    
    # NB shape parameter (alpha)
    alpha = 2.5
    
    # Draw straight from PyMC so the data matches the fitted likelihood exactly.
    y = pm.draw(
        pm.ZeroInflatedNegativeBinomial.dist(psi=psi, mu=mu, alpha=alpha),
        random_seed=42,
    ).astype(int)
    
    # One row per subject. mu, psi and alpha are the ground truth we can compare the fit against.
    df = pd.DataFrame(
        {
            "age": age_months,
            "sex": sex,
            "site": site,
            "age_z": age_z,
            "mu": mu,
            "psi": psi,
            "alpha": alpha,
            "y": y,
        }
    )
    
    # Sanity checks on the simulated data
    summary = pd.Series(
        {
            "n": n,
            "age_mean": age_months.mean(),
            "sex_male_prop": (sex == "M").mean(),
            "mean_mu": mu.mean(),
            "mean_psi": psi.mean(),
            # the fraction who were never in the running for a non-zero count (eg healthy subjects)
            "structural_zero_rate": (1 - psi).mean(),
            # the fraction of people who scored 0 (eg the healthy ones above, PLUS patients
            # who happened to score 0 this time)
            "zero_rate": (y == 0).mean(),
            "mean_y": y.mean(),
            "expected_mean_psi_mu": (
                psi * mu
            ).mean(),  # theoretical ZINB mean, should be close to mean_y
            "var_y": y.var(),  # much larger than mean_y: a Poisson would not fit these data
            "max_y": y.max(),
        }
    )
    summary




.. code:: text

    n                       2000.000000
    age_mean                 120.004500
    sex_male_prop              0.475500
    mean_mu                    4.073324
    mean_psi                   0.728246
    structural_zero_rate       0.271754
    zero_rate                  0.357500
    mean_y                     2.938000
    expected_mean_psi_mu       2.927550
    var_y                     14.333156
    max_y                     41.000000
    dtype: float64



The table shows that 35.75% (``zero_rate = 0.3775``) of subjects scored
zero. Of those, ~ 27% (``structural_zeros = 0.27``) are structural zeros
coming from the zero inflated component. The remaining ~8.75% are
sampling zeros, subjects in the negative binomial component whose draw
happened to land on 0.

Plot simulated data
-------------------

.. code:: ipython3

    import matplotlib.pyplot as plt
    import seaborn as sns
    
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df["y"], discrete=True, ax=ax, color="steelblue", edgecolor="white")
    ax.set_title("Simulated ZINB outcome distribution")
    ax.set_xlabel("Count outcome")
    ax.set_ylabel("Frequency")
    ax.set_xlim(0, np.quantile(df["y"], 0.99))
    ax.axvline(
        df["y"].mean(),
        color="crimson",
        linestyle="--",
        linewidth=2,
        label=f"Mean = {df['y'].mean():.2f}",
    )
    ax.legend()
    plt.tight_layout()
    plt.show()



.. image:: 15_HBR_ZINB_files/15_HBR_ZINB_6_0.png


Set up PCNtoolkit
-----------------

.. code:: ipython3

    import logging
    import warnings
    
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    
    import pcntoolkit.util.output
    from pcntoolkit import (
        HBR,
        NormativeModel,
        NormData,
        ZeroInflatedNegativeBinomialLikelihood,
        make_prior,
        plot_centiles_advanced,
    )
    
    sns.set_style("darkgrid")
    
    # Suppress some annoying warnings and logs
    pymc_logger = logging.getLogger("pymc")
    
    pymc_logger.setLevel(logging.WARNING)
    pymc_logger.propagate = False
    
    warnings.simplefilter(action="ignore", category=FutureWarning)
    pd.options.mode.chained_assignment = None  # default='warn'
    pcntoolkit.util.output.Output.set_show_messages(False)


.. code:: text

    /tmp/ipykernel_3236/2986618348.py:28: Pandas4Warning: The 'mode.chained_assignment' option is deprecated. It has had no effect since pandas 3.0, which removed the SettingWithCopyWarning it controlled. Chained assignment now emits a ChainedAssignmentError warning instead; use warnings.filterwarnings with category=ChainedAssignmentError to silence or escalate it. This option will be removed in pandas 4.0.
      pd.options.mode.chained_assignment = None  # default='warn'


Build and visualise NormData
----------------------------

.. code:: ipython3

    
    covariate_cols = ["age"]
    batch_effects = ["sex", "site"]
    response_variables = ["y"]
    
    # Make sure categories / numeric types are sensible
    df = df.copy()
    df["age"] = df["age"].astype(int)
    df["sex"] = df["sex"].astype(str)
    df["site"] = df["site"].astype(str)
    df["y"] = df["y"].astype(int)
    
    print(df)
    
    # Build NormData
    norm_data = NormData.from_dataframe(
        name="ZINB_CBCL_sim",
        dataframe=df,
        covariates=covariate_cols,
        batch_effects=batch_effects,
        response_vars=response_variables,
        remove_outliers=True,
        z_threshold=10,
    )
    
    # Split into train and test
    train, test = norm_data.train_test_split()
    
    # Visualize the train data
    features_to_model = response_variables
    feature_to_plot = features_to_model[0]
    df = train.to_dataframe()
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    
    sns.countplot(
        data=df,
        y=("batch_effects", "site"),
        hue=("batch_effects", "sex"),
        ax=ax[0],
        orient="h",
    )
    ax[0].legend(title="Sex")
    ax[0].set_title("Count of sites")
    ax[0].set_xlabel("Count")
    ax[0].set_ylabel("Site")
    
    
    sns.scatterplot(
        data=df,
        x=("X", "age"),
        y=("Y", feature_to_plot),
        hue=("batch_effects", "site"),
        style=("batch_effects", "sex"),
        ax=ax[1],
    )
    ax[1].legend([], [])
    ax[1].set_title(f"Scatter plot of age vs {feature_to_plot}")
    ax[1].set_xlabel("Age")
    ax[1].set_ylabel(feature_to_plot)
    
    print(norm_data.batch_effects)


.. code:: text

    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/dataio/norm_data.py:464: UserWarning: No grouping was set for outlier removal, so thresholds are computed across all rows and site differences are ignored. Consider remove_outliers_group_by=['site'] (if available) or your site column.
      dataframe = cls.remove_outliers(


.. code:: text

          age sex    site     age_z        mu       psi  alpha  y
    0     110   F  site13 -1.382274  2.747225  0.764310    2.5  0
    1     127   F  site17  0.966535  6.591107  0.700000    2.5  4
    2     124   F  site13  0.552039  5.406494  0.700000    2.5  0
    3     118   F  site12 -0.276952  3.991600  0.722198    2.5  2
    4     118   M   site9 -0.276952  2.987410  0.741809    2.5  4
    ...   ...  ..     ...       ...       ...       ...    ... ..
    1995  108   F   site9 -1.658604  2.365120  0.774120    2.5  1
    1996  121   M  site15  0.137543  3.739870  0.725616    2.5  0
    1997  132   F   site7  1.657361  7.351415  0.700000    2.5  0
    1998  115   M   site2 -0.691448  2.354906  0.757365    2.5  5
    1999  115   F   site3 -0.691448  3.064127  0.738520    2.5  0
    
    [2000 rows x 8 columns]
    <xarray.DataArray 'batch_effects' (observations: 1999, batch_effect_dims: 2)> Size: 96kB
    array([['F', 'site13'],
           ['F', 'site17'],
           ['F', 'site13'],
           ...,
           ['F', 'site7'],
           ['M', 'site2'],
           ['F', 'site3']], shape=(1999, 2), dtype='<U6')
    Coordinates:
      * observations       (observations) int64 16kB 0 1 2 3 ... 1995 1996 1997 1998
      * batch_effect_dims  (batch_effect_dims) <U4 32B 'sex' 'site'



.. image:: 15_HBR_ZINB_files/15_HBR_ZINB_10_2.png


HBR with ZINB likelihood
------------------------

In our HBR configuration below we dont use B-splines. The reason for
that is that the simulated data we created earlier are monotonic with
age (``eta_mu = 1.2 + 0.35 * age_z + ...``), so just a linear predictor
plus the softplus mapping in the HBR modelled ``mu`` is flexible enough.

.. code:: ipython3

    mu = make_prior(
        linear=True,
        slope=make_prior(dist_name="Normal", dist_params=(0.0, 5.0)),
        intercept=make_prior(
            random=True,  # random effects on the intercept for site and sex
            mu=make_prior(dist_name="Normal", dist_params=(0.0, 1.0)),
            sigma=make_prior(dist_name="Gamma", dist_params=(1.0, 1.0)),
        ),
        mapping="softplus",  # mu must be positive
    )
    
    alpha = make_prior(
        linear=True,
        slope=make_prior(dist_name="Normal", dist_params=(0.0, 1.0)),
        intercept=make_prior(dist_name="Normal", dist_params=(1.0, 1.0)),
        mapping="softplus",  # alpha must be positive
        mapping_params=(0.0, 2.0),
    )
    
    psi = make_prior(
        linear=True,
        slope=make_prior(dist_name="Normal", dist_params=(0, 1)),
        intercept=make_prior(dist_name="Normal", dist_params=(0, 1)),
        mapping="sigmoid",  # psi is a probability, must be in (0, 1)
    )
    
    likelihood = ZeroInflatedNegativeBinomialLikelihood(mu, alpha, psi)
    
    template_hbr = HBR(
        name="template",
        cores=4,
        progressbar=True,
        draws=1500,
        tune=500,
        chains=4,
        nuts_sampler="nutpie",
        likelihood=likelihood,
    )


.. code:: text

    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/util/output.py:401: UserWarning: Process: 3236 - 2026-12-02 17:31:33 - Passing ['draws', 'tune', 'cores', 'chains', 'nuts_sampler', 'progressbar'] directly to HBR(...) is deprecated. Use HBR(inference_method=MCMC(...)) instead.
      warnings.warn(message, category)


.. code:: ipython3

    model = NormativeModel(
        template_regression_model=template_hbr,
        savemodel=False,
        evaluate_model=False,
        saveresults=False,
        saveplots=False,
        # inscaler scales X (age), not Y. Age is a continuous covariate, so standardizing it is harmless
        inscaler="standardize",
        # outscaler scales Y. We must not apply the scaling here as
        # ZINB models counts, so Y must be non-negative and integer.
        outscaler="none",
    )
    
    model.fit_predict(train, test)



.. code:: text

    Output()



.. raw:: html

    <pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"></pre>





.. raw:: html

    <div><svg style="position: absolute; width: 0; height: 0; overflow: hidden">
    <defs>
    <symbol id="icon-database" viewBox="0 0 32 32">
    <path d="M16 0c-8.837 0-16 2.239-16 5v4c0 2.761 7.163 5 16 5s16-2.239 16-5v-4c0-2.761-7.163-5-16-5z"></path>
    <path d="M16 17c-8.837 0-16-2.239-16-5v6c0 2.761 7.163 5 16 5s16-2.239 16-5v-6c0 2.761-7.163 5-16 5z"></path>
    <path d="M16 26c-8.837 0-16-2.239-16-5v6c0 2.761 7.163 5 16 5s16-2.239 16-5v-6c0 2.761-7.163 5-16 5z"></path>
    </symbol>
    <symbol id="icon-file-text2" viewBox="0 0 32 32">
    <path d="M28.681 7.159c-0.694-0.947-1.662-2.053-2.724-3.116s-2.169-2.030-3.116-2.724c-1.612-1.182-2.393-1.319-2.841-1.319h-15.5c-1.378 0-2.5 1.121-2.5 2.5v27c0 1.378 1.122 2.5 2.5 2.5h23c1.378 0 2.5-1.122 2.5-2.5v-19.5c0-0.448-0.137-1.23-1.319-2.841zM24.543 5.457c0.959 0.959 1.712 1.825 2.268 2.543h-4.811v-4.811c0.718 0.556 1.584 1.309 2.543 2.268zM28 29.5c0 0.271-0.229 0.5-0.5 0.5h-23c-0.271 0-0.5-0.229-0.5-0.5v-27c0-0.271 0.229-0.5 0.5-0.5 0 0 15.499-0 15.5 0v7c0 0.552 0.448 1 1 1h7v19.5z"></path>
    <path d="M23 26h-14c-0.552 0-1-0.448-1-1s0.448-1 1-1h14c0.552 0 1 0.448 1 1s-0.448 1-1 1z"></path>
    <path d="M23 22h-14c-0.552 0-1-0.448-1-1s0.448-1 1-1h14c0.552 0 1 0.448 1 1s-0.448 1-1 1z"></path>
    <path d="M23 18h-14c-0.552 0-1-0.448-1-1s0.448-1 1-1h14c0.552 0 1 0.448 1 1s-0.448 1-1 1z"></path>
    </symbol>
    </defs>
    </svg>
    <style>/* CSS stylesheet for displaying xarray objects in notebooks */
    
    :root {
      --xr-font-color0: var(
        --jp-content-font-color0,
        var(--pst-color-text-base rgba(0, 0, 0, 1))
      );
      --xr-font-color2: var(
        --jp-content-font-color2,
        var(--pst-color-text-base, rgba(0, 0, 0, 0.54))
      );
      --xr-font-color3: var(
        --jp-content-font-color3,
        var(--pst-color-text-base, rgba(0, 0, 0, 0.38))
      );
      --xr-border-color: var(
        --jp-border-color2,
        hsl(from var(--pst-color-on-background, white) h s calc(l - 10))
      );
      --xr-disabled-color: var(
        --jp-layout-color3,
        hsl(from var(--pst-color-on-background, white) h s calc(l - 40))
      );
      --xr-background-color: var(
        --jp-layout-color0,
        var(--pst-color-on-background, white)
      );
      --xr-background-color-row-even: var(
        --jp-layout-color1,
        hsl(from var(--pst-color-on-background, white) h s calc(l - 5))
      );
      --xr-background-color-row-odd: var(
        --jp-layout-color2,
        hsl(from var(--pst-color-on-background, white) h s calc(l - 15))
      );
    }
    
    html[theme="dark"],
    html[data-theme="dark"],
    body[data-theme="dark"],
    body.vscode-dark {
      --xr-font-color0: var(
        --jp-content-font-color0,
        var(--pst-color-text-base, rgba(255, 255, 255, 1))
      );
      --xr-font-color2: var(
        --jp-content-font-color2,
        var(--pst-color-text-base, rgba(255, 255, 255, 0.54))
      );
      --xr-font-color3: var(
        --jp-content-font-color3,
        var(--pst-color-text-base, rgba(255, 255, 255, 0.38))
      );
      --xr-border-color: var(
        --jp-border-color2,
        hsl(from var(--pst-color-on-background, #111111) h s calc(l + 10))
      );
      --xr-disabled-color: var(
        --jp-layout-color3,
        hsl(from var(--pst-color-on-background, #111111) h s calc(l + 40))
      );
      --xr-background-color: var(
        --jp-layout-color0,
        var(--pst-color-on-background, #111111)
      );
      --xr-background-color-row-even: var(
        --jp-layout-color1,
        hsl(from var(--pst-color-on-background, #111111) h s calc(l + 5))
      );
      --xr-background-color-row-odd: var(
        --jp-layout-color2,
        hsl(from var(--pst-color-on-background, #111111) h s calc(l + 15))
      );
    }
    
    .xr-wrap {
      display: block !important;
      min-width: 300px;
      max-width: 700px;
      line-height: 1.6;
      padding-bottom: 4px;
    }
    
    .xr-text-repr-fallback {
      /* fallback to plain text repr when CSS is not injected (untrusted notebook) */
      display: none;
    }
    
    .xr-header {
      padding-top: 6px;
      padding-bottom: 6px;
    }
    
    .xr-header {
      border-bottom: solid 1px var(--xr-border-color);
      margin-bottom: 4px;
    }
    
    .xr-header > div,
    .xr-header > ul {
      display: inline;
      margin-top: 0;
      margin-bottom: 0;
    }
    
    .xr-obj-type,
    .xr-obj-name {
      margin-left: 2px;
      margin-right: 10px;
    }
    
    .xr-obj-type,
    .xr-group-box-contents > label {
      color: var(--xr-font-color2);
      display: block;
    }
    
    .xr-sections {
      padding-left: 0 !important;
      display: grid;
      grid-template-columns: 150px auto auto 1fr 0 20px 0 20px;
      margin-block-start: 0;
      margin-block-end: 0;
    }
    
    .xr-section-item {
      display: contents;
    }
    
    .xr-section-item > input,
    .xr-group-box-contents > input,
    .xr-array-wrap > input {
      display: block;
      opacity: 0;
      height: 0;
      margin: 0;
    }
    
    .xr-section-item > input + label,
    .xr-var-item > input + label {
      color: var(--xr-disabled-color);
    }
    
    .xr-section-item > input:enabled + label,
    .xr-var-item > input:enabled + label,
    .xr-array-wrap > input:enabled + label,
    .xr-group-box-contents > input:enabled + label {
      cursor: pointer;
      color: var(--xr-font-color2);
    }
    
    .xr-section-item > input:focus-visible + label,
    .xr-var-item > input:focus-visible + label,
    .xr-array-wrap > input:focus-visible + label,
    .xr-group-box-contents > input:focus-visible + label {
      outline: auto;
    }
    
    .xr-section-item > input:enabled + label:hover,
    .xr-var-item > input:enabled + label:hover,
    .xr-array-wrap > input:enabled + label:hover,
    .xr-group-box-contents > input:enabled + label:hover {
      color: var(--xr-font-color0);
    }
    
    .xr-section-summary {
      grid-column: 1;
      color: var(--xr-font-color2);
      font-weight: 500;
      white-space: nowrap;
    }
    
    .xr-section-summary > em {
      font-weight: normal;
    }
    
    .xr-span-grid {
      grid-column-end: -1;
    }
    
    .xr-section-summary > span {
      display: inline-block;
      padding-left: 0.3em;
    }
    
    .xr-group-box-contents > input:checked + label > span {
      display: inline-block;
      padding-left: 0.6em;
    }
    
    .xr-section-summary-in:disabled + label {
      color: var(--xr-font-color2);
    }
    
    .xr-section-summary-in + label:before {
      display: inline-block;
      content: "►";
      font-size: 11px;
      width: 15px;
      text-align: center;
    }
    
    .xr-section-summary-in:disabled + label:before {
      color: var(--xr-disabled-color);
    }
    
    .xr-section-summary-in:checked + label:before {
      content: "▼";
    }
    
    .xr-section-summary-in:checked + label > span {
      display: none;
    }
    
    .xr-section-summary,
    .xr-section-inline-details,
    .xr-group-box-contents > label {
      padding-top: 4px;
    }
    
    .xr-section-inline-details {
      grid-column: 2 / -1;
    }
    
    .xr-section-details {
      grid-column: 1 / -1;
      margin-top: 4px;
      margin-bottom: 5px;
    }
    
    .xr-section-summary-in ~ .xr-section-details {
      display: none;
    }
    
    .xr-section-summary-in:checked ~ .xr-section-details {
      display: contents;
    }
    
    .xr-children {
      display: inline-grid;
      grid-template-columns: 100%;
      grid-column: 1 / -1;
      padding-top: 4px;
    }
    
    .xr-group-box {
      display: inline-grid;
      grid-template-columns: 0px 30px auto;
    }
    
    .xr-group-box-vline {
      grid-column-start: 1;
      border-right: 0.2em solid;
      border-color: var(--xr-border-color);
      width: 0px;
    }
    
    .xr-group-box-hline {
      grid-column-start: 2;
      grid-row-start: 1;
      height: 1em;
      width: 26px;
      border-bottom: 0.2em solid;
      border-color: var(--xr-border-color);
    }
    
    .xr-group-box-contents {
      grid-column-start: 3;
      padding-bottom: 4px;
    }
    
    .xr-group-box-contents > label::before {
      content: "📂";
      padding-right: 0.3em;
    }
    
    .xr-group-box-contents > input:checked + label::before {
      content: "📁";
    }
    
    .xr-group-box-contents > input:checked + label {
      padding-bottom: 0px;
    }
    
    .xr-group-box-contents > input:checked ~ .xr-sections {
      display: none;
    }
    
    .xr-group-box-contents > input + label > span {
      display: none;
    }
    
    .xr-group-box-ellipsis {
      font-size: 1.4em;
      font-weight: 900;
      color: var(--xr-font-color2);
      letter-spacing: 0.15em;
      cursor: default;
    }
    
    .xr-array-wrap {
      grid-column: 1 / -1;
      display: grid;
      grid-template-columns: 20px auto;
    }
    
    .xr-array-wrap > label {
      grid-column: 1;
      vertical-align: top;
    }
    
    .xr-preview {
      color: var(--xr-font-color3);
    }
    
    .xr-array-preview,
    .xr-array-data {
      padding: 0 5px !important;
      grid-column: 2;
    }
    
    .xr-array-data,
    .xr-array-in:checked ~ .xr-array-preview {
      display: none;
    }
    
    .xr-array-in:checked ~ .xr-array-data,
    .xr-array-preview {
      display: inline-block;
    }
    
    .xr-dim-list {
      display: inline-block !important;
      list-style: none;
      padding: 0 !important;
      margin: 0;
    }
    
    .xr-dim-list li {
      display: inline-block;
      padding: 0;
      margin: 0;
    }
    
    .xr-dim-list:before {
      content: "(";
    }
    
    .xr-dim-list:after {
      content: ")";
    }
    
    .xr-dim-list li:not(:last-child):after {
      content: ",";
      padding-right: 5px;
    }
    
    .xr-has-index {
      font-weight: bold;
    }
    
    .xr-var-list,
    .xr-var-item {
      display: contents;
    }
    
    .xr-var-item > div,
    .xr-var-item label,
    .xr-var-item > .xr-var-name span {
      background-color: var(--xr-background-color-row-even);
      border-color: var(--xr-background-color-row-odd);
      margin-bottom: 0;
      padding-top: 2px;
    }
    
    .xr-var-item > .xr-var-name:hover span {
      padding-right: 5px;
    }
    
    .xr-var-list > li:nth-child(odd) > div,
    .xr-var-list > li:nth-child(odd) > label,
    .xr-var-list > li:nth-child(odd) > .xr-var-name span {
      background-color: var(--xr-background-color-row-odd);
      border-color: var(--xr-background-color-row-even);
    }
    
    .xr-var-name {
      grid-column: 1;
    }
    
    .xr-var-dims {
      grid-column: 2;
    }
    
    .xr-var-dtype {
      grid-column: 3;
      text-align: right;
      color: var(--xr-font-color2);
    }
    
    .xr-var-preview {
      grid-column: 4;
    }
    
    .xr-index-preview {
      grid-column: 2 / 5;
      color: var(--xr-font-color2);
    }
    
    .xr-var-name,
    .xr-var-dims,
    .xr-var-dtype,
    .xr-preview,
    .xr-attrs dt {
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      padding-right: 10px;
    }
    
    .xr-var-name:hover,
    .xr-var-dims:hover,
    .xr-var-dtype:hover,
    .xr-attrs dt:hover {
      overflow: visible;
      width: auto;
      z-index: 1;
    }
    
    .xr-var-attrs,
    .xr-var-data,
    .xr-index-data {
      display: none;
      border-top: 2px dotted var(--xr-background-color);
      padding-bottom: 20px !important;
      padding-top: 10px !important;
    }
    
    .xr-var-attrs-in + label,
    .xr-var-data-in + label,
    .xr-index-data-in + label {
      padding: 0 1px;
    }
    
    .xr-var-attrs-in:checked ~ .xr-var-attrs,
    .xr-var-data-in:checked ~ .xr-var-data,
    .xr-index-data-in:checked ~ .xr-index-data {
      display: block;
    }
    
    .xr-var-data > table {
      float: right;
    }
    
    .xr-var-data > pre,
    .xr-index-data > pre,
    .xr-var-data > table > tbody > tr {
      background-color: transparent !important;
    }
    
    .xr-var-name span,
    .xr-var-data,
    .xr-index-name div,
    .xr-index-data,
    .xr-attrs {
      padding-left: 25px !important;
    }
    
    .xr-attrs,
    .xr-var-attrs,
    .xr-var-data,
    .xr-index-data {
      grid-column: 1 / -1;
    }
    
    dl.xr-attrs {
      padding: 0;
      margin: 0;
      display: grid;
      grid-template-columns: 125px auto;
    }
    
    .xr-attrs dt,
    .xr-attrs dd {
      padding: 0;
      margin: 0;
      float: left;
      padding-right: 10px;
      width: auto;
    }
    
    .xr-attrs dt {
      font-weight: normal;
      grid-column: 1;
    }
    
    .xr-attrs dt:hover span {
      display: inline-block;
      background: var(--xr-background-color);
      padding-right: 10px;
    }
    
    .xr-attrs dd {
      grid-column: 2;
      white-space: pre-wrap;
      word-break: break-all;
    }
    
    .xr-icon-database,
    .xr-icon-file-text2,
    .xr-no-icon {
      display: inline-block;
      vertical-align: middle;
      width: 1em;
      height: 1.5em !important;
      stroke-width: 0;
      stroke: currentColor;
      fill: currentColor;
    }
    
    .xr-var-attrs-in:checked + label > .xr-icon-file-text2,
    .xr-var-data-in:checked + label > .xr-icon-database,
    .xr-index-data-in:checked + label > .xr-icon-database {
      color: var(--xr-font-color0);
      filter: drop-shadow(1px 1px 5px var(--xr-font-color2));
      stroke-width: 0.8px;
    }
    </style><pre class='xr-text-repr-fallback'>&lt;xarray.NormData&gt; Size: 61kB
    Dimensions:            (observations: 400, response_vars: 1, covariates: 1,
                            batch_effect_dims: 2, centile: 5)
    Coordinates:
      * observations       (observations) int64 3kB 1176 1275 1689 ... 745 690 95
      * response_vars      (response_vars) &lt;U1 4B &#x27;y&#x27;
      * covariates         (covariates) &lt;U3 12B &#x27;age&#x27;
      * batch_effect_dims  (batch_effect_dims) &lt;U4 32B &#x27;sex&#x27; &#x27;site&#x27;
      * centile            (centile) float64 40B 0.05 0.25 0.5 0.75 0.95
    Data variables:
        subject_ids        (observations) int64 3kB 1176 1275 1689 ... 745 690 95
        Y                  (observations, response_vars) float64 3kB 1.0 5.0 ... 3.0
        X                  (observations, covariates) float64 3kB 115.0 ... 115.0
        batch_effects      (observations, batch_effect_dims) &lt;U6 19kB &#x27;F&#x27; ... &#x27;si...
        Z                  (observations, response_vars) float64 3kB -0.2277 ... ...
        centiles           (centile, observations, response_vars) float64 16kB 0....
        baseline_logp      (observations, response_vars) float64 3kB -2.404 ... -...
        logp               (observations, response_vars) float64 3kB -2.084 ... -...
        Yhat               (observations, response_vars) float64 3kB 2.539 ... 2.584
    Attributes:
        real_ids:                       False
        is_scaled:                      False
        name:                           ZINB_CBCL_sim_test
        unique_batch_effects:           {np.str_(&#x27;sex&#x27;): [&#x27;F&#x27;, &#x27;M&#x27;], np.str_(&#x27;sit...
        batch_effect_counts:            defaultdict(&lt;function NormData.register_b...
        covariate_ranges:               {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 13...
        batch_effect_covariate_ranges:  {np.str_(&#x27;sex&#x27;): {&#x27;F&#x27;: {np.str_(&#x27;age&#x27;): {...</pre><div class='xr-wrap' style='display:none'><div class='xr-header'><div class='xr-obj-type'>xarray.NormData</div></div><ul class='xr-sections'><li class='xr-section-item'><input id='section-5dac6d30-4b15-4614-8d8e-eb16f84e958a' class='xr-section-summary-in' type='checkbox' disabled /><label for='section-5dac6d30-4b15-4614-8d8e-eb16f84e958a' class='xr-section-summary'>Dimensions:</label><div class='xr-section-inline-details'><ul class='xr-dim-list'><li><span class='xr-has-index'>observations</span>: 400</li><li><span class='xr-has-index'>response_vars</span>: 1</li><li><span class='xr-has-index'>covariates</span>: 1</li><li><span class='xr-has-index'>batch_effect_dims</span>: 2</li><li><span class='xr-has-index'>centile</span>: 5</li></ul></div></li><li class='xr-section-item'><input id='section-ff454a9f-529d-44d9-a839-16f0923eb692' class='xr-section-summary-in' type='checkbox' checked /><label for='section-ff454a9f-529d-44d9-a839-16f0923eb692' class='xr-section-summary' title='Expand/collapse section'>Coordinates: <span>(5)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><ul class='xr-var-list'><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>observations</span></div><div class='xr-var-dims'>(observations)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>1176 1275 1689 159 ... 745 690 95</div><input id='attrs-8cd1a406-b05c-47b9-8edf-8fd17d5a4cfb' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-8cd1a406-b05c-47b9-8edf-8fd17d5a4cfb' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-614d4b68-40a6-4326-bab9-31198e9f21d0' class='xr-var-data-in' type='checkbox'><label for='data-614d4b68-40a6-4326-bab9-31198e9f21d0' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([1176, 1275, 1689, ...,  745,  690,   95], shape=(400,))</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>response_vars</span></div><div class='xr-var-dims'>(response_vars)</div><div class='xr-var-dtype'>&lt;U1</div><div class='xr-var-preview xr-preview'>&#x27;y&#x27;</div><input id='attrs-a963524f-10bb-4d2a-bce0-486ea7ef4415' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-a963524f-10bb-4d2a-bce0-486ea7ef4415' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-8bb6c49f-c8d2-4887-8b95-8ce4ba7cc764' class='xr-var-data-in' type='checkbox'><label for='data-8bb6c49f-c8d2-4887-8b95-8ce4ba7cc764' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([&#x27;y&#x27;], dtype=&#x27;&lt;U1&#x27;)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>covariates</span></div><div class='xr-var-dims'>(covariates)</div><div class='xr-var-dtype'>&lt;U3</div><div class='xr-var-preview xr-preview'>&#x27;age&#x27;</div><input id='attrs-27e8abf8-bec4-484f-a150-9dbdb6111190' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-27e8abf8-bec4-484f-a150-9dbdb6111190' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-8d2d7eb1-9cdd-420f-afae-9c9f5424fb25' class='xr-var-data-in' type='checkbox'><label for='data-8d2d7eb1-9cdd-420f-afae-9c9f5424fb25' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([&#x27;age&#x27;], dtype=&#x27;&lt;U3&#x27;)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>batch_effect_dims</span></div><div class='xr-var-dims'>(batch_effect_dims)</div><div class='xr-var-dtype'>&lt;U4</div><div class='xr-var-preview xr-preview'>&#x27;sex&#x27; &#x27;site&#x27;</div><input id='attrs-bb90bb33-596f-4872-b7f4-2e99cbcddc97' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-bb90bb33-596f-4872-b7f4-2e99cbcddc97' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-a606b358-8526-4389-b07e-539c2cf0364c' class='xr-var-data-in' type='checkbox'><label for='data-a606b358-8526-4389-b07e-539c2cf0364c' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([&#x27;sex&#x27;, &#x27;site&#x27;], dtype=&#x27;&lt;U4&#x27;)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>centile</span></div><div class='xr-var-dims'>(centile)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>0.05 0.25 0.5 0.75 0.95</div><input id='attrs-94e3c61d-ac88-478f-ac53-df80119bdbe8' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-94e3c61d-ac88-478f-ac53-df80119bdbe8' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-a10cdde5-5aa1-42af-af62-5ca20f21415e' class='xr-var-data-in' type='checkbox'><label for='data-a10cdde5-5aa1-42af-af62-5ca20f21415e' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([0.05, 0.25, 0.5 , 0.75, 0.95])</pre></div></li></ul></div></li><li class='xr-section-item'><input id='section-fe6e8799-5bbb-44ea-9bc6-c6cf12e59dd6' class='xr-section-summary-in' type='checkbox' checked /><label for='section-fe6e8799-5bbb-44ea-9bc6-c6cf12e59dd6' class='xr-section-summary' title='Expand/collapse section'>Data variables: <span>(9)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><ul class='xr-var-list'><li class='xr-var-item'><div class='xr-var-name'><span>subject_ids</span></div><div class='xr-var-dims'>(observations)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>1176 1275 1689 159 ... 745 690 95</div><input id='attrs-77ebab77-f2b4-4470-953e-682eaa499086' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-77ebab77-f2b4-4470-953e-682eaa499086' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-5b785614-9d4e-4912-b5e5-58685e6dfadf' class='xr-var-data-in' type='checkbox'><label for='data-5b785614-9d4e-4912-b5e5-58685e6dfadf' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([1176, 1275, 1689,  159,  609, 1598,  826,  860, 1646, 1948, 1701,
            524,  440,  611, 1029, 1099,  331, 1597, 1679,  968, 1153, 1871,
            343,  938, 1332, 1220, 1470, 1271, 1772, 1453,  656,  820, 1599,
           1573, 1038, 1716, 1319, 1053,  999,  887, 1692,  956, 1821, 1287,
           1376,  547, 1294,  503, 1975, 1442, 1874, 1662, 1468, 1637,  894,
            567,  759, 1363,  799, 1487,  940, 1329,  770, 1648, 1493,   18,
             47,  677, 1900, 1473, 1669, 1400, 1203, 1915, 1228, 1739,  715,
            898, 1133,  311, 1240,   71,  508, 1450,  496, 1273,  396,  950,
           1604,  967, 1747,  699, 1388, 1585,  150,  403, 1274, 1164,  880,
           1588, 1693,  316, 1386,   33,  528, 1278, 1189,  174, 1550,  432,
           1066, 1179, 1349, 1611,  416, 1837,  680, 1034,   88,   50, 1795,
            472,  342,  970,  446,  151,  207, 1781,  652,  543,   68,  739,
           1091,  105,  175,  488, 1625, 1056,  426,  513,  570, 1564,  362,
            676, 1187,  140, 1556, 1740,  842, 1835, 1375,  772, 1784,  788,
            201,  473,  531, 1151,   92,  829,  993, 1723,  587,  490,    5,
            430, 1862, 1299, 1334,   78,  282, 1799, 1816, 1079, 1590, 1419,
            391, 1180,  838,  108,  225,   38, 1705,  945,  542, 1817, 1454,
           1397, 1930,   14,  106,  905, 1763,  845, 1536,  626,  405,  123,
            452,  816,  254, 1433,  933,  377,  424, 1430,  388,   83, 1347,
            195,  687,  110,  832,  299,  121, 1057,  442,  936, 1227, 1225,
           1264,  283, 1383,  710,  685, 1992,  131,  911, 1657,  815, 1774,
            439,  713, 1165, 1371, 1488, 1842, 1512, 1687, 1126, 1142, 1113,
           1144,  892, 1495,  557,  241,   55, 1535,  351,  787,  754,  667,
            431,  292, 1425,  748,  897,    0, 1858, 1777, 1630, 1755,  698,
            696,  862,  198, 1843, 1421,  458,  449,  232,   39, 1462, 1435,
            835,  951, 1895,  145,  453, 1382,  532, 1420, 1022, 1399, 1572,
            192, 1279,  463,  395,  738, 1221,  876,   82,  960,  536, 1013,
            775, 1920,  369, 1513, 1303, 1480, 1822,  907, 1031,  177, 1767,
            529, 1761,  413,  373,  612, 1810,  265, 1809, 1643, 1297,  964,
           1521, 1593,  918, 1484, 1323, 1324,  457,  574, 1283, 1802, 1603,
           1348,  812, 1311,  333,  769, 1213,  869,   99,  367, 1069,  294,
            846, 1614, 1017,   57, 1892,  213, 1891,  382, 1945, 1389,   13,
           1619, 1737,  825,   80,  153,  112, 1982, 1870, 1771, 1024, 1671,
            471, 1808, 1058, 1670,  422,  980,  885, 1083, 1594,  697, 1407,
           1672, 1559, 1944,  888,  857,  584, 1560, 1070,  837, 1238, 1015,
           1847,    2, 1111, 1352,  903, 1087,   34, 1875, 1232, 1681,  148,
            417,  745,  690,   95])</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>Y</span></div><div class='xr-var-dims'>(observations, response_vars)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>1.0 5.0 8.0 3.0 ... 4.0 0.0 0.0 3.0</div><input id='attrs-b3138e3d-c7ad-4386-8cf5-ed1c37dda01a' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-b3138e3d-c7ad-4386-8cf5-ed1c37dda01a' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-c7c0a0f9-5cb5-4ec4-8799-379726d948c8' class='xr-var-data-in' type='checkbox'><label for='data-c7c0a0f9-5cb5-4ec4-8799-379726d948c8' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([[ 1.],
           [ 5.],
           [ 8.],
           [ 3.],
           [14.],
           [ 3.],
           [ 6.],
           [ 0.],
           [ 0.],
           [ 4.],
           [ 2.],
           [ 0.],
           [11.],
           [ 4.],
           [ 4.],
           [ 2.],
           [ 1.],
           [ 9.],
           [ 0.],
           [ 7.],
    ...
           [ 1.],
           [ 3.],
           [ 1.],
           [ 0.],
           [ 6.],
           [ 0.],
           [ 0.],
           [ 0.],
           [ 7.],
           [ 2.],
           [ 2.],
           [ 0.],
           [ 9.],
           [ 1.],
           [ 3.],
           [10.],
           [ 4.],
           [ 0.],
           [ 0.],
           [ 3.]])</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>X</span></div><div class='xr-var-dims'>(observations, covariates)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>115.0 125.0 110.0 ... 132.0 115.0</div><input id='attrs-85f77c73-3fb2-4eaf-9dcc-dcd2691b391b' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-85f77c73-3fb2-4eaf-9dcc-dcd2691b391b' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-65e923f2-eb1a-49fb-8f6e-5fa40ec78fac' class='xr-var-data-in' type='checkbox'><label for='data-65e923f2-eb1a-49fb-8f6e-5fa40ec78fac' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([[115.],
           [125.],
           [110.],
           [127.],
           [129.],
           [129.],
           [125.],
           [132.],
           [116.],
           [116.],
           [112.],
           [115.],
           [132.],
           [119.],
           [116.],
           [118.],
           [117.],
           [126.],
           [120.],
           [131.],
    ...
           [115.],
           [124.],
           [112.],
           [115.],
           [128.],
           [121.],
           [124.],
           [113.],
           [120.],
           [130.],
           [132.],
           [130.],
           [113.],
           [132.],
           [108.],
           [128.],
           [111.],
           [117.],
           [132.],
           [115.]])</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>batch_effects</span></div><div class='xr-var-dims'>(observations, batch_effect_dims)</div><div class='xr-var-dtype'>&lt;U6</div><div class='xr-var-preview xr-preview'>&#x27;F&#x27; &#x27;site15&#x27; &#x27;F&#x27; ... &#x27;F&#x27; &#x27;site13&#x27;</div><input id='attrs-5b8664e9-9693-491a-b132-c55ba0bfbb6f' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-5b8664e9-9693-491a-b132-c55ba0bfbb6f' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-64aa2f7a-b1fd-4c00-92e1-09431ebe4ad4' class='xr-var-data-in' type='checkbox'><label for='data-64aa2f7a-b1fd-4c00-92e1-09431ebe4ad4' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([[&#x27;F&#x27;, &#x27;site15&#x27;],
           [&#x27;F&#x27;, &#x27;site4&#x27;],
           [&#x27;F&#x27;, &#x27;site20&#x27;],
           [&#x27;M&#x27;, &#x27;site5&#x27;],
           [&#x27;F&#x27;, &#x27;site15&#x27;],
           [&#x27;M&#x27;, &#x27;site0&#x27;],
           [&#x27;F&#x27;, &#x27;site11&#x27;],
           [&#x27;M&#x27;, &#x27;site15&#x27;],
           [&#x27;M&#x27;, &#x27;site11&#x27;],
           [&#x27;M&#x27;, &#x27;site1&#x27;],
           [&#x27;M&#x27;, &#x27;site8&#x27;],
           [&#x27;M&#x27;, &#x27;site6&#x27;],
           [&#x27;F&#x27;, &#x27;site17&#x27;],
           [&#x27;M&#x27;, &#x27;site0&#x27;],
           [&#x27;M&#x27;, &#x27;site19&#x27;],
           [&#x27;F&#x27;, &#x27;site17&#x27;],
           [&#x27;F&#x27;, &#x27;site14&#x27;],
           [&#x27;F&#x27;, &#x27;site8&#x27;],
           [&#x27;F&#x27;, &#x27;site5&#x27;],
           [&#x27;F&#x27;, &#x27;site11&#x27;],
    ...
           [&#x27;M&#x27;, &#x27;site13&#x27;],
           [&#x27;M&#x27;, &#x27;site6&#x27;],
           [&#x27;F&#x27;, &#x27;site1&#x27;],
           [&#x27;F&#x27;, &#x27;site5&#x27;],
           [&#x27;M&#x27;, &#x27;site17&#x27;],
           [&#x27;M&#x27;, &#x27;site1&#x27;],
           [&#x27;F&#x27;, &#x27;site13&#x27;],
           [&#x27;M&#x27;, &#x27;site16&#x27;],
           [&#x27;F&#x27;, &#x27;site7&#x27;],
           [&#x27;F&#x27;, &#x27;site11&#x27;],
           [&#x27;F&#x27;, &#x27;site4&#x27;],
           [&#x27;F&#x27;, &#x27;site5&#x27;],
           [&#x27;F&#x27;, &#x27;site8&#x27;],
           [&#x27;F&#x27;, &#x27;site9&#x27;],
           [&#x27;M&#x27;, &#x27;site14&#x27;],
           [&#x27;F&#x27;, &#x27;site2&#x27;],
           [&#x27;M&#x27;, &#x27;site2&#x27;],
           [&#x27;M&#x27;, &#x27;site17&#x27;],
           [&#x27;M&#x27;, &#x27;site9&#x27;],
           [&#x27;F&#x27;, &#x27;site13&#x27;]], dtype=&#x27;&lt;U6&#x27;)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>Z</span></div><div class='xr-var-dims'>(observations, response_vars)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>-0.2277 0.5299 ... -1.035 0.3704</div><input id='attrs-b3dca781-2e12-4e3a-a87b-26aff1639c67' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-b3dca781-2e12-4e3a-a87b-26aff1639c67' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-4646e88d-0715-4dfc-ad43-67a4860b1faf' class='xr-var-data-in' type='checkbox'><label for='data-4646e88d-0715-4dfc-ad43-67a4860b1faf' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([[-0.2277038 ],
           [ 0.52992506],
           [ 2.00684   ],
           [ 0.23660255],
           [ 1.69917954],
           [ 0.20391066],
           [ 0.73520931],
           [-1.02689075],
           [-1.02450569],
           [ 0.86838283],
           [ 0.38671029],
           [-1.00966332],
           [ 1.17750686],
           [ 0.77762457],
           [ 0.78331212],
           [-0.02487466],
           [-0.26868058],
           [ 1.19017809],
           [-1.06074932],
           [ 0.72967733],
    ...
           [-0.13800413],
           [ 0.27368644],
           [-0.14607513],
           [-1.04598522],
           [ 0.71099542],
           [-1.04161518],
           [-1.08224601],
           [-0.98700958],
           [ 1.13034289],
           [-0.11459062],
           [-0.12834294],
           [-1.06118984],
           [ 1.97646752],
           [-0.29889798],
           [ 0.97178568],
           [ 1.25251958],
           [ 1.17713551],
           [-1.04586258],
           [-1.03476445],
           [ 0.37039714]])</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>centiles</span></div><div class='xr-var-dims'>(centile, observations, response_vars)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>0.0 0.0 0.0 ... 8.133 13.41 8.371</div><input id='attrs-507d7828-6c52-4b09-a744-1049563a6d29' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-507d7828-6c52-4b09-a744-1049563a6d29' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-afa70cb7-5ced-4afc-9e56-84b5e7d084ed' class='xr-var-data-in' type='checkbox'><label for='data-afa70cb7-5ced-4afc-9e56-84b5e7d084ed' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([[[ 0.        ],
            [ 0.        ],
            [ 0.        ],
            ...,
            [ 0.        ],
            [ 0.        ],
            [ 0.        ]],
    
           [[ 0.        ],
            [ 0.        ],
            [ 0.        ],
            ...,
            [ 0.        ],
            [ 0.        ],
            [ 0.        ]],
    
           [[ 1.899     ],
            [ 2.35166667],
            [ 1.14116667],
            ...,
            [ 1.73483333],
            [ 2.382     ],
            [ 1.928     ]],
    
           [[ 4.03116667],
            [ 5.819     ],
            [ 3.08983333],
            ...,
            [ 3.98266667],
            [ 6.17916667],
            [ 4.07816667]],
    
           [[ 8.24283333],
            [12.01666667],
            [ 6.48233333],
            ...,
            [ 8.13333333],
            [13.408     ],
            [ 8.3715    ]]], shape=(5, 400, 1))</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>baseline_logp</span></div><div class='xr-var-dims'>(observations, response_vars)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>-2.404 -2.363 ... -2.592 -2.242</div><input id='attrs-79960fdf-89c5-46db-aa87-f76ee05a4a3f' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-79960fdf-89c5-46db-aa87-f76ee05a4a3f' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-0aae5eee-a4a1-4f14-ad97-9de1ed523003' class='xr-var-data-in' type='checkbox'><label for='data-0aae5eee-a4a1-4f14-ad97-9de1ed523003' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([[ -2.40444125],
           [ -2.36321579],
           [ -3.07861972],
           [ -2.24167175],
           [ -6.42854393],
           [ -2.24167175],
           [ -2.53060538],
           [ -2.59244358],
           [ -2.59244358],
           [ -2.26690458],
           [ -2.28751731],
           [ -2.59244358],
           [ -4.4337291 ],
           [ -2.26690458],
           [ -2.26690458],
           [ -2.28751731],
           [ -2.40444125],
           [ -3.45924446],
           [ -2.59244358],
           [ -2.76907336],
    ...
           [ -2.40444125],
           [ -2.24167175],
           [ -2.40444125],
           [ -2.59244358],
           [ -2.53060538],
           [ -2.59244358],
           [ -2.59244358],
           [ -2.59244358],
           [ -2.76907336],
           [ -2.28751731],
           [ -2.28751731],
           [ -2.59244358],
           [ -3.45924446],
           [ -2.40444125],
           [ -2.24167175],
           [ -3.91094759],
           [ -2.26690458],
           [ -2.59244358],
           [ -2.59244358],
           [ -2.24167175]])</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>logp</span></div><div class='xr-var-dims'>(observations, response_vars)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>-2.084 -2.715 ... -1.027 -2.237</div><input id='attrs-c15d198e-4c42-41c7-9a56-d2a8a74c3914' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-c15d198e-4c42-41c7-9a56-d2a8a74c3914' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-5f04a26f-0f7e-46c3-a7cb-016d4ab6495f' class='xr-var-data-in' type='checkbox'><label for='data-5f04a26f-0f7e-46c3-a7cb-016d4ab6495f' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([[-2.08431407],
           [-2.71450173],
           [-4.39733149],
           [-2.41374606],
           [-4.52599159],
           [-2.46283441],
           [-2.89577902],
           [-1.02568848],
           [-0.98432974],
           [-2.54489245],
           [-1.92151069],
           [-0.96097961],
           [-3.74136525],
           [-2.52912439],
           [-2.50919566],
           [-2.23108056],
           [-2.21536495],
           [-3.52030433],
           [-1.05824089],
           [-3.08566891],
    ...
           [-1.92043411],
           [-2.3557239 ],
           [-1.89359746],
           [-1.02093418],
           [-2.91779228],
           [-1.02503018],
           [-1.08395056],
           [-0.94541059],
           [-3.20686613],
           [-2.58334108],
           [-2.66039242],
           [-1.04724419],
           [-4.46311482],
           [-2.76169472],
           [-2.34564811],
           [-3.68650435],
           [-2.73150074],
           [-1.03081726],
           [-1.02657516],
           [-2.23675159]])</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>Yhat</span></div><div class='xr-var-dims'>(observations, response_vars)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>2.539 3.652 1.968 ... 3.928 2.584</div><input id='attrs-d4a3dd6f-38d0-4e3c-a950-9c4a9e351a7d' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-d4a3dd6f-38d0-4e3c-a950-9c4a9e351a7d' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-99b4283c-700f-4a38-8d81-d0b680187525' class='xr-var-data-in' type='checkbox'><label for='data-99b4283c-700f-4a38-8d81-d0b680187525' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([[2.53910262],
           [3.6516055 ],
           [1.96764311],
           [3.1776321 ],
           [4.05565603],
           [3.36350367],
           [3.58149946],
           [3.91067367],
           [2.13821002],
           [2.09928119],
           [1.71810691],
           [1.98597298],
           [4.51853405],
           [2.28639108],
           [2.27099421],
           [3.04560019],
           [2.85304412],
           [3.70708034],
           [2.87510132],
           [4.19959146],
    ...
           [2.12848325],
           [2.97638045],
           [2.10233241],
           [2.31712067],
           [3.66627851],
           [2.65216741],
           [3.57828836],
           [1.86251737],
           [3.03178879],
           [4.09928536],
           [4.36742273],
           [3.93865361],
           [2.27455563],
           [4.37306633],
           [1.40941814],
           [3.91662654],
           [1.6113903 ],
           [2.47308862],
           [3.92771968],
           [2.58436129]])</pre></div></li></ul></div></li><li class='xr-section-item'><input id='section-2b2f3bce-dfb2-4af3-91fc-d1b02ba77c5e' class='xr-section-summary-in' type='checkbox' checked /><label for='section-2b2f3bce-dfb2-4af3-91fc-d1b02ba77c5e' class='xr-section-summary' title='Expand/collapse section'>Attributes: <span>(7)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><dl class='xr-attrs'><dt><span>real_ids :</span></dt><dd>False</dd><dt><span>is_scaled :</span></dt><dd>False</dd><dt><span>name :</span></dt><dd>ZINB_CBCL_sim_test</dd><dt><span>unique_batch_effects :</span></dt><dd>{np.str_(&#x27;sex&#x27;): [&#x27;F&#x27;, &#x27;M&#x27;], np.str_(&#x27;site&#x27;): [&#x27;site13&#x27;, &#x27;site17&#x27;, &#x27;site12&#x27;, &#x27;site9&#x27;, &#x27;site5&#x27;, &#x27;site15&#x27;, &#x27;site1&#x27;, &#x27;site8&#x27;, &#x27;site16&#x27;, &#x27;site11&#x27;, &#x27;site2&#x27;, &#x27;site6&#x27;, &#x27;site18&#x27;, &#x27;site10&#x27;, &#x27;site14&#x27;, &#x27;site19&#x27;, &#x27;site4&#x27;, &#x27;site7&#x27;, &#x27;site3&#x27;, &#x27;site0&#x27;, &#x27;site20&#x27;]}</dd><dt><span>batch_effect_counts :</span></dt><dd>defaultdict(&lt;function NormData.register_batch_effects.&lt;locals&gt;.&lt;lambda&gt; at 0x7ad649bd9440&gt;, {np.str_(&#x27;sex&#x27;): {&#x27;F&#x27;: 1048, &#x27;M&#x27;: 951}, np.str_(&#x27;site&#x27;): {&#x27;site13&#x27;: 91, &#x27;site17&#x27;: 90, &#x27;site12&#x27;: 91, &#x27;site9&#x27;: 106, &#x27;site5&#x27;: 109, &#x27;site15&#x27;: 94, &#x27;site1&#x27;: 111, &#x27;site8&#x27;: 80, &#x27;site16&#x27;: 88, &#x27;site11&#x27;: 101, &#x27;site2&#x27;: 95, &#x27;site6&#x27;: 109, &#x27;site18&#x27;: 89, &#x27;site10&#x27;: 98, &#x27;site14&#x27;: 94, &#x27;site19&#x27;: 86, &#x27;site4&#x27;: 94, &#x27;site7&#x27;: 88, &#x27;site3&#x27;: 99, &#x27;site0&#x27;: 104, &#x27;site20&#x27;: 82}})</dd><dt><span>covariate_ranges :</span></dt><dd>{np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}</dd><dt><span>batch_effect_covariate_ranges :</span></dt><dd>{np.str_(&#x27;sex&#x27;): {&#x27;F&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;M&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}}, np.str_(&#x27;site&#x27;): {&#x27;site13&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site17&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site12&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site9&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site5&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site15&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site1&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site8&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site16&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site11&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site2&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site6&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site18&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site10&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site14&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site19&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site4&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site7&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site3&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site0&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 132.0}}, &#x27;site20&#x27;: {np.str_(&#x27;age&#x27;): {&#x27;min&#x27;: 108.0, &#x27;max&#x27;: 131.0}}}}</dd></dl></div></li></ul></div></div>



To model a discrete likelihood like ZINB we use a method called
randomized quantile residuals. This is what makes discrete y map to a
continuous, normally distributed z. This has the cost of making the
z-scores **stochastic**. So evaluation metrics computed from z-scores
give a different number every time you run the code. These are
``ShapiroW``, ``Skew`` and ``Kurtosis``.

``MSLL`` is also not meaningful for ZINB, as it compares ZINB (distrete)
to a baseline Gaussian which is continuous.

Importantly, the centiles curves and everything else on the y-space
remain **deterministic**.

Plot centiles
-------------

.. code:: ipython3

    plot_centiles_advanced(
        model,
        centiles=[
            0.25,
            0.4,
            0.5,
            0.75,
            0.95,
        ],  # the default centiles are[0.05, 0.25, 0.5, 0.75, 0.95]
        scatter_data=train,
        batch_effects={"site": ["site10"], "sex": ["M"]},
        show_other_data=True,
        harmonize_data=True,
    )



.. image:: 15_HBR_ZINB_files/15_HBR_ZINB_17_0.png




.. code:: text

    [<Figure size 640x480 with 1 Axes>]



As we saw earlier 35.75% (``zero_rate = 0.3575``) of the outcomes are
zero, so every centile below 0.3575 is expected to mostly be flat on the
zero line. That is why the 0.25 centile is a straight line at 0, while
the 0.4 centile starts to lift off 0.
