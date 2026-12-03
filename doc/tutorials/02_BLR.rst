Bayesian Linear Regression
==========================

.. container:: notebook-download

   :download:`Download Jupyter notebook <notebooks/02_BLR.ipynb>`

Welcome to this tutorial notebook that will go through the fitting and
evaluation of Normative models with Bayesian Linear Regression (BLR).

Let’s jump right in.

Imports
-------

.. code:: ipython3

    import logging
    import warnings
    
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns
    
    import pcntoolkit.util.output
    from pcntoolkit import (
        BLR,
        BsplineBasisFunction,
        NormativeModel,
        NormData,
        load_fcon1000,
        plot_centiles,
        plot_centiles_advanced,
        plot_qq,
        plot_ridge,
    )
    
    sns.set_style("darkgrid")
    
    # Suppress some annoying warnings and logs
    pymc_logger = logging.getLogger("pymc")
    
    pymc_logger.setLevel(logging.WARNING)
    pymc_logger.propagate = False
    
    warnings.simplefilter(action="ignore", category=FutureWarning)
    pd.options.mode.chained_assignment = None  # default='warn'
    pcntoolkit.util.output.Output.set_show_messages(True)


.. code:: text

    /tmp/ipykernel_2531/4085148349.py:30: Pandas4Warning: The 'mode.chained_assignment' option is deprecated. It has had no effect since pandas 3.0, which removed the SettingWithCopyWarning it controlled. Chained assignment now emits a ChainedAssignmentError warning instead; use warnings.filterwarnings with category=ChainedAssignmentError to silence or escalate it. This option will be removed in pandas 4.0.
      pd.options.mode.chained_assignment = None  # default='warn'


Load data
---------

First we download a small example dataset from GitHub. We use the
open-source
`fcon1000 <https://fcon_1000.projects.nitrc.org/fcpClassic/FcpTable.html>`__
dataset that is included in PCNtoolkit and can be loaded with one
command ``load_fcon1000()``.

This dataset contains derived structural MRI phenotypes from 1,078
subjects collected across 23 sites, including cortical thickness
measures, subcortical and ventricular volumes, and global brain-volume
estimates.

For this tutorial, we keep things simple and focus on one example
brain-related measure: the ``Right-Amygdala`` which is the volume of the
right amygdala, a deep brain structure.

.. code:: ipython3

    # Download an example dataset
    norm_data: NormData = load_fcon1000()
    
    # Select only a few features
    feature_to_model = [
        "Right-Amygdala",
    ]
    norm_data = norm_data.sel({"response_vars": feature_to_model})
    
    # Split into train and test sets
    train, test = norm_data.train_test_split()


.. code:: text

    Process: 2531 - 2026-12-02 17:21:32 - Removed 0 NANs
    Process: 2531 - 2026-12-02 17:21:32 - Dataset "fcon1000" created.
        - 1078 observations
        - 1078 unique subjects
        - 1 covariates
        - 213 response variables
        - 2 batch effects:
        	sex (2)
    	site (23)
        


.. code:: ipython3

    # Visualize the data
    feature_to_plot = feature_to_model[0]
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
    ax[0].set_xlabel("Site")
    ax[0].set_ylabel("Count")
    
    
    sns.scatterplot(
        data=df,
        x=("X", "age"),
        y=("Y", feature_to_plot),
        hue=("batch_effects", "site"),
        style=("batch_effects", "sex"),
        ax=ax[1],
    )
    # Show the site/sex legend outside the plot so it does not cover the points.
    ax[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize="small", ncol=2)
    ax[1].set_title(f"Scatter plot of age vs {feature_to_plot}")
    ax[1].set_xlabel("Age")
    ax[1].set_ylabel(feature_to_plot)
    
    plt.tight_layout()
    plt.show()



.. image:: 02_BLR_files/02_BLR_6_0.png


The left diagram shows some sites contain more subjects than others,
e.g., the biggest sites are in Beijing and Cambridge. The right diagram
shows that most of the subject are between 20 and 30 years old.

Normative model: BLR without batch effects
------------------------------------------

A normative model consists of a regression model for each response
variable. Two examples of regressions models you can use with PCNtoolkit
are the Bayesian Linear Regression (BLR) and Hierarchical Bayesian
Regression (HBR) models.

We start with a simple BLR model using a B-spline basis function. This
model assumes Gaussian response variables and ignores batch effects (be)
like site and sex.

.. code:: ipython3

    blr_no_be = BLR(
        name="template",
        # We use a B-spline basis expansion for the mean, so the predicted mean is a smooth function of the covariates
        basis_function_mean=BsplineBasisFunction(degree=3, nknots=5),
        # We want the variance to be a function of the covariates
        heteroskedastic=True,
    )

After specifying the regression model, we can configure a normative
model.

A normative model has a number of configuration options:

- ``savemodel``: Whether to save the model after fitting. It creates a
  JSON file containing your trained model parameters. This is useful to:

  - *Avoid re-fitting*: Load the saved model later instead of training
    from scratch every time.
  - *Share with collaborators*: Send the file to colleagues, who can
    update it with their own data, producing a better model trained on
    more data combined. We will cover this in the federated learning
    tutorial.

- ``evaluate_model``: Whether to evaluate the model after fitting. It
  computes a set of metrics are computed that tell you how well your
  model fits the data. For more information, see our evaluation metrics
  tutorial.

- ``saveresults``: Whether to save the per-subject results after
  predicting. Results include:

  - how far the observed value for this subject is from the fitted
    model’s predicted typical value for someone with similar covariates
    and batch effects (``Z``)
  - how statistically surprising the observed value for this subject is
    under the fitted model’s predicted distribution (``logp``).
  - fitted model’s predicted distribution at selected centiles (such as
    the 5th, 50th, and 95th centiles) for this subject (``centiles``)
  - summary of evaluation metrics for each response variable, when
    ``evaluate_model`` is enabled.

- ``saveplots``: Whether to save the plots after fitting.

- ``save_dir``: The directory to save the model, results, and plots.

- ``inscaler``: The scaler to use for the input data. Can be either one
  of “standardize”, “minmax”, “robminmax”, “none”

- ``outscaler``: The scaler to use for the output data. Can be either
  one of “standardize”, “minmax”, “robminmax”, “none”

.. code:: ipython3

    model_blr_no_be = NormativeModel(
        template_regression_model=blr_no_be,  # we select our BLR model
        savemodel=False,  # we dont need to save the model for this tutorial
        evaluate_model=True,  # we want to evaluate the model to see how well it fits the data
        saveresults=False,  # we don't need to save the results for this tutorial
        saveplots=False,
        save_dir="resources/blr/save_dir",
        inscaler="standardize",
        outscaler="standardize",
    )

Fit the model
~~~~~~~~~~~~~

With all that configured, we can fit the model.

The ``fit_predict`` function will fit the model, evaluate it, and save
the results and plots (if so configured).

After that, it will compute Z-scores and centiles for the test set.

All results can be found in the save directory.

.. code:: ipython3

    model_blr_no_be.fit_predict(train, test);


.. code:: text

    Process: 2531 - 2026-12-02 17:21:32 - Fitting models on 1 response variables.
    Process: 2531 - 2026-12-02 17:21:32 - Fitting model for Right-Amygdala.
    Process: 2531 - 2026-12-02 17:21:33 - Making predictions on 1 response variables.
    Process: 2531 - 2026-12-02 17:21:33 - Computing z-scores for 1 response variables.
    Process: 2531 - 2026-12-02 17:21:33 - Computing z-scores for Right-Amygdala.
    Process: 2531 - 2026-12-02 17:21:33 - Computing centiles for 1 response variables.
    Process: 2531 - 2026-12-02 17:21:33 - Computing centiles for Right-Amygdala.
    Process: 2531 - 2026-12-02 17:21:33 - Computing log-probabilities for 1 response variables.
    Process: 2531 - 2026-12-02 17:21:33 - Computing log-probabilities for 1 response variables.
    Process: 2531 - 2026-12-02 17:21:33 - Computing log-probabilities for Right-Amygdala.
    Process: 2531 - 2026-12-02 17:21:33 - Computing yhat for 1 response variables.
    Process: 2531 - 2026-12-02 17:21:33 - Computing yhat for Right-Amygdala.
    Process: 2531 - 2026-12-02 17:21:33 - Making predictions on 1 response variables.
    Process: 2531 - 2026-12-02 17:21:33 - Computing z-scores for 1 response variables.
    Process: 2531 - 2026-12-02 17:21:33 - Computing z-scores for Right-Amygdala.
    Process: 2531 - 2026-12-02 17:21:33 - Computing centiles for 1 response variables.
    Process: 2531 - 2026-12-02 17:21:33 - Computing centiles for Right-Amygdala.
    Process: 2531 - 2026-12-02 17:21:33 - Computing log-probabilities for 1 response variables.
    Process: 2531 - 2026-12-02 17:21:33 - Computing log-probabilities for 1 response variables.
    Process: 2531 - 2026-12-02 17:21:33 - Computing log-probabilities for Right-Amygdala.
    Process: 2531 - 2026-12-02 17:21:33 - Computing yhat for 1 response variables.
    Process: 2531 - 2026-12-02 17:21:33 - Computing yhat for Right-Amygdala.


Looking at the printed messages, we can identify three main steps:

1. | *“Fitting models on 1 response variables.”*
   | The model is being fitted on the **training data**.

2. | *“Making predictions on 1 response variables.”*
   | First, PCNtoolkit computes predictions on the **training data**.

3. | *“Making predictions on 1 response variables.”*
   | Then, PCNtoolkit computes predictions on the **test data**

Plot the results
~~~~~~~~~~~~~~~~

The PCNtoolkit offers some basic plotting functions:

1. ``plot_centiles``: Plot the predicted centiles for a model
2. ``plot_qq``: Plot the QQ-plot of the predicted Z-scores

Let’s start with the centiles plot:

.. code:: ipython3

    plot_centiles(model_blr_no_be, scatter_data=train);


.. code:: text

    Process: 2531 - 2026-12-02 17:21:33 - Dataset "centile" created.
        - 150 observations
        - 150 unique subjects
        - 1 covariates
        - 1 response variables
        - 2 batch effects:
        	sex (1)
    	site (1)
        
    Process: 2531 - 2026-12-02 17:21:33 - Computing centiles for 1 response variables.
    Process: 2531 - 2026-12-02 17:21:33 - Computing centiles for Right-Amygdala.
    Process: 2531 - 2026-12-02 17:21:33 - Harmonizing data on 1 response variables.
    Process: 2531 - 2026-12-02 17:21:33 - Harmonizing data for Right-Amygdala.



.. image:: 02_BLR_files/02_BLR_16_1.png


Now let’s see the qq plots

.. code:: ipython3

    plot_qq(test, plot_id_line=True);



.. image:: 02_BLR_files/02_BLR_18_0.png


Evaluation statistics
~~~~~~~~~~~~~~~~~~~~~

Evaluation statistcs are stored in the ``NormData`` object. There is a
separate tutorial for detailed explanations of each metric.

.. code:: ipython3

    # Show the evaluation metrics from the train set
    display(train.get_statistics_df())
    # Show the evaluation metrics from the train set
    display(test.get_statistics_df())



.. raw:: html

    <div>
    <style scoped>
        .dataframe tbody tr th:only-of-type {
            vertical-align: middle;
        }
    
        .dataframe tbody tr th {
            vertical-align: top;
        }
    
        .dataframe thead th {
            text-align: right;
        }
    </style>
    <table border="1" class="dataframe">
      <thead>
        <tr style="text-align: right;">
          <th>statistic</th>
          <th>EXPV</th>
          <th>Kurtosis</th>
          <th>MACE</th>
          <th>MAPE</th>
          <th>MLL</th>
          <th>MSLL</th>
          <th>R2</th>
          <th>RMSE</th>
          <th>Rho</th>
          <th>Rho_p</th>
          <th>SMSE</th>
          <th>ShapiroW</th>
          <th>Skewness</th>
        </tr>
        <tr>
          <th>response_vars</th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>Right-Amygdala</th>
          <td>0.049283</td>
          <td>0.362545</td>
          <td>0.164147</td>
          <td>0.113002</td>
          <td>1.394218</td>
          <td>-0.024721</td>
          <td>0.04928</td>
          <td>238.886624</td>
          <td>0.104821</td>
          <td>0.002059</td>
          <td>0.95072</td>
          <td>0.989083</td>
          <td>0.395347</td>
        </tr>
      </tbody>
    </table>
    </div>



.. raw:: html

    <div>
    <style scoped>
        .dataframe tbody tr th:only-of-type {
            vertical-align: middle;
        }
    
        .dataframe tbody tr th {
            vertical-align: top;
        }
    
        .dataframe thead th {
            text-align: right;
        }
    </style>
    <table border="1" class="dataframe">
      <thead>
        <tr style="text-align: right;">
          <th>statistic</th>
          <th>EXPV</th>
          <th>Kurtosis</th>
          <th>MACE</th>
          <th>MAPE</th>
          <th>MLL</th>
          <th>MSLL</th>
          <th>R2</th>
          <th>RMSE</th>
          <th>Rho</th>
          <th>Rho_p</th>
          <th>SMSE</th>
          <th>ShapiroW</th>
          <th>Skewness</th>
        </tr>
        <tr>
          <th>response_vars</th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>Right-Amygdala</th>
          <td>0.024233</td>
          <td>-0.114859</td>
          <td>0.192422</td>
          <td>0.115741</td>
          <td>1.371398</td>
          <td>-0.009872</td>
          <td>0.023432</td>
          <td>233.161634</td>
          <td>0.060457</td>
          <td>0.376596</td>
          <td>0.976568</td>
          <td>0.992029</td>
          <td>0.052696</td>
        </tr>
      </tbody>
    </table>
    </div>


Normative model: warped-BLR without batch effects
-------------------------------------------------

Now we fit a more flexible warped-BLR model.The warp lets the model
handle response distributions that are non-Gaussian, for example when
the data are skewed or have heavier tails. We again ignore the batch
effects (be).

Find more information about the warped-BLR (w-BLR) on this paper: >
Fraza, C. J., Dinga, R., Beckmann, C. F., & Marquand, A. F. (2021).
Warped Bayesian linear regression for normative modelling of big data.
NeuroImage, 245, 118715.
https://doi.org/10.1016/j.neuroimage.2021.118715

.. code:: ipython3

    # To reduce tutorial clutter, we suppress the internal "Process: ..." messages.
    # For your own analyses, we recommend keeping them enabled to better understand
    # what is happening and to help us troubleshoot any issues you report.
    pcntoolkit.util.output.Output.set_show_messages(False)

.. code:: ipython3

    wblr_no_be = BLR(
        name="template",
        # We use a B-spline basis expansion for the mean, so the predicted mean is a smooth function of the covariates
        basis_function_mean=BsplineBasisFunction(degree=3, nknots=5),
        # We want the variance to be a function of the covariates
        heteroskedastic=True,
        # Allow warping
        warp_name="warpsinharcsinh",  # We configure a sinh-arcsinh warp
    )

.. code:: ipython3

    model_wblr_no_be = NormativeModel(
        template_regression_model=wblr_no_be,  # we select our w-BLR model
        savemodel=False,  # we dont need to save the model for this tutorial
        evaluate_model=True,  # we want to evaluate the model to see how well it fits the data
        saveresults=False,  # we don't need to save the results for this tutorial
        saveplots=False,
        save_dir="resources/blr/save_dir",
        inscaler="standardize",
        outscaler="standardize",
    )

Fit the model
~~~~~~~~~~~~~

.. code:: ipython3

    model_wblr_no_be.fit_predict(train, test);

Plot the results
~~~~~~~~~~~~~~~~

.. code:: ipython3

    # centile plots
    plot_centiles(model_wblr_no_be, scatter_data=train)
    # qq-plots
    plot_qq(test, plot_id_line=True)
    # Show the evaluation metrics from the train set
    display(train.get_statistics_df())
    # Show the evaluation metrics from the train set
    display(test.get_statistics_df())



.. image:: 02_BLR_files/02_BLR_28_0.png



.. image:: 02_BLR_files/02_BLR_28_1.png



.. raw:: html

    <div>
    <style scoped>
        .dataframe tbody tr th:only-of-type {
            vertical-align: middle;
        }
    
        .dataframe tbody tr th {
            vertical-align: top;
        }
    
        .dataframe thead th {
            text-align: right;
        }
    </style>
    <table border="1" class="dataframe">
      <thead>
        <tr style="text-align: right;">
          <th>statistic</th>
          <th>EXPV</th>
          <th>Kurtosis</th>
          <th>MACE</th>
          <th>MAPE</th>
          <th>MLL</th>
          <th>MSLL</th>
          <th>R2</th>
          <th>RMSE</th>
          <th>Rho</th>
          <th>Rho_p</th>
          <th>SMSE</th>
          <th>ShapiroW</th>
          <th>Skewness</th>
        </tr>
        <tr>
          <th>response_vars</th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>Right-Amygdala</th>
          <td>0.053678</td>
          <td>-0.706583</td>
          <td>0.164279</td>
          <td>0.112221</td>
          <td>1.413469</td>
          <td>-0.005469</td>
          <td>0.053459</td>
          <td>238.36098</td>
          <td>0.130566</td>
          <td>0.000121</td>
          <td>0.946541</td>
          <td>0.984889</td>
          <td>0.184046</td>
        </tr>
      </tbody>
    </table>
    </div>



.. raw:: html

    <div>
    <style scoped>
        .dataframe tbody tr th:only-of-type {
            vertical-align: middle;
        }
    
        .dataframe tbody tr th {
            vertical-align: top;
        }
    
        .dataframe thead th {
            text-align: right;
        }
    </style>
    <table border="1" class="dataframe">
      <thead>
        <tr style="text-align: right;">
          <th>statistic</th>
          <th>EXPV</th>
          <th>Kurtosis</th>
          <th>MACE</th>
          <th>MAPE</th>
          <th>MLL</th>
          <th>MSLL</th>
          <th>R2</th>
          <th>RMSE</th>
          <th>Rho</th>
          <th>Rho_p</th>
          <th>SMSE</th>
          <th>ShapiroW</th>
          <th>Skewness</th>
        </tr>
        <tr>
          <th>response_vars</th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>Right-Amygdala</th>
          <td>0.02236</td>
          <td>-0.891607</td>
          <td>0.196683</td>
          <td>0.115126</td>
          <td>1.411649</td>
          <td>0.030379</td>
          <td>0.022108</td>
          <td>233.31961</td>
          <td>0.049145</td>
          <td>0.472434</td>
          <td>0.977892</td>
          <td>0.978739</td>
          <td>0.046302</td>
        </tr>
      </tbody>
    </table>
    </div>


Normative model: warped-BLR with batch effects
----------------------------------------------

Now we keep the same warped-BLR model but we also model the batch
effects (be). Here, the batches are variables such as site and sex.
Adding batch effects lets the model account for systematic differences
between groups, instead of forcing all groups to follow exactly the same
mean and variance patterns.

.. code:: ipython3

    wblr_with_be = BLR(
        name="template",
        # We use a B-spline basis expansion for the mean, so the predicted mean is a smooth function of the covariates
        basis_function_mean=BsplineBasisFunction(degree=3, nknots=5),
        # We want the variance to be a function of the covariates
        heteroskedastic=True,
        # Allow warping
        warp_name="warpsinharcsinh",  # We configure a sinh-arcsinh warp
        # Model the batch effects (sex and site)
        fixed_effect=True,  # We model offsets in the mean for each individual batch effect
        fixed_effect_slope=True,  # We model a fixed effect in the slope of the mean for each individual batch effect
        fixed_effect_var_slope=True,  # We model a fixed effect in the slope of the variance for each individual batch effect
    )

.. code:: ipython3

    model_wblr_with_be = NormativeModel(
        template_regression_model=wblr_with_be,  # we select our w-BLR model
        savemodel=False,  # we dont need to save the model for this tutorial
        evaluate_model=True,  # we want to evaluate the model to see how well it fits the data
        saveresults=False,  # we don't need to save the results for this tutorial
        saveplots=False,
        save_dir="resources/blr/save_dir",
        inscaler="standardize",
        outscaler="standardize",
    )

Fit the model
~~~~~~~~~~~~~

.. code:: ipython3

    model_wblr_with_be.fit_predict(train, test);


.. code:: text

    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.052806862952399e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/util/output.py:401: UserWarning: Process: 2531 - 2026-12-02 17:21:49 - Posterior estimation failed: 
    Matrix is not positive definite. 
    The optimizer could not find a stable solution. Retrying optimization.
      warnings.warn(message, category)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.054848470979744e-29.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 8.945389383034163e-29.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.4823879946942112e-34.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.867588466884767e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.052806862952419e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.2843913930544738e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.9482348860252014e-44.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.05240197297613e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.05264209388172e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.052806862952327e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.052450342971202e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.052806862952296e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.693656229389666e-39.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.2054592728038437e-44.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.05280686295233e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 7.867916323639435e-39.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.0373660957075289e-42.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 2.8872030492619107e-44.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.076846062005243e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.052806862952278e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.052806862952232e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.052806862952401e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.05282157940751e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.052806862952339e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 6.05280686295235e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/regression_model/blr.py:792: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 3.866868269481252e-45.
      invAXt: np.ndarray = linalg.solve(self.A, X.T, check_finite=False)


Plot the results
~~~~~~~~~~~~~~~~

Because this model includes batch effects, we can now visualize results
not only over all data, but also separately for specific groups such as
sites or sexes.

Below we show a few useful options: ``plot_centiles_advanced`` to
highlight specific batch effects in the plot, ``plot_qq`` to inspect
model fit by batch effects, and ``plot_ridge`` to compare the
distribution of responses or Z-scores across batch effects.

.. code:: ipython3

    plot_centiles_advanced(
        model_wblr_with_be,
        scatter_data=train,
        # Plot these centiles, the default is [0.05, 0.25, 0.5, 0.75, 0.95]
        centiles=[0.05, 0.5, 0.95],
        # Highlight a specific gender from specific sites
        batch_effects={
            "site": [
                "Beijing_Zang",
                "AnnArbor_a",
            ],
            "sex": ["M"],
        },
        # Show other data not belonging to the groups above
        show_other_data=True,
        # Harmonize the scatterdata, this means that we 'remove' the batch effects from the data, by simulating what the data would have looked like if all data was from the same batch.
        harmonize_data=True,
    );



.. image:: 02_BLR_files/02_BLR_35_0.png


When we call ``plot_centiles_advanced``, the function prints messages
such as *Computing centiles* and *Harmonizing data for Right-Amygdala*.
These messages appear because the plot also computes centiles and
harmonize the data for *based on the batch effects* that you selected in
the function call (see ``batch_effects`` keyword argument).

   **Exercise** Set ``batch_effects='all'`` in
   ``plot_centiles_advanced``. How does that affect your plotted
   centiles and scatter data?

.. code:: ipython3

    # qq-plot
    plot_qq(test, plot_id_line=True)
    # Show the evaluation metrics from the train set
    display(train.get_statistics_df())
    # Show the evaluation metrics from the train set
    display(test.get_statistics_df())



.. image:: 02_BLR_files/02_BLR_37_0.png



.. raw:: html

    <div>
    <style scoped>
        .dataframe tbody tr th:only-of-type {
            vertical-align: middle;
        }
    
        .dataframe tbody tr th {
            vertical-align: top;
        }
    
        .dataframe thead th {
            text-align: right;
        }
    </style>
    <table border="1" class="dataframe">
      <thead>
        <tr style="text-align: right;">
          <th>statistic</th>
          <th>EXPV</th>
          <th>Kurtosis</th>
          <th>MACE</th>
          <th>MAPE</th>
          <th>MLL</th>
          <th>MSLL</th>
          <th>R2</th>
          <th>RMSE</th>
          <th>Rho</th>
          <th>Rho_p</th>
          <th>SMSE</th>
          <th>ShapiroW</th>
          <th>Skewness</th>
        </tr>
        <tr>
          <th>response_vars</th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>Right-Amygdala</th>
          <td>0.397187</td>
          <td>-0.231778</td>
          <td>0.092154</td>
          <td>0.086405</td>
          <td>1.172992</td>
          <td>-0.245946</td>
          <td>0.397184</td>
          <td>190.22071</td>
          <td>0.611982</td>
          <td>1.042380e-89</td>
          <td>0.602816</td>
          <td>0.997764</td>
          <td>0.115015</td>
        </tr>
      </tbody>
    </table>
    </div>



.. raw:: html

    <div>
    <style scoped>
        .dataframe tbody tr th:only-of-type {
            vertical-align: middle;
        }
    
        .dataframe tbody tr th {
            vertical-align: top;
        }
    
        .dataframe thead th {
            text-align: right;
        }
    </style>
    <table border="1" class="dataframe">
      <thead>
        <tr style="text-align: right;">
          <th>statistic</th>
          <th>EXPV</th>
          <th>Kurtosis</th>
          <th>MACE</th>
          <th>MAPE</th>
          <th>MLL</th>
          <th>MSLL</th>
          <th>R2</th>
          <th>RMSE</th>
          <th>Rho</th>
          <th>Rho_p</th>
          <th>SMSE</th>
          <th>ShapiroW</th>
          <th>Skewness</th>
        </tr>
        <tr>
          <th>response_vars</th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
          <th></th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>Right-Amygdala</th>
          <td>0.284997</td>
          <td>-0.335128</td>
          <td>0.144615</td>
          <td>0.094122</td>
          <td>1.245328</td>
          <td>-0.135942</td>
          <td>0.28454</td>
          <td>199.571465</td>
          <td>0.511536</td>
          <td>8.408896e-16</td>
          <td>0.71546</td>
          <td>0.988855</td>
          <td>0.188521</td>
        </tr>
      </tbody>
    </table>
    </div>


QQ-plot and ridge plot per batch effect
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Finally, we show how we can use ``plot_qq`` and ``plot_ridge`` split
based on the batch effects (here we choose to split based on males and
females):

.. code:: ipython3

    # Show the qq-plot per sex
    plot_qq(test, plot_id_line=True, hue_data="sex", split_data="sex")
    sns.set_theme(style="darkgrid", rc={"axes.facecolor": (0, 0, 0, 0)})



.. image:: 02_BLR_files/02_BLR_39_0.png


.. code:: ipython3

    # Show the ridge plot per sex
    plot_ridge(test, "Z", split_by="sex")
    # We can also show the 'Y' variable
    plot_ridge(test, "Y", split_by="sex");


.. code:: text

    /opt/hostedtoolcache/Python/3.13.18/x64/lib/python3.13/site-packages/seaborn/axisgrid.py:123: UserWarning: Tight layout not applied. tight_layout cannot make Axes height small enough to accommodate all Axes decorations.
      self._figure.tight_layout(*args, **kwargs)
    /opt/hostedtoolcache/Python/3.13.18/x64/lib/python3.13/site-packages/seaborn/axisgrid.py:123: UserWarning: Tight layout not applied. The bottom and top margins cannot be made large enough to accommodate all Axes decorations.
      self._figure.tight_layout(*args, **kwargs)
    /opt/hostedtoolcache/Python/3.13.18/x64/lib/python3.13/site-packages/seaborn/axisgrid.py:123: UserWarning: Tight layout not applied. The bottom and top margins cannot be made large enough to accommodate all Axes decorations.
      self._figure.tight_layout(*args, **kwargs)
    /opt/hostedtoolcache/Python/3.13.18/x64/lib/python3.13/site-packages/seaborn/axisgrid.py:123: UserWarning: Tight layout not applied. The bottom and top margins cannot be made large enough to accommodate all Axes decorations.
      self._figure.tight_layout(*args, **kwargs)
    /opt/hostedtoolcache/Python/3.13.18/x64/lib/python3.13/site-packages/seaborn/axisgrid.py:123: UserWarning: Tight layout not applied. The bottom and top margins cannot be made large enough to accommodate all Axes decorations.
      self._figure.tight_layout(*args, **kwargs)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/util/plotter.py:1132: UserWarning: Tight layout not applied. tight_layout cannot make Axes height small enough to accommodate all Axes decorations.
      g.figure.tight_layout()



.. image:: 02_BLR_files/02_BLR_40_1.png


.. code:: text

    /opt/hostedtoolcache/Python/3.13.18/x64/lib/python3.13/site-packages/seaborn/axisgrid.py:123: UserWarning: Tight layout not applied. tight_layout cannot make Axes height small enough to accommodate all Axes decorations.
      self._figure.tight_layout(*args, **kwargs)
    /opt/hostedtoolcache/Python/3.13.18/x64/lib/python3.13/site-packages/seaborn/axisgrid.py:123: UserWarning: Tight layout not applied. The bottom and top margins cannot be made large enough to accommodate all Axes decorations.
      self._figure.tight_layout(*args, **kwargs)
    /opt/hostedtoolcache/Python/3.13.18/x64/lib/python3.13/site-packages/seaborn/axisgrid.py:123: UserWarning: Tight layout not applied. The bottom and top margins cannot be made large enough to accommodate all Axes decorations.
      self._figure.tight_layout(*args, **kwargs)
    /opt/hostedtoolcache/Python/3.13.18/x64/lib/python3.13/site-packages/seaborn/axisgrid.py:123: UserWarning: Tight layout not applied. The bottom and top margins cannot be made large enough to accommodate all Axes decorations.
      self._figure.tight_layout(*args, **kwargs)
    /opt/hostedtoolcache/Python/3.13.18/x64/lib/python3.13/site-packages/seaborn/axisgrid.py:123: UserWarning: Tight layout not applied. The bottom and top margins cannot be made large enough to accommodate all Axes decorations.
      self._figure.tight_layout(*args, **kwargs)
    /home/runner/work/PCNtoolkit/PCNtoolkit/pcntoolkit/util/plotter.py:1132: UserWarning: Tight layout not applied. tight_layout cannot make Axes height small enough to accommodate all Axes decorations.
      g.figure.tight_layout()



.. image:: 02_BLR_files/02_BLR_40_3.png


Compare the three models
------------------------

.. code:: ipython3

    models = {
        "BLR (no be)": model_blr_no_be,
        "w-BLR (no be)": model_wblr_no_be,
        "w-BLR (with be)": model_wblr_with_be,
    }
    
    # Plot the centiles of each model to compare
    for model_name, m in models.items():
        print(model_name)
        plot_centiles(m, scatter_data=train)


.. code:: text

    BLR (no be)



.. image:: 02_BLR_files/02_BLR_42_1.png


.. code:: text

    w-BLR (no be)



.. image:: 02_BLR_files/02_BLR_42_3.png


.. code:: text

    w-BLR (with be)



.. image:: 02_BLR_files/02_BLR_42_5.png


The 0.05 centile and even the 0.5 centile of the 3rd model (w-BLR with
batch effects) can become negative, even though the response variable
here, Right-Amygdala, is a volume and therefore should remain positive.
So, modelling each batch effect (site) seems to not improve the model. A
likely reason is that the dataset is very heterogeneous: uneven site
sizes, several small sites, and sites that cover different, sometimes
narrow age ranges (see the cell in the beginning of this notebook where
we visualise the data).

This is a useful reminder that a more flexible model is not always a
better model. To model the approximately Gaussian distributed Right
Amygdala volume, the simpler BLR without batch effects model (1st model)
seems to be the best choice. It is important to always *understand your
data* before you select a model.

What’s next?
------------

Now we have a normative BLR model, we can use it to:

- Harmonize data
- Synthesize new data

Harmonize
~~~~~~~~~

In PCNtoolkit, harmonization happens after we fit a model. For each
subject, it uses the fitted model to predict what their measured value
(Y) would be if they came from a single reference group (e.g., a
specific site and sex). A big advantage of this method is that its
transformation is invertible so you can always go back to your original
Y values.

Let’s first harmonize to the Beijing_Zang which has subjects ages 18-26:

.. code:: ipython3

    # Select the reference group: Beijing_Zang is one of the largest sites
    # (198 subjects) but they are all aged 18-26.
    reference_batch_effect = {
        "site": "Beijing_Zang",
        "sex": "M",
    }
    
    # Harmonize
    model_wblr_with_be.harmonize(test, reference_batch_effect=reference_batch_effect)
    
    plt.style.use("seaborn-v0_8")
    df = test.to_dataframe()
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    sns.scatterplot(
        data=df,
        x=("X", "age"),
        y=("Y", feature_to_plot),
        hue=("batch_effects", "site"),
        ax=ax[0],
    )
    sns.scatterplot(
        data=df,
        x=("X", "age"),
        y=("Y_harmonized", feature_to_plot),
        hue=("batch_effects", "site"),
        ax=ax[1],
    )
    ax[0].title.set_text("Unharmonized")
    ax[1].title.set_text("Harmonized to Beijing_Zang (ages 18-26)")
    ax[0].legend([], [])
    ax[1].legend([], [])
    ax[0].set_xlabel("Age")
    ax[0].set_ylabel(feature_to_plot)
    ax[1].set_xlabel("Age")
    ax[1].set_ylabel(feature_to_plot)
    plt.tight_layout()
    plt.show()



.. image:: 02_BLR_files/02_BLR_46_0.png


Notice that the oldest subjects get **negative** volumes after
harmonizing. The reference group is a *choice*, so let’s harmonize the
same data again, this time to ``ICBM``, which covers the full age range
(19-85):

.. code:: ipython3

    # Now harmonize the same data to ICBM instead: a smaller site (85
    # subjects) but it spans the full age range (19-85).
    reference_batch_effect = {
        "site": "ICBM",
        "sex": "M",
    }
    
    # Harmonize
    model_wblr_with_be.harmonize(test, reference_batch_effect=reference_batch_effect)
    
    plt.style.use("seaborn-v0_8")
    df = test.to_dataframe()
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    sns.scatterplot(
        data=df,
        x=("X", "age"),
        y=("Y", feature_to_plot),
        hue=("batch_effects", "site"),
        ax=ax[0],
    )
    sns.scatterplot(
        data=df,
        x=("X", "age"),
        y=("Y_harmonized", feature_to_plot),
        hue=("batch_effects", "site"),
        ax=ax[1],
    )
    ax[0].title.set_text("Unharmonized")
    ax[1].title.set_text("Harmonized to ICBM (ages 19-85)")
    ax[0].legend([], [])
    ax[1].legend([], [])
    ax[0].set_xlabel("Age")
    ax[0].set_ylabel(feature_to_plot)
    ax[1].set_xlabel("Age")
    ax[1].set_ylabel(feature_to_plot)
    plt.tight_layout()
    plt.show()



.. image:: 02_BLR_files/02_BLR_48_0.png


When harmonizing to ICBM no subjects get negative volumes.

*So why with the Beijing_Zang we got negative volumes while with the
ICBM not?*

Ans. To harmonize an old subject, the model has to guess what
Beijing_Zang looks like at age 70. But Beijing_Zang only has people up
to 26, so it has to extrapolate for older ages. In contrast, ICBM has
older people, so it does not extrapolate and its values can remain
within the accepted positive range.

   **Exercise**: We used the 3rd model - the one *with modeled batch
   effects* - for harmonization. Why do you think that is? And what
   would happen if you used a model *without batch effects* (the 1st or
   2nd)?

Synthesize
~~~~~~~~~~

Our models can synthesize new data that follows the learned
distribution.

Not only the distribution of the response variables given a covariate is
learned, but also the ranges of the covariates *within* each batch
effect. So if we have fitted a model on a number of sites, and subjects
from A have an age between 10 and 20, then the synthesized
pseudo-subjects from site A will also have an age between 10 and 20.

Not only that, but we also sample the batch effects in the frequency of
the batch effects in the original data. So if the train data contained
twice as many subjects from site A as site B, then the synthesized
pseudo-subjects will also have twice as many subjects from site A as
site B.

.. code:: ipython3

    # Generate 10000 synthetic datapoints from scratch
    synthetic_data = model_wblr_with_be.synthesize(
        covariate_range_per_batch_effect=True, n_samples=10000
    )  # <- also easy
    plot_centiles_advanced(
        model_wblr_with_be,
        covariate="age",  # Which covariate to plot on the x-axis
        scatter_data=synthetic_data,
        show_other_data=True,
        harmonize_data=True,
        show_legend=True,
    );



.. image:: 02_BLR_files/02_BLR_52_0.png


.. code:: ipython3

    # Synthesize new Y data for existing X data
    new_test_data = test.copy()
    
    # Remove the Y data, this way we will synthesize new Y data for the existing X data
    if hasattr(new_test_data, "Y"):
        del new_test_data["Y"]
    
    synthetic = model_wblr_with_be.synthesize(
        new_test_data
    )  # <- will fill in the missing Y data
    plot_centiles_advanced(
        model_wblr_with_be,
        centiles=[0.05, 0.5, 0.95],  # Plot arbitrary centiles
        covariate="age",  # Which covariate to plot on the x-axis
        scatter_data=train,  # Scatter the train data points
        batch_effects="all",  # You can set this to "all" to show all batch effects
        show_other_data=True,  # Show data points that do not match any batch effects
        harmonize_data=True,  # Set this to False to see the difference
        show_legend=False,  # Don't show the legend because it crowds the plot
    );



.. image:: 02_BLR_files/02_BLR_53_0.png

