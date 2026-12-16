Transfer a pretrained model to your own data
============================================

.. container:: notebook-download

   :download:`Download Jupyter notebook <notebooks/12_transfer_pretrained.ipynb>`

The `PCN lab <https://predictiveclinicalneuroscience.com/>`__ shares a
collection of pretrained models on
`SURFdrive <https://surfdrive.surf.nl/s/NbqsLSa9zRrea7i>`__. Currently
we cover structural MRI, functional MRI and diffusion MRI. In this
tutorial we will show you how to transfer such a model to your own data.

If you prefer a graphical interface to writing code,
`PCNportal <https://pcnportal.dccn.nl/>`__ lets you transfer these
pretrained models through a web browser.

Imports
-------

.. code:: ipython3

    import os
    import warnings
    
    import pandas as pd
    import seaborn as sns
    
    import pcntoolkit.util.output
    from pcntoolkit import (
        NormativeModel,
        NormData,
        fetch_model,
        list_models,
        load_fcon1000,
        plot_centiles_advanced,
    )
    
    sns.set_style("darkgrid")
    
    warnings.simplefilter(action="ignore", category=FutureWarning)
    pd.options.mode.chained_assignment = None
    pcntoolkit.util.output.Output.set_show_messages(False)

1. See which pretrained models are available
--------------------------------------------

The pretrained models live on
`SURFdrive <https://surfdrive.surf.nl/s/NbqsLSa9zRrea7i>`__.
``list_models()`` asks the server which ones are available.

.. code:: ipython3

    list_models()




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
          <th></th>
          <th>kind</th>
          <th>modality</th>
          <th>measure</th>
          <th>name</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>models</td>
          <td>anat</td>
          <td>thickness</td>
          <td>meas-thickness_atlas-DES_alg-BLRw</td>
        </tr>
        <tr>
          <th>1</th>
          <td>models</td>
          <td>anat</td>
          <td>thickness</td>
          <td>meas-thickness_atlas-DES_alg-HBRSHASHb</td>
        </tr>
        <tr>
          <th>2</th>
          <td>models</td>
          <td>anat</td>
          <td>thickness</td>
          <td>meas-thickness_atlas-DK_alg-HBRSHASHb</td>
        </tr>
        <tr>
          <th>3</th>
          <td>models</td>
          <td>anat</td>
          <td>SCvolume</td>
          <td>meas-SCvolume_atlas-aseg_alg-BLRw</td>
        </tr>
        <tr>
          <th>4</th>
          <td>models</td>
          <td>anat</td>
          <td>SCvolume</td>
          <td>meas-SCvolume_atlas-aseg_alg-HBRSHASHb</td>
        </tr>
        <tr>
          <th>5</th>
          <td>models</td>
          <td>anat</td>
          <td>area</td>
          <td>meas-area_atlas-DES_alg-BLRw</td>
        </tr>
        <tr>
          <th>6</th>
          <td>models</td>
          <td>anat</td>
          <td>area</td>
          <td>meas-area_atlas-DES_alg-HBRSHASHb</td>
        </tr>
        <tr>
          <th>7</th>
          <td>models</td>
          <td>anat</td>
          <td>area</td>
          <td>meas-area_atlas-DK_alg-BLRw</td>
        </tr>
        <tr>
          <th>8</th>
          <td>models</td>
          <td>anat</td>
          <td>area</td>
          <td>meas-area_atlas-DK_alg-HBRSHASHb</td>
        </tr>
        <tr>
          <th>9</th>
          <td>models</td>
          <td>anat</td>
          <td>GMvolume</td>
          <td>meas-GMvolume_atlas-vox_sw-FSLANTs_desc-smooth...</td>
        </tr>
        <tr>
          <th>10</th>
          <td>models</td>
          <td>anat</td>
          <td>GMvolume</td>
          <td>meas-GMvolume_atlas-vox_sw-FSLANTs_desc-smooth...</td>
        </tr>
        <tr>
          <th>11</th>
          <td>models</td>
          <td>anat</td>
          <td>GMvolume</td>
          <td>meas-GMvolume_atlas-vox_sw-FSLANTs_desc-unsmoo...</td>
        </tr>
        <tr>
          <th>12</th>
          <td>models</td>
          <td>anat</td>
          <td>jacobian</td>
          <td>meas-jacobian_atlas-vox_sw-ANTs_alg-BLRw</td>
        </tr>
        <tr>
          <th>13</th>
          <td>models</td>
          <td>anat</td>
          <td>jacobian</td>
          <td>meas-jacobian_atlas-vox_sw-ANTs_desc-reversed_...</td>
        </tr>
        <tr>
          <th>14</th>
          <td>models</td>
          <td>anat</td>
          <td>WMvolume</td>
          <td>meas-WMvolume_atlas-vox_sw-FSLANTs_desc-smooth...</td>
        </tr>
        <tr>
          <th>15</th>
          <td>models</td>
          <td>anat</td>
          <td>WMvolume</td>
          <td>meas-WMvolume_atlas-vox_sw-FSLANTs_desc-smooth...</td>
        </tr>
        <tr>
          <th>16</th>
          <td>models</td>
          <td>anat</td>
          <td>WMvolume</td>
          <td>meas-WMvolume_atlas-vox_sw-FSLANTs_desc-unsmoo...</td>
        </tr>
        <tr>
          <th>17</th>
          <td>models</td>
          <td>dwi</td>
          <td>fa</td>
          <td>meas-fa_atlas-JHU_alg-BLRw</td>
        </tr>
        <tr>
          <th>18</th>
          <td>models</td>
          <td>func</td>
          <td>fc</td>
          <td>meas-fc_atlas-Yeo17_alg-BLRw</td>
        </tr>
        <tr>
          <th>19</th>
          <td>correlation_matrices</td>
          <td>anat</td>
          <td>thickness</td>
          <td>meas-thickness_atlas-DK_corrmat</td>
        </tr>
        <tr>
          <th>20</th>
          <td>correlation_matrices</td>
          <td>anat</td>
          <td>SCvolume</td>
          <td>meas-SCvolume_atlas-aseg_corrmat</td>
        </tr>
      </tbody>
    </table>
    </div>



The names follow a BIDS-like scheme,
``meas-<measure>_atlas-<atlas>_alg-<algorithm>``, sometimes with extra
keys:

+-----------------------+-----------------------+-----------------------+
| Key                   | Meaning               | Examples              |
+=======================+=======================+=======================+
| ``meas``              | What is modelled      | ``thickness``,        |
|                       |                       | ``area``,             |
|                       |                       | ``SCvolume``          |
|                       |                       | (subcortical volume), |
|                       |                       | ``GMvolume`` (gray    |
|                       |                       | matter volume),       |
|                       |                       | ``WMvolume`` (white   |
|                       |                       | matter volume),       |
|                       |                       | ``jacobian``, ``fa``  |
|                       |                       | (fractional           |
|                       |                       | anisotropy), ``fc``   |
|                       |                       | (functional           |
|                       |                       | connectivity)         |
+-----------------------+-----------------------+-----------------------+
| ``atlas``             | How the brain is      | ``DES`` (Destrieux),  |
|                       | divided into regions  | ``DK``                |
|                       |                       | (Desikan-Killiany),   |
|                       |                       | ``aseg``, ``JHU``,    |
|                       |                       | ``Yeo17``, ``vox``    |
|                       |                       | (voxelwise)           |
+-----------------------+-----------------------+-----------------------+
| ``alg``               | Algorithm             | ``BLRw``: Bayesian    |
|                       |                       | Linear Regression     |
|                       |                       | with a warp (`Fraza   |
|                       |                       | et al.,               |
|                       |                       | 2021 <https://doi.    |
|                       |                       | org/10.1016/j.neuroim |
|                       |                       | age.2021.118715>`__); |
|                       |                       | ``HBRSHASHb``:        |
|                       |                       | Hierarchical Bayesian |
|                       |                       | Regression with a     |
|                       |                       | SHASH likelihood (`de |
|                       |                       | Boer et al.,          |
|                       |                       | 202                   |
|                       |                       | 4 <https://direct.mit |
|                       |                       | .edu/imag/article/doi |
|                       |                       | /10.1162/imag_a_00132 |
|                       |                       | /120371/Non-Gaussian- |
|                       |                       | normative-modelling-w |
|                       |                       | ith-hierarchical>`__) |
+-----------------------+-----------------------+-----------------------+
| ``sw`` (optional)     | Software that         | ``ANTs``, ``FSLANTs`` |
|                       | produced the input    |                       |
|                       | measures              |                       |
+-----------------------+-----------------------+-----------------------+
| ``desc`` (optional)   | Any other detail      | ``smooth``,           |
|                       |                       | ``unsmooth``          |
+-----------------------+-----------------------+-----------------------+

Each model comes in one or more **versions** (``1.0``, ``1.1``, …). A
new version may, for example, add subjects or sites. On SURFdrive,
``CHANGES.md`` in the model folder says what changed.

All our pretrained models are estimated on healthy subjects only.

2. Pick the model that matches our data
---------------------------------------

The model has to match the data we want to transfer it to. A decisive
factor is the modality: a model trained on cortical thickness cannot say
anything about diffusion measures.

The data we will select for this tutorial is the FCON1000 dataset, which
contains structural MRI parcellated with the Destrieux atlas. For this
reason, we decide to use the pretrained model
``meas-thickness_atlas-DES_alg-BLRw``: cortical thickness, Destrieux
parcellation, trained on 67,720 scans from 89 sites.

   Exercise: Can you select another pretrained model that matches
   FCON1000? If yes, run the analysis again with it and compare the
   centiles.

.. code:: ipython3

    # Download the model, unless it is already in save_dir
    model_dir = fetch_model(
        "meas-thickness_atlas-DES_alg-BLRw",
        version="1.1", # select a specific version of the model for reproducibility
        save_dir=os.path.abspath("resources/pretrained"),
    )
    
    print(f"Model available at {model_dir}")


.. code:: text

    Downloading [##############################] 4 / 4 MB
    Unzipping   [##############################] 102 / 102 MB


.. code:: text

    Model available at c:\Users\kontsi\Documents\GitHub\PCNtoolkit-local\examples\resources\pretrained\meas-thickness_atlas-DES_alg-BLRw\1.1


3. Load the model and see what it expects
-----------------------------------------

A pretrained model carries its own configuration: the covariates it was
trained with and the brain measures it can predict. In
`SURFdrive <https://surfdrive.surf.nl/s/NbqsLSa9zRrea7i>`__ each model’s
version carries a ``README.md`` that can help you find this info.

Loading may print a warning that the model was saved with an older
PCNtoolkit version. That is expected: PCNtoolkit updates the old model
file to the current format while loading it, so you can keep using
models published earlier.

.. code:: ipython3

    model = NormativeModel.load(model_dir)
    
    covariates = model.covariates
    batch_effects = list(model.unique_batch_effects.keys())
    
    print(f"Covariates    : {covariates}")
    print(f"Batch effects : {batch_effects}")
    for be in batch_effects:
        levels = model.unique_batch_effects[be]
        print(f"  {be}: {len(levels)} levels, e.g. {list(levels)[:3]}")
    print(f"Response vars : {len(model.response_vars)}")


.. code:: text

    C:\Users\kontsi\Documents\GitHub\PCNtoolkit-local\pcntoolkit\util\migration.py:178: UserWarning: This model was saved with PCNtoolkit v1.1.1, but you are running v1.4.0. Loading this model in v1.4.0...
      warnings.warn(
    C:\Users\kontsi\Documents\GitHub\PCNtoolkit-local\pcntoolkit\util\migration.py:178: UserWarning: This model was saved with PCNtoolkit v1.1.2, but you are running v1.4.0. Loading this model in v1.4.0...
      warnings.warn(


.. code:: text

    Covariates    : ['age']
    Batch effects : ['site', 'sex']
      site: 89 levels, e.g. ['ABCD_01', 'ABCD_02', 'ABCD_03']
      sex: 2 levels, e.g. ['F', 'M']
    Response vars : 150


4. Prepare our own data
-----------------------

Matching the modality was the first step; two more things need to line
up.

a. **The brain measures must have the same names.** Only measures
   present in both the model and our data can be transferred. Some
   response variables may also have failed to fit during the original
   training, so we skip those as well.

b. **The batch effects must use the same encoding.** The BLR lifespan
   models code sex as ``F``/``M``, whereas FCON1000 codes it as
   ``0``/``1``. Without this recoding the transfer does not recognise
   the sex groups.

.. code:: ipython3

    # Load FCON1000 as a dataframe
    fcon = load_fcon1000().to_dataframe()
    fcon.columns = [c[1] if isinstance(c, tuple) else c for c in fcon.columns]
    
    # The lifespan BLR models expect sex coded as F/M
    if (
        set(fcon["sex"].unique()) <= {0, 1}
    ):  # note that load_fcon1000() already converts sex to M/F, so this check is not strictly necessary
        fcon["sex"] = fcon["sex"].map({0: "F", 1: "M"})
    
    fcon["sub_id"] = fcon.index.astype(str)
    
    # Keep response variables that the model knows AND that were fitted successfully
    shared = [v for v in model.response_vars if v in fcon.columns]
    response_vars = [v for v in shared if model[v].is_fitted]
    
    print(f"Shared with the pretrained model : {len(shared)}")
    print(f"Of which successfully fitted     : {len(response_vars)}")
    print(f"Skipped (not fitted)             : {sorted(set(shared) - set(response_vars))}")


.. code:: text

    Shared with the pretrained model : 150
    Of which successfully fitted     : 150
    Skipped (not fitted)             : []


For this tutorial we transfer only one response variable to keep the
output readable and fast. You can skip the next cell to transfer all of
the response variables.

.. code:: ipython3

    response_vars = [
        "lh_MeanThickness_thickness",
    ]

Also for this tutorial we pick a single site from the FCON1000 dataset.
The pretrained model has never seen this site, which is exactly why we
need to perform the transfer.

Transfer can handle any number of sites at once, learning a separate
offset for each. Add more names to the ``sites`` list below to transfer
to several sites together.

.. code:: ipython3

    print(f"FCON1000 contains {fcon['site'].nunique()} sites:")
    print()
    print(fcon["site"].value_counts().to_string())


.. code:: text

    FCON1000 contains 23 sites:
    
    site
    Beijing_Zang         198
    Cambridge_Buckner    198
    Oulu                 102
    ICBM                  85
    NewYork_a             83
    Milwaukee_b           46
    AnnArbor_b            32
    Cleveland             31
    SaintLouis            31
    Atlanta               28
    Berlin_Margulies      26
    NewYork_a_ADHD        25
    AnnArbor_a            24
    Baltimore             23
    Oxford                22
    Bangor                20
    Leiden_2200           19
    Newark                19
    Queensland            19
    PaloAlto              17
    Munchen               15
    Leiden_2180           12
    Pittsburgh             3


.. code:: ipython3

    sites = ["Beijing_Zang"]
    my_data = fcon[fcon["site"].isin(sites)]
    
    print(f"Selected {len(sites)} site(s): {len(my_data)} subjects")
    print(f"Age range: {my_data['age'].min():.1f} - {my_data['age'].max():.1f}")
    print(my_data["sex"].value_counts().to_string())


.. code:: text

    Selected 1 site(s): 198 subjects
    Age range: 18.0 - 26.0
    sex
    F    122
    M     76


We wrap the dataframe in a ``NormData`` object and split it in two:

The **adaptation set** is used to learn how our new site differs from
the sites the reference model was trained on (aka “site correction”).

The **test set** is what we actually compute deviation scores for.

The adaptation set needs enough subjects to estimate the site offset
reliably; we recommend 20–100 healthy controls per new site. The test
set can be any size, down to a single patient.

.. code:: ipython3

    norm_data = NormData.from_dataframe(
        name="my_site",
        dataframe=my_data,
        covariates=covariates,
        batch_effects=batch_effects,
        response_vars=response_vars,
        subject_ids="sub_id",
        remove_Nan=True,
    )
    
    # Half to adapt the model to our site, half to compute deviation scores for
    adapt, test = norm_data.train_test_split(splits=[0.5, 0.5])
    
    print(f"Adaptation set: {adapt.X.shape[0]} subjects")
    print(f"Test set      : {test.X.shape[0]} subjects")


.. code:: text

    Adaptation set: 99 subjects
    Test set      : 99 subjects


5. Transfer
-----------

Everything is in place, so the transfer itself is a single call. It
adapts the pretrained model to our site and returns predictions for the
test set.

.. code:: ipython3

    transferred_model = model.transfer_predict(
        adapt, test, save_dir=os.path.abspath("resources/transferred_model")
    )

6. Plot
-------

The transferred model is an ordinary PCNtoolkit model, so we can plot
centiles for it just like any other.

Note that the centiles only span the age range of the site we
transferred to, not the age range of the reference model.

.. code:: ipython3

    plot_centiles_advanced(
        transferred_model,
        scatter_data=test,
        batch_effects="all",
        show_legend=False,
    );



.. image:: 12_transfer_pretrained_files/12_transfer_pretrained_21_0.png

