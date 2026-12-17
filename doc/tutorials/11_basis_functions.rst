Basis functions
===============

.. container:: notebook-download

   :download:`Download Jupyter notebook <notebooks/11_basis_functions.ipynb>`

Every normative model, BLR or HBR, needs to know how the response
variable may change with a covariate, for example how cortical volume
changes with age. The **basis function** sets this.

The simplest choice is a straight line (``LinearBasisFunction``). But
brain measures rarely change in a straight line across the lifespan, so
the classic choice is a B-spline (``BsplineBasisFunction``). It lets the
curve bend, which gives the model more flexibility.

.. code:: ipython3

    import os
    
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    
    from pcntoolkit import (
        BLR,
        BsplineBasisFunction,
        CompositeBasisFunction,
        LinearBasisFunction,
        make_prior,
    )
    
    # Load fcon1000 data
    data_path = os.path.join("pcntoolkit_resources", "data", "fcon1000.csv")
    url = "https://raw.githubusercontent.com/predictive-clinical-neuroscience/PCNtoolkit-demo/refs/heads/main/data/fcon1000.csv"
    df = pd.read_csv(data_path if os.path.exists(data_path) else url)
    
    covariates = ["age", "sex"]
    X = df[covariates].to_numpy()
    
    # For simplicity, show the output for only 2 women and 2 men
    X_example = df.groupby("sex").head(2)[covariates].to_numpy()

The covariates are age (column 0) and sex (column 1). Covariates must be
numbers, so sex is coded 0 for women and 1 for men. In the other
tutorials sex is a batch effect, which also accepts labels such as “F”
and “M”.

1. Basis functions in BLR and HBR
---------------------------------

.. code:: ipython3

    # Basis function of the mean in BLR
    blr = BLR(basis_function_mean=BsplineBasisFunction(basis_column=0, degree=3, nknots=5))
    
    # Basis function of mu in HBR
    mu = make_prior(
        linear=True, basis_function=BsplineBasisFunction(basis_column=0, degree=3, nknots=5)
    )

+---------------------------------------+-------------------------+-----------------------+
| Basis function                        | Columns                 | Use for               |
+=======================================+=========================+=======================+
| ``LinearBasisFunction``               | 1                       | a straight line       |
+---------------------------------------+-------------------------+-----------------------+
| ``PolynomialBasisFunction``           | ``degree``              | a simple curve (x,    |
|                                       |                         | x², …)                |
+---------------------------------------+-------------------------+-----------------------+
| ``BsplineBasisFunction``              | ``nknots + degree - 1`` | a smooth, flexible    |
|                                       |                         | curve                 |
+---------------------------------------+-------------------------+-----------------------+
| ``FractionalPolynomialBasisFunction`` | ``order``               | curves such as        |
|                                       |                         | log(x), for positive  |
|                                       |                         | covariates only       |
+---------------------------------------+-------------------------+-----------------------+
| ``CompositeBasisFunction``            | sum of its parts        | a different basis     |
|                                       |                         | function per          |
|                                       |                         | covariate             |
+---------------------------------------+-------------------------+-----------------------+

2. B-spline basis function
--------------------------

A B-spline turns one covariate into several columns. This is called a
**basis expansion**. The model gives each column a weight, and the
weighted columns add up to the curve.

- ``basis_column`` is the column of ``X`` to expand, counted from 0.
  Here 0 is age and 1 is sex.
- More ``nknots`` let the curve bend more, but add parameters to
  estimate.
- ``degree=1`` gives straight pieces with corners. ``degree=3`` gives a
  smooth curve.

.. code:: ipython3

    spline = BsplineBasisFunction(basis_column=0, degree=3, nknots=5)
    spline.fit(X)
    print(spline.dimension)
    pd.DataFrame(spline.transform(X_example)).round(2)


.. code:: text

    7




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
          <th>0</th>
          <th>1</th>
          <th>2</th>
          <th>3</th>
          <th>4</th>
          <th>5</th>
          <th>6</th>
          <th>7</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>0.00</td>
          <td>0.24</td>
          <td>0.59</td>
          <td>0.18</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>1.0</td>
        </tr>
        <tr>
          <th>1</th>
          <td>0.03</td>
          <td>0.51</td>
          <td>0.40</td>
          <td>0.05</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>1.0</td>
        </tr>
        <tr>
          <th>2</th>
          <td>0.16</td>
          <td>0.60</td>
          <td>0.23</td>
          <td>0.02</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.00</td>
          <td>0.22</td>
          <td>0.59</td>
          <td>0.19</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
        </tr>
      </tbody>
    </table>
    </div>



``dimension`` = 7. Columns 0-6 are the basis expansion of age
(``nknots + degree - 1`` = 5 + 3 - 1). Column 7 is sex, copied
unchanged.

.. code:: ipython3

    ages = np.linspace(X[:, 0].min(), X[:, 0].max(), 200)
    grid = np.column_stack([ages, np.zeros((200, 1))])
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
    for ax, (degree, nknots) in zip(axes, [(1, 5), (3, 5), (3, 10)], strict=True):
        b = BsplineBasisFunction(basis_column=0, degree=degree, nknots=nknots)
        b.fit(X)
        ax.plot(ages, b.transform(grid)[:, : b.dimension])
        ax.set_title(f"degree={degree}, nknots={nknots} ({b.dimension} columns)")
        ax.set_xlabel("age")
    plt.show()



.. image:: 11_basis_functions_files/11_basis_functions_9_0.png


3. Composite basis function
---------------------------

A composite takes a list of **parts**, one basis function per covariate.
Here only age, the first covariate, has a part. So sex is left out, and
a warning tells you so.

.. code:: ipython3

    composite = CompositeBasisFunction(
        # basis_column=0 is age. Sex (column 1) has no part
        [BsplineBasisFunction(basis_column=0, degree=3, nknots=5)]
    )
    composite.fit(X)
    composite.dimension


.. code:: text

    C:\tmp\ipykernel_9052\2438693427.py:5: UserWarning: Some covariates have no basis part and are not used. Set include_untransformed=True to copy them unchanged (the behaviour before v1.4.1).
      composite.fit(X)




.. code:: text

    7



To keep sex unchanged, as a plain spline does, set
``include_untransformed=True``. The warning then disappears.

.. code:: ipython3

    composite = CompositeBasisFunction(
        [BsplineBasisFunction(basis_column=0, degree=3, nknots=5)],
        include_untransformed=True,
    )
    composite.fit(X)
    composite.dimension




.. code:: text

    8



Or give sex its own part. Here age gets a spline and sex a straight
line, which gives the same 8 columns.

.. code:: ipython3

    composite = CompositeBasisFunction(
        [
            BsplineBasisFunction(basis_column=0, degree=3, nknots=5),  # age
            LinearBasisFunction(basis_column=1),  # sex
        ]
    )
    composite.fit(X)
    print(composite.dimension)
    pd.DataFrame(composite.transform(X_example)).round(2)


.. code:: text

    8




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
          <th>0</th>
          <th>1</th>
          <th>2</th>
          <th>3</th>
          <th>4</th>
          <th>5</th>
          <th>6</th>
          <th>7</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>0.00</td>
          <td>0.24</td>
          <td>0.59</td>
          <td>0.18</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>1.0</td>
        </tr>
        <tr>
          <th>1</th>
          <td>0.03</td>
          <td>0.51</td>
          <td>0.40</td>
          <td>0.05</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>1.0</td>
        </tr>
        <tr>
          <th>2</th>
          <td>0.16</td>
          <td>0.60</td>
          <td>0.23</td>
          <td>0.02</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.00</td>
          <td>0.22</td>
          <td>0.59</td>
          <td>0.19</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
        </tr>
      </tbody>
    </table>
    </div>



Columns 0-6 are the age spline and column 7 is sex.

Interactions
~~~~~~~~~~~~

An interaction lets the age curve differ between men and women.
``interactions=[(0, 1)]`` multiplies the first part in the list (age)
with the second part (sex).

.. code:: ipython3

    composite = CompositeBasisFunction(
        [
            BsplineBasisFunction(basis_column=0, degree=3, nknots=5),
            LinearBasisFunction(basis_column=1),
        ],
        interactions=[(0, 1)],
    )
    composite.fit(X)
    print(composite.dimension)
    pd.DataFrame(composite.transform(X_example)).round(2)


.. code:: text

    15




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
          <th>0</th>
          <th>1</th>
          <th>2</th>
          <th>3</th>
          <th>4</th>
          <th>5</th>
          <th>6</th>
          <th>7</th>
          <th>8</th>
          <th>9</th>
          <th>10</th>
          <th>11</th>
          <th>12</th>
          <th>13</th>
          <th>14</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>0</th>
          <td>0.00</td>
          <td>0.24</td>
          <td>0.59</td>
          <td>0.18</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>1.0</td>
          <td>0.00</td>
          <td>0.24</td>
          <td>0.59</td>
          <td>0.18</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
        </tr>
        <tr>
          <th>1</th>
          <td>0.03</td>
          <td>0.51</td>
          <td>0.40</td>
          <td>0.05</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>1.0</td>
          <td>0.03</td>
          <td>0.51</td>
          <td>0.40</td>
          <td>0.05</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
        </tr>
        <tr>
          <th>2</th>
          <td>0.16</td>
          <td>0.60</td>
          <td>0.23</td>
          <td>0.02</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.00</td>
          <td>0.00</td>
          <td>0.00</td>
          <td>0.00</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
        </tr>
        <tr>
          <th>3</th>
          <td>0.00</td>
          <td>0.22</td>
          <td>0.59</td>
          <td>0.19</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.00</td>
          <td>0.00</td>
          <td>0.00</td>
          <td>0.00</td>
          <td>0.0</td>
          <td>0.0</td>
          <td>0.0</td>
        </tr>
      </tbody>
    </table>
    </div>



Columns 8-14 are age x sex. Women are coded 0 and men 1, so these
columns are 0 for women and copy the age columns for men.
