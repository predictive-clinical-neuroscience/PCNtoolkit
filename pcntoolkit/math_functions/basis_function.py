from __future__ import annotations

import copy
import warnings
from abc import ABC, abstractmethod

import numpy as np
from scipy.interpolate import BSpline

from pcntoolkit.util.migration import registry
from pcntoolkit.util.output import Errors, Output


def create_basis_function(
    basis_type: str | dict | None,
    basis_column: int = 0,
    **kwargs,
) -> BasisFunction:
    if isinstance(basis_type, dict):
        return BasisFunction.from_dict(basis_type)
    elif basis_type in ["polynomial", "PolynomialBasisFunction"]:
        return PolynomialBasisFunction(basis_column, **kwargs)
    elif basis_type in ["bspline", "BsplineBasisFunction"]:
        new_knots = kwargs.pop("knots", [])
        if isinstance(new_knots, list):
            new_knots = np.array(new_knots)
        return BsplineBasisFunction(basis_column, **kwargs, knots=new_knots)
    elif basis_type in ["Composite", "CompositeBasis"]:
        # from_dict passes parts already loaded with the model's version
        parts = [
            p if isinstance(p, BasisFunction) else BasisFunction.from_dict(p)
            for p in kwargs["parts"]
        ]
        interactions = kwargs.get("interactions", None)
        composite = CompositeBasisFunction(
            parts,
            interactions=interactions,
            include_untransformed=kwargs.get("include_untransformed", False),
        )
        composite.n_features_in = kwargs.get("n_features_in")
        composite.is_fitted = kwargs.get("is_fitted", all(p.is_fitted for p in parts))
        return composite
    elif basis_type in ["fractional_polynomial", "FractionalPolynomialBasisFunction"]:
        return FractionalPolynomialBasisFunction(basis_column, **kwargs)
    else:
        return LinearBasisFunction(basis_column, **kwargs)


class BasisFunction(ABC):
    def __init__(
        self,
        basis_column: int = 0,
        **kwargs,
    ):
        self.basis_column = basis_column
        self.is_fitted: bool = kwargs.get("is_fitted", False)
        self.basis_name: str = kwargs.get("basis_name", "basis")
        self.min: float | None = kwargs.get("min", None)
        self.max: float | None = kwargs.get("max", None)
        self.compute_min: bool = self.min is None
        self.compute_max: bool = self.max is None

    @classmethod
    def from_dict(cls, my_dict: dict, version: str | None = None) -> "BasisFunction":
        # Apply any registered BasisFunction migrations for this version.
        my_dict = registry.migrate("BasisFunction", my_dict, version=version)
        basis_function_type = my_dict["basis_function"]
        # The parts have no ptk_version of their own, so pass the model's
        # version down; otherwise they are migrated as if saved with v0.0.0.
        if basis_function_type in ["Composite", "CompositeBasis"]:
            parts = [cls.from_dict(p, version=version) for p in my_dict["parts"]]
            my_dict = {**my_dict, "parts": parts}
        return create_basis_function(basis_function_type, **my_dict)

    @classmethod
    def from_args(cls, name: str, args: dict) -> BasisFunction:
        basis_function_type = args.pop(name, "linear")
        if basis_function_type == "bspline":
            nknots = args.pop(f"{name}_nknots", 3)
            degree = args.pop(f"{name}_degree", 3)
            left_expand = args.pop(f"{name}_left_expand", 0.05)
            right_expand = args.pop(f"{name}_right_expand", 0.05)
            knot_method = args.pop(f"{name}_knot_method", "uniform")
            basis_column = args.pop(f"{name}_basis_column", None)
            return BsplineBasisFunction(
                basis_column=basis_column,
                degree=degree,
                nknots=nknots,
                left_expand=left_expand,
                right_expand=right_expand,
                knot_method=knot_method,
            )
        elif basis_function_type == "polynomial":
            degree = args.pop(f"{name}_degree", 3)
            basis_column = args.pop(f"{name}_basis_column", None)
            return PolynomialBasisFunction(basis_column=basis_column, degree=degree)
        else:
            basis_column = args.pop(f"{name}_basis_column", None)
            return LinearBasisFunction(basis_column=basis_column)

    def fit(self, X: np.ndarray) -> None:
        if len(X.shape) == 1:
            X = X[:, None]
        array = X[:, self.basis_column]
        if self.compute_min:
            self.min = np.min(array)
        if self.compute_max:
            self.max = np.max(array)
        self._fit(array)
        self.is_fitted = True

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError(Output.error(Errors.ERROR_BASIS_FUNCTION_NOT_FITTED))
        if len(X.shape) == 1:
            X = X[:, None]
        all_arrays = []
        for i in range(X.shape[1]):
            if i == self.basis_column:
                array = X[:, i]
                squeezed = np.squeeze(array)
                if squeezed.ndim > 1:
                    raise ValueError(Output.error(Errors.ERROR_DATA_MUST_BE_1D))
                transformed_array = self._transform(array)
                if transformed_array.ndim == 1:
                    transformed_array = transformed_array.reshape(-1, 1)
                all_arrays.append(transformed_array)
            else:
                copied_array = copy.deepcopy(X[:, i])
                all_arrays.append(copied_array[:, None])
        return np.concatenate(all_arrays, axis=1)

    @abstractmethod
    def _fit(self, data: np.ndarray) -> None:
        pass

    @abstractmethod
    def _transform(self, data: np.ndarray) -> np.ndarray:
        pass

    def to_dict(self) -> dict:
        mydict = copy.deepcopy(self.__dict__)
        mydict["basis_function"] = self.__class__.__name__
        return mydict

    @property
    @abstractmethod
    def dimension(self):
        pass


class PolynomialBasisFunction(BasisFunction):
    def __init__(
        self,
        basis_column: int = 0,
        degree: int = 3,
        **kwargs,
    ):
        super().__init__(basis_column, **kwargs)
        self.degree = degree
        self.basis_name = "poly"

    def _fit(self, data: np.ndarray) -> None:
        pass

    def _transform(self, data: np.ndarray) -> np.ndarray:
        transformed_array = np.power.outer(data, np.arange(1, self.degree + 1))
        return transformed_array

    @property
    def dimension(self):
        return self.degree


class BsplineBasisFunction(BasisFunction):
    """B-spline basis function for nonlinear covariate effects.

    Transforms the selected covariate into a B-spline design matrix using
    the specified degree and knot configuration.

    By default, only the B-spline basis functions are returned. The original
    covariate can optionally be included as an additional linear term by
    setting ``include_linear=True``. Since linear functions are already
    contained in the span of the B-spline basis, including this term may
    introduce linear dependence and is primarily provided for backward
    compatibility with models fitted using earlier PCNtoolkit versions.
    See `issue #542 <https://github.com/predictive-clinical-neuroscience/PCNtoolkit/issues/542>`_


    Parameters
    ----------
    basis_column : int, default=0
        Index of the covariate to which the B-spline transformation is applied.
    degree : int, default=3
        Degree of the B-spline basis.
    nknots : int, default=5
        Number of knots used to construct the basis.
    left_expand : float, default=0.05
        Fraction by which the lower boundary is expanded beyond the observed
        data range.
    right_expand : float, default=0.05
        Fraction by which the upper boundary is expanded beyond the observed
        data range.
    knot_method : {"uniform", "quantile"}, default="uniform"
        Method used to determine knot locations.
    knots : array-like or None, default=None
        Predefined knot sequence. If None, knots are estimated during fitting.
    include_linear : bool, default=False
        If True, prepend the original covariate to the B-spline design matrix.
        This reproduces the behavior of earlier PCNtoolkit versions and may
        introduce a redundant column.
    drop_first : bool, default=False
        If True, drop the first B-spline column. The B-spline columns sum to
        one, so together with an intercept one of them is redundant. Dropping
        it keeps the same set of curves, but makes each coefficient
        identifiable, which keeps transferred priors informative.

    Raises
    ------
    ValueError
        If ``knot_method`` is not ``"uniform"`` or ``"quantile"``.
    """

    def __init__(
        self,
        basis_column: int = 0,
        degree: int = 3,
        nknots: int = 5,
        left_expand: float = 0.05,
        right_expand: float = 0.05,
        knot_method: str = "uniform",
        knots: np.ndarray | list = None,
        include_linear: bool = False,
        drop_first: bool = False,
        **kwargs,
    ):
        super().__init__(basis_column, **kwargs)
        if knot_method not in ("uniform", "quantile"):
            raise ValueError(
                f"Unknown knot_method '{knot_method}'. "
                "Supported methods are 'uniform' and 'quantile'."
            )
        self.degree = degree
        self.nknots = nknots
        self.left_expand = left_expand
        self.right_expand = right_expand
        self.knot_method = knot_method
        self.include_linear = include_linear
        self.drop_first = drop_first
        if knots is not None:
            self.knots = list(knots)
        else:
            self.knots = None
        self.basis_name = "bspline"

    def _fit(self, data: np.ndarray) -> None:
        mymin = self.min
        mymax = self.max
        delta = mymax - mymin
        aug_min = mymin - delta * self.left_expand
        aug_max = mymax + delta * self.right_expand
        if self.knot_method == "uniform":
            knots = np.linspace(aug_min, aug_max, self.nknots)
        elif self.knot_method == "quantile":
            knots = np.percentile(data, np.linspace(0, 100, self.nknots))
        knots = np.concatenate(
            [[aug_min] * self.degree, knots, [aug_max] * self.degree]
        )
        self.knots = list(knots)

    def _transform(self, data: np.ndarray) -> np.ndarray:
        spline = BSpline.design_matrix(
            data,
            self.knots,
            self.degree,
            extrapolate=True,
        ).toarray()
        if self.drop_first:
            spline = spline[:, 1:]

        if self.include_linear:
            return np.concatenate((data.reshape(-1, 1), spline), axis=1)

        return spline

    def to_dict(self) -> dict:
        mydict = super().to_dict()
        mydict["degree"] = self.degree
        mydict["nknots"] = self.nknots
        mydict["left_expand"] = self.left_expand
        mydict["right_expand"] = self.right_expand
        mydict["knot_method"] = self.knot_method
        mydict["include_linear"] = self.include_linear
        mydict["drop_first"] = self.drop_first
        if self.knots is not None:
            mydict["knots"] = list(self.knots)
        else:
            mydict["knots"] = None
        return mydict

    @property
    def dimension(self):
        return (
            self.degree
            + self.nknots
            - 1
            + int(self.include_linear)
            - int(self.drop_first)
        )


class LinearBasisFunction(BasisFunction):
    def __init__(self, basis_column: int = 0, **kwargs):
        super().__init__(basis_column, **kwargs)
        self.basis_name = "linear"

    def _fit(self, data: np.ndarray) -> None:
        pass

    def _transform(self, data: np.ndarray) -> np.ndarray:
        return data

    @property
    def dimension(self):
        return 1


class CompositeBasisFunction(BasisFunction):
    """Combine basis functions and optionally construct pairwise interactions.

    An interaction lets the effect of one covariate depend on another,
    e.g. a different age curve for each sex. ``(0, 1)`` means
    ``parts[0] x parts[1]``.

    Output columns: first each covariate's basis (in covariate order),
    then the interaction columns. Covariates with no part are excluded by
    default. Example with covariates ``[age, sex, x3]``::

        parts=[BsplineBasisFunction(basis_column=0),   # age, 7 columns
               LinearBasisFunction(basis_column=1)]    # sex, 1 column
        interactions=[(0, 1)]

        columns 0-6   age B-spline
        column  7     sex
        columns 8-14  age B-spline x sex

    Here ``x3`` is excluded. To include it, add
    ``LinearBasisFunction(basis_column=2)`` to ``parts``. Alternatively,
    ``include_untransformed=True`` copies every uncovered covariate in its
    original position, before the interaction columns.

    Parameters
    ----------
    parts : list of BasisFunction
        Each element is a basis function that operates on a specific covariate column.
    interactions : list of tuple[int, int], optional
        Pairs of indices into ``parts`` (not covariate columns). For each
        pair ``(i, j)``, the products of all columns of ``parts[i]`` and
        ``parts[j]`` are appended to the output. Default: no interactions.

    include_untransformed : bool, default=False
        Copy covariates without a part into the output. Models saved before
        v1.4.1 are migrated to True to preserve their fitted design matrix.

    Attributes
    ----------
    n_features_in : int or None
        Number of input covariates, recorded by ``fit``. For a fitted legacy
        model without this field, the first ``transform`` records the width.
    is_fitted : bool
        Whether the composite has been fitted.
    dimension : int
        Number of output columns. With ``include_untransformed=True`` and
        unknown input width, warns and assumes zero uncovered covariates.

    Raises
    ------
    ValueError
        If an interaction is not a pair of integers, or refers to a part
        index outside ``0`` to ``len(parts) - 1``. Also raised by
        ``transform`` if called before ``fit``. Also raised for an empty
        selection, an invalid covariate index, or a changed input width.

    Notes
    -----
    Interaction terms are mathematical products of component basis outputs.
    Linear dependencies in the resulting design matrix are not detected or
    removed automatically.
    """

    def __init__(
        self,
        parts: list[BasisFunction],
        interactions: list[tuple[int, int]] | None = None,
        *,
        include_untransformed: bool = False,
    ) -> None:
        super().__init__(basis_column=0)
        if not parts and not include_untransformed:
            raise ValueError("Select at least one basis part.")
        self.parts = parts
        self.include_untransformed = include_untransformed
        self.n_features_in: int | None = None
        self.interactions = [] if interactions is None else interactions
        for pair in self.interactions:
            # Saved models store pairs as JSON lists, so accept lists too.
            if not isinstance(pair, (tuple, list)):
                raise ValueError(
                    Output.error(
                        Errors.ERROR_WRONG_TYPE,
                        name="Each interaction",
                        expected=(
                            "two numbers in round brackets inside a list, "
                            "e.g. interactions=[(0, 1)] or [(0, 1), (0, 2)]"
                        ),
                    )
                )
            if len(pair) != 2:
                raise ValueError(
                    f"Interaction {tuple(pair)} has {len(pair)} indices, but "
                    "only pairwise interactions (two numbers) such as (0, 1) "
                    "are supported. "
                )
            for k in pair:
                if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
                    raise ValueError(
                        Output.error(
                            Errors.ERROR_WRONG_TYPE,
                            name=f"Each part number in interaction {tuple(pair)}",
                            expected="an integer",
                        )
                    )
            for k in pair:
                # Reject negatives too: Python would read -1 as the last part.
                if not 0 <= k < len(parts):
                    raise ValueError(
                        f"Interaction {tuple(pair)} refers to part {k}, but "
                        f"valid part indices are 0 to {len(parts) - 1}."
                    )

    def _fit(self, data: np.ndarray) -> None:
        pass

    def _transform(self, data: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Use CompositeBasisFunction.transform instead.")

    def _validate_input(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 1:
            X = X[:, None]
        if X.ndim != 2 or X.shape[1] == 0:
            raise ValueError("X must contain one or more covariate columns.")
        for bf in self.parts:
            column = bf.basis_column
            if (
                isinstance(column, (bool, np.bool_))
                or not isinstance(column, (int, np.integer))
                or not 0 <= column < X.shape[1]
            ):
                raise ValueError(
                    f"basis_column must be an integer between 0 and "
                    f"{X.shape[1] - 1}; got {column!r}."
                )
        return X

    def fit(self, X: np.ndarray) -> None:
        X = self._validate_input(X)
        covered = {p.basis_column for p in self.parts}
        if not self.include_untransformed and len(covered) < X.shape[1]:
            warnings.warn(
                "Some covariates have no basis part and are not used. Set "
                "include_untransformed=True to copy them unchanged (the "
                "behaviour before v1.4.1).",
                UserWarning,
                stacklevel=2,
            )
        self.is_fitted = False
        for bf in self.parts:
            basis_column = bf.basis_column
            bf.basis_column = 0
            try:
                bf.fit(X[:, basis_column])
            finally:
                bf.basis_column = basis_column
        self.n_features_in = X.shape[1]
        self.is_fitted = True

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform input covariates using the fitted basis parts.

        Parameters
        ----------
        X : np.ndarray
            Input covariates in the same column order as during fitting.
            Column order is not validated.

        Returns
        -------
        np.ndarray
            Basis expansions, optional copied covariates, and interactions.
        """
        if not self.is_fitted:
            raise ValueError(Output.error(Errors.ERROR_BASIS_FUNCTION_NOT_FITTED))
        X = self._validate_input(X)
        if self.n_features_in is not None and X.shape[1] != self.n_features_in:
            raise ValueError(
                f"X has {X.shape[1]} columns; expected {self.n_features_in} "
                "columns, as during fit."
            )

        mats = []
        part_mats = [None] * len(self.parts)

        for c in range(X.shape[1]):
            transformed = False

            for part_idx, bf in enumerate(self.parts):
                if bf.basis_column == c:
                    bf.basis_column = 0
                    try:
                        mat = bf.transform(X[:, c])
                    finally:
                        bf.basis_column = c

                    mats.append(mat)
                    part_mats[part_idx] = mat
                    transformed = True

            if not transformed and self.include_untransformed:
                mats.append(X[:, c][:, None])

        for i, j in self.interactions:
            left = part_mats[i]
            right = part_mats[j]

            interaction = (left[:, :, None] * right[:, None, :]).reshape(X.shape[0], -1)

            mats.append(interaction)

        result = np.concatenate(mats, axis=1)
        # Legacy composites saved fitted parts but no input width. The first
        # transform records that width without refitting their spline knots.
        self.n_features_in = X.shape[1]
        return result

    def to_dict(self) -> dict:
        return {
            "basis_function": "CompositeBasis",
            "parts": [bf.to_dict() for bf in self.parts],
            "interactions": self.interactions,
            "include_untransformed": self.include_untransformed,
            "n_features_in": self.n_features_in,
            "is_fitted": self.is_fitted,
        }

    @property
    def dimension(self) -> int:
        interaction_dimension = sum(
            self.parts[i].dimension * self.parts[j].dimension
            for i, j in self.interactions
        )

        uncovered = 0
        if self.include_untransformed:
            if self.n_features_in is None:
                warnings.warn(
                    "dimension does not count covariates copied by "
                    "include_untransformed=True yet, because the number of "
                    "covariates is unknown until fit(). Call fit() first.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                uncovered = self.n_features_in - len(
                    {p.basis_column for p in self.parts}
                )
        return sum(p.dimension for p in self.parts) + interaction_dimension + uncovered


class FractionalPolynomialBasisFunction(BasisFunction):
    """
    Fractional polynomial basis function for modelling smooth nonlinear
    effects.

    The input must be strictly positive (do not standardize the covariates).
    Power convention:
        p = 0      -> log(x)
        p != 0     -> x**p

    Repeated powers:
        [p, p, p]  -> x**p, x**p * log(x), x**p * log(x)**2
    """

    DEFAULT_POWER_SET = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]

    AGE_FP_POWER_PRESETS = {
        1: {
            "default": [0.5],
        },
        2: {
            "default": [0.5, 1.0],
        },
        3: {
            "default": [0.5, 1.0, 2.0],
        },
    }

    def __init__(
        self,
        basis_column: int = 0,
        order: int = 3,
        powers: list | tuple | str | None = "default",
        power_set: list | tuple | None = None,
        eps: float = 1e-8,
        **kwargs,
    ):
        """
        Initialise the fractional polynomial basis function.

        Parameters
        ----------
        basis_column : int, default=0
            Column index to transform.

        order : int, default=3
            Fractional polynomial order. Must be 1, 2, or 3.

        powers : list, tuple, str, or None, default="default"

        power_set : list, tuple, or None, default=None
            Allowed fractional polynomial powers.

        eps : float, default=1e-8
            Numerical stability constant.
        """
        super().__init__(basis_column, **kwargs)

        if order not in [1, 2, 3]:
            raise ValueError("Fractional polynomial order must be 1, 2, or 3.")

        self.basis_name = "fractional_polynomial"
        self.order = int(order)
        self.eps = float(eps)

        self.power_set = (
            list(self.DEFAULT_POWER_SET)
            if power_set is None
            else [float(p) for p in power_set]
        )

        if powers is None:
            powers = "default"

        if isinstance(powers, str):
            presets = self.AGE_FP_POWER_PRESETS[self.order]

            if powers not in presets:
                raise ValueError(
                    f"Unknown preset '{powers}' for FP order {self.order}. "
                    f"Available presets are: {list(presets.keys())}"
                )

            self.powers = list(presets[powers])
        else:
            self.powers = [float(p) for p in powers]

        if len(self.powers) != self.order:
            raise ValueError(
                f"FP order {self.order} requires exactly {self.order} powers, "
                f"but received {len(self.powers)}: {self.powers}"
            )

        for power in self.powers:
            if power not in self.power_set:
                raise ValueError(
                    f"Power {power} is not in the allowed FP power set: "
                    f"{self.power_set}"
                )

    def _validate_positive_finite_input(self, data: np.ndarray) -> np.ndarray:
        """
        Validate that input values are finite and strictly positive.

        Returns
        -------
        np.ndarray
            One-dimensional validated input array.
        """
        x = np.asarray(data, dtype=float).reshape(-1)

        if not np.all(np.isfinite(x)):
            raise ValueError(
                "FractionalPolynomialBasisFunction received non-finite values."
            )

        if np.any(x <= 0):
            raise ValueError(
                "FractionalPolynomialBasisFunction requires strictly positive "
                "input values. Please shift or rescale the covariate before "
                "applying this basis function."
            )

        return np.maximum(x, self.eps)

    def _fit(self, data: np.ndarray) -> None:
        """
        This function is added just for compatibility with parent class.
        It only validates training data without computing or storing any
        parameters.
        """
        self._validate_positive_finite_input(data)

    def _transform(self, data: np.ndarray) -> np.ndarray:
        """
        Transform data into the fractional polynomial basis matrix.

        Returns
        -------
        np.ndarray
            Basis matrix of shape `(n_samples, order)`.
        """
        x = self._validate_positive_finite_input(data)
        log_x = np.log(x)

        columns = []
        power_counts = {}

        for power in self.powers:
            repeat_index = power_counts.get(power, 0)

            if power == 0.0:
                column = log_x.copy()
            else:
                column = np.power(x, power)

            if repeat_index > 0:
                column = column * np.power(log_x, repeat_index)

            columns.append(column)
            power_counts[power] = repeat_index + 1

        return np.column_stack(columns)

    @property
    def dimension(self) -> int:
        """
        Number of generated basis columns.
        """
        return self.order

    def to_dict(self) -> dict:
        """
        Serialize the basis function configuration.
        """
        mydict = super().to_dict()
        mydict["order"] = self.order
        mydict["powers"] = list(self.powers)
        mydict["power_set"] = list(self.power_set)
        mydict["eps"] = self.eps
        return mydict
