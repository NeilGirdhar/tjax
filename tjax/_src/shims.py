from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import update_wrapper
from typing import Any, Concatenate, Self, cast, overload

import jax
from jax.tree_util import Partial

from .function_markers import all_wrapper_assignments, jit_marker


def jit[F: Callable[..., Any]](func: F, **kwargs: object) -> F:
    """A version of jax.jit that preserves flags.

    This ensures that abstract methods stay abstract, method overrides remain overrides.
    """
    retval = jax.jit(func, **kwargs)  # type: ignore
    _ = update_wrapper(retval, func, all_wrapper_assignments)
    setattr(retval, jit_marker, kwargs)
    # Return type is fixed by https://github.com/NeilGirdhar/jax/tree/jit_annotation.
    return cast("F", retval)


class custom_vjp[**P, R_co]:  # ruff:ignore[non-camel-case-class-name]
    """A shim class over jax.custom_vjp that uses ParamSpec.

    Args:
        func: The function to decorate.
        static_argnums: The indices of the **static** arguments -- nothing to do with
            differentiation.
    """

    vjp: jax.custom_vjp[R_co]

    def __init__(self, func: Callable[P, R_co], *, static_argnums: tuple[int, ...] = ()) -> None:
        super().__init__()
        static_argnums = tuple(sorted(static_argnums))
        self.vjp = jax.custom_vjp(func, nondiff_argnums=static_argnums)
        _ = update_wrapper(self, func, all_wrapper_assignments)

    def defvjp(self, fwd: Callable[P, tuple[R_co, Any]], bwd: Callable[..., Any]) -> None:
        self.vjp.defvjp(fwd, bwd)

    def __call__(self, /, *args: P.args, **kwargs: P.kwargs) -> R_co:
        return self.vjp(*args, **kwargs)


class custom_vjp_method[U, **P, R_co]:  # ruff:ignore[non-camel-case-class-name]
    """A shim class over jax.custom_vjp that uses ParamSpec and works with methods.

    Args:
        func: The method to decorate.
        static_argnums: The indices of the **static** arguments -- nothing to do with
            differentiation.
    """

    vjp: jax.custom_vjp[R_co]

    def __init__(
        self, func: Callable[Concatenate[U, P], R_co], *, static_argnums: tuple[int, ...] = ()
    ) -> None:
        super().__init__()
        static_argnums = tuple(sorted(static_argnums))
        self.vjp = jax.custom_vjp(func, nondiff_argnums=static_argnums)
        _ = update_wrapper(self, func, all_wrapper_assignments)

    def defvjp(
        self, fwd: Callable[Concatenate[U, P], tuple[R_co, Any]], bwd: Callable[..., Any]
    ) -> None:
        self.vjp.defvjp(fwd, bwd)

    def __call__(self, u: U, /, *args: P.args, **kwargs: P.kwargs) -> R_co:
        return self.vjp(u, *args, **kwargs)

    @overload
    def __get__(self, instance: None, owner: object = None) -> Self: ...
    @overload
    def __get__(self, instance: U, owner: object = None) -> Callable[P, R_co]: ...
    def __get__(self, instance: Any, owner: object = None) -> Callable[..., R_co]:
        if instance is None:
            return self
        # Create a partial function application corresponding to a bound method.
        return Partial(self, instance)


class custom_jvp[**P, R_co]:  # ruff:ignore[non-camel-case-class-name]
    """A shim class over jax.custom_jvp that uses ParamSpec.

    Args:
        func: The function to decorate.
        nondiff_argnums: The indices of the non-differentiated arguments.
    """

    def __init__(self, func: Callable[P, R_co], *, nondiff_argnums: tuple[int, ...] = ()) -> None:
        super().__init__()
        nondiff_argnums = tuple(sorted(nondiff_argnums))
        self.jvp = jax.custom_jvp(func, nondiff_argnums=nondiff_argnums)
        _ = update_wrapper(self, func, all_wrapper_assignments)

    def defjvp(self, jvp: Callable[..., tuple[R_co, R_co]]) -> None:
        """Implement the custom forward pass of the custom derivative.

        Args:
            jvp: The custom forward pass.
        """
        _ = self.jvp.defjvp(jvp)

    def __call__(self, /, *args: P.args, **kwargs: P.kwargs) -> R_co:
        return self.jvp(*args, **kwargs)


class custom_jvp_method[U, **P, R_co]:  # ruff:ignore[non-camel-case-class-name]
    """A shim class over jax.custom_jvp that uses ParamSpec and works with methods.

    Args:
        func: The method to decorate.
        nondiff_argnums: The indices of the non-differentiated arguments.
    """

    def __init__(
        self, func: Callable[Concatenate[U, P], R_co], *, nondiff_argnums: tuple[int, ...] = ()
    ) -> None:
        super().__init__()
        nondiff_argnums = tuple(sorted(nondiff_argnums))
        self.jvp = jax.custom_jvp(func, nondiff_argnums=nondiff_argnums)
        _ = update_wrapper(self, func, all_wrapper_assignments)

    def defjvp(self, jvp: Callable[Concatenate[U, P], tuple[R_co, R_co]]) -> None:
        """Implement the custom forward pass of the custom derivative.

        Args:
            jvp: The custom forward pass.
        """
        _ = self.jvp.defjvp(jvp)

    def __call__(self, u: U, /, *args: P.args, **kwargs: P.kwargs) -> R_co:
        return self.jvp(u, *args, **kwargs)

    @overload
    def __get__(self, instance: None, owner: object = None) -> Self: ...
    @overload
    def __get__(self, instance: U, owner: object = None) -> Callable[P, R_co]: ...
    def __get__(self, instance: Any, owner: Any = None) -> Callable[..., R_co]:
        if instance is None:
            return self
        # Create a partial function application corresponding to a bound method.
        return Partial(self, instance)


def hessian[U](
    fun: Callable[..., U],
    argnums: int | Sequence[int] = 0,
    *,
    has_aux: bool = False,
    holomorphic: bool = False,
    reverse_only: bool = False,
) -> Callable[..., U]:
    """Compute the Hessian of ``fun``.

    Wraps :func:`jax.hessian` (forward-over-reverse) by default, or uses
    double reverse-mode (``jacrev(jacrev(...))`` when ``reverse_only=True``.

    Args:
        fun: The scalar-valued function to differentiate.
        argnums: Which positional argument(s) to differentiate with respect to.
        has_aux: If ``True``, ``fun`` returns ``(value, aux)`` and the Hessian
            is computed only for ``value``.
        holomorphic: If ``True``, assume ``fun`` is holomorphic.
        reverse_only: If ``True``, use double reverse-mode instead of
            forward-over-reverse.  This can be cheaper when the input
            dimensionality is large.
    """
    if not reverse_only:
        return jax.hessian(fun, argnums=argnums, has_aux=has_aux, holomorphic=holomorphic)
    return jax.jacrev(
        jax.jacrev(fun, argnums, has_aux=has_aux, holomorphic=holomorphic),
        argnums,
        has_aux=has_aux,
        holomorphic=holomorphic,
    )
