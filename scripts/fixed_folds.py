"""Reproduce the unshuffled grouped folds used for the paper.

The paper used NumPy 2.2.6 and scikit-learn 1.7.2 on ARM. Groups were assigned in reverse np.argsort(group sizes) order. For paired data
all group sizes are equal, and the order of ties can vary across processors and library versions.

This implementation repeats the original sorting order in Python. For the same pair IDs and number of folds, the assignment is
deterministic. Shuffled folds still use scikit-learn.

Groups may have different sizes. If the reproduced quicksort requires a fallback to heapsort, the function raises RuntimeError.
"""
from functools import lru_cache

import numpy as np
from sklearn.model_selection import GroupKFold as _GroupKFold
from sklearn.utils import indexable


@lru_cache(maxsize=4096)
def _order(sizes):
    """np.argsort(sizes) step by step as in the plain C code of numpy: quicksort (median of three) with insertion sort."""
    v, a, stack = sizes, list(range(len(sizes))), []
    left, right, depth = 0, len(sizes) - 1, 2 * (len(sizes).bit_length() - 1)
    while True:
        while right - left > 15:
            if depth < 0:
                raise RuntimeError("numpy would change to heapsort here, which this function does not repeat")
            mid = left + ((right - left) >> 1)
            if v[a[mid]] < v[a[left]]: a[mid], a[left] = a[left], a[mid]
            if v[a[right]] < v[a[mid]]: a[right], a[mid] = a[mid], a[right]
            if v[a[mid]] < v[a[left]]: a[mid], a[left] = a[left], a[mid]
            pivot, i, j = v[a[mid]], left, right - 1
            a[mid], a[j] = a[j], a[mid]
            while True:
                i += 1
                while v[a[i]] < pivot: i += 1
                j -= 1
                while pivot < v[a[j]]: j -= 1
                if i >= j: break
                a[i], a[j] = a[j], a[i]
            a[i], a[right - 1] = a[right - 1], a[i]
            depth -= 1
            if i - left < right - i:                       # the larger part waits on the stack
                stack.append((i + 1, right, depth)); right = i - 1
            else:
                stack.append((left, i - 1, depth)); left = i + 1
        for i in range(left + 1, right + 1):
            x, j = a[i], i
            while j > left and v[x] < v[a[j - 1]]:
                a[j] = a[j - 1]; j -= 1
            a[j] = x
        if not stack: return a
        left, right, depth = stack.pop()


class GroupKFold(_GroupKFold):
    """GroupKFold(n_splits) with the folds of the paper. With shuffle=True it is the class of scikit-learn, unchanged."""

    def split(self, X, y=None, groups=None):
        if getattr(self, "shuffle", False):
            yield from super().split(X, y, groups)
            return
        X, y, groups = indexable(X, y, groups)                 # all of the same length
        names, group = np.unique(np.asarray(groups), return_inverse=True)
        if len(names) < self.n_splits:
            raise ValueError(f"{self.n_splits} folds need at least {self.n_splits} groups, got {len(names)}")
        sizes = np.bincount(group.ravel()); load = [0] * self.n_splits; fold_of = np.zeros(len(names), int)
        for g in reversed(_order(tuple(sizes.tolist()))):  # largest group first, each to the fold with the fewest rows
            k = load.index(min(load)); load[k] += int(sizes[g]); fold_of[g] = k
        fold = fold_of[group.ravel()]
        for k in range(self.n_splits):
            yield np.flatnonzero(fold != k), np.flatnonzero(fold == k)
