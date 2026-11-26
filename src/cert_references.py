"""Exhaustive, preparation-bound normal references and frozen residual summaries."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
from scipy.spatial.distance import cdist

from cert_model_variants import ENDPOINT_SCORE, WINDOW_SCORE


@dataclass(frozen=True)
class ReferenceWindow:
    item_id: str
    group: str
    members: tuple[str, ...]
    # All actual input dependencies, including members. Tokens are qualified
    # source events, or days under a separately checked unique-event contract.
    source_tokens: object  # Explicit event set or a checked compact CERT DaySpan.


class ReferencePool:
    """No fitted state: exact distances to already standardized train windows."""
    def __init__(self, preparation_id, feature_columns, values, windows):
        self.preparation_id = preparation_id
        self.feature_columns = tuple(feature_columns)
        self.values = np.asarray(values)
        self.windows = tuple(windows)
        if (self.values.ndim != 3 or self.values.shape[1] != 5
                or self.values.shape[2] != len(self.feature_columns)
                or not np.isfinite(self.values).all() or self.values.dtype != np.float32
                or len(self.values) != len(windows)
                or len({w.item_id for w in windows}) != len(windows)
                or len(set(self.feature_columns)) != len(self.feature_columns)):
            raise ValueError('Unique IDs and finite float32 five-day train windows required')
        for w in windows:
            if (len(w.members) != 5 or len(set(w.members)) != 5 or w.members[-1] != w.item_id
                    or not w.group or not w.source_tokens):
                raise ValueError('Invalid reference provenance')
        self.flat = self.values.reshape(len(self.values), 5 * len(self.feature_columns)).astype(np.float64)
        self.ids = np.asarray([w.item_id for w in windows], dtype=str)

    def _query(self, values, preparation_id, feature_columns):
        values = np.asarray(values)
        if (preparation_id != self.preparation_id or tuple(feature_columns) != self.feature_columns
                or values.shape != self.values.shape[1:] or values.dtype != np.float32
                or not np.isfinite(values).all()):
            raise ValueError('Query must use the identical preparation, schema and float32 window')
        return values

    def distances(self, values):
        """Exhaustive float64 accumulation; no rounded norm/dot-product shortcut."""
        flat = np.asarray(values, dtype=np.float64).reshape(1, -1)
        return np.sqrt(cdist(flat, self.flat, metric='sqeuclidean')[0] / flat.shape[1])

    def ranked(self, query, values, *, cross_group=False):
        distances = self.distances(values)
        order = np.lexsort((self.ids, distances))
        for i in order:
            candidate = self.windows[i]
            if (candidate.item_id == query.item_id or cross_group and candidate.group == query.group
                    or candidate.source_tokens & query.source_tokens
                    or np.array_equal(self.values[i], values)):
                continue
            yield i, float(distances[i])

    def calibrate(self, *, maximum=256, minimum=32, minimum_groups=2):
        if maximum < 1 or minimum < 1 or minimum > maximum or minimum_groups < 2:
            raise ValueError('Invalid cutoff support policy')
        order = sorted(range(len(self.windows)), key=lambda i: (
            hashlib.sha256((self.preparation_id + ':' + self.windows[i].item_id).encode()).hexdigest(),
            self.windows[i].item_id))[:maximum]
        anchors, support_groups = [], set()
        for i in order:
            nearest = next(self.ranked(self.windows[i], self.values[i], cross_group=True), None)
            row = dict(item_id=self.windows[i].item_id, group=self.windows[i].group,
                       neighbour=None, distance=None)
            if nearest is not None:
                j, distance = nearest
                row.update(neighbour=self.windows[j].item_id, neighbour_group=self.windows[j].group, distance=distance)
                support_groups.update((self.windows[i].group, self.windows[j].group))
            anchors.append(row)
        distances = [a['distance'] for a in anchors if a['distance'] is not None]
        supported = len(distances) >= minimum and len(support_groups) >= minimum_groups
        return dict(status='supported' if supported else 'insufficient_train_support',
            preparation_id=self.preparation_id, feature_columns=list(self.feature_columns),
            cutoff=float(np.percentile(distances, 95, method='linear')) if supported else None,
            percentile=95, quantile_method='linear', anchors=anchors, valid_anchors=len(distances),
            groups=len(support_groups), maximum_anchors=maximum, minimum_valid_anchors=minimum,
            minimum_groups=minimum_groups, assessment_used=False)

    def search(self, query, values, *, preparation_id, feature_columns, calibration, maximum=5):
        values = self._query(values, preparation_id, feature_columns)
        if not 1 <= maximum <= 5:
            raise ValueError('At most five references allowed')
        cutoff = calibration['cutoff']
        if (calibration['preparation_id'] != self.preparation_id
                or tuple(calibration['feature_columns']) != self.feature_columns):
            raise ValueError('Cutoff belongs to a different preparation/schema')
        if calibration['status'] != 'supported' or cutoff is None:
            return dict(status='no_reliable_reference', reason='insufficient_train_support', references=[], cutoff=None)
        if not np.isfinite(cutoff) or cutoff < 0:
            raise ValueError('Finite nonnegative train cutoff required')
        selected, used = [], set()
        for i, distance in self.ranked(query, values):
            if distance > cutoff:
                break
            if (used.intersection(self.windows[i].members)
                    or any(np.array_equal(self.values[i], self.values[r['index']]) for r in selected)):
                continue
            selected.append(dict(index=i, item_id=self.windows[i].item_id, distance=distance))
            used.update(self.windows[i].members)
            if len(selected) == maximum:
                break
        return dict(status='matched' if selected else 'no_reliable_reference',
            reason=None if selected else 'no_admissible_window_within_train_cutoff',
            references=selected, cutoff=float(cutoff), maximum=maximum,
            partial=bool(selected) and len(selected) < maximum)


def feature_groups(columns):
    from datasets.cert_experiments import HISTORY_COLUMNS
    from datasets.cert_file_usb import COLUMNS
    history = set(HISTORY_COLUMNS) | set(COLUMNS)
    groups = {k: [] for k in ('activity', 'logon', 'device_usb', 'file', 'http', 'email', 'history')}
    for i, name in enumerate(columns):
        if name in history:
            group = 'history'
        elif name.startswith(('device_', 'connect_', 'disconnect_')):
            group = 'device_usb'
        elif name.startswith(('logon_', 'logoff_')):
            group = 'logon'
        elif name.startswith(('file_', 'http_', 'email_')):
            group = name.split('_', 1)[0]
        else:
            group = 'activity'
        groups[group].append(i)
    return groups


def residual_summary(values, reconstruction, columns, score_policy, expected_scores, *, indices=None):
    """Preserve the scorer's torch float32 arithmetic and named reduction."""
    import torch
    values, reconstruction = np.asarray(values), np.asarray(reconstruction)
    if (values.ndim != 3 or values.shape[1:] != (5, len(columns))
            or values.dtype != np.float32 or reconstruction.dtype != np.float32
            or values.shape != reconstruction.shape or not np.isfinite(reconstruction).all()
            or not np.isfinite(values).all() or score_policy not in (WINDOW_SCORE, ENDPOINT_SCORE)):
        raise ValueError('Aligned finite float32 LSTM windows and a named score policy required')
    residual = (torch.from_numpy(reconstruction) - torch.from_numpy(values)).square()
    scores = residual.mean(dim=(1, 2)) if score_policy == WINDOW_SCORE else residual[:, -1, :].mean(dim=1)
    scores = scores.numpy()
    if not np.array_equal(scores, expected_scores) or scores.dtype != np.asarray(expected_scores).dtype:
        raise ValueError('Squared residual reduction differs from frozen score')
    squared = residual.numpy()
    groups = feature_groups(columns)
    reports = []
    selected = range(len(squared)) if indices is None else indices
    for i in selected:
        cells = squared[i]
        cells64 = cells.astype(np.float64)
        weights = np.ones_like(cells64) / cells.size
        if score_policy == ENDPOINT_SCORE:
            weights[:] = 0
            weights[-1] = 1 / cells.shape[1]
        contribution = cells64 * weights
        by_group = {name: dict(columns=[columns[j] for j in indices],
            mean_by_time=cells64[:, indices].mean(axis=1).tolist(),
            score_contribution_by_time=contribution[:, indices].sum(axis=1).tolist(),
            score_contribution=float(contribution[:, indices].sum()))
            for name, indices in groups.items() if indices}
        total = sum(v['score_contribution'] for v in by_group.values())
        if not np.isclose(total, scores[i], rtol=1e-6, atol=1e-7):
            raise ValueError('Grouped residual contributions do not reconstruct the score')
        reports.append(dict(score=float(scores[i]), score_policy=score_policy, score_from_residual_exact=True,
            mean_by_time=cells64.mean(axis=1).tolist(), contribution_by_time=contribution.sum(axis=1).tolist(),
            groups=by_group, contribution_sum=total, float32_reduction_difference=total-float(scores[i])))
    return squared, reports


def endpoint_comparison(query, reference, columns):
    """Original prepared tabular values; descriptive differences, no attribution."""
    query, reference = np.asarray(query), np.asarray(reference)
    if query.shape != reference.shape or query.shape != (len(columns),):
        raise ValueError('Aligned endpoint vectors required')
    return [dict(feature=name, query=float(q), reference=float(r), difference=float(q-r))
            for name, q, r in zip(columns, query, reference, strict=True)]
