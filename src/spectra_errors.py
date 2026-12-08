"""Paginated diagnostic view of sealed, saved decisions."""
import csv
import io
from zipfile import ZipFile

import numpy as np

from spectra_overview import overview, sealed_files


DECISION_CELL = {'fp': 1, 'fn': 2, 'tp': 3}


def error_page(root, entry, profile, kind, offset=0, limit=25):
    run = overview(root, entry)
    if profile not in run['profiles'] or kind not in DECISION_CELL:
        raise ValueError('Unknown profile or decision type')
    if offset < 0 or not 1 <= limit <= 100:
        raise ValueError('Invalid page')
    _, folder, _ = entry
    _, _, verified = sealed_files(root, (run['name'], folder, run['manifest']))
    if run['role'] == 'calibration':
        source = 'predictions_calibration.npz'
        payload = io.BytesIO(verified(source, 64 << 20))
        with ZipFile(payload) as archive:
            if sum(m.file_size for m in archive.infolist()) > 256 << 20:
                raise ValueError('Oversized predictions')
        with np.load(payload, allow_pickle=False) as z:
            ids, labels, scores, decisions = (z[k] for k in ('item_ids', 'y', 'scores', profile))
    else:
        source = 'predictions_validation.csv'
        reader = csv.DictReader(io.StringIO(verified(source, 64 << 20).decode()))
        rows = [(r['item_id'], int(r['y_true']), float(r['score']), int(r['prediction'])) for r in reader]
        ids, labels, scores, decisions = (np.asarray([r[i] for r in rows]) for i in range(4))

    if (ids.ndim != 1 or ids.dtype.kind != 'U' or np.any(ids == '')
            or len(set(ids.tolist())) != len(ids)
            or any(a.shape != ids.shape for a in (labels, scores, decisions))
            or scores.dtype.kind not in 'fiu' or not np.isfinite(scores).all()
            or not np.isin(labels, (0, 1)).all() or not np.isin(decisions, (0, 1)).all()):
        raise ValueError('Invalid prediction rows')
    metrics = run['profiles'][profile]
    comparison_scores = scores
    if run['role'] == 'validation' and run['model'] == 'lstm_autoencoder':
        # CSV stores short decimal representations of the model's float32 values.
        comparison_scores = scores.astype(np.float32)
    if (not np.isfinite(comparison_scores).all()
            or not np.array_equal(decisions, comparison_scores >= metrics['threshold'])):
        raise ValueError('Saved decisions differ from the profile threshold')
    cells = labels.astype(int)*2 + decisions.astype(int)
    counts = np.bincount(cells, minlength=4)
    if counts.tolist() != [metrics[k] for k in ('tn', 'fp', 'fn', 'tp')]:
        raise ValueError('Prediction counts differ from sealed metrics')
    indexes = np.flatnonzero(cells == DECISION_CELL[kind])
    items = []
    for i in indexes[offset:offset+limit]:
        row = dict(score=float(scores[i]), truth=int(labels[i]), decision=int(decisions[i]))
        if kind == 'tp':
            row['rowNumber'] = int(i) + 1
        else:
            row['itemId'] = str(ids[i])
        items.append(row)
    return dict(source=source, total=len(indexes), items=items)
