"""Check exact CERT personal-history dependencies before reference selection."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import json

import numpy as np
import pandas as pd

from datasets.cert_experiments import CAUSAL_POLICIES, GLOBAL_POLICY
from datasets import cert_file_usb


@dataclass(frozen=True)
class DaySpan:
    """Compact exact source-overlap tokens under unique source-event ownership.

    Each span is a contiguous range in the same hash-bound account chronology.
    It represents actual personal dependencies plus the five window members.
    Distinct accounts cannot share source events under the verified CERT proof.
    """
    account: str
    first: int
    last: int

    def __bool__(self):
        return self.first <= self.last

    def __and__(self, other):
        if not isinstance(other, DaySpan):
            raise TypeError('Cannot mix source-event proof contracts')
        return self.account == other.account and max(self.first, other.first) <= min(self.last, other.last)


class HistoryProof:
    def __init__(self, metadata, policy):
        if (policy not in (*CAUSAL_POLICIES, GLOBAL_POLICY) or metadata.item_id.duplicated().any()
                or not metadata.split.eq('train').all() or not metadata.label.isin([0, 1]).all()):
            raise ValueError('Unique original-primary-train metadata and supported policy required')
        self.policy = policy
        self.personal = policy in CAUSAL_POLICIES
        self.accounts, self.position, self.normal = {}, {}, {}
        ordered = metadata.sort_values(['account_id', 'date', 'item_id'])
        for account, rows in ordered.groupby('account_id', sort=False):
            ids = rows.item_id.tolist()
            dates = pd.to_datetime(rows.date).to_numpy(dtype='datetime64[D]').astype(int)
            if (len(dates) > 1 and (np.diff(dates) <= 0).any()) or rows.group.nunique() != 1:
                raise ValueError('Ambiguous account chronology or incident group')
            labels = rows.label.to_numpy()
            self.accounts[account] = dict(ids=ids, dates=dates, labels=labels, group=rows.group.iloc[0])
            positive_prefix = np.cumsum(labels)
            for i, item in enumerate(ids):
                self.position[item] = (account, i)
                self.normal[item] = bool(positive_prefix[i] == 0 if self.personal
                    else labels[i] == 0 and (i == 0 or labels[i-1] == 0))

    def _expected(self, item):
        account, i = self.position[item]
        data = self.accounts[account]
        dates, ids = data['dates'], data['ids']
        start30 = int(np.searchsorted(dates, dates[i]-30))
        start7 = int(np.searchsorted(dates, dates[i]-7))
        return account, i, data, ids[start30:i], ids[start7:i]

    def verify(self, path):
        """Check saved direct lists and the entire expanding predecessor chain."""
        seen = set()
        with gzip.open(path / 'history_dependencies.jsonl.gz', 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                item = row['item_id']
                if item not in self.position or item in seen:
                    raise ValueError('Unknown or duplicate historical dependency')
                seen.add(item)
                account, i, data, past30, past7 = self._expected(item)
                previous_date = None if i == 0 else str(np.datetime64(int(data['dates'][i-1]), 'D'))
                if (row['account_id'] != account
                        or row['cutoff_exclusive'] != str(np.datetime64(int(data['dates'][i]), 'D'))
                        or row['rolling30_members'] != (past30 if self.personal else [])
                        or row['rolling7_members'] != (past7 if self.personal else [])
                        or row['previous_active_date'] != previous_date):
                    raise ValueError('Saved history differs from causal same-account dependencies')
                if self.personal and row.get('previous_active_item_id') != (data['ids'][i-1] if i else None):
                    raise ValueError('Broken expanding personal-history predecessor chain')
                expected_vocab = ('all earlier same-account observed days' if i else 'frozen global train vocabulary') if self.personal else 'frozen global train vocabulary'
                if row['novelty_reference'] != expected_vocab:
                    raise ValueError('Unsupported vocabulary dependency')
        if seen != set(self.position):
            raise ValueError('Missing personal-history records')
        file_usb_rows = 0
        if self.policy in cert_file_usb.POLICIES:
            seen = set()
            frozen = self.policy == cert_file_usb.FROZEN_POLICY
            with gzip.open(path / 'file_usb_dependencies.jsonl.gz', 'rt') as stream:
                for line in stream:
                    row = json.loads(line)
                    item = row['item_id']
                    if item not in self.position or item in seen:
                        raise ValueError('Unknown or duplicate file/USB dependency')
                    seen.add(item)
                    account, i, data, past30, _ = self._expected(item)
                    available = data['ids'][:min(i, 5)] if frozen else past30
                    members = available if len(available) >= 5 else []
                    expected_reference = ('first5_frozen' if frozen else 'rolling30') if members else 'frozen_global_train'
                    if (row['account_id'] != account or row['available_personal_members'] != available
                            or row['profile_members'] != members or row['reference'] != expected_reference
                            or row['cutoff_exclusive'] != str(np.datetime64(int(data['dates'][i]), 'D'))):
                        raise ValueError('Saved file/USB profile differs from actual dependencies')
            if seen != set(self.position):
                raise ValueError('Missing file/USB dependency records')
            file_usb_rows = len(seen)
        return dict(history_rows=len(self.position), file_usb_rows=file_usb_rows,
            causal_predecessors_exact=True, personal_dependency_labels_checked=True,
            scope='Metadata labels filter diagnostic references only; no model feature/history is cleaned or refitted.')

    def span(self, members):
        account, end = self.position[members[-1]]
        data = self.accounts[account]
        start = end-4
        if start < 0 or tuple(data['ids'][start:end+1]) != tuple(members):
            raise ValueError('Window is not the exact five active-day chronology')
        first = 0 if self.personal else max(start-1, 0)
        return DaySpan(account, first, end)

    def details(self, members):
        span = self.span(members)
        data = self.accounts[span.account]
        dependencies = data['ids'][span.first:span.last+1]
        return dict(window_members=list(members), personal_dependencies_outside_window=[
            item for item in dependencies if item not in members],
            all_dependency_labels_background=all(data['labels'][span.first:span.last+1] == 0),
            group=data['group'], account_id=span.account,
            global_state_scope='Original permitted fit state; global training population is not relabeled as clean background.')
