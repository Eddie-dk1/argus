"""Read-only source verification for selected primary-train CERT accounts."""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
import csv
from datetime import date
import gzip
import hashlib
import heapq
import io
import json

import numpy as np
import pandas as pd

from datasets.cert_days import Day, FEATURES, HEADERS, SOURCES
from experiment_tracking import file_sha256
from prepare_cert_days import HashedReader, gzip_text


MEMBER_HEADER = ['day_key', 'event_id', 'raw_record_index', 'second', 'label']


def update_membership(digest, event_id, index, second, label):
    digest.update((json.dumps([event_id, int(index), int(second), int(label)], separators=(',', ':')) + '\n').encode())


def stream_source(path, source, number, spec, accounts, allowed_days, positives, writer, checks):
    if path.stat().st_size != spec['size_bytes']:
        raise ValueError('Publisher source size changed')
    hashed = HashedReader(path)
    count, kept, dates, previous = 0, 0, {}, None
    with io.TextIOWrapper(io.BufferedReader(hashed, 1024 * 1024), encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != HEADERS[source]:
            raise ValueError('Publisher source header changed')
        for count, raw in enumerate(reader, 1):
            if count % 5_000_000 == 0:
                print(json.dumps(dict(source=source, scanned_records=count, retained_records=kept)), flush=True)
            if len(raw) != len(HEADERS[source]) or not all(raw[:4]):
                raise ValueError('Malformed publisher record')
            if raw[2] not in accounts:
                continue
            token = raw[1][:10]
            if token not in dates:
                dates[token] = date(int(token[6:]), int(token[:2]), int(token[3:5])).isoformat()
            day = dates[token]
            key = raw[2] + ':' + day
            if key not in allowed_days:
                raise ValueError('Selected raw account-day outside permitted primary train')
            second = int(raw[1][11:13]) * 3600 + int(raw[1][14:16]) * 60 + int(raw[1][17:19])
            order = (day, second)
            if previous is not None and order < previous:
                raise ValueError('Nonchronological selected source records')
            previous = order
            label = int((source, raw[0]) in positives)
            if label and positives[source, raw[0]] != key:
                raise ValueError('Observable source event has a different account-day')
            kept += 1
            writer.write(json.dumps(dict(source=source, raw_record_index=count, day_key=key,
                source_label=label, fields={name: value for name, value in zip(HEADERS[source], raw, strict=True)
                                           if name != 'content'}, content_policy='not a feature; original content remains in the hash-bound CSV')) + '\n')
            yield day, second, number, count, tuple(raw), label
    if count != spec['rows'] or hashed.hash.hexdigest() != spec['sha256']:
        raise ValueError('Publisher source count or SHA-256 changed')
    checks[source] = dict(rows=count, retained_records=kept, sha256=hashed.hash.hexdigest(),
                          original_sha256_verified=True, trace_records=kept)
    print(json.dumps(dict(source=source, complete=True, scanned_records=count, retained_records=kept)), flush=True)


def reaggregate_accounts(raw_root, specs, expected, positives, output):
    """Rebuild all selected histories once, retaining exact per-day source links."""
    if expected.empty or expected.item_id.duplicated().any() or not expected.split.eq('train').all():
        raise ValueError('Reaggregation requires selected original primary-train accounts')
    output.mkdir(parents=True, exist_ok=True)
    accounts, allowed = set(expected.account_id), set(expected.day_key)
    checks, contexts, catalog = {}, {}, {}
    raw_hashes, counts = defaultdict(hashlib.sha256), defaultdict(int)
    columns = ['item_id', 'day_key', 'account_id', 'date', 'split', 'group', 'label', *FEATURES]
    metadata = expected.set_index('day_key', drop=False)
    with ExitStack() as stack:
        daily_file = stack.enter_context((output / 'reaggregated_account_days.csv').open('w', newline=''))
        daily = csv.DictWriter(daily_file, fieldnames=columns)
        daily.writeheader()
        member_file = gzip_text(stack, output / 'day_members.jsonl.gz')
        generators = []
        for number, source in enumerate(SOURCES):
            trace = gzip_text(stack, output / (source + '_records.jsonl.gz'))
            generator = stream_source(raw_root / (source + '.csv'), source, number, specs[source], accounts,
                                      allowed, positives, trace, checks)
            generators.append(generator)
            stack.callback(generator.close)
        current, days, members, member_line = None, {}, defaultdict(list), 0

        def flush():
            nonlocal member_line
            for account, accumulator in sorted(days.items()):
                key = account + ':' + current
                row = metadata.loc[key]
                raw = accumulator.features(current)
                if accumulator.label != row['label']:
                    raise ValueError('Observable source label and saved account-day disagree')
                daily.writerow({**{name: row[name] for name in columns[:7]}, **raw})
                contexts[key] = accumulator.context()
                member_line += 1
                member_file.write(json.dumps(dict(day_key=key, members=members[account])) + '\n')
                catalog[key] = dict(item_id=row.item_id, day_key=key, date=current, account_id=account,
                    source_label=int(row['label']), raw_features=raw,
                    membership_catalog='day_members.jsonl.gz', membership_record=member_line,
                    sources={source: dict(count=counts[key, source],
                        membership_sha256=raw_hashes[key, source].hexdigest(),
                        raw_sha256=specs[source]['sha256'], trace=source + '_records.jsonl.gz') for source in SOURCES})

        for day, second, number, ordinal, raw, label in heapq.merge(*generators):
            if day != current:
                if current is not None:
                    flush()
                current, days, members = day, {}, defaultdict(list)
            source, account = SOURCES[number], raw[2]
            if account not in days:
                days[account] = Day()
            days[account].add(source, raw, second, label)
            key = account + ':' + day
            update_membership(raw_hashes[key, source], raw[0], ordinal, second, label)
            counts[key, source] += 1
            members[account].append([source, ordinal, raw[0], second, label])
        if current is not None:
            flush()
    rebuilt = pd.read_csv(output / 'reaggregated_account_days.csv')
    if set(rebuilt.item_id) != set(expected.item_id) or len(rebuilt) != len(expected):
        raise ValueError('Raw reaggregation changed the selected active-day population')
    original = expected.set_index('item_id').loc[rebuilt.item_id]
    if not np.array_equal(rebuilt[FEATURES].to_numpy(), original[FEATURES].to_numpy()):
        raise ValueError('Raw account-day numerical features do not reproduce')
    return rebuilt, contexts, catalog, checks


def verify_saved_membership(days, expected, catalog):
    allowed = set(expected.day_key)
    reports = {}
    for source in SOURCES:
        digests, counts = defaultdict(hashlib.sha256), defaultdict(int)
        with gzip.open(days / (source + '_membership.csv.gz'), 'rt', newline='') as stream:
            reader = csv.reader(stream, strict=True)
            if next(reader, None) != MEMBER_HEADER:
                raise ValueError('Saved membership header changed')
            for key, event, ordinal, second, label in reader:
                if key in allowed:
                    update_membership(digests[key], event, ordinal, second, label)
                    counts[key] += 1
        for key in allowed:
            original = catalog[key]['sources'][source]
            if counts[key] != original['count'] or digests[key].hexdigest() != original['membership_sha256']:
                raise ValueError('Raw source membership differs from saved membership')
        reports[source] = dict(selected_records=sum(counts.values()), exact_ids_indices_order_seconds_labels=True)
    return reports


def verify_saved_context(days, expected, contexts):
    remaining = set(expected.day_key)
    with gzip.open(days / 'day_context.jsonl.gz', 'rt') as stream:
        for line in stream:
            value = json.loads(line)
            key = value.pop('day_key')
            if key in remaining:
                if value != contexts[key]:
                    raise ValueError('Raw source vocabulary differs from saved daily context')
                remaining.remove(key)
    if remaining:
        raise ValueError('Missing saved selected daily context')
    return dict(exact_contexts=len(contexts), context_source_sha256=file_sha256(days / 'day_context.jsonl.gz'))
