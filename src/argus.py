"""Argus frozen runtime: inspect, exact replay, CERT diagnosis and raw synthetic scenarios."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[1]
CPU_THREAD_VARIABLES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                        'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--root', type=Path, required=True, help='Existing output root; artifacts are isolated and study resume is explicit')
    commands = result.add_subparsers(dest='command', required=True)
    for name in ('inspect', 'replay', 'scenario'):
        command = commands.add_parser(name)
        command.add_argument('--run', type=Path, required=True, help='Sealed isolated candidate or operating-point bundle')
        command.add_argument('--profile', help='Mandatory for an operating bundle; no automatic fallback')
        command.add_argument('--expected-manifest', help='Optional expected model complete.json SHA256')
        if name in ('inspect', 'replay'):
            command.add_argument('--source', type=Path, help='Sealed saved-input artifact; replay defaults to the model itself')
            command.add_argument('--role', choices=('validation', 'calibration', 'assessment'))
            command.add_argument('--expected-source-manifest', help='Optional saved-input complete.json SHA256')
        else:
            command.add_argument('--preparation', type=Path, required=True)
            command.add_argument('--split', choices=('train', 'validation', 'test'), default='validation')
            command.add_argument('--position', choices=('endpoint', 'earlier'), default='endpoint')
            command.add_argument('--operation', choices=('noop', 'double', 'zero', 'set'), default='noop')
            command.add_argument('--field', default='bytes_sent', help='Only bytes_sent is supported')
            command.add_argument('--value', type=float, help='Finite nonnegative number; operation=set only')
            command.add_argument('--item-id', help='Optional eligible endpoint; default selection uses IDs/time, no labels or scores')
    command = commands.add_parser('diagnose', help='Run the pinned, full S3 CERT replay/diagnosis protocol')
    command.add_argument('--model-variants', type=Path, required=True)
    command.add_argument('--operating-points', type=Path, required=True)
    command.add_argument('--config', type=Path, default=PROJECT / 'configs/s3_frozen_diagnostics_v1.json')
    for name in ('investigate', 'references'):
        command = commands.add_parser(name, help='Run the fixed CERT diagnostic protocol or view its sealed artifact')
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument('--artifact', type=Path, help='View existing sealed evidence without replay')
        source.add_argument('--processed', type=Path, help='CERT processed source root for a new fixed diagnostic run')
        command.add_argument('--expected-manifest')
        command.add_argument('--config', type=Path)
        if name == 'investigate':
            command.add_argument('--raw-root', type=Path)
        else:
            command.add_argument('--investigation', type=Path)
    command = commands.add_parser('quality-study', help='Plan, inspect or explicitly execute the bounded S4 study')
    command.add_argument('--action', choices=('plan', 'status', 'run'), default='plan')
    command.add_argument('--processed', type=Path)
    command.add_argument('--plan', type=Path)
    command.add_argument('--study', type=Path)
    command.add_argument('--cycle', choices=('A', 'B'))
    command.add_argument('--config', type=Path, default=PROJECT / 'configs/cert_s4_comparison_engine_v1.json')
    command = commands.add_parser('spectra', help='View saved run metadata and profiles on loopback')
    command.add_argument('--run', type=Path, action='append', default=[],
                         help='Registered candidate under --root; repeat for additional runs')
    command.add_argument('--port', type=int, default=8765)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == 'spectra':
        from serve_spectra import serve
        serve(args.root, args.run, args.port)
        return 0
    # Before importing numpy/sklearn/PyTorch, retain the original CPU replay settings.
    for name in CPU_THREAD_VARIABLES:
        os.environ[name] = '1'
    if args.command in ('investigate', 'references'):
        if args.artifact:
            extra = args.raw_root if args.command == 'investigate' else args.investigation
            if extra or args.config:
                raise ValueError('A sealed artifact view does not take extraction/config arguments')
            from cert_evidence_view import view
            print(view(args.artifact, args.root, args.command, expected_manifest=args.expected_manifest))
            return 0
        if args.expected_manifest:
            raise ValueError('--expected-manifest applies to --artifact views')
        extra = args.raw_root if args.command == 'investigate' else args.investigation
        if extra is None:
            raise ValueError('New investigate needs --raw-root; new references needs --investigation')
        script = 'run_cert_investigation.py' if args.command == 'investigate' else 'run_cert_references.py'
        option = '--raw-root' if args.command == 'investigate' else '--investigation'
        command = [sys.executable, str(PROJECT / 'src' / script), '--root', str(args.root), '--processed', str(args.processed), option, str(extra)]
        if args.config:
            command += ['--config', str(args.config)]
        return subprocess.run(command, check=False).returncode
    if args.command == 'quality-study':
        command = [sys.executable, str(PROJECT / 'src/run_cert_quality_study.py'), '--root', str(args.root), '--action', args.action, '--config', str(args.config)]
        for key in ('processed', 'plan', 'study', 'cycle'):
            if getattr(args, key) is not None:
                command += ['--'+key, str(getattr(args, key))]
        return subprocess.run(command, check=False).returncode
    if args.command == 'diagnose':
        # Keep the established test-access/write audit guard in its own process.
        return subprocess.run([sys.executable, str(PROJECT / 'src/run_frozen_diagnostics.py'),
            '--root', str(args.root), '--model-variants', str(args.model_variants),
            '--operating-points', str(args.operating_points), '--config', str(args.config)], check=False).returncode
    from inference import load_frozen_run
    run = load_frozen_run(args.run, profile=args.profile, expected_manifest_sha256=args.expected_manifest)
    if args.command == 'scenario':
        from synthetic_scenarios import run_scenario
        output = run_scenario(run, args.preparation, args.root, split=args.split, position=args.position,
            operation=args.operation, field=args.field, value=args.value, item_id=args.item_id)
    else:
        from frozen_runtime import inspect_run, replay_run
        if args.command == 'inspect' and args.source is None and (args.role or args.expected_source_manifest):
            raise ValueError('Input inspection with --role/--expected-source-manifest requires --source')
        action = inspect_run if args.command == 'inspect' else replay_run
        output = action(run, args.root, source=args.source, role=args.role,
                        expected_source_manifest=args.expected_source_manifest)
    print(output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
