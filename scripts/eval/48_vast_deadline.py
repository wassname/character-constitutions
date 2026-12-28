"""Arm an independent systemd deadline against one exact Vast instance. -- PI/OpenAI (Sol)"""
import argparse
import hashlib
import json
import os
import shlex
import ssl
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _ssl_ctx() -> ssl.SSLContext:
    for cand in (os.environ.get('SSL_CERT_FILE', ''), '/etc/ssl/certs/ca-certificates.crt', '/etc/ssl/cert.pem'):
        if cand and Path(cand).is_file():
            return ssl.create_default_context(cafile=cand)
    return ssl.create_default_context()


def api(path: str, method: str = 'GET') -> dict:
    entries = dict(line.split('=', 1) for line in (ROOT / '.env').read_text().splitlines() if '=' in line and not line.startswith('#'))
    key = entries['VASTAI_API_KEY'].strip().strip('"').strip("'")
    request = urllib.request.Request('https://console.vast.ai/api/v0' + path, method=method,
                                    data=b'{}' if method == 'DELETE' else None,
                                    headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=30, context=_ssl_ctx()) as response:
        return json.load(response)


def destroy_exact(instance_id: int, label: str, out: Path) -> None:
    instances = api('/instances/')['instances']
    live = [row for row in instances if row['id'] == instance_id]
    if live:
        assert len(live) == 1 and live[0]['label'] == label, 'exact instance/label mismatch'
        result = api(f'/instances/{instance_id}/', 'DELETE')
        assert result['success'] is True, result
        assert all(row['id'] != instance_id for row in api('/instances/')['instances']), 'destroy not confirmed'
    out.write_text(json.dumps({'author': 'PI/OpenAI (Sol)', 'instance_id': instance_id,
                              'label': label, 'absent_confirmed': True, 'confirmed_epoch': time.time()}, indent=2) + '\n')


def arm(state_path: Path, out: Path, label: str) -> None:
    state = json.loads(state_path.read_text())
    instance_id, deadline = state['instance_id'], state['hard_destroy_epoch']
    assert deadline > time.time() + 60
    unit = f'cg-vast-{instance_id}-deadline'
    at = datetime.fromtimestamp(deadline, timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    directory = out / 'deadline_guard'; directory.mkdir(exist_ok=True)
    frozen = directory / 'guard.py'; frozen.write_bytes(Path(__file__).read_bytes()); frozen.chmod(0o700)
    # PI/OpenAI: the frozen helper needs the project credential path, not its archive's parent path.
    source = frozen.read_text().replace('ROOT = Path(__file__).resolve().parents[2]', f'ROOT = Path({str(ROOT)!r})', 1)
    compile(source, str(frozen), 'exec')
    frozen.write_text(source)
    command = shlex.join(['/usr/bin/python3', str(frozen), 'destroy', '--instance-id', str(instance_id),
                          '--label', label, '--out', str(directory / 'destroy_verified.json')])
    service = f'[Unit]\nDescription=Exact-ID Vast hard deadline {instance_id}\n[Service]\nType=oneshot\nUser={os.environ["USER"]}\nWorkingDirectory={ROOT}\nExecStart={command}\nTimeoutStartSec=120\nRestart=on-failure\nRestartSec=15\n'
    timer = f'[Unit]\nDescription=Hard deadline for Vast {instance_id}\n[Timer]\nOnCalendar={at}\nPersistent=true\nAccuracySec=1s\nRandomizedDelaySec=0\nUnit={unit}.service\n[Install]\nWantedBy=timers.target\n'
    for suffix, text in [('service', service), ('timer', timer)]:
        local = directory / f'{unit}.{suffix}'; local.write_text(text)
    has_sudo = subprocess.run(['sudo', '-n', 'true'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if has_sudo:
        for suffix in ('service', 'timer'):
            local = directory / f'{unit}.{suffix}'
            subprocess.run(['sudo', '-n', 'install', '-m', '644', str(local), f'/etc/systemd/system/{unit}.{suffix}'], check=True)
        subprocess.run(['sudo', '-n', 'systemctl', 'daemon-reload'], check=True)
        subprocess.run(['sudo', '-n', 'systemctl', 'enable', '--now', f'{unit}.timer'], check=True)
        props = subprocess.check_output(['systemctl', 'show', f'{unit}.timer', '--property=ActiveState,UnitFileState,NextElapseUSecRealtime,TimersCalendar'], text=True)
        assert 'ActiveState=active' in props and 'UnitFileState=enabled' in props, props
        assert at.removesuffix(' UTC') in props, props
        mode = 'systemd_system'
    else:
        # Container / no-passwordless-sudo fallback: independent detached Python deadline process.
        # On re-arm/extend for the same instance, replace the previous detached timer cleanly.
        prev_receipt_p = out / 'deadline_guard_armed.json'
        if prev_receipt_p.is_file():
            try:
                prev = json.loads(prev_receipt_p.read_text())
                if prev.get('instance_id') == instance_id and prev.get('mode') == 'detached_watchdog':
                    for ln in str(prev.get('systemctl_show', '')).splitlines():
                        if ln.startswith('DetachedPid='):
                            old_pid = int(ln.split('=', 1)[1].strip())
                            if old_pid > 1 and old_pid != os.getpid():
                                os.kill(old_pid, 15)
            except Exception:
                pass
        delay = max(1, int(deadline - time.time()))
        log_p = directory / f'{unit}.detached.log'
        proc = subprocess.Popen(
            ['/usr/bin/python3', '-c',
             f'import subprocess, time; time.sleep({delay}); '
             f'subprocess.run({["/usr/bin/python3", str(frozen), "destroy", "--instance-id", str(instance_id), "--label", label, "--out", str(directory / "destroy_verified.json")]!r}, check=False)'],
            stdin=subprocess.DEVNULL,
            stdout=open(log_p, 'ab'),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        props = f'DetachedPid={proc.pid}\nDelaySec={delay}\nDeadlineUTC={at}\n'
        mode = 'detached_watchdog'
    receipt = {'author': 'PI/OpenAI (Sol)', 'instance_id': instance_id, 'label': label, 'deadline_epoch': deadline,
               'deadline_utc': at, 'unit': unit, 'mode': mode, 'state_path': str(state_path), 'systemctl_show': props,
               'guard_sha256': hashlib.sha256(frozen.read_bytes()).hexdigest(),
               'policy': 'Destroy exact instance at absolute cap even if controller is stuck; retrieval must finish before this deadline.'}
    (out / 'deadline_guard_armed.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('EXACT-ID DEADLINE GUARD ARMED ' + json.dumps(receipt), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['arm', 'destroy'])
    parser.add_argument('--state', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--instance-id', type=int)
    args = parser.parse_args()
    if args.action == 'arm':
        arm(args.state.resolve(), args.out.resolve(), args.label)
    else:
        destroy_exact(args.instance_id, args.label, args.out.resolve())


if __name__ == '__main__':
    main()
