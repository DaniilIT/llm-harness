"""Check Codex policy decisions without executing the sample commands."""

import json
import subprocess
from pathlib import Path

RULES = Path(__file__).with_name('rules') / 'default.rules'


def decision(command: str) -> str | None:
    result = subprocess.run(
        ['codex', 'execpolicy', 'check', '--rules', str(RULES), '--', *command.split()],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return json.loads(result.stdout).get('decision')


def main() -> None:
    cases = {
        'git --no-optional-locks --no-pager status': 'allow',
        'git --no-pager ls-remote origin refs/heads/main': 'allow',
        'uv add pytest': 'prompt',
        'uv pip install pytest': 'prompt',
        'pip3 install pytest': 'prompt',
    }
    for prefix in ('git', 'git --no-pager'):
        for command in (
            'reset',
            'reset --hard',
            'reset -q --hard',
            'reset --quiet --hard HEAD',
            'clean -fd',
            'clean -d -f',
            'clean -x -d -f',
            'clean -n',
            'push',
            'push --force origin main',
            'push origin main --force',
        ):
            cases[f'{prefix} {command}'] = 'forbidden'
        cases[f'{prefix} commit'] = 'prompt'
        cases[f'{prefix} config'] = 'prompt'
        cases[f'{prefix} status -sb'] = None
        cases[f'{prefix} --no-optional-locks status -sbuall'] = 'allow'

    failures = []
    for command, expected in cases.items():
        actual = decision(command)
        if actual != expected:
            failures.append(f'{command} — ожидалось {expected}, получено {actual}')
    if failures:
        raise SystemExit('\n'.join(failures))
    print(f'Пройдено проверок — {len(cases)}')


if __name__ == '__main__':
    main()
