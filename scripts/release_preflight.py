"""Read-only C01 release preflight. It never deploys or changes server data.

Examples:
  python scripts/release_preflight.py --skip-network
  python scripts/release_preflight.py --dist frontend/dist-mobile
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]


def read_env(path):
    values = {}
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#') or '=' not in stripped:
            continue
        key, value = stripped.split('=', 1)
        values[key.strip()] = value.strip().strip('"\'')
    return values


def check(checks, name, ok, detail, severity='fail'):
    checks.append({'name': name, 'status': 'pass' if ok else severity, 'detail': detail})


def validate_origin(origin):
    """Mirror frontend validateBackend for production: trusted HTTPS, no local host."""
    origin = (origin or '').strip()
    try:
        parts = urlsplit(origin)
    except ValueError:
        return False, 'API 地址不是有效 URL'
    if parts.username or parts.password or parts.query or parts.fragment or parts.path not in ('', '/'):
        return False, 'API 地址不能带账号、路径、查询或锚点'
    if parts.scheme != 'https':
        return False, '生产 API 必须是 HTTPS'
    if not parts.hostname or parts.hostname.lower() in ('localhost', '127.0.0.1', '::1', '0.0.0.0'):
        return False, '生产 API 不能指向本机'
    if any(token in parts.hostname.lower() for token in ('example', 'your.', 'placeholder')):
        return False, 'API 地址仍是占位域名'
    return True, origin.rstrip('/')


def mobile_environment_checks(repo_root):
    checks = []
    path = Path(repo_root) / 'frontend/.env.mobile'
    if not path.is_file():
        check(checks, 'mobile-env', False, '缺少 frontend/.env.mobile')
        return checks, None
    values = read_env(path)
    check(checks, 'mobile-env', True, '读取 frontend/.env.mobile')
    check(checks, 'mobile-flag', values.get('VITE_MOBILE') == '1', 'VITE_MOBILE 必须为 1')
    check(checks, 'mock-api', values.get('VITE_USE_MOCK_API') == '0', 'VITE_USE_MOCK_API 必须为 0')
    ok, detail = validate_origin(values.get('VITE_API_ORIGIN'))
    check(checks, 'api-origin', ok, detail)
    return checks, detail if ok else None


def dist_checks(dist_dir, origin):
    checks = []
    directory = Path(dist_dir)
    index = directory / 'index.html'
    if not index.is_file():
        check(checks, 'dist-build', False, f'缺少构建产物 {index}')
        return checks
    check(checks, 'dist-build', True, f'找到构建入口 {index}')
    assets = directory / 'assets'
    bundle = '\n'.join(path.read_text(encoding='utf-8', errors='ignore')
                       for path in sorted(assets.glob('*.js'))) if assets.is_dir() else ''
    check(checks, 'dist-api-origin', bool(origin and origin in bundle),
          f'构建资源应包含生产 API 地址 {origin}' if origin else '没有可用 API 地址')
    return checks


def receipt_checks(repo_root, expected_origin=None):
    checks = []
    path = Path(repo_root) / 'release/android/build-receipt.json'
    try:
        receipt = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        check(checks, 'android-receipt', False, '无法读取 Android 构建收据')
        return checks
    if not isinstance(receipt, dict):
        check(checks, 'android-receipt', False, 'Android 构建收据应为 JSON 对象')
        return checks
    check(checks, 'android-receipt', True, '读取 release/android/build-receipt.json')
    check(checks, 'android-production', receipt.get('productionReady') is True,
          '收据 productionReady 必须为 true（当前为 %r）' % (receipt.get('productionReady'),))
    backend = str(receipt.get('backend') or '')
    backend_ok, backend_origin = validate_origin(backend)
    check(checks, 'android-backend', backend_ok and (expected_origin is None or backend_origin == expected_origin),
          '收据后端必须为生产 HTTPS，并与生产环境中的 API 地址一致')
    expected_sha = str(receipt.get('sha256') or '').lower()
    valid_sha = bool(re.fullmatch(r'[0-9a-f]{64}', expected_sha))
    check(checks, 'android-sha', valid_sha, '构建收据应带 64 位 SHA256')

    filename = receipt.get('apkFile')
    if filename is None:
        candidates = sorted(path.parent.glob('*.apk'))
    elif isinstance(filename, str) and re.fullmatch(r'[^/\\:]+\.apk', filename, flags=re.IGNORECASE):
        candidates = [path.parent / filename]
    else:
        candidates = []
    if len(candidates) != 1 or not candidates[0].is_file() or candidates[0].is_symlink():
        check(checks, 'android-artifact', False, '收据应指定同目录下唯一可读取的 APK')
        return checks

    apk = candidates[0]
    try:
        with apk.open('rb') as stream:
            actual_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    except OSError:
        check(checks, 'android-artifact', False, f'无法读取 APK：{apk.name}')
    else:
        check(checks, 'android-artifact', valid_sha and actual_sha == expected_sha,
              f'{apk.name} SHA256={actual_sha}，应与构建收据一致')
    return checks


def _probe(checks, name, url, opener, timeout, expected_status):
    try:
        with opener(url, timeout=timeout) as response:
            body = response.read(4096).decode('utf-8', 'replace')
            status = getattr(response, 'status', None) or response.getcode()
    except HTTPError as error:
        status, body = error.code, error.read(4096).decode('utf-8', 'replace')
    except (URLError, OSError, ValueError) as error:
        check(checks, name, False, f'{url} 无法访问：{error}')
        return None
    if status != expected_status:
        check(checks, name, False, f'{url} 返回 HTTP {status}，期望 {expected_status}；{body[:160]}')
        return None
    check(checks, name, True, f'{url} 返回 HTTP {status}')
    return body


def network_checks(origin, opener=urlopen, timeout=8):
    checks = []
    if not origin:
        return checks
    body = _probe(checks, 'https-health', origin + '/health', opener, timeout, 200)
    if body is not None:
        try:
            payload = json.loads(body)
        except ValueError:
            payload = {}
        check(checks, 'health-payload', isinstance(payload, dict) and payload.get('status') == 'healthy'
              and payload.get('database') == 'connected', 'GET /health 应返回 status=healthy、database=connected')
    _probe(checks, 'auth-guard', origin + '/api/coach/today', opener, timeout, 401)
    return checks


def git_checks(repo_root):
    checks = []
    try:
        status = subprocess.run(['git', 'status', '--porcelain'], cwd=repo_root, text=True,
                                capture_output=True, timeout=15, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        check(checks, 'git-clean', False, f'无法检查 git 状态：{error}', severity='warn')
        return checks
    check(checks, 'git-clean', not status, '发布候选应来自干净提交；当前工作区有未提交改动' if status else 'git 工作区干净',
          severity='warn')
    return checks


def run_preflight(repo_root=REPO_ROOT, *, skip_network=False, dist_dir=None, opener=urlopen,
                  timeout=8, skip_git=False):
    repo_root = Path(repo_root)
    checks, origin = mobile_environment_checks(repo_root)
    checks.extend(receipt_checks(repo_root, expected_origin=origin))
    if dist_dir:
        checks.extend(dist_checks(dist_dir, origin))
    if origin and not skip_network:
        checks.extend(network_checks(origin, opener=opener, timeout=timeout))
    if not skip_git:
        checks.extend(git_checks(repo_root))
    failed = any(item['status'] == 'fail' for item in checks)
    return {'schema_version': 'release-preflight-v1', 'origin': origin,
            'checks': checks, 'passed': not failed,
            'note': '只读预检；没有部署、登录、写入服务器或替代三轮真机彩排。'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=REPO_ROOT)
    parser.add_argument('--dist', type=Path)
    parser.add_argument('--skip-network', action='store_true')
    parser.add_argument('--skip-git', action='store_true')
    parser.add_argument('--timeout', type=float, default=8)
    args = parser.parse_args()
    result = run_preflight(args.repo, skip_network=args.skip_network, dist_dir=args.dist,
                           timeout=args.timeout, skip_git=args.skip_git)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
