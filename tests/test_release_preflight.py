"""C01 release-readiness checks without deploying or touching the server."""
import io
import json
from hashlib import sha256
from urllib.error import HTTPError

from scripts.release_preflight import (
    dist_checks,
    mobile_environment_checks,
    network_checks,
    receipt_checks,
    run_preflight,
    validate_origin,
)


def make_repo(tmp_path, *, production_ready=True, origin='https://api.xingshan.test'):
    frontend = tmp_path / 'frontend'
    frontend.mkdir(parents=True)
    (frontend / '.env.mobile').write_text(
        f'VITE_MOBILE=1\nVITE_API_ORIGIN={origin}\nVITE_USE_MOCK_API=0\n', encoding='utf-8')
    release = tmp_path / 'release/android'
    release.mkdir(parents=True)
    artifact = b'isolated APK test fixture'
    (release / 'candidate.apk').write_bytes(artifact)
    receipt = {'productionReady': production_ready, 'backend': origin,
               'apkFile': 'candidate.apk', 'sha256': sha256(artifact).hexdigest()}
    (release / 'build-receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
    return tmp_path


def test_origin_must_be_production_https_without_embedded_credentials():
    for origin in ('https://api.xingshan.test', 'https://39.106.15.162'):
        assert validate_origin(origin)[0]
    for origin in ('http://api.xingshan.test', 'https://127.0.0.1', 'https://localhost:5001',
                   'https://user:pass@api.xingshan.test', 'https://api.xingshan.test/path?x=1',
                   'https://your.domain.com', '', None):
        assert validate_origin(origin)[0] is False, origin


def test_mobile_env_and_receipt_checks_catch_debug_or_incomplete_release(tmp_path):
    repo = make_repo(tmp_path)
    checks, origin = mobile_environment_checks(repo)
    assert origin == 'https://api.xingshan.test'
    assert all(item['status'] == 'pass' for item in checks)
    assert all(item['status'] == 'pass' for item in receipt_checks(repo))

    repo2 = make_repo(tmp_path / 'second', production_ready=False, origin='https://api.xingshan.test')
    (repo2 / 'frontend/.env.mobile').write_text(
        'VITE_MOBILE=1\nVITE_API_ORIGIN=http://127.0.0.1:5001\nVITE_USE_MOCK_API=1\n', encoding='utf-8')
    checks, origin = mobile_environment_checks(repo2)
    failed = {item['name'] for item in checks if item['status'] == 'fail'}
    assert origin is None
    assert {'mock-api', 'api-origin'} <= failed
    bad_receipt = {item['name'] for item in receipt_checks(repo2) if item['status'] == 'fail'}
    assert 'android-production' in bad_receipt
    receipt_path = repo2 / 'release/android/build-receipt.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    receipt['backend'] = 'http://127.0.0.1:5001 via adb reverse'
    receipt_path.write_text(json.dumps(receipt), encoding='utf-8')
    assert 'android-backend' in {item['name'] for item in receipt_checks(repo2) if item['status'] == 'fail'}


def test_dist_checks_require_the_built_bundle_to_embed_the_production_origin(tmp_path):
    dist = tmp_path / 'dist'
    (dist / 'assets').mkdir(parents=True)
    (dist / 'index.html').write_text('<html></html>', encoding='utf-8')
    (dist / 'assets/app.js').write_text('const origin="https://api.xingshan.test"', encoding='utf-8')
    assert all(item['status'] == 'pass' for item in dist_checks(dist, 'https://api.xingshan.test'))
    checks = dist_checks(dist, 'https://other.example.test')
    assert any(item['status'] == 'fail' for item in checks)
    checks = dist_checks(tmp_path / 'missing', 'https://api.xingshan.test')
    assert checks[0]['status'] == 'fail'


def test_receipt_must_match_real_artifact_and_production_origin(tmp_path):
    repo = make_repo(tmp_path)
    release = repo / 'release/android'
    receipt_path = release / 'build-receipt.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    (release / 'candidate.apk').write_bytes(b'unexpected other build')
    checks = receipt_checks(repo, expected_origin='https://different.test')
    assert {item['name'] for item in checks if item['status'] == 'fail'} == {
        'android-backend', 'android-artifact',
    }

    receipt['apkFile'] = '../candidate.apk'
    receipt_path.write_text(json.dumps(receipt), encoding='utf-8')
    assert receipt_checks(repo)[-1]['status'] == 'fail'


def test_legacy_receipt_with_single_apk_still_verifies_the_digest(tmp_path):
    repo = make_repo(tmp_path)
    release = repo / 'release/android'
    receipt_path = release / 'build-receipt.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    del receipt['apkFile']
    receipt_path.write_text(json.dumps(receipt), encoding='utf-8-sig')
    assert receipt_checks(repo)[-1]['status'] == 'pass'
    (release / 'second.apk').touch()
    assert receipt_checks(repo)[-1]['status'] == 'fail'


class Response:
    status = 200

    def __init__(self, body):
        self.body = body

    def read(self, _limit=None):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def fake_opener(url, timeout=None):
    if url.endswith('/health'):
        return Response(b'{"status":"healthy","database":"connected"}')
    if url.endswith('/api/coach/today'):
        raise HTTPError(url, 401, 'Unauthorized', {}, io.BytesIO(b'{"success":false}'))
    raise AssertionError(url)


def test_network_checks_require_healthy_api_and_anonymous_auth_guard():
    checks = network_checks('https://api.xingshan.test', opener=fake_opener)
    assert all(item['status'] == 'pass' for item in checks)
    assert {item['name'] for item in checks} == {'https-health', 'health-payload', 'auth-guard'}

    def bad_opener(url, timeout=None):
        if url.endswith('/health'):
            response = Response(b'<html>HTTP Server Test Page</html>')
            response.status = 404
            return response
        raise HTTPError(url, 404, 'Not Found', {}, io.BytesIO(b'not found'))

    failed = {item['name'] for item in network_checks('https://api.xingshan.test', opener=bad_opener)
              if item['status'] == 'fail'}
    assert {'https-health', 'auth-guard'} <= failed


def test_full_preflight_is_read_only_and_fails_closed_for_an_unreleased_repo(tmp_path):
    repo = make_repo(tmp_path)
    result = run_preflight(repo, skip_network=False, skip_git=True, opener=fake_opener)
    assert result['passed'] is True
    assert result['origin'] == 'https://api.xingshan.test'
    assert result['note'].startswith('只读预检')

    repo_no_release = make_repo(tmp_path / 'not-released', production_ready=False)
    result = run_preflight(repo_no_release, skip_git=True, opener=fake_opener)
    assert result['passed'] is False
    assert 'android-production' in {item['name'] for item in result['checks'] if item['status'] == 'fail'}

    skipped = run_preflight(repo, skip_network=True, skip_git=True)
    assert skipped['passed'] is True
    assert not any(item['name'] == 'https-health' for item in skipped['checks'])
