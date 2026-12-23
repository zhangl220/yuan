"""C01 production transport flags: Secure cookies and trusted single-proxy headers."""
from flask import request
from werkzeug.middleware.proxy_fix import ProxyFix

from app import create_app

ISOLATED = {'TESTING': True, 'SECRET_KEY': 'transport-test', 'SQLALCHEMY_DATABASE_URI': 'sqlite:///:memory:'}


def test_secure_cookies_are_opt_in_and_cover_session_and_remember_cookie(monkeypatch):
    for key in ('COOKIE_SECURE', 'TRUST_PROXY', 'TRUST_PROXY_HOPS'):
        monkeypatch.delenv(key, raising=False)
    plain = create_app(ISOLATED)
    assert plain.config['SESSION_COOKIE_SECURE'] is False
    assert not isinstance(plain.wsgi_app, ProxyFix)

    secure = create_app({**ISOLATED, 'COOKIE_SECURE': True})
    for key in ('SESSION_COOKIE_SECURE', 'SESSION_COOKIE_HTTPONLY', 'REMEMBER_COOKIE_SECURE', 'REMEMBER_COOKIE_HTTPONLY'):
        assert secure.config[key] is True
    assert secure.config['SESSION_COOKIE_SAMESITE'] == 'Lax'
    assert secure.config['REMEMBER_COOKIE_SAMESITE'] == 'Lax'

    monkeypatch.setenv('COOKIE_SECURE', '1')
    from_env = create_app(ISOLATED)
    assert from_env.config['SESSION_COOKIE_SECURE'] is True


def test_single_proxy_headers_are_honoured_only_when_trust_proxy_is_enabled(monkeypatch):
    for key in ('COOKIE_SECURE', 'TRUST_PROXY', 'TRUST_PROXY_HOPS'):
        monkeypatch.delenv(key, raising=False)

    def build(config):
        application = create_app({**ISOLATED, **config})

        @application.route('/__transport_probe')
        def probe():
            return {'remote': request.remote_addr, 'scheme': request.scheme, 'host': request.host}

        return application

    headers = {'X-Forwarded-For': '203.0.113.9, 198.51.100.2',
               'X-Forwarded-Proto': 'https', 'X-Forwarded-Host': 'api.release.invalid'}
    baseline = build({}).test_client().get('/__transport_probe', headers=headers,
                                           environ_base={'REMOTE_ADDR': '127.0.0.1'})
    assert baseline.json['remote'] == '127.0.0.1'
    assert baseline.json['scheme'] == 'http'

    proxied = build({'TRUST_PROXY': True, 'TRUST_PROXY_HOPS': 1}).test_client().get(
        '/__transport_probe', headers=headers, environ_base={'REMOTE_ADDR': '127.0.0.1'})
    assert proxied.json['remote'] == '198.51.100.2'
    assert proxied.json['scheme'] == 'https'
    assert proxied.json['host'] == 'api.release.invalid'


def test_deployment_example_documents_required_transport_flags():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / 'deploy/aliyun/.env.aliyun.example').read_text(encoding='utf-8')
    for line in ('COOKIE_SECURE=1', 'TRUST_PROXY=1', 'TRUST_PROXY_HOPS=1'):
        assert line in text
