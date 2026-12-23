import os
import time
import pytest

os.environ.setdefault("PYTHON_DOTENV_DISABLED","1")
os.environ.setdefault("DATABASE_URL","sqlite:///:memory:")
os.environ.setdefault("SECRET_KEY","health-test")
from app import app, db, limiter
from backend.models.health import HealthSample

@pytest.fixture
def device(monkeypatch):
    monkeypatch.setattr(limiter,"enabled",False)
    with app.app_context():
        db.create_all()
    def create():
        client=app.test_client()
        name='health'+str(time.time_ns())[-12:]
        response=client.post('/api/auth/register',json=dict(username=name,email=name+'@example.com',password='secret123'))
        assert response.status_code==201
        uid=client.get('/api/auth/me').json['user']['id']
        token=client.post('/api/health/bind',json=dict(device='testdevice'),headers={'X-FitMind-Account':str(uid)}).json['token']
        def push(*items):
            return app.test_client().post('/api/health/sync',json=dict(batch='a',items=items,user=uid),headers={'Authorization':'Bearer '+token})
        return client,push
    return create

record=dict(kind='steps',uid='s',version=1,source='com.mihealthsync.app',unit='steps',value=120,
            start=1797868800000,end=1797869800000,offset=480)

def test_replay_and_change(device):
    client,push=device()
    other,_=device()
    assert push(record).json['created']==1
    assert push(record).json['duplicate']==1
    assert push(dict(record,version=2,value=130)).json['updated']==1
    assert push(record).json['duplicate']==1
    assert client.get('/api/health/summary').json['days'][0]['values']['steps']==130
    assert other.get('/api/health/records').json['records']==[]
    assert push(dict(record,deleted=True)).json['deleted']==1
    assert push(record).json['duplicate']==1
    assert client.get('/api/health/summary').json['days']==[]

def test_rollback_and_revoke(device):
    client,push=device()
    assert push(record,dict(record,uid='bad',source='phone')).status_code==400
    assert client.get('/api/health/records').json['records']==[]
    heart=dict(record,uid='h',kind='heart',unit='bpm',value=88,samples=[[record['start'],73],[record['end'],88]])
    assert push(heart).status_code==200
    assert client.get('/api/health/summary').json['days'][0]['values']['heart']['count']==2
    assert client.delete('/api/account/data',json={'password':'secret123'}).status_code==200
    assert push(heart).status_code==401
    assert not client.get('/api/health/records').json['records']
    with app.app_context():
        assert not HealthSample.query.count()

def test_logout(device):
    client,push=device()
    client.post('/api/auth/logout')
    assert push(record).status_code==401
    assert client.get('/api/health/summary').status_code in (401,302)
