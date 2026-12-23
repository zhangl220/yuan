"""Create missing wearable tables on an existing SQLite file, never drop existing data."""
import argparse
import sys
from pathlib import Path
from sqlalchemy import create_engine, inspect

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.models.health import HealthRecord, HealthSample, HealthDaily, HealthSyncState


def upgrade(path):
    target=path.resolve(strict=True)
    engine=create_engine('sqlite:///'+target.as_posix())
    tables=[model.__table__ for model in (HealthRecord,HealthSample,HealthDaily,HealthSyncState)]
    try:
        with engine.begin() as conn:
            for table in tables:
                table.create(conn,checkfirst=True)
                for index in table.indexes:
                    index.create(conn,checkfirst=True)
                columns={column['name'] for column in inspect(conn).get_columns(table.name)}
                if not set(table.columns.keys()) <= columns:
                    raise RuntimeError('Unexpected schema: '+table.name)
            if conn.exec_driver_sql('pragma integrity_check').scalar()!='ok':
                raise RuntimeError('Database integrity check failed')
        print('Health schema verified:',len(tables),'tables')
    finally:
        engine.dispose()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('sqlite_file',type=Path)
    upgrade(parser.parse_args().sqlite_file)
