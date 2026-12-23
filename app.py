"""Application assembly for 型膳双擎 FitMind / 元身智界.

Domain models, services and routes live under backend/. This module keeps the
Flask application object, request hooks and backwards-compatible re-exports so
existing tools (wsgi.py, start.py, init_db.py, tests) keep importing app.
"""
from flask import Flask
from flask_login import current_user
import os
from pathlib import Path
from dotenv import load_dotenv
import logging
from backend.extensions import db, limiter, login_manager, init_extensions
from backend.models.account import User, UserProfile, FitnessGoal, AdminUser, calculate_profile_bmr
from backend.routes.account import register_account_routes
from backend.models.records import ExerciseLog, MealLog, WeightLog
from backend.services.records import (
    _build_exercise_log_meta, _build_meal_history_summary, _build_meal_log_meta,
    _build_training_history_summary, _clamp_score, _exercise_quality_score, _meal_flags_for_log,
    _normalize_log_source, _parse_history_end_date, _read_exercise_log_meta, _read_meal_log_meta,
    _safe_float, _safe_json_dict, _serialize_exercise_log, _serialize_meal_log,
)
from backend.services.nutrition import DAILY_QUOTES, generate_fallback_nutrition_analysis, get_daily_quote
from backend.models.plans import ExerciseLib, ExerciseRuleDB, FitnessPlan, fitness_plan_exercise_lib
from backend.models.food import FoodDB
from backend.models.legacy import CommunityPost, CommunityComment, CommunityLike, DietRecord, PromptTemplate, SystemSettings
from backend.services.food_catalog import (
    BAIDU_API_KEY, BAIDU_SECRET_KEY, _baidu_access_token_cache, DEFAULT_EXERCISE_RULES,
    DEFAULT_FOOD_DB, _seed_food, COMPETITION_FOOD_DB, ALL_SEED_FOOD_DB, FOOD_DB_FILE_CANDIDATES,
    _food_items_cache, _normalize_food_text, _calc_name_match_score,
    _build_match_entries_for_food_recognition, _get_baidu_access_token, _normalize_food_item_shape,
    _load_food_items_from_local_json, ensure_exercise_food_seed_data,
)
from backend.services.text_models import (
    GeminiTextModel, _resolve_doubao_text_model, get_doubao_model, parse_natural_language_food,
)
from backend.bootstrap import (
    create_default_admin, create_default_prompts, ensure_database_schema, init_database,
)

# The imports above that are not referenced below are deliberate compatibility
# re-exports for tests, scripts and older imports such as `from app import ...`.

# 加载环境变量；本地演示以 .env 为准，避免系统里残留的空变量盖住配置。
if os.getenv('PYTHON_DOTENV_DISABLED') != '1':
    load_dotenv(override=True)

# 豆包 AI 配置将在实际使用时进行

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 简单的内存缓存用于AI分析结果

# 百度智能云配置（仅从环境变量读取，禁止硬编码密钥）

# 每日鼓励名人名言库


def _generate_secret_key(application):
    """开发环境自动生成 SECRET_KEY，避免硬编码。"""
    key = os.getenv('SECRET_KEY')
    if key and key not in ('your-secret-key-here', 'your-production-secret-key', 'change-me'):
        return key
    secret_path = Path(application.instance_path) / '.secret_key'
    try:
        if secret_path.exists():
            return secret_path.read_text().strip()
        secret_path.parent.mkdir(parents=True, exist_ok=True)
        import secrets
        generated = secrets.token_hex(32)
        secret_path.write_text(generated, encoding='utf-8')
        logger.info('自动生成 SECRET_KEY 并保存到 %s', secret_path)
        return generated
    except Exception as e:
        logger.warning('SECRET_KEY 自动生成失败，使用临时值: %s', e)
        import secrets
        return secrets.token_hex(32)


def after_request(response):
    response.headers.pop('Content-Security-Policy', None)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['X-XSS-Protection'] = '1; mode=block'
    return response


def _enabled(value):
    return value is True or str(value or '').strip().lower() in ('1', 'true', 'yes', 'on')


def load_user(user_id):
    raw_id = str(user_id or '')
    if raw_id.startswith('admin:'):
        return AdminUser.query.get(int(raw_id.split(':', 1)[1]))
    if raw_id.startswith('user:'):
        return User.query.get(int(raw_id.split(':', 1)[1]))
    try:
        numeric_id = int(raw_id)
    except (TypeError, ValueError):
        return None
    user = User.query.get(numeric_id)
    if user:
        return user
    admin = AdminUser.query.get(numeric_id)
    if admin:
        return admin
    return None


def serialize_current_user():
    """Return the authenticated user's account, profile, goal and stats for Vue."""
    if not getattr(current_user, 'is_authenticated', False) or not isinstance(current_user, User):
        return None

    profile = current_user.profile
    active_goal = FitnessGoal.query.filter_by(
        user_id=current_user.id,
        is_active=True
    ).order_by(FitnessGoal.created_at.desc()).first()

    profile_data = None
    if profile:
        profile_data = {
            'height': profile.height,
            'weight': profile.weight,
            'age': profile.age,
            'gender': profile.gender,
            'activity_level': profile.activity_level,
            'bmr': profile.bmr,
            'fitness_goals': profile.fitness_goals,
        }

    goal_data = None
    if active_goal:
        goal_data = {
            'id': active_goal.id,
            'goal_type': active_goal.goal_type,
            'goal_type_display': active_goal.goal_type_display,
            'target_weight': active_goal.target_weight,
            'current_weight': active_goal.current_weight,
            'target_date': active_goal.target_date.isoformat() if active_goal.target_date else None,
            'created_at': active_goal.created_at.isoformat() if active_goal.created_at else None,
        }

    latest_weight = WeightLog.query.filter_by(user_id=current_user.id).order_by(
        WeightLog.date.desc(), WeightLog.id.desc()
    ).first()

    return {
        'id': current_user.id,
        'username': current_user.username,
        'email': current_user.email,
        'created_at': current_user.created_at.isoformat() if current_user.created_at else None,
        'profile': profile_data,
        'latest_weight': ({
            'weight': latest_weight.weight,
            'date': latest_weight.date.isoformat(),
            'bmi': latest_weight.bmi,
        } if latest_weight else None),
        'active_goal': goal_data,
        'stats': {
            'exercise_logs': ExerciseLog.query.filter_by(user_id=current_user.id).count(),
            'meal_logs': MealLog.query.filter_by(user_id=current_user.id).count(),
            'weight_logs': WeightLog.query.filter_by(user_id=current_user.id).count(),
            'goals': FitnessGoal.query.filter_by(user_id=current_user.id).count(),
        },
    }


from backend.routes.sessions import WorkoutAnalysis
from backend.routes.plans import TrainingPlan


def create_app(config=None):
    """Build an isolated Flask app. The default module-level ``app`` uses this too."""
    application = Flask(__name__)
    overrides = dict(config or {})

    if os.getenv('VERCEL') or os.getenv('DATABASE_URL') or 'SQLALCHEMY_DATABASE_URI' in overrides:
        application.config['SECRET_KEY'] = overrides.get('SECRET_KEY') or os.getenv('SECRET_KEY') or _generate_secret_key(application)
        application.config['SQLALCHEMY_DATABASE_URI'] = overrides.get('SQLALCHEMY_DATABASE_URI') or os.getenv('DATABASE_URL')
        application.config['DEBUG'] = False
    else:
        application.config['SECRET_KEY'] = overrides.get('SECRET_KEY') or _generate_secret_key(application)
        application.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(os.path.dirname(os.path.abspath(__file__)), 'instance', 'fitness_app.db')
        application.config['DEBUG'] = True

    application.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    application.config.update(overrides)
    if _enabled(overrides.get('COOKIE_SECURE', os.getenv('COOKIE_SECURE'))):
        application.config.update(
            SESSION_COOKIE_SECURE=True, SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax',
            REMEMBER_COOKIE_SECURE=True, REMEMBER_COOKIE_HTTPONLY=True, REMEMBER_COOKIE_SAMESITE='Lax',
            PREFERRED_URL_SCHEME='https',
        )
    trust_proxy = overrides.get('TRUST_PROXY', os.getenv('TRUST_PROXY'))
    if _enabled(trust_proxy):
        from werkzeug.middleware.proxy_fix import ProxyFix
        try:
            hops = max(0, min(5, int(overrides.get('TRUST_PROXY_HOPS', os.getenv('TRUST_PROXY_HOPS', '1')))))
        except (TypeError, ValueError):
            hops = 1
        application.wsgi_app = ProxyFix(
            application.wsgi_app, x_for=hops, x_proto=hops, x_host=hops, x_port=hops, x_prefix=0,
        )
    uri = application.config['SQLALCHEMY_DATABASE_URI']
    if 'SQLALCHEMY_ENGINE_OPTIONS' not in overrides:
        application.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
            'pool_pre_ping': True,
            # Recycling the sole SQLite in-memory connection discards the entire test DB.
            'pool_recycle': -1 if uri == 'sqlite:///:memory:' else 300,
        }

    init_extensions(application)
    application.after_request(after_request)
    login_manager.user_loader(load_user)

    schema_state = {'initialized': False}

    def init_database_schema():
        with application.app_context():
            db.create_all()
            ensure_exercise_food_seed_data()
            try:
                from sqlalchemy import text
                db.session.execute(text("ALTER TABLE exercise_log ADD COLUMN exercise_description TEXT"))
                db.session.commit()
                logger.info("exercise_description 字段添加成功")
            except Exception as e:
                error_msg = str(e).lower()
                if 'already exists' in error_msg or 'duplicate column' in error_msg or 'duplicat' in error_msg:
                    logger.info("exercise_description 字段已存在")
                else:
                    logger.warning("添加 exercise_description 字段失败: %s", e)
                db.session.rollback()

    def ensure_schema_initialized():
        if schema_state['initialized']:
            return
        try:
            init_database_schema()
            schema_state['initialized'] = True
        except Exception as e:
            logger.warning("数据库 schema 初始化失败: %s", e)

    application.extensions['fitmind_schema_state'] = schema_state
    application.extensions['fitmind_init_database_schema'] = init_database_schema
    application.before_request(ensure_schema_initialized)

    from backend.routes.health import bp as health_bp
    application.register_blueprint(health_bp)
    from backend.routes.records import register_record_routes
    from backend.routes.sessions import register_workout_sessions
    from backend.routes.plans import register_training_plans
    from backend.routes.nutrition_plan import register_nutrition_routes
    from backend.routes.account_data import register_account_data_routes
    from mixed_food_routes import register_mixed_food_routes
    from backend.routes.fit3d import register_fit3d

    register_account_routes(application, db, limiter, User, UserProfile, FitnessGoal, serialize_current_user)
    register_record_routes(application)
    register_workout_sessions(
        application, db, User, ExerciseLog, _build_exercise_log_meta, _serialize_exercise_log,
    )
    register_training_plans(application, db, User)
    register_nutrition_routes(application, User, TrainingPlan, WorkoutAnalysis)
    register_account_data_routes(application, User, TrainingPlan, WorkoutAnalysis)
    register_mixed_food_routes(
        application, db, User, MealLog, _serialize_meal_log, limiter, _build_match_entries_for_food_recognition,
    )
    application.config['FIT3D_ROOT'] = str(overrides.get('FIT3D_ROOT', os.getenv('FIT3D_ROOT', ''))).strip()
    register_fit3d(application, limiter)

    if os.getenv('VERCEL'):
        with application.app_context():
            try:
                init_database()
                print('[OK] Vercel环境数据库初始化成功')
            except Exception as e:
                print(f'[WARN] Vercel环境数据库初始化失败: {e}')

    return application


app = create_app()

if __name__ == '__main__':
    with app.app_context():
        init_database()
    app.run(debug=True, host='0.0.0.0', port=5001)
