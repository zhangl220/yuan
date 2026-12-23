"""Registered explicitly by app.py; shares the existing meal log and reports."""
import copy
import secrets
import hashlib
import time
from datetime import datetime, timezone

from flask import Blueprint, current_app, jsonify, request, session
from flask_login import current_user
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from werkzeug.exceptions import RequestEntityTooLarge

from mixed_food_analysis import (MAX_REQUEST_BYTES, MealAnalysisError, analyze_image, apply_local_nutrition,
                                 calculate_meal, locate_food_foreground, match_food_reference_details, number,
                                 prepare_image, text)
from food_portion_estimate import (MAX_PLATE_CM, MAX_TILT_DEG, MIN_PLATE_CM, MIN_TILT_DEG,
                                   attach_estimates, image_aspect)
from food_analysis_cache import AnalysisResultCache
from backend.extensions import db as shared_db
from backend.models.account import User as SharedUser
from backend.models.records import MealLog as SharedMealLog

ANALYSIS_MAX_AGE = 7200


class MixedMealSaveModel(shared_db.Model):
    __tablename__ = 'mixed_meal_save'

    user_id = shared_db.Column(shared_db.Integer, shared_db.ForeignKey(SharedUser.id, ondelete='CASCADE'), primary_key=True)
    analysis_id = shared_db.Column(shared_db.String(64), primary_key=True)
    meal_id = shared_db.Column(shared_db.Integer, shared_db.ForeignKey(SharedMealLog.id, ondelete='CASCADE'),
                               nullable=False, unique=True)
    meal = shared_db.relationship(SharedMealLog, backref=shared_db.backref('mixed_save', uselist=False,
                                                                          cascade='all, delete-orphan'))


def register_mixed_food_routes(app, db, user_model, meal_model, serialize_meal, limiter, nutrition_entries=None):
    if db is shared_db and user_model is SharedUser and meal_model is SharedMealLog:
        MixedMealSave = MixedMealSaveModel
    else:
        class MixedMealSave(db.Model):
            __tablename__ = 'mixed_meal_save'

            user_id = db.Column(db.Integer, db.ForeignKey(user_model.id, ondelete='CASCADE'), primary_key=True)
            analysis_id = db.Column(db.String(64), primary_key=True)
            meal_id = db.Column(db.Integer, db.ForeignKey(meal_model.id, ondelete='CASCADE'),
                                nullable=False, unique=True)
            meal = db.relationship(meal_model, backref=db.backref('mixed_save', uselist=False,
                                                                 cascade='all, delete-orphan'))

    bp = Blueprint('mixed_food', __name__)
    analysis_cache = AnalysisResultCache()
    foreground_cache = AnalysisResultCache(ttl=900,max_entries=32,wait_timeout=38)

    def signer():
        return URLSafeTimedSerializer(current_app.config['SECRET_KEY'], salt='mixed-food-v1')

    def signed_analysis(token):
        if not isinstance(token, str) or len(token) > 60000:
            raise MealAnalysisError('分析凭证无效，请重新分析')
        expired = MealAnalysisError('分析结果已超过两小时，请重新分析', 'analysis_expired', 410)
        try:
            signed, issued_at = signer().loads(token, max_age=ANALYSIS_MAX_AGE, return_timestamp=True)
        except SignatureExpired as exc:
            raise expired from exc
        except BadSignature as exc:
            raise MealAnalysisError('分析凭证无效，请重新分析', 'invalid_token') from exc
        deadline = signed.get('expires_at', int(issued_at.timestamp()) + ANALYSIS_MAX_AGE)
        if int(time.time()) >= deadline:
            raise expired
        if not session.get('mixed_food_nonce') or signed.get('nonce') != session['mixed_food_nonce']:
            raise MealAnalysisError('浏览器会话已变化，请重新分析后保存', 'invalid_session', 403)
        return signed['analysis'], signed['nonce'], deadline

    def body():
        request.max_content_length = MAX_REQUEST_BYTES
        if request.content_length and request.content_length > MAX_REQUEST_BYTES:
            raise RequestEntityTooLarge()
        value = request.get_json(silent=True)
        if not isinstance(value, dict):
            raise MealAnalysisError('请提交有效的 JSON 数据')
        return value

    @bp.errorhandler(MealAnalysisError)
    def analysis_error(exc):
        response = jsonify(success=False, error=str(exc), code=exc.code,
                           **({'retry_after': exc.retry_after} if exc.retry_after else {}),
                           **({'candidates': exc.candidates} if exc.candidates else {}))
        if exc.retry_after:
            response.headers['Retry-After'] = str(exc.retry_after)
        return response, exc.status

    @bp.errorhandler(RequestEntityTooLarge)
    def oversized(_exc):
        return jsonify(success=False, error='图片过大，请压缩后上传', code='image_too_large'), 413

    @bp.errorhandler(SQLAlchemyError)
    def storage_failed(exc):
        db.session.rollback()
        current_app.logger.warning('Mixed meal database operation failed (%s)', type(exc).__name__)
        return jsonify(success=False, error='保存暂时失败，请重试；无需重新分析', code='save_failed'), 500

    def already_saved(meal):
        return jsonify(success=True, message='这次分析已保存，无需重复记录', data=serialize_meal(meal)), 200

    def find_committed_meal(user_id, analysis_id):
        return meal_model.query.join(MixedMealSave).filter(
            meal_model.user_id == user_id,
            MixedMealSave.user_id == user_id,
            MixedMealSave.analysis_id == analysis_id,
        ).first()

    @bp.route('/api/food/mixed-analyze', methods=['POST'])
    @limiter.limit('6 per minute')
    def analyze():
        data = body()
        notes = text(data.get('notes'), 600)
        weight = data.get('total_weight_g')
        if weight is not None:
            weight = number(weight, '整餐可食重量', 1, 10000)
        # Scale calibration only feeds the independent portion estimate below, so
        # it is deliberately absent from the cache key: changing it re-uses the
        # vision result and answers immediately instead of calling the provider.
        plate_cm = data.get('plate_diameter_cm')
        plate_cm = None if plate_cm in (None, '') else number(plate_cm, '盘子直径', MIN_PLATE_CM, MAX_PLATE_CM)
        tilt_deg = data.get('plate_tilt_deg')
        tilt_deg = None if tilt_deg in (None, '') else number(tilt_deg, '拍摄俯角', MIN_TILT_DEG, MAX_TILT_DEG)
        image_url = prepare_image(data.get('image_data'))
        # Session-bound fingerprints ensure two users never share photo results.
        # Notes and weight are part of the key, so corrections bypass the cache.
        nonce = session.get('mixed_food_nonce') or secrets.token_hex(16)
        session['mixed_food_nonce'] = nonce
        fingerprint = hashlib.sha256('\0'.join((nonce, image_url, notes, str(weight))).encode()).hexdigest()
        try:
            analysis, cache_hit = analysis_cache.get_or_compute(
                fingerprint, lambda: analyze_image(image_url, notes, weight))
        except TimeoutError as exc:
            raise MealAnalysisError('这张照片仍在分析中，照片已保留，请稍候再试。',
                                    'analysis_pending', 503, retry_after=3) from exc
        # The cache hands out one shared object; decorate a copy so a calibration
        # from one request can never leak into another request's numbers.
        analysis = copy.deepcopy(analysis)
        if nutrition_entries:
            try:
                apply_local_nutrition(analysis, nutrition_entries())
            except Exception:
                current_app.logger.warning('Local mixed food nutrition unavailable; retaining model estimates')
        try:
            attach_estimates(analysis, image_aspect(image_url), plate_cm, tilt_deg)
        except Exception:
            # A geometry failure must never cost the user a usable nutrition result.
            current_app.logger.warning('Portion geometry estimate unavailable', exc_info=True)
        analysis['user_notes'] = notes
        # Also works before login; the same browser session can log in and save later.
        token = signer().dumps({'analysis': analysis, 'nonce': nonce})
        return jsonify(success=True, data={
            **analysis, **calculate_meal(analysis), 'analysis_token': token, 'expires_in': ANALYSIS_MAX_AGE,
            'cache_hit': cache_hit,
        })

    @bp.route('/api/food/foreground', methods=['POST'])
    @limiter.limit('6 per minute')
    def foreground():
        data=body()
        image_url=prepare_image(data.get('image_data'))
        nonce=session.get('mixed_food_nonce') or secrets.token_hex(16)
        session['mixed_food_nonce']=nonce
        key=hashlib.sha256((nonce+'\0'+image_url).encode()).hexdigest()
        try:
            outline,cache_hit=foreground_cache.get_or_compute(key,lambda:locate_food_foreground(image_url))
        except TimeoutError as exc:
            raise MealAnalysisError('食物轮廓仍在确认，可先查看营养结果。','foreground_pending',503) from exc
        return jsonify(success=True,data={**outline,'cache_hit':cache_hit})

    @bp.route('/api/food/mixed-rematch', methods=['POST'])
    @limiter.limit('20 per minute')
    def rematch():
        data = body()
        analysis, nonce, deadline = signed_analysis(data.get('analysis_token'))
        component = next((item for item in analysis['components'] if item['id'] == data.get('component_id')), None)
        adding = data.get('add') is True
        if 'catalog_id' in data:
            from backend.services.meal_catalog import catalog, compatible_entry
            library = catalog()
            food = library['foods'].get(str(data['catalog_id']))
            if not food or not compatible_entry(food['id'], data.get('catalog_version')):
                raise MealAnalysisError('食物或版本已变化，请刷新后核对')
            if any(value is None for value in food['per100'].values()):
                raise MealAnalysisError('该条目缺少营养值，请换一条')
            if adding:
                if len(analysis['components']) >= 20:
                    raise MealAnalysisError('一餐最多记录 20 项')
                grams = number(data.get('grams'), '食材重量', 0.1, 5000)
                component = dict(id='manual-' + secrets.token_hex(6), name=food['name'], grams=grams,
                                 grams_min=grams, grams_max=grams, inferred=False, user_added=True,
                                 cooking_method=food['prep'], evidence='用户补录', confidence='low')
                analysis['components'].append(component)
            elif component is None:
                raise MealAnalysisError('未找到此食材，请重新核对', 'invalid_component')
            matched = dict(name=food['name'], per100g=food['per100'], food_id=food['id'],
                           preparation=food['prep'], group=food['group'], source_version=library['version'],
                           source='USDA SR Legacy' if food['id'].startswith('usda-') else 'Foodwake')
        else:
            if component is None:
                raise MealAnalysisError('未找到此食材，请重新核对', 'invalid_component')
            name = data.get('name')
            if not isinstance(name, str) or not 1 <= len(name.strip()) <= 120:
                raise MealAnalysisError('请填写 1–120 字的食材名称')
            try:
                entries = nutrition_entries() if nutrition_entries else ()
            except Exception as exc:
                current_app.logger.warning('Mixed meal nutrition lookup failed (%s)', type(exc).__name__)
                raise MealAnalysisError('暂时无法读取食物库，请重试。当前估算已保留。', 'nutrition_unavailable', 503) from exc
            matched = match_food_reference_details(name.strip(), entries)
        name, nutrients = matched['name'], matched['per100g']
        provenance = {key: matched[key] for key in (
            'food_id', 'source', 'source_version', 'preparation', 'source_description',
            'source_record_id', 'dataset_sha256', 'group',
        ) if matched.get(key) is not None}
        if len(analysis['components']) == 1 and analysis['meal_name'] == component['name']:
            analysis['meal_name'] = name
        component.update(
            original_name=component.get('original_name', component['name']),
            name=name,
            name_corrected=True,
            per100g=nutrients,
            nutrition_source='local_database',
            nutrition_reference=name,
            nutrition_provenance=provenance,
        )
        remaining = deadline - int(time.time())
        if remaining <= 0:
            raise MealAnalysisError('分析结果已超过两小时，请重新分析', 'analysis_expired', 410)
        token = signer().dumps({'analysis': analysis, 'nonce': nonce, 'expires_at': deadline})
        return jsonify(success=True, data={
            'analysis_id': analysis['analysis_id'],
            'analysis_token': token,
            'expires_in': remaining,
            'meal_name': analysis['meal_name'],
            'component': component,
        })

    @bp.route('/api/food/mixed-save', methods=['POST'])
    @limiter.limit('20 per minute')
    def save():
        if not current_user.is_authenticated:
            return jsonify(success=False, error='请先登录，再保存到饮食记录', code='login_required'), 401
        if not isinstance(current_user, user_model):
            return jsonify(success=False, error='请使用普通用户账号记录饮食', code='user_required'), 403
        data = body()
        analysis, _, _ = signed_analysis(data.get('analysis_token'))
        meal_type = data.get('meal_type')
        if meal_type not in ('breakfast', 'lunch', 'dinner', 'snack'):
            raise MealAnalysisError('请选择餐次')
        try:
            record_date = datetime.strptime(data['date'], '%Y-%m-%d').date() if data.get('date') else datetime.now(timezone.utc).date()
        except (ValueError, TypeError) as exc:
            raise MealAnalysisError('日期格式应为 YYYY-MM-DD') from exc
        calculated = calculate_meal(analysis, data.get('components'), data.get('consumed_percent', 100))
        user_id = current_user.id
        analysis_id = analysis['analysis_id']
        existing = find_committed_meal(user_id, analysis_id)
        if existing:
            return already_saved(existing)

        # Meals written before this table was introduced retain their original ids and metadata.
        existing = meal_model.query.filter_by(user_id=user_id).filter(
            meal_model.analysis_result['log_meta']['analysis_id'].as_string() == analysis_id
        ).order_by(meal_model.id).first()
        if existing:
            return already_saved(existing)
        totals = calculated['totals']
        note = text(data.get('notes'), 600)
        meal = meal_model(
            user_id=user_id, date=record_date, meal_type=meal_type,
            food_name=analysis['meal_name'], quantity=calculated['total_grams'],
            amount=calculated['total_grams'], unit='g',
            calories=round(totals['calories']), protein=totals['protein'],
            carbs=totals['carbs'], fat=totals['fat'],
            food_description='、'.join(item['name'] for item in calculated['components'])[:500],
            analysis_result={
                'notes': note, 'source': 'scan', 'confidence': 'photo_estimate',
                'basic_nutrition': {'total_calories': round(totals['calories']),
                                    'protein': totals['protein'], 'carbohydrates': totals['carbs'], 'fat': totals['fat']},
                'mixed_food': {**analysis, **calculated},
                'log_meta': {'source': 'scan', 'analysis_id': analysis_id,
                             'analysis_kind': 'mixed_food', 'provider': analysis['provider']},
            },
        )
        try:
            db.session.add(MixedMealSave(user_id=user_id, analysis_id=analysis_id, meal=meal))
            db.session.commit()
        except IntegrityError:
            # The competing transaction wrote the key first. Roll back our meal too.
            db.session.rollback()
            winner = find_committed_meal(user_id, analysis_id)
            if winner is None:
                raise
            return already_saved(winner)
        except Exception as exc:
            return storage_failed(exc)
        return jsonify(success=True, message='已保存到饮食记录，并纳入饮食分析', data=serialize_meal(meal)), 201

    app.register_blueprint(bp)
    return MixedMealSave
