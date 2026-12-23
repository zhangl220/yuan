"""Integration adapter for the external visual fitness coach project.

The referenced open-source project is useful as a MediaPipe/OpenCV coaching
pipeline reference, but its action recognizer is currently a placeholder. This
adapter keeps that boundary explicit and routes actual prediction through this
project's existing pose SVM/rule-feedback stack.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable

from pose_svm_classifier import predict_pose_class, svm_artifact_status


DEFAULT_EXTERNAL_ROOT = Path(
    r"D:\迅雷下载\visual-based-virtual-fitness-coach-master\visual-based-virtual-fitness-coach-master"
)


ACTION_FEEDBACK = {
    "squat": {
        "action_cn": "深蹲",
        "user_message": "膝盖容易向内扣，下一次让膝盖和脚尖保持同向，脚跟踩稳。",
        "next_step": "下一组先降一点重量，做 8-10 次高质量深蹲。",
        "coach_note": "重点看膝、髋、踝轨迹和躯干前倾角。",
    },
    "push_up": {
        "action_cn": "俯卧撑",
        "user_message": "身体要保持一条线，胸口接近地面再推起，不要塌腰。",
        "next_step": "下一组先做上斜俯卧撑，保证全程动作。",
        "coach_note": "重点看肩、肘、髋、踝是否成线。",
    },
    "plank": {
        "action_cn": "平板支撑",
        "user_message": "腰部不要下沉，收紧腹部，让肩、髋、脚踝接近一条线。",
        "next_step": "下一组缩短到 30 秒，先保证姿势质量。",
        "coach_note": "静态动作要暂停塌腰状态的有效计时。",
    },
    "bicep_curl": {
        "action_cn": "杠铃弯举",
        "user_message": "手臂不要借力甩动，肘部固定，慢慢放下。",
        "next_step": "下一组降低重量，做慢速离心。",
        "coach_note": "重点看肘位置、躯干摆动和腕部角度。",
    },
    "later_raise": {
        "action_cn": "侧平举",
        "user_message": "不要耸肩，手肘带动到肩高即可。",
        "next_step": "下一组减轻重量，顶部停 1 秒。",
        "coach_note": "重点看肩高度、肘角和躯干摆动。",
    },
}


def audit_external_visual_coach_project(root: Path | str = DEFAULT_EXTERNAL_ROOT) -> Dict[str, Any]:
    """Audit whether the external project is suitable to integrate."""
    root = Path(root)
    license_path = root / "LICENSE"
    action_path = root / "src" / "action_recognition.py"
    pose_path = root / "src" / "pose_estimation_v2.py"
    requirements_path = root / "requirements.txt"

    license_text = license_path.read_text(encoding="utf-8", errors="ignore") if license_path.exists() else ""
    action_text = action_path.read_text(encoding="utf-8", errors="ignore") if action_path.exists() else ""
    requirements = requirements_path.read_text(encoding="utf-8", errors="ignore") if requirements_path.exists() else ""

    usable_assets = []
    limitations = []

    if "MIT License" in license_text:
        license_name = "MIT"
    else:
        license_name = "unknown"
        limitations.append("license_not_confirmed")

    if pose_path.exists() and "mediapipe" in requirements.lower():
        usable_assets.append("mediapipe_pose_pipeline")
    if "opencv" in requirements.lower():
        usable_assets.append("opencv_camera_pipeline")

    placeholder_markers = ["return", "不检测", "现在不检测", "无法识别"]
    if action_path.exists() and any(marker in action_text for marker in placeholder_markers):
        limitations.append("action_recognition_placeholder")

    if not (root / "data" / "models").exists():
        limitations.append("no_transferable_trained_action_model")

    return {
        "exists": root.exists(),
        "root": str(root),
        "license": license_name,
        "usable_assets": usable_assets,
        "limitations": limitations,
        "integration_decision": "use_as_reference_pipeline_and_feedback_adapter",
    }


def build_user_friendly_feedback(prediction: Dict[str, Any], expected_action: str | None = None) -> Dict[str, Any]:
    """Convert model output into feedback a fitness user can understand."""
    if prediction.get("accepted") is False:
        top_candidates = prediction.get("guardrail", {}).get("top_candidates") or []
        candidate_text = " / ".join(item.get("label", "") for item in top_candidates[:2] if item.get("label"))
        return {
            "action": "uncertain",
            "action_cn": "需重新判断",
            "confidence_level": "偏低，需要重试",
            "user_message": "当前这一帧的动作判断还不够稳，系统不会拿不确定结果硬给结论。",
            "next_step": f"请完整入镜并再做一次完整动作。{f'当前最接近：{candidate_text}。' if candidate_text else ''}",
            "coach_note": "优先重新站位、补光、完整做完一整次动作，再继续识别。",
            "accuracy_boundary": "低置信度时主动暂缓结论，比误判后给错建议更安全。",
        }

    label = str(prediction.get("label") or expected_action or "unknown")
    template = ACTION_FEEDBACK.get(label, {
        "action_cn": "当前动作",
        "user_message": "动作质量还需要结合正侧面画面继续判断，请保持全身入镜。",
        "next_step": "下一组降低速度，先保证动作完整。",
        "coach_note": "需要补充该动作的真实样本和错误样例。",
    })
    confidence = prediction.get("confidence")
    if confidence is None:
        confidence_text = "待校准"
    elif confidence >= 0.8:
        confidence_text = "较高"
    elif confidence >= 0.6:
        confidence_text = "中等"
    else:
        confidence_text = "偏低，需要换角度或补样本"

    return {
        "action": label,
        "action_cn": template["action_cn"],
        "confidence_level": confidence_text,
        "user_message": template["user_message"],
        "next_step": template["next_step"],
        "coach_note": template["coach_note"],
        "accuracy_boundary": "动作识别结果用于训练辅助，不替代专业教练和医疗判断。",
    }


def predict_with_visual_coach_adapter(landmarks: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Run the local SVM predictor and return user-facing coaching feedback."""
    prediction = predict_pose_class(landmarks)
    if not prediction.get("success"):
        return {
            "success": False,
            "status": svm_artifact_status(),
            "feedback": build_user_friendly_feedback({"label": "unknown", "confidence": None}),
        }
    return {
        "success": True,
        "prediction": prediction,
        "feedback": build_user_friendly_feedback(prediction),
        "status": svm_artifact_status(),
    }
