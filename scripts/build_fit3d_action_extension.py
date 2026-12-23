"""Build the annotated action-library extension for FIT3D named exercises.

The output is an *annotated candidate list*, not runtime-verified SVM support:
``runtime_svm_verified`` is always false because the FIT3D model consumes
SMPL-H rotations, not the app's MediaPipe landmark features.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fit3d_pose_features import is_named_exercise_label  # noqa: E402


# Chinese display names are manual translations checked against the local
# RepDB free tier and exercises-dataset-zh metadata where a confident match
# exists. ``annotation_confidence`` marks entries that still need review.
ACTION_ANNOTATIONS: Dict[str, Dict[str, Any]] = {
    "band_pull_apart": {
        "display_name_zh": "弹力带拉开",
        "display_name_en": "Band Pull Apart",
        "equipment": ["band"],
        "target_regions": ["shoulders", "back", "scapular_control"],
        "annotation_confidence": "high",
        "references": {"repdb_slug": "band-pull-apart"},
    },
    "barbell_dead_row": {
        "display_name_zh": "杠铃硬拉式划船",
        "display_name_en": "Barbell Dead Row",
        "equipment": ["barbell"],
        "target_regions": ["back", "biceps", "glutes", "hamstrings"],
        "annotation_confidence": "medium",
        "notes": "FIT3D 特有命名，介于硬拉与俯身划船之间，需对照原视频确认。",
    },
    "barbell_row": {
        "display_name_zh": "杠铃俯身划船",
        "display_name_en": "Barbell Row",
        "equipment": ["barbell"],
        "target_regions": ["back", "biceps", "scapular_control"],
        "annotation_confidence": "high",
        "references": {"repdb_slug": "barbell-row"},
    },
    "barbell_shrug": {
        "display_name_zh": "杠铃耸肩",
        "display_name_en": "Barbell Shrug",
        "equipment": ["barbell"],
        "target_regions": ["traps", "back", "shoulders"],
        "annotation_confidence": "high",
        "references": {"repdb_slug": "shrug", "exercises_dataset_zh_name": "barbell shrug"},
    },
    "burpees": {
        "display_name_zh": "波比跳",
        "display_name_en": "Burpees",
        "equipment": ["bodyweight"],
        "target_regions": ["full_body", "cardio", "chest", "legs"],
        "annotation_confidence": "high",
        "references": {"repdb_slug": "burpees", "exercises_dataset_zh_name": "burpee"},
    },
    "clean_and_press": {
        "display_name_zh": "高翻推举",
        "display_name_en": "Clean and Press",
        "equipment": ["barbell"],
        "target_regions": ["full_body", "shoulders", "legs", "back"],
        "annotation_confidence": "high",
        "references": {"exercises_dataset_zh_name": "barbell clean and press"},
    },
    "deadlift": {
        "display_name_zh": "硬拉",
        "display_name_en": "Deadlift",
        "equipment": ["barbell"],
        "target_regions": ["glutes", "hamstrings", "back", "core"],
        "annotation_confidence": "high",
        "references": {"repdb_slug": "deadlift", "exercises_dataset_zh_name": "barbell deadlift"},
    },
    "diamond_pushup": {
        "display_name_zh": "钻石俯卧撑",
        "display_name_en": "Diamond Push-Up",
        "equipment": ["bodyweight"],
        "target_regions": ["chest", "triceps", "shoulders"],
        "annotation_confidence": "high",
        "references": {"repdb_slug": "diamond-push-ups", "exercises_dataset_zh_name": "diamond push-up"},
    },
    "drag_curl": {
        "display_name_zh": "拖拽弯举",
        "display_name_en": "Drag Curl",
        "equipment": ["barbell", "dumbbell"],
        "target_regions": ["biceps", "forearms"],
        "annotation_confidence": "high",
        "references": {"repdb_slug": "drag-curl", "exercises_dataset_zh_name": "barbell drag curl"},
    },
    "dumbbell_biceps_curls": {
        "display_name_zh": "哑铃肱二头弯举",
        "display_name_en": "Dumbbell Biceps Curls",
        "equipment": ["dumbbell"],
        "target_regions": ["biceps", "forearms"],
        "annotation_confidence": "high",
        "references": {"repdb_slug": "bicep-curl"},
        "related_project_exercise_code": "bicep_curl",
    },
    "dumbbell_curl_trifecta": {
        "display_name_zh": "哑铃三合一弯举",
        "display_name_en": "Dumbbell Curl Trifecta",
        "equipment": ["dumbbell"],
        "target_regions": ["biceps", "forearms"],
        "annotation_confidence": "medium",
        "notes": "复合弯举流程，公开动作库未检索到一致条目，中文名为人工翻译。",
    },
    "dumbbell_hammer_curls": {
        "display_name_zh": "哑铃锤式弯举",
        "display_name_en": "Dumbbell Hammer Curls",
        "equipment": ["dumbbell"],
        "target_regions": ["biceps", "forearms"],
        "annotation_confidence": "high",
        "references": {"repdb_slug": "hammer-curl", "exercises_dataset_zh_name": "dumbbell hammer curl"},
    },
    "dumbbell_high_pulls": {
        "display_name_zh": "哑铃高拉",
        "display_name_en": "Dumbbell High Pulls",
        "equipment": ["dumbbell"],
        "target_regions": ["shoulders", "traps", "back"],
        "annotation_confidence": "high",
    },
    "dumbbell_overhead_shoulder_press": {
        "display_name_zh": "哑铃过顶肩推",
        "display_name_en": "Dumbbell Overhead Shoulder Press",
        "equipment": ["dumbbell"],
        "target_regions": ["shoulders", "triceps"],
        "annotation_confidence": "high",
        "references": {"repdb_slug": "dumbbell-shoulder-press", "exercises_dataset_zh_name": "dumbbell standing overhead press"},
    },
    "dumbbell_reverse_lunge": {
        "display_name_zh": "哑铃后撤弓步",
        "display_name_en": "Dumbbell Reverse Lunge",
        "equipment": ["dumbbell"],
        "target_regions": ["quadriceps", "glutes", "hamstrings"],
        "annotation_confidence": "high",
        "references": {"repdb_slug": "reverse-lunge"},
    },
    "dumbbell_scaptions": {
        "display_name_zh": "哑铃肩胛平面抬举",
        "display_name_en": "Dumbbell Scaptions",
        "equipment": ["dumbbell"],
        "target_regions": ["shoulders", "scapular_control", "back"],
        "annotation_confidence": "medium",
        "notes": "scaption = 肩胛平面抬举，中文名需康复/训练专业复核。",
    },
    "man_maker": {
        "display_name_zh": "推举波比（Man Maker）",
        "display_name_en": "Man Maker",
        "equipment": ["dumbbell"],
        "target_regions": ["full_body", "shoulders", "back", "legs"],
        "annotation_confidence": "high",
    },
    "mule_kick": {
        "display_name_zh": "驴踢",
        "display_name_en": "Mule Kick",
        "equipment": ["bodyweight"],
        "target_regions": ["glutes", "hamstrings"],
        "annotation_confidence": "medium",
    },
    "neutral_overhead_shoulder_press": {
        "display_name_zh": "对握过顶肩推",
        "display_name_en": "Neutral-Grip Overhead Shoulder Press",
        "equipment": ["dumbbell"],
        "target_regions": ["shoulders", "triceps"],
        "annotation_confidence": "high",
    },
    "one_arm_row": {
        "display_name_zh": "单臂划船",
        "display_name_en": "One-Arm Row",
        "equipment": ["dumbbell"],
        "target_regions": ["back", "biceps", "core"],
        "annotation_confidence": "high",
        "references": {"repdb_slug": "single-arm-db-row", "exercises_dataset_zh_name": "dumbbell one arm bent-over row"},
    },
    "overhead_extension_thruster": {
        "display_name_zh": "过顶臂屈伸推蹲",
        "display_name_en": "Overhead Extension Thruster",
        "equipment": ["dumbbell"],
        "target_regions": ["full_body", "shoulders", "triceps", "legs"],
        "annotation_confidence": "medium",
        "notes": "过顶臂屈伸与推蹲的复合动作，中文名为人工翻译。",
    },
    "overhead_trap_raises": {
        "display_name_zh": "过顶斜方肌上提",
        "display_name_en": "Overhead Trap Raises",
        "equipment": ["dumbbell"],
        "target_regions": ["traps", "shoulders", "back"],
        "annotation_confidence": "medium",
    },
    "pushup": {
        "display_name_zh": "俯卧撑",
        "display_name_en": "Push-Up",
        "equipment": ["bodyweight"],
        "target_regions": ["chest", "triceps", "shoulders", "core"],
        "annotation_confidence": "high",
        "related_project_exercise_code": "push_up",
    },
    "side_lateral_raise": {
        "display_name_zh": "侧平举",
        "display_name_en": "Side Lateral Raise",
        "equipment": ["dumbbell", "band"],
        "target_regions": ["shoulders"],
        "annotation_confidence": "high",
        "references": {"exercises_dataset_zh_name": "dumbbell lateral raise"},
        "related_project_exercise_code": "later_raise",
    },
    "squat": {
        "display_name_zh": "深蹲",
        "display_name_en": "Squat",
        "equipment": ["bodyweight", "barbell", "dumbbell"],
        "target_regions": ["quadriceps", "glutes", "hamstrings", "core"],
        "annotation_confidence": "high",
        "related_project_exercise_code": "squat",
    },
    "standing_ab_twists": {
        "display_name_zh": "站姿转体",
        "display_name_en": "Standing Ab Twists",
        "equipment": ["bodyweight"],
        "target_regions": ["core", "obliques"],
        "annotation_confidence": "high",
        "references": {"repdb_slug": "torso-twists"},
    },
    "w_raise": {
        "display_name_zh": "W 字平举",
        "display_name_en": "W Raise",
        "equipment": ["dumbbell", "bodyweight"],
        "target_regions": ["shoulders", "back", "traps"],
        "annotation_confidence": "medium",
    },
    "walk_the_box": {
        "display_name_zh": "绕箱行走（待复核）",
        "display_name_en": "Walk the Box",
        "equipment": ["box"],
        "target_regions": ["cardio", "legs", "core"],
        "annotation_confidence": "low",
        "notes": "未在公开动作库检索到一致条目，动作语义需观看原始视频确认，暂不并入正式动作库。",
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", default=str(ROOT / "docs" / "evaluation" / "fit3d_run_20261217" / "data_audit.json"))
    parser.add_argument("--metrics", default=str(ROOT / "models" / "pose_svm_fit3d_named28_metrics.json"))
    parser.add_argument("--output", default=str(ROOT / "data" / "action_library" / "fit3d_action_library_extension.json"))
    args = parser.parse_args()

    audit = json.loads(Path(args.audit).read_text(encoding="utf-8"))
    metrics_path = Path(args.metrics)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None

    primary_family = None
    per_class_metrics: Dict[str, Any] = {}
    if metrics:
        scope_result = metrics["scope_result"]
        primary_family = scope_result["primary_model"]
        per_class_metrics = scope_result["models"][primary_family]["test"]["clip_level"]["per_class"]

    actions = []
    for label in sorted(ACTION_ANNOTATIONS):
        annotation = dict(ACTION_ANNOTATIONS[label])
        stats = audit["labels"].get(label, {})
        benchmark = per_class_metrics.get(label)
        item = {
            "exercise_code": label,
            "fit3d_label": label,
            "display_name_zh": annotation["display_name_zh"],
            "display_name_en": annotation["display_name_en"],
            "equipment": annotation["equipment"],
            "target_regions": annotation["target_regions"],
            "library_status": "candidate_from_fit3d_benchmark",
            "runtime_svm_verified": False,
            "support_level_recommendation": "library_guided_only_until_mediapipe_rules_and_real_user_validation",
            "annotation_confidence": annotation["annotation_confidence"],
            "recommend_for_library": annotation["annotation_confidence"] != "low",
            "needs_manual_review": annotation["annotation_confidence"] != "high",
            "related_project_exercise_code": annotation.get("related_project_exercise_code"),
            "references": annotation.get("references", {}),
            "notes": annotation.get("notes", ""),
            "fit3d_data": {
                "clips": stats.get("clips"),
                "frames": stats.get("frames"),
                "subjects": stats.get("subjects"),
                "split_clips": stats.get("split_clips"),
                "flags": stats.get("flags"),
            },
            "fit3d_benchmark": {
                "model_family": primary_family,
                "metrics_file": str(metrics_path.relative_to(ROOT)).replace("\\", "/") if metrics else None,
                "evaluation": "held-out subjects s10+s11, clip-level",
                "precision": benchmark.get("precision") if benchmark else None,
                "recall": benchmark.get("recall") if benchmark else None,
                "f1": benchmark.get("f1") if benchmark else None,
                "support_clips": benchmark.get("support") if benchmark else None,
            },
        }
        actions.append(item)

    warmup_labels = sorted(
        label for label in audit["labels"] if not is_named_exercise_label(label)
    )
    payload = {
        "schema_version": "fit3d_action_library_extension_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_dataset": {
            "name": "FIT3D (local MotionHub smplh_52 conversion)",
            "fit3d_root": audit["fit3d_root"],
            "dataset_fingerprint_sha256": audit["dataset_fingerprint_sha256"],
            "license_status": audit["source_and_license"]["license_status"],
        },
        "evidence_tier": "public_dataset_benchmark_fit3d_smplh",
        "primary_model_family": primary_family,
        "candidate_action_count": len(actions),
        "recommended_action_count": sum(1 for item in actions if item["recommend_for_library"]),
        "aliases_to_existing_project_codes": {
            item["exercise_code"]: item["related_project_exercise_code"]
            for item in actions
            if item.get("related_project_exercise_code")
        },
        "actions": actions,
        "excluded_labels": {
            "warmup_segments": warmup_labels,
            "reason": "warmup_* 只有片段编号，没有可核实的标准动作语义，不进入动作库候选。",
        },
        "integration_notes": [
            "本文件是带标注的候选扩展，不会自动写入 ExerciseRuleDB / DEFAULT_EXERCISE_RULES，也不会把任何动作标成 svm_verified。",
            "FIT3D 模型输入是 SMPL-H 关节旋转特征，与 App 运行时 MediaPipe 33 关键点的 15 维特征不同，不能直接替换 models/pose_svm_public_classifier.joblib。",
            "若要把候选动作接入实时识别，需要为每个动作补 MediaPipe 规则/阈值、真实用户授权样本与回归测试。",
            "references 仅用于核对英文/中文名称；RepDB 数据若进入 App 需保留署名 'Exercise data by RepDB (repdb.co)'，exercises-dataset-zh 代码/数据为 MIT，媒体资源署名 © Gym visual。",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "candidate_action_count": len(actions),
        "recommended_action_count": payload["recommended_action_count"],
        "low_confidence": [item["exercise_code"] for item in actions if item["annotation_confidence"] == "low"],
        "warmup_excluded": len(warmup_labels),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
