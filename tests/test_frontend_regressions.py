from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read(relative_path):
    return (ROOT / relative_path).read_text(encoding="utf-8")


def check_mobile_shell_and_router_are_app_only():
    app_text = read("frontend/src/mobile/MobileApp.vue")
    router_text = read("frontend/src/router/index.js")
    main_text = read("frontend/src/main.js")

    for phrase in ("首页", "训练", "饮食", "我的"):
        if phrase not in app_text:
            raise AssertionError(f"Mobile shell is missing navigation label: {phrase}")
    for route in ("/workout/session", "/diet/capture", "/profile/fit3d", "/auth"):
        if route not in router_text:
            raise AssertionError(f"Mobile router is missing route: {route}")
    for route in ("/community", "/buddy", "/commercial", "/merchant-dashboard", "/profile/more", "/health", "/showcase"):
        if f"path: '{route}" in router_text:
            raise AssertionError(f"Retired mobile route is still reachable: {route}")
    if "MobileApp" not in main_text:
        raise AssertionError("APP entry does not mount MobileApp")
    if "createWebHistory" in router_text:
        raise AssertionError("APP router still uses browser history")


def check_mobile_training_and_diet_pages_keep_core_flows():
    training = read("frontend/src/mobile/MobileTraining.vue")
    diet = read("frontend/src/mobile/MobileDiet.vue")
    home = read("frontend/src/mobile/MobileHome.vue")

    for phrase in ("看数字人示范", "开始检验", "我的计划", "训练记录"):
        if phrase not in training:
            raise AssertionError(f"Mobile training page is missing: {phrase}")
    for phrase in ("拍照", "记录", "饮食"):
        if phrase not in diet:
            raise AssertionError(f"Mobile diet page is missing: {phrase}")
    for phrase in ("最近训练", "开始今天的训练", "先学深蹲", "今日饮食"):
        if phrase not in home:
            raise AssertionError(f"Mobile home page is missing: {phrase}")


def check_voice_settings_control_both_training_modes():
    settings = read("frontend/src/mobile/MobileSettings.vue")
    app = read("frontend/src/mobile/MobileApp.vue")
    follow = read("frontend/src/mobile/MobileSession.vue")
    camera = read("frontend/src/components/AITrainer.vue")
    if "setTrainingVoiceEnabled" not in settings or "axios" in settings:
        raise AssertionError("Training voice preferences should be local")
    if "trainingVoiceEnabled()" not in follow or "trainingVoiceEnabled()" not in camera:
        raise AssertionError("Both training modes must load the voice preference")
    if "FloatingHealthAssistant" in app:
        raise AssertionError("The mobile shell still mounts the old assistant")


if __name__ == "__main__":
    check_mobile_shell_and_router_are_app_only()
    check_mobile_training_and_diet_pages_keep_core_flows()
    check_voice_settings_control_both_training_modes()
    print("frontend regression checks passed")
