#pragma once
// Localized UI strings and font selection for the Win32 launcher across all 13 ARMS languages.
#include "runtime/host_settings.h"

namespace armsvr {

struct LauncherStrings {
    // Window & header
    const wchar_t* window_title;
    const wchar_t* header_subtitle;
    const wchar_t* xr_desktop_build;
    const wchar_t* xr_ready_active;
    const wchar_t* xr_prefix;
    const wchar_t* data_prefix;

    // Top slanted tabs
    const wchar_t* tab_video;
    const wchar_t* tab_vr;
    const wchar_t* tab_audio_controls;

    // Tab 0: General / Video
    const wchar_t* sec_video;
    const wchar_t* hint_fullscreen_hotkey;
    const wchar_t* lbl_language;
    const wchar_t* hint_language;
    const wchar_t* auto_lang_prefix;
    const wchar_t* lbl_win_mode;
    const wchar_t* hint_win_mode;
    const wchar_t* lbl_res_scale;
    const wchar_t* hint_res_scale;
    const wchar_t* lbl_aniso;
    const wchar_t* hint_aniso;
    const wchar_t* lbl_post;
    const wchar_t* hint_post;
    const wchar_t* lbl_present;
    const wchar_t* hint_present;
    const wchar_t* lbl_target_fps;
    const wchar_t* hint_target_fps;
    const wchar_t* win_mode_items[3];
    const wchar_t* res_scale_items[3];
    const wchar_t* aniso_items[4];
    const wchar_t* post_items[3];
    const wchar_t* present_items[3];
    const wchar_t* fps_items[6];
    const wchar_t* controller_style_items[4];
    const wchar_t* tog_show_fps;
    const wchar_t* tog_show_fps_desc;
    const wchar_t* pill_on;
    const wchar_t* pill_off;
    const wchar_t* video_footer_note;

    // Tab 1: VR Settings
    const wchar_t* vr_auto_badge;
    const wchar_t* vr_auto_info;
    const wchar_t* sec_vr_quality;
    const wchar_t* vr_fxaa_lbl;
    const wchar_t* vr_fxaa_desc;
    const wchar_t* vr_fxaa_on;
    const wchar_t* vr_fxaa_off;
    const wchar_t* vr_sharpen_lbl;
    const wchar_t* vr_sharpen_desc;
    const wchar_t* vr_sharpen_on;
    const wchar_t* vr_sharpen_off;
    const wchar_t* vr_mirror_lbl;
    const wchar_t* vr_mirror_desc;
    const wchar_t* vr_mirror_on;
    const wchar_t* vr_mirror_off;
    const wchar_t* vr_shadows_lbl;
    const wchar_t* vr_shadows_desc;
    const wchar_t* vr_shadows_on;
    const wchar_t* vr_shadows_off;
    const wchar_t* vr_dynres_lbl;
    const wchar_t* vr_dynres_desc;
    const wchar_t* vr_dynres_on;
    const wchar_t* vr_dynres_off;
    const wchar_t* sec_vr_camera;
    const wchar_t* vr_slider_hint;
    const wchar_t* vr_eye_height_lbl;
    const wchar_t* vr_eye_height_sub;

    // Tab 2: Audio & Controls
    const wchar_t* sec_audio;
    const wchar_t* audio_win_default_prefix;
    const wchar_t* audio_no_active;
    const wchar_t* audio_default_item;
    const wchar_t* audio_default_suffix;
    const wchar_t* lbl_audio_device;
    const wchar_t* btn_refresh;
    const wchar_t* lbl_controller_style;
    const wchar_t* controller_sync_note;
    const wchar_t* ctrl_title_nintendo;
    const wchar_t* ctrl_title_auto_nintendo;
    const wchar_t* ctrl_title_xbox;
    const wchar_t* ctrl_title_auto_xbox;
    const wchar_t* ctrl_title_ps;
    const wchar_t* stick_move;
    const wchar_t* dpad_menu;
    const wchar_t* legend_nintendo;
    const wchar_t* legend_xbox;
    const wchar_t* legend_ps;
    const wchar_t* sec_keyboard;
    const wchar_t* kb_keys[9];
    const wchar_t* kb_descs[9];

    // Bottom bar & toasts
    const wchar_t* btn_reset;
    const wchar_t* btn_save;
    const wchar_t* btn_desktop;
    const wchar_t* btn_desktop_sub;
    const wchar_t* btn_play;
    const wchar_t* btn_play_sub_xr;
    const wchar_t* btn_play_sub_novr;
    const wchar_t* toast_audio_refreshed;
    const wchar_t* toast_reset;
    const wchar_t* toast_saved;
    const wchar_t* toast_height_reset;
};

const LauncherStrings& launcher_strings(GameLanguage lang);
const wchar_t* launcher_ui_font_face(GameLanguage lang);

}  // namespace armsvr
