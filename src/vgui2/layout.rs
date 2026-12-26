//! Valve VGUI2 `VPanel` / `Panel` tree, exact `ComputeWide`/`ComputeTall`/`ComputePos`
//! proportional layout engine, `VPanel::Solve()` with exact `pin_to_sibling` math (`PinDeltas` +
//! `iSign` from `tf2_src/vgui2/src/VPanel.cpp:190-225`), `zpos` sorting, nested clip rects,
//! and generic VGUI2 control painting (`Panel`, `EditablePanel`, `CExLabel`, `ImagePanel`,
//! `CTFImagePanel`, `ScalableImagePanel`, `ContinuousProgressBar`, `CTFHealthPanel`, etc.).

use crate::vgui2::anim::PanelAnimOverride;
use crate::vgui2::fs::VguiFs;
use crate::vgui2::kv::{parse_c_atof, parse_c_atoi, KvNode};
use crate::vgui2::localize::LocalizeTable;
use crate::vgui2::scheme::{VguiColor, VguiScheme};
use crate::vgui2::surface::{VguiBlendMode, VguiSurface};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ControlKind {
    #[default]
    Panel,
    EditablePanel,
    Label,
    ImagePanel,
    TfImagePanel,
    ScalableImagePanel,
    ContinuousProgressBar,
    TfProgressBar,
    TfHealthPanel,
    IconPanel,
    BuildingHealthBar,
    ModelPanel,
    Button,
}

impl ControlKind {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "cexlabel" | "label" => ControlKind::Label,
            "imagepanel" | "animatingimagepanel" | "bitmapimagepanel" => ControlKind::ImagePanel,
            "ctfimagepanel" | "ctfclassimage" => ControlKind::TfImagePanel,
            "scalableimagepanel" => ControlKind::ScalableImagePanel,
            "continuousprogressbar" | "progressbar" | "ctfhudescortprogressbar" => {
                ControlKind::ContinuousProgressBar
            }
            "ctfprogressbar" | "circularprogressbar" => ControlKind::TfProgressBar,
            "ctfhealthpanel" => ControlKind::TfHealthPanel,
            "ciconpanel" | "cbuildingstatusalerttray" => ControlKind::IconPanel,
            "cbuildinghealthbar" => ControlKind::BuildingHealthBar,
            "cmodelpanel" | "ctfplayermodelpanel" | "citemmodelpanel" => ControlKind::ModelPanel,
            "ceximagebutton" | "cexbutton" | "button" => ControlKind::Button,
            "editablepanel" => ControlKind::EditablePanel,
            _ => ControlKind::Panel,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextAlign {
    NorthWest,
    North,
    NorthEast,
    #[default]
    West,
    Center,
    East,
    SouthWest,
    South,
    SouthEast,
}

impl TextAlign {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "north-west" | "northwest" => TextAlign::NorthWest,
            "north" | "top" => TextAlign::North,
            "north-east" | "northeast" => TextAlign::NorthEast,
            "west" | "left" => TextAlign::West,
            "center" => TextAlign::Center,
            "east" | "right" => TextAlign::East,
            "south-west" | "southwest" => TextAlign::SouthWest,
            "south" | "bottom" => TextAlign::South,
            "south-east" | "southeast" => TextAlign::SouthEast,
            _ => TextAlign::West,
        }
    }
}

/// Exact Valve `Panel::PinCorner_e` (`VPanel.cpp:27-51`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum PinCorner {
    #[default]
    TopLeft = 0,
    TopRight = 1,
    BottomLeft = 2,
    BottomRight = 3,
    CenterTop = 4,
    CenterRight = 5,
    CenterBottom = 6,
    CenterLeft = 7,
}

const PIN_DELTAS: [[f32; 2]; 8] = [
    [0.0, 0.0], // PIN_TOPLEFT
    [1.0, 0.0], // PIN_TOPRIGHT
    [0.0, 1.0], // PIN_BOTTOMLEFT
    [1.0, 1.0], // PIN_BOTTOMRIGHT
    [0.5, 0.0], // PIN_CENTER_TOP
    [1.0, 0.5], // PIN_CENTER_RIGHT
    [0.5, 1.0], // PIN_CENTER_BOTTOM
    [0.0, 0.5], // PIN_CENTER_LEFT
];

impl PinCorner {
    pub fn from_str(s: Option<&str>) -> Self {
        let Some(raw) = s else {
            return PinCorner::TopLeft;
        };
        let t = raw.trim().to_ascii_lowercase();
        match t.as_str() {
            "pin_topleft" | "0" => PinCorner::TopLeft,
            "pin_topright" | "1" => PinCorner::TopRight,
            "pin_bottomleft" | "2" => PinCorner::BottomLeft,
            "pin_bottomright" | "3" => PinCorner::BottomRight,
            "pin_center_top" | "4" => PinCorner::CenterTop,
            "pin_center_right" | "5" => PinCorner::CenterRight,
            "pin_center_bottom" | "6" => PinCorner::CenterBottom,
            "pin_center_left" | "7" => PinCorner::CenterLeft,
            _ => PinCorner::TopLeft,
        }
    }
}

/// Exact Valve `ComputeWide` (`Panel.cpp:8638-8717`).
pub fn compute_wide(
    wstr: Option<&str>,
    tstr: Option<&str>,
    default_wide: i32,
    parent_wide: i32,
    parent_tall: i32,
    screen_tall: i32,
    proportional: bool,
    computing_other: bool,
) -> i32 {
    let Some(mut s) = wstr.map(str::trim).filter(|s| !s.is_empty()) else {
        return default_wide;
    };
    let mut full = false;
    let mut prop_tall = false;
    let mut prop_parent = false;
    let mut prop_self = false;
    let mut base_wide = default_wide;

    let first = s.as_bytes()[0].to_ascii_lowercase();
    if first == b'f' {
        full = true;
        s = &s[1..];
    } else if first == b'o' {
        s = &s[1..];
        if computing_other {
            return 0;
        }
        prop_tall = true;
        base_wide = compute_tall(
            tstr,
            wstr,
            default_wide,
            parent_wide,
            parent_tall,
            screen_tall,
            proportional,
            true,
        );
        if proportional {
            base_wide = VguiScheme::proportional_normalize(screen_tall, base_wide);
        }
    } else if first == b'p' {
        prop_parent = true;
        s = &s[1..];
    } else if first == b's' {
        prop_self = true;
        s = &s[1..];
    }

    let fl = parse_c_atof(s).unwrap_or(0.0);
    let iv = parse_c_atoi(s).unwrap_or(0);

    if prop_tall {
        let scaled = if proportional {
            VguiScheme::proportional_scale(screen_tall, base_wide)
        } else {
            base_wide
        };
        (scaled as f32 * fl) as i32
    } else if prop_parent {
        // Note: Valve `Panel.cpp:8695-8699` actually does `nParentWide * flWide` when `iv == 0`
        // (since `p0.5` has `atoi("0.5") == 0` -> `wide = (parent_wide - 0) * 0.5`!)
        let sub = VguiScheme::proportional_scale(screen_tall, iv);
        ((parent_wide - sub) as f32 * fl) as i32
    } else if prop_self {
        (default_wide as f32 * fl) as i32
    } else {
        let scaled = if proportional {
            VguiScheme::proportional_scale(screen_tall, iv)
        } else {
            iv
        };
        if full {
            parent_wide - scaled
        } else {
            scaled
        }
    }
}

/// Exact Valve `ComputeTall` (`Panel.cpp:8719-8799`).
pub fn compute_tall(
    tstr: Option<&str>,
    wstr: Option<&str>,
    default_tall: i32,
    parent_wide: i32,
    parent_tall: i32,
    screen_tall: i32,
    proportional: bool,
    computing_other: bool,
) -> i32 {
    let Some(mut s) = tstr.map(str::trim).filter(|s| !s.is_empty()) else {
        return default_tall;
    };
    let mut full = false;
    let mut prop_wide = false;
    let mut prop_parent = false;
    let mut prop_self = false;
    let mut base_tall = default_tall;

    let first = s.as_bytes()[0].to_ascii_lowercase();
    if first == b'f' {
        full = true;
        s = &s[1..];
    } else if first == b'o' {
        s = &s[1..];
        if computing_other {
            return 0;
        }
        prop_wide = true;
        base_tall = compute_wide(
            wstr,
            tstr,
            default_tall,
            parent_wide,
            parent_tall,
            screen_tall,
            proportional,
            true,
        );
        if proportional {
            base_tall = VguiScheme::proportional_normalize(screen_tall, base_tall);
        }
    } else if first == b'p' {
        prop_parent = true;
        s = &s[1..];
    } else if first == b's' {
        prop_self = true;
        s = &s[1..];
    }

    let fl = parse_c_atof(s).unwrap_or(0.0);
    let iv = parse_c_atoi(s).unwrap_or(0);

    if prop_wide {
        let scaled = if proportional {
            VguiScheme::proportional_scale(screen_tall, base_tall)
        } else {
            base_tall
        };
        (scaled as f32 * fl) as i32
    } else if prop_parent {
        let sub = VguiScheme::proportional_scale(screen_tall, iv);
        ((parent_tall - sub) as f32 * fl) as i32
    } else if prop_self {
        (default_tall as f32 * fl) as i32
    } else {
        let scaled = if proportional {
            VguiScheme::proportional_scale(screen_tall, iv)
        } else {
            iv
        };
        if full {
            parent_tall - scaled
        } else {
            scaled
        }
    }
}

#[derive(Clone, Copy)]
enum PosOp {
    Set,
    Add,
    Sub,
}

/// Exact Valve `ComputePos` (`Panel.cpp:8802-8913`), supporting `r`, `c`, `s`, `p` prefixes and
/// chained `+`/`-` expressions (e.g. `cs-0.5`, `rs1-5`, `c-212`, `r55`, `p0.5+10`).
pub fn compute_pos(
    input: Option<&str>,
    default_pos: i32,
    size: i32,
    parent_size: i32,
    screen_tall: i32,
    proportional: bool,
) -> i32 {
    let mut pos = default_pos;
    if let Some(s) = input.map(str::trim).filter(|s| !s.is_empty()) {
        compute_pos_inner(s, &mut pos, size, parent_size, screen_tall, proportional, PosOp::Set);
    }
    pos
}

fn compute_pos_inner(
    mut s: &str,
    pos: &mut i32,
    size: i32,
    parent_size: i32,
    screen_tall: i32,
    proportional: bool,
    op: PosOp,
) {
    if s.is_empty() {
        return;
    }
    let mut right_align = false;
    let mut center_align = false;
    let mut prop_self = false;
    let mut prop_parent = false;

    let b0 = s.as_bytes()[0].to_ascii_lowercase();
    if b0 == b'r' {
        right_align = true;
        s = &s[1..];
    } else if b0 == b'c' {
        center_align = true;
        s = &s[1..];
    }

    if let Some(&b1) = s.as_bytes().first() {
        let b1 = b1.to_ascii_lowercase();
        if b1 == b's' {
            prop_self = true;
            s = &s[1..];
        } else if b1 == b'p' {
            prop_parent = true;
            s = &s[1..];
        }
    }

    let iv = parse_c_atoi(s).unwrap_or(0);
    let fl = parse_c_atof(s).unwrap_or(0.0);

    let delta = if prop_self {
        (size as f32 * fl) as i32
    } else if prop_parent {
        (parent_size as f32 * fl) as i32
    } else if proportional {
        VguiScheme::proportional_scale(screen_tall, iv)
    } else {
        iv
    };

    let new_pos = if right_align {
        parent_size - delta
    } else if center_align {
        (parent_size / 2) + delta
    } else {
        delta
    };

    match op {
        PosOp::Set => *pos = new_pos,
        PosOp::Add => *pos += new_pos,
        PosOp::Sub => *pos -= new_pos,
    }

    // Advance past optional sign and numeric characters to detect chained `+` or `-`
    let bytes = s.as_bytes();
    let mut idx = 0;
    if idx < bytes.len() && (bytes[idx] == b'-' || bytes[idx] == b'+') {
        idx += 1;
    }
    while idx < bytes.len() && (bytes[idx].is_ascii_digit() || bytes[idx] == b'.') {
        idx += 1;
    }
    if idx < bytes.len() {
        match bytes[idx] {
            b'+' => compute_pos_inner(
                &s[idx + 1..],
                pos,
                size,
                parent_size,
                screen_tall,
                proportional,
                PosOp::Add,
            ),
            b'-' => compute_pos_inner(
                &s[idx + 1..],
                pos,
                size,
                parent_size,
                screen_tall,
                proportional,
                PosOp::Sub,
            ),
            _ => {}
        }
    }
}

/// Parsed, concrete VGUI2 control panel node inside a panel tree.
#[derive(Debug, Clone)]
pub struct VPanelNode {
    pub field_name: String,
    pub field_name_lower: String,
    pub control_kind: ControlKind,
    // Raw `.res` layout strings (re-evaluated on viewport resize!)
    pub xpos_str: String,
    pub ypos_str: String,
    pub wide_str: String,
    pub tall_str: String,
    pub proportional: bool,
    pub proportional_to_parent: bool,
    pub zpos: i32,
    pub visible: bool,
    pub enabled: bool,
    pub alpha: u8,
    // Sibling pinning
    pub pin_to_sibling: Option<String>,
    pub pin_my_corner: PinCorner,
    pub pin_their_corner: PinCorner,
    // Styling
    pub paint_background: bool,
    pub paint_background_type: i32, // 0 = filled, 2 = rounded corners, 3 = textured
    pub rounded_corners: u8,
    pub paint_border: bool,
    pub border_name: String,
    pub fgcolor: VguiColor,
    pub fgcolor_explicit: bool,
    pub bgcolor: VguiColor,
    pub bgcolor_explicit: bool,
    pub fill_color: Option<VguiColor>,
    pub draw_color: VguiColor,
    // Label properties
    pub label_text: String,
    pub font_name: String,
    pub text_align: TextAlign,
    pub text_inset_x: i32,
    pub text_inset_y: i32,
    pub all_caps: bool,
    pub wrap: bool,
    pub center_wrap: bool,
    pub auto_wide_to_contents: bool,
    // Image properties
    pub image: String,
    pub icon_name: String,
    pub icon_pixel_rect: Option<[f32; 4]>,
    pub icon_raw_mat: bool,
    pub teambg: [Option<String>; 4], // index 1..=3
    pub scale_image: bool,
    pub src_corner_w: i32,
    pub src_corner_h: i32,
    pub draw_corner_w: i32,
    pub draw_corner_h: i32,
    // Dynamic live state set by TF2 HUD controllers
    pub progress: f32, // 0..1 for ContinuousProgressBar / CTFProgressBar / CTFHealthPanel
    pub progress_dir: i32, // 0=East, 1=West, 2=North, 3=South
    pub radial_bg: VguiColor,
    pub radial_fg: VguiColor,
    pub radial_warn: VguiColor,
    pub radial_warn_pct: f32,
    pub fg_image: String,
    pub bg_image: String,
    pub reverse_progress: bool,
    pub active_team: u8,
    pub bounds_override: Option<[i32; 4]>, // optional direct pixel override `(x, y, w, h)`
    // Solved layout outputs (in viewport pixel coordinates)
    pub rel_x: i32,
    pub rel_y: i32,
    pub abs_x: i32,
    pub abs_y: i32,
    pub wide: i32,
    pub tall: i32,
    pub solved: bool,
    last_self_solve: (i32, i32, i32, i32, i32, i32),
    last_children_solve: (i32, i32, i32, i32, i32, i32),
    last_bounds_override: Option<[i32; 4]>,
    /// Last resolved label text used when `auto_wide_to_contents` is enabled, so unchanged
    /// auto-sized labels keep parent `solve_children` 100% cached across frames!
    last_auto_text: String,
    pub children: Vec<VPanelNode>,
    zpos_order: Vec<usize>,
}

impl VPanelNode {
    pub fn from_kv(kv: &KvNode, scheme: &VguiScheme, default_visible: bool) -> Self {
        let field_name = kv
            .get_str("fieldName")
            .unwrap_or(&kv.key)
            .to_owned();
        let control_kind = kv
            .get_str("ControlName")
            .map(ControlKind::from_str)
            .unwrap_or(ControlKind::Panel);

        let default_paint_bg = match control_kind {
            ControlKind::Label
            | ControlKind::ImagePanel
            | ControlKind::TfImagePanel
            | ControlKind::ScalableImagePanel
            | ControlKind::TfHealthPanel
            | ControlKind::IconPanel
            | ControlKind::BuildingHealthBar
            | ControlKind::EditablePanel => false,
            ControlKind::ContinuousProgressBar => true,
            _ => kv.get_str("bgcolor_override").is_some() || kv.get_str("bgcolor").is_some(),
        };

        let paint_background = kv.get_bool("paintbackground", default_paint_bg);
        let paint_background_type = kv.get_i32("PaintBackgroundType", 0);
        let rounded_corners = kv.get_i32("RoundedCorners", 15).clamp(0, 15) as u8;
        let border_name = kv.get_str("border").unwrap_or("").to_owned();
        let paint_border = kv.get_bool("paintborder", !border_name.is_empty());

        let fg_raw = kv.get_str("fgcolor_override").or_else(|| kv.get_str("fgcolor"));
        let fgcolor_explicit = fg_raw.is_some();
        let fgcolor = fg_raw
            .map(|s| scheme.get_color(s, VguiColor::WHITE))
            .unwrap_or(VguiColor::WHITE);

        let bg_raw = kv.get_str("bgcolor_override").or_else(|| kv.get_str("bgcolor"));
        let bgcolor_explicit = bg_raw.is_some();
        let default_bg = if control_kind == ControlKind::ContinuousProgressBar {
            VguiColor::rgba(0, 0, 0, 140)
        } else {
            VguiColor::TRANSPARENT
        };
        let bgcolor = bg_raw
            .map(|s| scheme.get_color(s, default_bg))
            .unwrap_or(default_bg);

        let fill_color = kv
            .get_str("fillcolor")
            .map(|s| scheme.get_color(s, VguiColor::TRANSPARENT));
        let draw_color = kv
            .get_str("drawColor")
            .or_else(|| kv.get_str("iconColor"))
            .map(|s| scheme.get_color(s, VguiColor::WHITE))
            .unwrap_or(VguiColor::WHITE);

        let alpha = kv.get_i32("alpha", 255).clamp(0, 255) as u8;
        let visible = kv.get_bool("visible", default_visible);
        let enabled = kv.get_bool("enabled", true);

        let pin_to_sibling = kv
            .get_str("pin_to_sibling")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let pin_my_corner = PinCorner::from_str(kv.get_str("pin_corner_to_sibling"));
        let pin_their_corner = PinCorner::from_str(kv.get_str("pin_to_sibling_corner"));

        let radial_fg = kv
            .get_str("color_active")
            .map(|s| scheme.get_color(s, VguiColor::rgba(235, 226, 202, 255)))
            .unwrap_or(VguiColor::rgba(235, 226, 202, 255));
        let radial_bg = kv
            .get_str("color_inactive")
            .map(|s| scheme.get_color(s, VguiColor::rgba(60, 56, 52, 200)))
            .unwrap_or(VguiColor::rgba(60, 56, 52, 200));
        let radial_warn = kv
            .get_str("color_warning")
            .map(|s| scheme.get_color(s, VguiColor::rgba(235, 80, 50, 255)))
            .unwrap_or(VguiColor::rgba(235, 80, 50, 255));
        let radial_warn_pct = kv.get_f32("percent_warning", 0.75);

        // Load nested child controls if this section contains sub-sections with ControlName/fieldName
        let mut children = Vec::new();
        for sub in kv.children() {
            if sub.is_section()
                && !sub.key.to_ascii_lowercase().starts_with("if_")
                && (sub.get_str("ControlName").is_some() || sub.get_str("fieldName").is_some())
            {
                children.push(VPanelNode::from_kv(sub, scheme, true));
            }
        }

        let zpos_order = if children.is_empty() {
            Vec::new()
        } else {
            let zvals: Vec<i32> = children.iter().map(|c| c.zpos).collect();
            compute_vgui_zpos_order(&zvals)
        };
        let field_name_lower = field_name.to_ascii_lowercase();

        Self {
            field_name,
            field_name_lower,
            control_kind,
            xpos_str: kv.get_str("xpos").unwrap_or("0").to_owned(),
            ypos_str: kv.get_str("ypos").unwrap_or("0").to_owned(),
            wide_str: kv.get_str("wide").unwrap_or("0").to_owned(),
            tall_str: kv.get_str("tall").unwrap_or("0").to_owned(),
            proportional: true,
            proportional_to_parent: kv.get_bool("proportionalToParent", false),
            zpos: kv.get_i32("zpos", 0),
            visible,
            enabled,
            alpha,
            pin_to_sibling,
            pin_my_corner,
            pin_their_corner,
            paint_background,
            paint_background_type,
            rounded_corners,
            paint_border,
            border_name,
            fgcolor,
            fgcolor_explicit,
            bgcolor,
            bgcolor_explicit,
            fill_color,
            draw_color,
            label_text: kv.get_str("labelText").unwrap_or("").to_owned(),
            font_name: kv.get_str("font").unwrap_or("Default").to_owned(),
            text_align: TextAlign::from_str(kv.get_str("textAlignment").unwrap_or("west")),
            text_inset_x: kv.get_i32("textinsetx", 0),
            text_inset_y: kv.get_i32("textinsety", 0),
            all_caps: kv.get_bool("allcaps", false),
            wrap: kv.get_bool("wrap", false),
            center_wrap: kv.get_bool("centerwrap", false),
            auto_wide_to_contents: kv.get_bool("auto_wide_tocontents", false),
            image: kv.get_str("image").unwrap_or("").to_owned(),
            icon_name: kv.get_str("icon").unwrap_or("").to_owned(),
            icon_pixel_rect: None,
            icon_raw_mat: false,
            teambg: [
                None,
                kv.get_str("teambg_1").map(str::to_owned),
                kv.get_str("teambg_2").map(str::to_owned),
                kv.get_str("teambg_3").map(str::to_owned),
            ],
            scale_image: kv.get_bool("scaleImage", false),
            src_corner_w: kv.get_i32("src_corner_width", 0),
            src_corner_h: kv.get_i32("src_corner_height", 0),
            draw_corner_w: kv.get_i32("draw_corner_width", 0),
            draw_corner_h: kv.get_i32("draw_corner_height", 0),
            progress: 1.0,
            progress_dir: kv.get_i32("direction", 0),
            radial_bg,
            radial_fg,
            radial_warn,
            radial_warn_pct,
            fg_image: kv.get_str("fg_image").unwrap_or("").to_owned(),
            bg_image: kv.get_str("bg_image").unwrap_or("").to_owned(),
            reverse_progress: false,
            active_team: 0,
            bounds_override: None,
            rel_x: 0,
            rel_y: 0,
            abs_x: 0,
            abs_y: 0,
            wide: 0,
            tall: 0,
            solved: false,
            last_self_solve: (i32::MIN, i32::MIN, -1, -1, -1, -1),
            last_children_solve: (i32::MIN, i32::MIN, -1, -1, -1, -1),
            last_bounds_override: None,
            last_auto_text: String::new(),
            children,
            zpos_order,
        }
    }

    #[inline]
    pub fn rebuild_zpos_order(&mut self) {
        if self.children.is_empty() {
            self.zpos_order.clear();
        } else {
            let mut zvals = [0i32; 64];
            if self.children.len() <= zvals.len() {
                for (i, c) in self.children.iter().enumerate() {
                    zvals[i] = c.zpos;
                }
                self.zpos_order = compute_vgui_zpos_order(&zvals[..self.children.len()]);
            } else {
                let zv: Vec<i32> = self.children.iter().map(|c| c.zpos).collect();
                self.zpos_order = compute_vgui_zpos_order(&zv);
            }
        }
    }

    /// Populate children from a TF2 `.res` file (where the root file contains an optional self
    /// section matching `self.field_name` plus sibling child control sections).
    pub fn load_res_children(&mut self, res_root: &KvNode, scheme: &VguiScheme) {
        for sub in res_root.children() {
            if !sub.is_section() {
                continue;
            }
            if sub.key.to_ascii_lowercase().starts_with("if_") {
                continue;
            }
            let sub_fname = sub.get_str("fieldName").unwrap_or(&sub.key);
            if sub_fname.eq_ignore_ascii_case(&self.field_name) {
                // Apply container self-overrides from the `.res` file (e.g., `HudPlayerHealth` inside
                // `HudPlayerHealth.res` sets its own `xpos`/`ypos`/`wide`/`tall`!).
                self.apply_kv_overrides(sub, scheme);
                // Also load any nested children inside the self section
                for nested in sub.children() {
                    if nested.is_section()
                        && !nested.key.to_ascii_lowercase().starts_with("if_")
                        && (nested.get_str("ControlName").is_some()
                            || nested.get_str("fieldName").is_some())
                    {
                        self.upsert_child(VPanelNode::from_kv(nested, scheme, true));
                    }
                }
            } else {
                self.upsert_child(VPanelNode::from_kv(sub, scheme, true));
            }
        }
    }

    pub fn apply_kv_overrides(&mut self, kv: &KvNode, scheme: &VguiScheme) {
        if let Some(v) = kv.get_str("xpos") {
            self.xpos_str = v.to_owned();
        }
        if let Some(v) = kv.get_str("ypos") {
            self.ypos_str = v.to_owned();
        }
        if let Some(v) = kv.get_str("wide") {
            self.wide_str = v.to_owned();
        }
        if let Some(v) = kv.get_str("tall") {
            self.tall_str = v.to_owned();
        }
        if kv.find("zpos").is_some() {
            self.zpos = kv.get_i32("zpos", self.zpos);
        }
        if kv.find("visible").is_some() {
            self.visible = kv.get_bool("visible", self.visible);
        }
        if kv.find("enabled").is_some() {
            self.enabled = kv.get_bool("enabled", self.enabled);
        }
        if kv.find("alpha").is_some() {
            self.alpha = kv.get_i32("alpha", self.alpha as i32).clamp(0, 255) as u8;
        }
        if kv.find("proportionalToParent").is_some() {
            self.proportional_to_parent = kv.get_bool("proportionalToParent", false);
        }
        if let Some(s) = kv.get_str("pin_to_sibling") {
            self.pin_to_sibling = if s.trim().is_empty() {
                None
            } else {
                Some(s.trim().to_owned())
            };
        }
        if kv.find("pin_corner_to_sibling").is_some() {
            self.pin_my_corner = PinCorner::from_str(kv.get_str("pin_corner_to_sibling"));
        }
        if kv.find("pin_to_sibling_corner").is_some() {
            self.pin_their_corner = PinCorner::from_str(kv.get_str("pin_to_sibling_corner"));
        }
        if let Some(c) = kv.get_str("fgcolor_override").or_else(|| kv.get_str("fgcolor")) {
            self.fgcolor = scheme.get_color(c, self.fgcolor);
            self.fgcolor_explicit = true;
        }
        if let Some(c) = kv.get_str("bgcolor_override").or_else(|| kv.get_str("bgcolor")) {
            self.bgcolor = scheme.get_color(c, self.bgcolor);
            self.bgcolor_explicit = true;
        }
        if kv.find("paintbackground").is_some() {
            self.paint_background = kv.get_bool("paintbackground", self.paint_background);
        }
        if kv.find("PaintBackgroundType").is_some() {
            self.paint_background_type = kv.get_i32("PaintBackgroundType", self.paint_background_type);
        }
        if let Some(b) = kv.get_str("border") {
            self.border_name = b.to_owned();
            if kv.find("paintborder").is_none() {
                self.paint_border = !b.is_empty();
            }
        }
        if kv.find("paintborder").is_some() {
            self.paint_border = kv.get_bool("paintborder", self.paint_border);
        }
    }

    pub fn upsert_child(&mut self, child: VPanelNode) {
        if let Some(existing) = self
            .children
            .iter_mut()
            .find(|c| c.field_name.eq_ignore_ascii_case(&child.field_name))
        {
            *existing = child;
        } else {
            self.children.push(child);
        }
        self.rebuild_zpos_order();
    }

    pub fn find_child(&self, name: &str) -> Option<&VPanelNode> {
        self.children
            .iter()
            .find(|c| c.field_name.eq_ignore_ascii_case(name))
    }

    pub fn find_child_mut(&mut self, name: &str) -> Option<&mut VPanelNode> {
        self.children
            .iter_mut()
            .find(|c| c.field_name.eq_ignore_ascii_case(name))
    }

    pub fn find_descendant_mut(&mut self, name: &str) -> Option<&mut VPanelNode> {
        if self.field_name.eq_ignore_ascii_case(name) {
            return Some(self);
        }
        for c in &mut self.children {
            if let Some(found) = c.find_descendant_mut(name) {
                return Some(found);
            }
        }
        None
    }

    /// Solve layout for `self` and all children (including recursive `pin_to_sibling` resolution
    /// matching `VPanel::Solve()` in `VPanel.cpp:170-235`).
    #[inline]
    fn auto_wide_unchanged(
        &self,
        localize: &LocalizeTable,
        vars: &HashMap<String, String>,
    ) -> bool {
        if !self.auto_wide_to_contents || self.control_kind != ControlKind::Label {
            return true;
        }
        localize.resolve_text(&self.label_text, vars).as_ref() == self.last_auto_text.as_str()
    }

    pub fn solve_tree(
        &mut self,
        parent_abs_x: i32,
        parent_abs_y: i32,
        parent_w: i32,
        parent_h: i32,
        screen_w: i32,
        screen_h: i32,
        scheme: &VguiScheme,
        surface: &mut VguiSurface,
        localize: &LocalizeTable,
        vars: &HashMap<String, String>,
    ) {
        let self_key = (parent_abs_x, parent_abs_y, parent_w, parent_h, screen_w, screen_h);
        if !(self.solved
            && self.bounds_override == self.last_bounds_override
            && self.last_self_solve == self_key
            && self.auto_wide_unchanged(localize, vars))
        {
            let (align_w, align_h) = if self.proportional_to_parent {
                (parent_w, parent_h)
            } else {
                (screen_w, screen_h)
            };

            if let Some([ox, oy, ow, oh]) = self.bounds_override {
                self.rel_x = ox;
                self.rel_y = oy;
                self.wide = ow;
                self.tall = oh;
            } else {
                self.wide = compute_wide(
                    Some(&self.wide_str),
                    Some(&self.tall_str),
                    self.wide,
                    align_w,
                    align_h,
                    screen_h,
                    self.proportional,
                    false,
                );
                self.tall = compute_tall(
                    Some(&self.tall_str),
                    Some(&self.wide_str),
                    self.tall,
                    align_w,
                    align_h,
                    screen_h,
                    self.proportional,
                    false,
                );
                if self.auto_wide_to_contents && self.control_kind == ControlKind::Label {
                    let resolved_cow = localize.resolve_text(&self.label_text, vars);
                    self.last_auto_text.clear();
                    self.last_auto_text.push_str(resolved_cow.as_ref());
                    let upper_owned;
                    let resolved: &str = if self.all_caps {
                        upper_owned = resolved_cow.to_uppercase();
                        &upper_owned
                    } else {
                        resolved_cow.as_ref()
                    };
                    let fspec = scheme.resolve_font(&self.font_name, screen_h, true);
                    let (tw, _) = surface.fonts.measure_text(&fspec, resolved);
                    let inset = VguiScheme::proportional_scale(screen_h, self.text_inset_x);
                    self.wide = tw.ceil() as i32 + inset * 2;
                }
                self.rel_x = compute_pos(
                    Some(&self.xpos_str),
                    0,
                    self.wide,
                    align_w,
                    screen_h,
                    self.proportional,
                );
                self.rel_y = compute_pos(
                    Some(&self.ypos_str),
                    0,
                    self.tall,
                    align_h,
                    screen_h,
                    self.proportional,
                );
            }

            self.abs_x = parent_abs_x + self.rel_x;
            self.abs_y = parent_abs_y + self.rel_y;
            self.solved = true;
            self.last_self_solve = self_key;
            self.last_bounds_override = self.bounds_override;
        }

        self.solve_children(screen_w, screen_h, scheme, surface, localize, vars);
    }

    fn solve_children(
        &mut self,
        screen_w: i32,
        screen_h: i32,
        scheme: &VguiScheme,
        surface: &mut VguiSurface,
        localize: &LocalizeTable,
        vars: &HashMap<String, String>,
    ) {
        let p_abs_x = self.abs_x;
        let p_abs_y = self.abs_y;
        let p_w = self.wide;
        let p_h = self.tall;
        let n = self.children.len();
        if n == 0 {
            return;
        }

        let children_key = (p_abs_x, p_abs_y, p_w, p_h, screen_w, screen_h);
        let children_cached = self.last_children_solve == children_key
            && self.zpos_order.len() == n
            && self.children.iter().all(|c| {
                c.solved
                    && c.bounds_override == c.last_bounds_override
                    && c.auto_wide_unchanged(localize, vars)
            });

        if !children_cached {
            // Phase 1: compute every child's unpinned `(rel_x, rel_y, wide, tall)`.
            for child in &mut self.children {
                child.solved = false;
                let (align_w, align_h) = if child.proportional_to_parent {
                    (p_w, p_h)
                } else {
                    (screen_w, screen_h)
                };
                if let Some([ox, oy, ow, oh]) = child.bounds_override {
                    child.rel_x = ox;
                    child.rel_y = oy;
                    child.wide = ow;
                    child.tall = oh;
                } else {
                    child.wide = compute_wide(
                        Some(&child.wide_str),
                        Some(&child.tall_str),
                        child.wide,
                        align_w,
                        align_h,
                        screen_h,
                        child.proportional,
                        false,
                    );
                    child.tall = compute_tall(
                        Some(&child.tall_str),
                        Some(&child.wide_str),
                        child.tall,
                        align_w,
                        align_h,
                        screen_h,
                        child.proportional,
                        false,
                    );
                    if child.auto_wide_to_contents && child.control_kind == ControlKind::Label {
                        let resolved_cow = localize.resolve_text(&child.label_text, vars);
                        child.last_auto_text.clear();
                        child.last_auto_text.push_str(resolved_cow.as_ref());
                        let upper_owned;
                        let resolved: &str = if child.all_caps {
                            upper_owned = resolved_cow.to_uppercase();
                            &upper_owned
                        } else {
                            resolved_cow.as_ref()
                        };
                        let fspec = scheme.resolve_font(&child.font_name, screen_h, true);
                        let (tw, _) = surface.fonts.measure_text(&fspec, resolved);
                        let inset = VguiScheme::proportional_scale(screen_h, child.text_inset_x);
                        child.wide = tw.ceil() as i32 + inset * 2;
                    }
                    child.rel_x = compute_pos(
                        Some(&child.xpos_str),
                        0,
                        child.wide,
                        align_w,
                        screen_h,
                        child.proportional,
                    );
                    child.rel_y = compute_pos(
                        Some(&child.ypos_str),
                        0,
                        child.tall,
                        align_h,
                        screen_h,
                        child.proportional,
                    );
                }
                child.last_bounds_override = child.bounds_override;
            }

            // Phase 2: resolve sibling pinning (`pin_to_sibling`) with cycle guard (`VPanel.cpp:190-225`).
            if n <= 64 {
                let mut visiting = [false; 64];
                for i in 0..n {
                    solve_child_pin(&mut self.children, i, p_abs_x, p_abs_y, &mut visiting[..n]);
                }
            } else {
                let mut visiting = vec![false; n];
                for i in 0..n {
                    solve_child_pin(&mut self.children, i, p_abs_x, p_abs_y, &mut visiting);
                }
            }
            if self.zpos_order.len() != n {
                self.rebuild_zpos_order();
            }
            self.last_children_solve = children_key;
        }

        // Phase 3: recurse into grandchildren!
        for child in &mut self.children {
            if !child.children.is_empty() {
                child.solve_children(screen_w, screen_h, scheme, surface, localize, vars);
            }
        }
    }

    /// Paint `self` and all visible children sorted by `zpos` (with nested clip rect).
    #[allow(clippy::too_many_arguments)]
    pub fn paint_tree(
        &self,
        fs: &VguiFs,
        scheme: &VguiScheme,
        localize: &LocalizeTable,
        vars: &HashMap<String, String>,
        anim_overrides: &HashMap<String, PanelAnimOverride>,
        surface: &mut VguiSurface,
        parent_alpha: u8,
        clip_to_self: bool,
    ) {
        let ov = if anim_overrides.is_empty() {
            None
        } else {
            anim_overrides.get(&self.field_name_lower)
        };
        let visible = ov.and_then(|o| o.visible).unwrap_or(self.visible);
        if !visible {
            return;
        }
        let local_alpha = ov.and_then(|o| o.alpha).unwrap_or(self.alpha);
        let eff_alpha = ((local_alpha as u16 * parent_alpha as u16 + 127) / 255) as u8;
        if eff_alpha == 0 || self.wide <= 0 || self.tall <= 0 {
            return;
        }

        let (_, screen_h) = surface.viewport_size();
        let do_clip = clip_to_self && self.control_kind != ControlKind::Label;
        if do_clip {
            surface.push_clip(self.abs_x, self.abs_y, self.wide, self.tall);
        }

        let fg = ov
            .and_then(|o| o.fgcolor)
            .unwrap_or(self.fgcolor)
            .scale_alpha(eff_alpha);
        let bg = ov
            .and_then(|o| o.bgcolor)
            .unwrap_or(self.bgcolor)
            .scale_alpha(eff_alpha);
        let border = if self.paint_border && !self.border_name.is_empty() {
            scheme.get_border(&self.border_name)
        } else {
            None
        };

        // 1. Border (paintfirst = true, e.g. ScalableImageBorder!)
        if let Some(b) = border {
            if b.paint_first() {
                surface.draw_border(
                    fs,
                    b,
                    self.abs_x,
                    self.abs_y,
                    self.wide,
                    self.tall,
                    screen_h,
                    eff_alpha,
                );
            }
        }

        // 2. Panel background fill (or `fillcolor` on `ImagePanel`!)
        if self.paint_background && bg.a > 0 {
            if self.paint_background_type == 2 {
                let rad = VguiScheme::proportional_scale(screen_h, 4).max(2) as f32;
                surface.draw_rounded_rect(
                    self.abs_x as f32,
                    self.abs_y as f32,
                    self.wide as f32,
                    self.tall as f32,
                    rad,
                    self.rounded_corners,
                    bg,
                );
            } else {
                surface.draw_filled_rect(
                    self.abs_x as f32,
                    self.abs_y as f32,
                    self.wide as f32,
                    self.tall as f32,
                    bg,
                );
            }
        }

        // 3. Control-specific foreground paint
        match self.control_kind {
            ControlKind::ImagePanel
            | ControlKind::TfImagePanel
            | ControlKind::ScalableImagePanel
            | ControlKind::IconPanel => {
                if let Some(fc) = self.fill_color {
                    let c = fc.scale_alpha(eff_alpha);
                    if c.a > 0 {
                        surface.draw_filled_rect(
                            self.abs_x as f32,
                            self.abs_y as f32,
                            self.wide as f32,
                            self.tall as f32,
                            c,
                        );
                    }
                }
                let img_name = self
                    .teambg
                    .get(self.active_team as usize)
                    .and_then(|o| o.as_deref())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&self.image);
                if !img_name.is_empty() {
                    let prepend_vgui = !self.icon_raw_mat;
                    if let Some(meta) = surface.load_vgui_texture(fs, img_name, prepend_vgui) {
                        let tint = self.draw_color.scale_alpha(eff_alpha);
                        let is_9slice = self.src_corner_w > 0
                            && self.src_corner_h > 0
                            && self.draw_corner_w > 0
                            && self.draw_corner_h > 0;
                        if is_9slice {
                            let dcw =
                                VguiScheme::proportional_scale(screen_h, self.draw_corner_w) as f32;
                            let dch =
                                VguiScheme::proportional_scale(screen_h, self.draw_corner_h) as f32;
                            surface.draw_9slice(
                                self.abs_x as f32,
                                self.abs_y as f32,
                                self.wide as f32,
                                self.tall as f32,
                                meta,
                                self.src_corner_w,
                                self.src_corner_h,
                                dcw,
                                dch,
                                tint,
                            );
                        } else {
                            let (dw, dh) = if self.scale_image
                                || self.control_kind == ControlKind::ScalableImagePanel
                                || self.control_kind == ControlKind::TfImagePanel
                                || self.control_kind == ControlKind::IconPanel
                            {
                                (self.wide as f32, self.tall as f32)
                            } else {
                                (meta.width as f32, meta.height as f32)
                            };
                            let uv = if let Some([px, py, pw, ph]) = self.icon_pixel_rect {
                                let aw = meta.width.max(1) as f32;
                                let ah = meta.height.max(1) as f32;
                                [px / aw, py / ah, (px + pw) / aw, (py + ph) / ah]
                            } else {
                                [0.0, 0.0, 1.0, 1.0]
                            };
                            let blend = if meta.multiply {
                                VguiBlendMode::Multiply
                            } else if meta.additive {
                                VguiBlendMode::Additive
                            } else {
                                VguiBlendMode::Alpha
                            };
                            surface.draw_textured_rect(
                                self.abs_x as f32,
                                self.abs_y as f32,
                                dw,
                                dh,
                                uv,
                                meta.tex_id,
                                tint,
                                blend,
                            );
                        }
                    }
                }
            }
            ControlKind::BuildingHealthBar => {
                // Exact Valve `CBuildingHealthBar` (`tf_hud_building_status.cpp:136-139`):
                // vertical bottom-up segmented bar, gap=YRES(1), seg=YRES(3), red below 50%.
                let bg_c = VguiColor::rgba(35, 32, 30, 175).scale_alpha(eff_alpha);
                surface.draw_filled_rect(
                    self.abs_x as f32,
                    self.abs_y as f32,
                    self.wide as f32,
                    self.tall as f32,
                    bg_c,
                );
                let frac = self.progress.clamp(0.0, 1.0);
                let gap = VguiScheme::proportional_scale(screen_h, 1).max(1);
                let seg_h = VguiScheme::proportional_scale(screen_h, 3).max(2);
                let step = seg_h + gap;
                let total_segs = ((self.tall + gap) / step).max(1);
                let filled_segs = (total_segs as f32 * frac).ceil() as i32;
                let bar_c = if frac < 0.5 {
                    VguiColor::rgba(255, 40, 40, 255)
                } else {
                    VguiColor::rgba(235, 226, 202, 255)
                }
                .scale_alpha(eff_alpha);
                for s in 0..filled_segs.min(total_segs) {
                    let sy = self.abs_y + self.tall - (s + 1) * seg_h - s * gap;
                    if sy >= self.abs_y {
                        surface.draw_filled_rect(
                            self.abs_x as f32,
                            sy as f32,
                            self.wide as f32,
                            seg_h as f32,
                            bar_c,
                        );
                    }
                }
            }
            ControlKind::TfHealthPanel => {
                // Exact Valve `CTFHealthPanel::Paint` (`tf_hud_playerstatus.cpp:604-650`):
                // Draws `hud/health_color` clipped bottom-to-top by `m_flHealth` (or `hud/health_dead` if <= 0)!
                if self.progress <= 0.0 {
                    if let Some(meta) = surface.load_vgui_texture(fs, "hud/health_dead", false) {
                        surface.draw_textured_rect(
                            self.abs_x as f32,
                            self.abs_y as f32,
                            self.wide as f32,
                            self.tall as f32,
                            [0.0, 0.0, 1.0, 1.0],
                            meta.tex_id,
                            VguiColor::WHITE.scale_alpha(eff_alpha),
                            VguiBlendMode::Alpha,
                        );
                    }
                } else if let Some(meta) = surface.load_vgui_texture(fs, "hud/health_color", false)
                {
                    let frac = self.progress.clamp(0.0, 1.0);
                    let dy = self.tall as f32 * (1.0 - frac);
                    let fh = self.tall as f32 - dy;
                    let v0 = 1.0 - frac;
                    surface.draw_textured_rect(
                        self.abs_x as f32,
                        self.abs_y as f32 + dy,
                        self.wide as f32,
                        fh,
                        [0.0, v0, 1.0, 1.0],
                        meta.tex_id,
                        fg,
                        VguiBlendMode::Alpha,
                    );
                }
            }
            ControlKind::ContinuousProgressBar => {
                let frac = self.progress.clamp(0.0, 1.0);
                if frac > 0.0 && fg.a > 0 {
                    let (fx, fy, fw, fh) = match self.progress_dir {
                        1 => {
                            // West
                            let fw = self.wide as f32 * frac;
                            (self.abs_x as f32 + (self.wide as f32 - fw), self.abs_y as f32, fw, self.tall as f32)
                        }
                        2 => {
                            // North
                            let fh = self.tall as f32 * frac;
                            (self.abs_x as f32, self.abs_y as f32 + (self.tall as f32 - fh), self.wide as f32, fh)
                        }
                        3 => {
                            // South
                            (self.abs_x as f32, self.abs_y as f32, self.wide as f32, self.tall as f32 * frac)
                        }
                        _ => {
                            // East (default!)
                            (self.abs_x as f32, self.abs_y as f32, self.wide as f32 * frac, self.tall as f32)
                        }
                    };
                    surface.draw_filled_rect(fx, fy, fw, fh, fg);
                }
            }
            ControlKind::TfProgressBar => {
                if !self.fg_image.is_empty() || !self.bg_image.is_empty() {
                    let fg_name = if !self.fg_image.is_empty() {
                        &self.fg_image
                    } else {
                        &self.bg_image
                    };
                    let bg_name = if !self.bg_image.is_empty() {
                        &self.bg_image
                    } else {
                        &self.fg_image
                    };
                    if let (Some(bg_m), Some(fg_m)) = (
                        surface.load_vgui_texture(fs, bg_name, true),
                        surface.load_vgui_texture(fs, fg_name, true),
                    ) {
                        surface.draw_circular_textured_pie(
                            self.abs_x as f32,
                            self.abs_y as f32,
                            self.wide as f32,
                            self.tall as f32,
                            self.progress,
                            bg_m.tex_id,
                            fg_m.tex_id,
                            VguiColor::WHITE.scale_alpha(eff_alpha),
                            self.reverse_progress,
                        );
                    }
                } else {
                    let active_col = if self.progress >= self.radial_warn_pct {
                        self.radial_warn
                    } else {
                        self.radial_fg
                    };
                    surface.draw_radial_pie(
                        self.abs_x as f32,
                        self.abs_y as f32,
                        self.wide as f32,
                        self.tall as f32,
                        self.progress,
                        self.radial_bg.scale_alpha(eff_alpha),
                        active_col.scale_alpha(eff_alpha),
                    );
                }
            }
            ControlKind::Label | ControlKind::Button => {
                if !self.label_text.is_empty() && fg.a > 0 {
                    let text_cow = localize.resolve_text(&self.label_text, vars);
                    let upper_owned;
                    let text: &str = if self.all_caps {
                        upper_owned = text_cow.to_uppercase();
                        &upper_owned
                    } else {
                        text_cow.as_ref()
                    };
                    if !text.is_empty() {
                        let font_key = ov
                            .and_then(|o| o.font.as_deref())
                            .unwrap_or(&self.font_name);
                        let fspec = scheme.resolve_font(font_key, screen_h, true);
                        let ix = VguiScheme::proportional_scale(screen_h, self.text_inset_x) as f32;
                        let iy = VguiScheme::proportional_scale(screen_h, self.text_inset_y) as f32;
                        let line_h = fspec.tall_px.max(6) as f32;
                        let horiz_center = self.center_wrap
                            || matches!(
                                self.text_align,
                                TextAlign::North | TextAlign::Center | TextAlign::South
                            );
                        let horiz_right = !self.center_wrap
                            && matches!(
                                self.text_align,
                                TextAlign::NorthEast | TextAlign::East | TextAlign::SouthEast
                            );

                        if !self.wrap && !self.center_wrap && !text.contains('\n') {
                            // Zero-allocation single-line fast path (~99% of TF2 HUD labels!)
                            let line = text.trim_end_matches('\r');
                            if !line.is_empty() {
                                let start_y = match self.text_align {
                                    TextAlign::NorthWest | TextAlign::North | TextAlign::NorthEast => {
                                        self.abs_y as f32 + iy
                                    }
                                    TextAlign::West | TextAlign::Center | TextAlign::East => {
                                        self.abs_y as f32 + (self.tall as f32 - line_h) * 0.5 + iy
                                    }
                                    TextAlign::SouthWest | TextAlign::South | TextAlign::SouthEast => {
                                        self.abs_y as f32 + self.tall as f32 - line_h - iy
                                    }
                                };
                                let tx = if horiz_center {
                                    let (lw, _) = surface.fonts.measure_text(&fspec, line);
                                    self.abs_x as f32 + (self.wide as f32 - lw) * 0.5 + ix
                                } else if horiz_right {
                                    let (lw, _) = surface.fonts.measure_text(&fspec, line);
                                    self.abs_x as f32 + self.wide as f32 - lw - ix
                                } else {
                                    self.abs_x as f32 + ix
                                };
                                surface.draw_text(&fspec, tx, start_y, line, fg);
                            }
                        } else {
                            let max_w = (self.wide as f32 - ix * 2.0).max(8.0);
                            let mut lines: Vec<String> = Vec::new();
                            for raw_line in text.split('\n') {
                                let clean = raw_line.trim_end_matches('\r');
                                if self.wrap || self.center_wrap {
                                    let mut cur = String::new();
                                    for word in clean.split_whitespace() {
                                        let cand = if cur.is_empty() {
                                            word.to_owned()
                                        } else {
                                            format!("{cur} {word}")
                                        };
                                        let (cw, _) = surface.fonts.measure_text(&fspec, &cand);
                                        if !cur.is_empty() && cw > max_w {
                                            lines.push(cur);
                                            cur = word.to_owned();
                                        } else {
                                            cur = cand;
                                        }
                                    }
                                    lines.push(cur);
                                } else {
                                    lines.push(clean.to_owned());
                                }
                            }
                            let total_h = line_h * lines.len().max(1) as f32;
                            let start_y = match self.text_align {
                                TextAlign::NorthWest | TextAlign::North | TextAlign::NorthEast => {
                                    self.abs_y as f32 + iy
                                }
                                TextAlign::West | TextAlign::Center | TextAlign::East => {
                                    self.abs_y as f32 + (self.tall as f32 - total_h) * 0.5 + iy
                                }
                                TextAlign::SouthWest | TextAlign::South | TextAlign::SouthEast => {
                                    self.abs_y as f32 + self.tall as f32 - total_h - iy
                                }
                            };
                            for (li, line) in lines.iter().enumerate() {
                                if line.is_empty() {
                                    continue;
                                }
                                let tx = if horiz_center {
                                    let (lw, _) = surface.fonts.measure_text(&fspec, line);
                                    self.abs_x as f32 + (self.wide as f32 - lw) * 0.5 + ix
                                } else if horiz_right {
                                    let (lw, _) = surface.fonts.measure_text(&fspec, line);
                                    self.abs_x as f32 + self.wide as f32 - lw - ix
                                } else {
                                    self.abs_x as f32 + ix
                                };
                                let ty = start_y + li as f32 * line_h;
                                surface.draw_text(&fspec, tx, ty, line, fg);
                            }
                        }
                    }
                }
            }
            ControlKind::ModelPanel => {
                if self.field_name.eq_ignore_ascii_case("classmodelpanel")
                    && self.wide > 0
                    && self.tall > 0
                {
                    surface.draw_textured_rect(
                        self.abs_x as f32,
                        self.abs_y as f32,
                        self.wide as f32,
                        self.tall as f32,
                        [0.0, 0.0, 1.0, 1.0],
                        crate::vgui2::surface::VGUI_TEX_CLASS_PORTRAIT,
                        VguiColor::rgba(255, 255, 255, eff_alpha),
                        VguiBlendMode::Alpha,
                    );
                }
            }
            ControlKind::Panel | ControlKind::EditablePanel => {}
        }

        // 4. Paint children in Valve's exact `VPanel::SetZPos()` order (`VPanel.cpp:540-585`),
        //    reusing precomputed `zpos_order` (zero per-frame allocations or O(N^2) sorts!).
        if !self.children.is_empty() {
            if self.zpos_order.len() == self.children.len() {
                for &idx in &self.zpos_order {
                    self.children[idx].paint_tree(
                        fs,
                        scheme,
                        localize,
                        vars,
                        anim_overrides,
                        surface,
                        eff_alpha,
                        true,
                    );
                }
            } else {
                let zvals: Vec<i32> = self.children.iter().map(|c| c.zpos).collect();
                let order = compute_vgui_zpos_order(&zvals);
                for idx in order {
                    self.children[idx].paint_tree(
                        fs,
                        scheme,
                        localize,
                        vars,
                        anim_overrides,
                        surface,
                        eff_alpha,
                        true,
                    );
                }
            }
        }

        // 5. Border (paintfirst = false, e.g. classic line Borders)
        if let Some(b) = border {
            if !b.paint_first() {
                surface.draw_border(
                    fs,
                    b,
                    self.abs_x,
                    self.abs_y,
                    self.wide,
                    self.tall,
                    screen_h,
                    eff_alpha,
                );
            }
        }

        if do_clip {
            surface.pop_clip();
        }
    }
}

/// Exact recursive `VPanel::Solve()` sibling-pinning solver (`tf2_src/vgui2/src/VPanel.cpp:190-225`).
fn solve_child_pin(
    siblings: &mut [VPanelNode],
    idx: usize,
    parent_abs_x: i32,
    parent_abs_y: i32,
    visiting: &mut [bool],
) {
    if siblings[idx].solved || visiting[idx] {
        return;
    }
    visiting[idx] = true;

    let mut base_x = siblings[idx].rel_x;
    let mut base_y = siblings[idx].rel_y;
    let my_w = siblings[idx].wide;
    let my_h = siblings[idx].tall;

    if let Some(target_name) = siblings[idx].pin_to_sibling.clone() {
        if let Some(sib_idx) = siblings
            .iter()
            .position(|s| s.field_name.eq_ignore_ascii_case(&target_name))
        {
            if sib_idx != idx {
                solve_child_pin(siblings, sib_idx, parent_abs_x, parent_abs_y, visiting);
                let sib_rel_x = siblings[sib_idx].abs_x - parent_abs_x;
                let sib_rel_y = siblings[sib_idx].abs_y - parent_abs_y;
                let sib_w = siblings[sib_idx].wide;
                let sib_h = siblings[sib_idx].tall;

                let their_c = siblings[idx].pin_their_corner;
                let my_c = siblings[idx].pin_my_corner;

                // Exact `iSign` sign flip from `VPanel.cpp:206-214`!
                let sign_x = match their_c {
                    PinCorner::CenterLeft | PinCorner::TopLeft | PinCorner::BottomLeft => -1,
                    _ => 1,
                };
                let sign_y = match their_c {
                    PinCorner::CenterTop | PinCorner::TopLeft | PinCorner::TopRight => -1,
                    _ => 1,
                };

                let td = PIN_DELTAS[their_c as usize];
                let md = PIN_DELTAS[my_c as usize];

                base_x = sib_rel_x
                    + (sib_w as f32 * td[0]) as i32
                    - (my_w as f32 * md[0]) as i32
                    + base_x * sign_x;
                base_y = sib_rel_y
                    + (sib_h as f32 * td[1]) as i32
                    - (my_h as f32 * md[1]) as i32
                    + base_y * sign_y;
            }
        }
    }

    siblings[idx].abs_x = (parent_abs_x + base_x).clamp(-32767, 32767);
    siblings[idx].abs_y = (parent_abs_y + base_y).clamp(-32767, 32767);
    siblings[idx].solved = true;
    visiting[idx] = false;
}

/// Replicate Valve's exact `VPanel::SetZPos()` insertion order (`VPanel.cpp:540-585`):
/// All children start in `.res` order with `zpos = 0`, then each child has `SetZPos(z)` called
/// in `.res` order, bubbling left while `prev.z > z` or right while `next.z < z`.
/// Critically, for positive `zpos` siblings sharing the same `zpos` (e.g. `AmmoInClip` and
/// `AmmoInClipShadow` both at `zpos 5`), the later shadow stops BEFORE the earlier foreground
/// label and paints BEHIND it — matching live TF2 pixel-for-pixel!
pub fn compute_vgui_zpos_order(target_z: &[i32]) -> Vec<usize> {
    let n = target_z.len();
    let mut list: Vec<(usize, i32)> = (0..n).map(|i| (i, 0)).collect();
    for orig_idx in 0..n {
        let z = target_z[orig_idx];
        let Some(mut pos) = list.iter().position(|&(idx, _)| idx == orig_idx) else {
            continue;
        };
        list[pos].1 = z;
        loop {
            if pos > 0 && list[pos - 1].1 > z {
                list.swap(pos - 1, pos);
                pos -= 1;
            } else if pos + 1 < n && list[pos + 1].1 < z {
                list.swap(pos, pos + 1);
                pos += 1;
            } else {
                break;
            }
        }
    }
    list.into_iter().map(|(idx, _)| idx).collect()
}
