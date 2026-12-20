//! Minimal, zero-dependency 3D math tailored for Source Engine Z-up coordinates
//! and Vulkan reverse-Z infinite perspective clip space.

#[derive(Debug, Clone, Copy)]
pub struct Mat4(pub [[f32; 4]; 4]); // column-major for GLSL

impl Mat4 {
    #[inline]
    pub fn mul(self, rhs: Mat4) -> Mat4 {
        let mut out = [[0.0f32; 4]; 4];
        for col in 0..4 {
            for row in 0..4 {
                out[col][row] = self.0[0][row] * rhs.0[col][0]
                    + self.0[1][row] * rhs.0[col][1]
                    + self.0[2][row] * rhs.0[col][2]
                    + self.0[3][row] * rhs.0[col][3];
            }
        }
        Mat4(out)
    }

    /// Right-handed Z-up look-at matrix from eye position and Source `QAngle` (pitch, yaw) in degrees.
    pub fn look_from_source_angles(eye: [f32; 3], pitch_deg: f32, yaw_deg: f32) -> Self {
        let fwd = source_angles_forward(pitch_deg, yaw_deg);
        let world_up = [0.0f32, 0.0, 1.0];
        let mut right = cross3(fwd, world_up);
        let rlen = len3(right);
        if rlen < 1e-5 {
            right = [0.0, -1.0, 0.0];
        } else {
            right = [right[0] / rlen, right[1] / rlen, right[2] / rlen];
        }
        let up = cross3(right, fwd);

        // Camera space: +X right, +Y up, -Z forward (standard OpenGL/Vulkan view convention)
        let bx = right;
        let by = up;
        let bz = [-fwd[0], -fwd[1], -fwd[2]];

        Mat4([
            [bx[0], by[0], bz[0], 0.0],
            [bx[1], by[1], bz[1], 0.0],
            [bx[2], by[2], bz[2], 0.0],
            [-dot3(bx, eye), -dot3(by, eye), -dot3(bz, eye), 1.0],
        ])
    }

    /// Vulkan reverse-Z infinite perspective matrix (`+Y` down, `z_ndc = near / (-z_eye)` in `(0, 1]`).
    pub fn perspective_reverse_z_vk(fov_y_deg: f32, aspect: f32, near: f32) -> Self {
        let f = 1.0 / (fov_y_deg.to_radians() * 0.5).tan();
        Mat4([
            [f / aspect.max(0.01), 0.0, 0.0, 0.0],
            [0.0, -f, 0.0, 0.0], // Vulkan clip space has +Y downward
            [0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, near, 0.0],
        ])
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `Mat4` is `[[f32; 4]; 4]`, 64 contiguous bytes, no padding.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr() as *const u8, 64) }
    }
}

/// Convert Source Engine `(pitch_deg, yaw_deg)` into a unit forward vector in Z-up world space.
/// In Source: `yaw = 0` is `+X`, `yaw = +90` is `+Y`, `pitch = +90` looks DOWN (`-Z`).
#[inline]
pub fn source_angles_forward(pitch_deg: f32, yaw_deg: f32) -> [f32; 3] {
    let p = pitch_deg.to_radians();
    let y = yaw_deg.to_radians();
    let cp = p.cos();
    [cp * y.cos(), cp * y.sin(), -p.sin()]
}

#[inline]
pub fn source_angles_right(yaw_deg: f32) -> [f32; 3] {
    let y = yaw_deg.to_radians();
    [y.sin(), -y.cos(), 0.0]
}

#[inline]
pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

/// Convert a Source Engine 4:3 horizontal FOV (`fov_desired`, `viewmodel_fov`, Sniper zoom `20°`)
/// into exact vertical FOV (`fov_y_deg`) for perspective projection at any aspect ratio.
///
/// Matches Valve `ScaleFOVByWidthRatio(fov_43, aspect / (4/3))` followed by `CalcFovY(fov_x, aspect)`
/// (`game/client/view.cpp:1136`, `engine/gl_rmain.cpp:450`): the viewport aspect cancels out, giving
/// `tan(fov_y / 2) = tan(fov_43 / 2) * (3 / 4)`.
/// Examples: `90° -> 73.74°`, `75° -> 59.84°`, `70° -> 55.41°`, `54° -> 41.83°`, `20° -> 15.07°`.
#[inline]
pub fn source_fov_43_to_fov_y(fov_43_deg: f32) -> f32 {
    let half_rad = (fov_43_deg.clamp(5.0, 160.0) * 0.5).to_radians();
    (half_rad.tan() * 0.75).atan().to_degrees() * 2.0
}

/// Project a 3D Source world-space point into 2D viewport screen coordinates using the active
/// Vulkan reverse-Z `view_proj` matrix. Returns `None` if the point is behind the camera
/// (matching Source Engine `GetVectorInHudSpace` / `FrustumTransform` `w < 0.001` rejection).
#[inline]
pub fn project_world_to_screen(
    view_proj: Mat4,
    world: [f32; 3],
    vp_min: [f32; 2],
    vp_size: [f32; 2],
) -> Option<[f32; 2]> {
    let m = view_proj.0;
    let cx = m[0][0] * world[0] + m[1][0] * world[1] + m[2][0] * world[2] + m[3][0];
    let cy = m[0][1] * world[0] + m[1][1] * world[1] + m[2][1] * world[2] + m[3][1];
    let cw = m[0][3] * world[0] + m[1][3] * world[1] + m[2][3] * world[2] + m[3][3];
    if cw < 0.001 {
        return None;
    }
    let inv_w = 1.0 / cw;
    let ndc_x = cx * inv_w;
    let ndc_y = cy * inv_w;
    Some([
        vp_min[0] + (ndc_x * 0.5 + 0.5) * vp_size[0],
        vp_min[1] + (ndc_y * 0.5 + 0.5) * vp_size[1],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_fov_43_to_fov_y_matches_valve_projection() {
        // Exact Valve ScaleFOVByWidthRatio + CalcFovY: 2 * atan(tan(fov43/2) * 3/4)
        assert!((source_fov_43_to_fov_y(90.0) - 73.73980).abs() < 1e-3);
        assert!((source_fov_43_to_fov_y(75.0) - 59.84044).abs() < 1e-3);
        assert!((source_fov_43_to_fov_y(70.0) - 55.41293).abs() < 1e-3);
        assert!((source_fov_43_to_fov_y(54.0) - 41.82812).abs() < 1e-3);
        assert!((source_fov_43_to_fov_y(20.0) - 15.06676).abs() < 1e-3);
    }
}
