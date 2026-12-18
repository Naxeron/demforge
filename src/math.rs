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
