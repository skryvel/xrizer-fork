#version 450
// Stage override fragment shader: primary color tint plus a vignette fading
// to the secondary color by 3D distance from the playspace origin, matching
// Compositor_StageRenderSettings. Single-channel (BC4) textures are handled
// by an RRR1 image view swizzle, so no greyscale logic is needed here.
layout(set = 0, binding = 0) uniform sampler2D tex;
layout(location = 0) in vec2 uv;
layout(location = 1) in vec3 worldPos;
layout(location = 0) out vec4 color;
layout(push_constant, std430) uniform pc {
	layout(offset = 64) vec4 primary;
	vec4 secondary;
	vec4 vignette; // x: inner radius, y: outer radius, z/w: unused
};

void main() {
	vec3 c = texture(tex, uv).rgb * primary.rgb;
	if (vignette.y > vignette.x) {
		float fade = smoothstep(vignette.x, vignette.y, length(worldPos));
		c = mix(c, secondary.rgb, fade);
	}
	color = vec4(c, 1.0f);
}
