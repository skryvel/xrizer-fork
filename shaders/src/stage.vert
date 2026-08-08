#version 450
// Renders a compositor stage override model (SetStageOverride_Async).
// The model transform is baked into the vertex buffer at upload, so
// positions are already in tracking space.
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec2 inUv;
layout(location = 0) out vec2 outUv;
layout(location = 1) out vec3 outWorldPos;
layout(push_constant, std430) uniform pc {
	mat4 viewProj;
};

void main() {
	outUv = inUv;
	outWorldPos = inPosition;
	gl_Position = viewProj * vec4(inPosition, 1.0f);
}
