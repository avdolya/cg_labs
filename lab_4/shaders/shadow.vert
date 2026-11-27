#version 450 core

layout(location = 0) in vec3 in_position;

layout(std140, set = 0, binding = 0) uniform GlobalUniforms {
	mat4 view_projection;
	mat4 model;
	vec4 camera_position;
	vec4 ambient;
	vec4 light_direction;
	vec4 light_color;
	vec4 albedo;
	mat4 light_view_projection;
	vec4 shadow_parameters;
	vec4 specular;
} global_uniforms;

void main() {
	// Перевожу вершину из координат модели в пространство света для записи глубины.
	gl_Position = global_uniforms.light_view_projection * global_uniforms.model * vec4(in_position, 1.0);
}
